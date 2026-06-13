#!/usr/bin/env python3
# coding: utf-8
"""Small CRNN-CTC model for grid CAPTCHA question text OCR."""

from __future__ import annotations

from typing import List

import torch
from torch import nn


class QuestionCRNN(nn.Module):
    """A compact grayscale CRNN for short Chinese question images.

    Input shape: [B, 1, H, W], default H=48.
    Output shape: [T, B, C] for nn.CTCLoss.
    """

    def __init__(self, num_classes: int, hidden_size: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),          # H/2, W/2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),          # H/4, W/4
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),          # H/8, keep width steps
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.1,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x).mean(dim=2)  # [B, C, W']; ONNX-friendly height pooling.
        sequence = features.permute(2, 0, 1)  # [T, B, C]
        output, _ = self.rnn(sequence)
        return self.fc(output)


def ctc_greedy_decode(logits: torch.Tensor, charset: List[str], blank_id: int = 0) -> List[str]:
    """Decode [T, B, C] logits with CTC collapse."""
    pred = logits.argmax(dim=2).detach().cpu().transpose(0, 1).tolist()
    texts: List[str] = []
    for seq in pred:
        chars = []
        prev = blank_id
        for idx in seq:
            if idx != blank_id and idx != prev:
                chars.append(charset[idx])
            prev = idx
        texts.append("".join(chars))
    return texts
