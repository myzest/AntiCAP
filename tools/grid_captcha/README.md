# 九宫格语义验证码本地分类流水线

这个目录用于先把“顶部题目 + 下方 3x3 图片格子”的验证码做成可训练数据，再训练轻量分类/识别模型，并逐步接入 AntiCAP 主包。当前题目图 OCR 已提供第一版默认 ONNX 推理入口。

## 1. 分析单张样例布局

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/analyze_layout.py \
  /absolute/path/captcha.png \
  --out /Users/zest/myworks/AntiCAP/work/grid/layout.json \
  --annotated /Users/zest/myworks/AntiCAP/work/grid/layout_annotated.png
```

输出会打印：图片尺寸、顶部题目区域、九宫格区域、9 个 tile 坐标，并保存带框预览图。

如果自动识别不准，手工指定九宫格：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/analyze_layout.py \
  /absolute/path/captcha.png \
  --grid-bbox 12,80,300,300 \
  --question-bbox 0,0,324,80 \
  --gap 2
```

`--grid-bbox` 支持 `x,y,w,h`，也支持 `xyxy:x1,y1,x2,y2`。

## 2. 自动切出 9 个 tile

单张：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/slice_tiles.py \
  /absolute/path/captcha.png \
  --layout /Users/zest/myworks/AntiCAP/work/grid/layout.json \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid/sliced
```

批量目录：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/slice_tiles.py \
  /absolute/path/raw_captchas \
  --grid-bbox 12,80,300,300 \
  --question-bbox 0,0,324,80 \
  --gap 2 \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid/sliced
```

输出结构示例：

```text
/Users/zest/myworks/AntiCAP/work/grid/sliced/sample001/
├── layout.json
├── question.png
├── tile_01.png
├── ...
└── tile_09.png
```

## 3. 半自动标注

逐张显示 tile，输入类别名，脚本会保存到 `dataset_raw/class_name/`：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/label_tiles.py \
  /Users/zest/myworks/AntiCAP/work/grid/sliced \
  --dataset-dir /Users/zest/myworks/AntiCAP/work/grid/dataset_raw
```

如果类别固定，建议加白名单，避免输错：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/label_tiles.py \
  /Users/zest/myworks/AntiCAP/work/grid/sliced \
  --dataset-dir /Users/zest/myworks/AntiCAP/work/grid/dataset_raw \
  --classes car,bus,bike,traffic_light,background
```

## 4. 生成训练/验证集

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/split_dataset.py \
  /Users/zest/myworks/AntiCAP/work/grid/dataset_raw \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid/dataset \
  --val-ratio 0.2
```

输出为 PyTorch `ImageFolder` 结构：

```text
/Users/zest/myworks/AntiCAP/work/grid/dataset/
├── train/class_name/*.png
└── val/class_name/*.png
```

## 5. 训练轻量分类模型

默认使用 `mobilenet_v3_small`，适合先快速跑通。脚本默认不下载预训练权重，保持本地离线；如果你本机已有 torchvision 缓存或允许下载，可加 `--pretrained`。

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/train_classifier.py \
  /Users/zest/myworks/AntiCAP/work/grid/dataset \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid/model_mbv3 \
  --model mobilenet_v3_small \
  --epochs 20 \
  --batch-size 32
```

可选模型：`mobilenet_v3_small`、`mobilenet_v3_large`、`resnet18`、`efficientnet_b0`。

如果要导出 ONNX：

```bash
pip install onnx
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/train_classifier.py \
  /Users/zest/myworks/AntiCAP/work/grid/dataset \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid/model_mbv3 \
  --export-onnx
```

产物：

```text
best.pt       # 验证集最佳 PyTorch 权重
last.pt       # 最后一轮权重
classes.json  # 类别、输入尺寸、归一化参数
best.onnx     # 可选
```

## 6. 本地预测九宫格

先以“题目已解析成目标类别”的方式预测，例如目标类别是 `car`：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/predict_grid.py \
  /absolute/path/captcha.png \
  --layout /Users/zest/myworks/AntiCAP/work/grid/layout.json \
  --model-path /Users/zest/myworks/AntiCAP/work/grid/model_mbv3/best.pt \
  --target car \
  --threshold 0.5
```

输出每格类别和置信度，最后给出类似：

```text
selected: [1, 4, 7]
```

后续再把“题目 OCR/解析 → target 类别 → 九宫格分类 → 返回编号”封装进 AntiCAP 的 `Handler.Grid_Select(...)`。

## 7. YOLO 标注骨架（通用九宫格目标检测）

当前推荐先导出 **tile 模式**，每张 3x3 小图作为一张 YOLO 标注图片。导出器只复制真实采集图片、生成目录和空标签文件，不会伪造 bbox。

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/export_yolo_dataset.py \
  --collector-output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid_yolo/dataset_tiles \
  --mode tiles \
  --classes 萝卜,卷心菜,生姜,辣椒,绿色的番茄,大蒜,蘑菇,红色的番茄,黄瓜,洋葱,番茄,南瓜,白色的洋葱,紫色的洋葱,黄色的辣椒 \
  --empty-labels
```

输出结构：

```text
/Users/zest/myworks/AntiCAP/work/grid_yolo/dataset_tiles/
├── data.yaml
├── manifest.json
├── images/train
├── images/val
├── labels/train
└── labels/val
```

`manifest.json` 会记录每张 tile 对应的原始样本、题目图 `question_raw.png`、assembled 图和格子编号，方便标注时回看题目语义。

类别列表不要过早写死。不同数据源可以使用不同 `--classes`，也可以决定是否合并细分类，例如把“红色的番茄/绿色的番茄/番茄”合并为一个 `番茄`，或保留颜色作为独立类别。

## 8. AntiCAP 通用调用语义草案

第一版入口：

```python
result = handler.Grid_Select(
    question_base64,
    grid_base64,
    target="苹果",
    yolo_model_path="/abs/best.pt",
)
```

兼容语义：

- `question_base64`：清晰题目图；当前采集器输出为 `/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output/images/{sampleId}/question_raw.png`。
- `grid_base64`：默认按 assembled 图处理，即顶部题目 + 下方九宫格；也可通过 `source_mode="grid"` 传纯九宫格图。
- `target`：规则层目标类别；YOLO 只输出每个 tile 的 objects，不直接输出答案编号。
- `grid_bbox="x,y,w,h"`：可显式指定九宫格区域，用于兼容非当前采集器布局。
- `source_mode`：`"auto"`、`"assembled"` 或 `"grid"`。
- `target_aliases`：可传同义词/类别映射，例如 `{"番茄": ["红色的番茄", "绿色的番茄"]}`。

返回编号规则保持：

```text
1 2 3
4 5 6
7 8 9
```

## 9. 题目图 OCR 模型（question_raw.png → 文字）

题目 OCR 只使用真实采集样本，不自动伪造标签、bbox 或题目文本。`question_raw.png` 文件名保持不变；在当前采集链路中，它实际是增强后的 question 图。

当前主包默认模型为：

```text
/Users/zest/myworks/AntiCAP/AntiCAP/AntiCAP-Models/[AntiCAP]-GridQuestion-OCR.onnx
/Users/zest/myworks/AntiCAP/AntiCAP/AntiCAP-Models/[AntiCAP]-GridQuestion-CharSets.txt
```

### 9.1 训练标签来源

训练标签来自采集输出中的中文 `questionDescription` 字段：

```text
/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output/labels/{sampleId}.json
/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output_70/labels/{sampleId}.json
```

字段示例：

```json
"questionDescription": "正好4个萝卜"
```

如需人工补标，可逐张打开 `question_raw.png` 并输入题目文字：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/label_question_text.py \
  --collector-output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output \
  --open-image
```

如需覆盖已有标注：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/label_question_text.py \
  --collector-output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output \
  --open-image \
  --overwrite
```

### 9.2 导出 OCR 数据集

当前 100 张中文样本导出命令：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/export_question_ocr_dataset.py \
  --collector-output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output \
  --collector-output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output_70 \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid_question_ocr/dataset_100 \
  --val-ratio 0.2 \
  --seed 2026
```

输出：

```text
/Users/zest/myworks/AntiCAP/work/grid_question_ocr/dataset_100/
├── charset.json
├── manifest.json
├── train.jsonl
├── val.jsonl
└── images/
```

如果没有填写 `questionDescription`，导出器会跳过空标签并在汇总中报告。

### 9.3 训练并导出 CRNN-CTC ONNX

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/train_question_ocr.py \
  /Users/zest/myworks/AntiCAP/work/grid_question_ocr/dataset_100 \
  --out-dir /Users/zest/myworks/AntiCAP/work/grid_question_ocr/model_100_onnx \
  --epochs 300 \
  --batch-size 16 \
  --lr 0.001 \
  --device cpu \
  --export-onnx
```

主要产物：

```text
/Users/zest/myworks/AntiCAP/work/grid_question_ocr/model_100_onnx/
├── best.pt
├── best.onnx
├── classes.json
└── [AntiCAP]-GridQuestion-CharSets.txt
```

第一版原型数据量为 100 张中文样本，当前验证集 exact 为 `16/20`。ONNXRuntime 评估与 PyTorch 输出一致：train `75/80`，val `16/20`，适合作为 ONNX 接入验证模型。

### 9.4 本地预测题目文字

PyTorch 权重预测：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/predict_question_ocr.py \
  /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output/images/{sampleId}/question_raw.png \
  --model-path /Users/zest/myworks/AntiCAP/work/grid_question_ocr/model_100_onnx/best.pt
```

主包默认 ONNX 推理：

```python
from AntiCAP import Handler

handler = Handler()
text = handler.Grid_Question_OCR(question_base64)
```

默认预处理与训练保持一致：灰度、`image_height=48`、`max_width=384`、归一化 `(x - 0.5) / 0.5`；ONNX 输出按 `[T, B, C]` 使用 CTC greedy decode，`blank_id=0`。

如需返回细节或指定自定义 ONNX/charset：

```python
result = handler.Grid_Question_OCR(
    question_base64,
    question_ocr_model_path="/Users/zest/myworks/AntiCAP/AntiCAP/AntiCAP-Models/[AntiCAP]-GridQuestion-OCR.onnx",
    charset_path="/Users/zest/myworks/AntiCAP/AntiCAP/AntiCAP-Models/[AntiCAP]-GridQuestion-CharSets.txt",
    return_detail=True,
)
```

后续自动链路可以是：

```python
question_text = handler.Grid_Question_OCR(question_base64)
target = parse_question_text(question_text)  # 规则层：例如“正好4个萝卜” -> “萝卜”
result = handler.Grid_Select(question_base64, grid_base64, target=target, yolo_model_path="/abs/yolo/best.pt")
```

### 9.5 兼容模式：.pt 与相似度索引

最终项目模型格式应使用 `.onnx` 模型 + charset 文件。为兼容前期实验，`Handler.Grid_Question_OCR()` 仍会根据后缀自动选择：

```python
# .pt -> PyTorch CRNN-CTC 权重，适合训练调试阶段
text = handler.Grid_Question_OCR(
    question_base64,
    question_ocr_model_path="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/model_100_onnx/best.pt",
)

# .json -> 相似度索引 OCR，仅作为小样本/历史实验 fallback
text = handler.Grid_Question_OCR(
    question_base64,
    question_ocr_model_path="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/question_index.json",
)
```

### 9.6 后续数据扩充重点

建议滚动扩充到 `300~500+` 中文样本，重点补充易混淆类别：

- 黄瓜 / 南瓜
- 大蒜 / 生姜
- 1 / 4
- 紫色 / 绿色
- 蘑菇 / 洋葱
