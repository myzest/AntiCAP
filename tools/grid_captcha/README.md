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

## 9. 题目图 OCR（question_raw.png → 文字）

题目 OCR 默认沿用 RapidOCR 官方中文 OCR 库，不再依赖项目自训练 GridQuestion ONNX。`question_raw.png` 文件名保持不变；在当前采集链路中，它实际是增强后的 question 图。

默认调用方式：

```python
from AntiCAP import Handler

handler = Handler()
text = handler.Grid_Question_OCR(question_base64)
```

内部使用 RapidOCR 的单行识别模式：

```python
engine(image, use_det=False, use_cls=False, use_rec=True)
```

说明：当前 question 图已经是裁剪后的单行题目图，默认文本检测 `use_det=True` 会在这些低高度图片上大量漏检，因此应关闭检测，直接走识别。

### 9.1 依赖

```bash
python -m pip install rapidocr
```

项目依赖文件已加入 `rapidocr`。RapidOCR 会使用其官方模型完成中文 OCR。

### 9.2 100 条中文样本评估

评估脚本：

```bash
python /Users/zest/myworks/AntiCAP/tools/grid_captcha/eval_rapidocr_question_ocr.py \
  --collector-output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output \
  --collector-output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output_70 \
  --mode rec \
  --out /Users/zest/myworks/AntiCAP/work/grid_question_ocr/rapidocr_eval_100_rec.json
```

结果：

```text
total: 100
exact: 95 / 100
exactRate: 95.00%
charAccuracyAvg: 99.00%
avg time: 28.6 ms / image
```

`Grid_Question_OCR` 默认会对 RapidOCR 原始输出做轻量清洗：仅保留中文和数字，去除 `#` 等噪声。按该清洗口径，当前 100 条样本为：

```text
clean exact: 99 / 100
```

唯一剩余错误是漏掉末尾字：

```text
target: 正好4个萝卜
pred:   正好4个萝
```

### 9.3 AntiCAP 接口细节

默认 RapidOCR：

```python
text = handler.Grid_Question_OCR(question_base64)
```

返回细节：

```python
result = handler.Grid_Question_OCR(question_base64, return_detail=True)
```

典型返回：

```json
{
  "text": "少于4个番茄",
  "rawText": "少于4个番茄",
  "method": "rapidocr_rec",
  "score": 0.91,
  "requestedUseGpu": false,
  "useGpu": false,
  "useDet": false,
  "useCls": false,
  "cleanRule": "keep_chinese_and_digits"
}
```

### 9.4 兼容模式

自训练 GridQuestion ONNX 已从项目默认模型中移除。为兼容历史实验，仍保留显式 fallback：

```python
# .pt -> 历史 PyTorch CRNN-CTC 权重，仅用于实验回放
text = handler.Grid_Question_OCR(
    question_base64,
    question_ocr_model_path="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/model_100_onnx/best.pt",
)

# .onnx -> 显式 ONNX fallback，必须传 charset_path
text = handler.Grid_Question_OCR(
    question_base64,
    question_ocr_model_path="/absolute/path/to/custom.onnx",
    charset_path="/absolute/path/to/charset.txt",
)

# .json -> 相似度索引 OCR，仅作为历史小样本 fallback
text = handler.Grid_Question_OCR(
    question_base64,
    question_ocr_model_path="/Users/zest/myworks/AntiCAP/work/grid_question_ocr/question_index.json",
)
```

### 9.5 后续重点

题目文字识别不再靠采样扩充解决。题材更新时，真正需要扩充的是九宫格图片目标检测/分类能力，而不是题目 OCR。
