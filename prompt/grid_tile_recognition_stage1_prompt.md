# AntiCAP 九宫格 tile 识别第一阶段提示词

你现在接手本地项目：

`/Users/zest/myworks/AntiCAP`

请全程使用中文回复。

## 任务背景

AntiCAP 是一个 Python 图像识别库，本次工作只涉及本地已有样本的数据整理、索引构建和人工标注工具开发。

核心入口文件：

`/Users/zest/myworks/AntiCAP/AntiCAP/core.py`

核心类：

`Handler`

当前已经完成“九宫格题目文字 OCR”方向调整，默认使用 RapidOCR：

```python
handler.Grid_Question_OCR(question_base64)
```

相关文件：

- `/Users/zest/myworks/AntiCAP/AntiCAP/modules/grid_question_ocr.py`
- `/Users/zest/myworks/AntiCAP/tools/grid_captcha/eval_rapidocr_question_ocr.py`
- `/Users/zest/myworks/AntiCAP/tools/grid_captcha/question_ocr_test.html`
- `/Users/zest/myworks/AntiCAP/tools/grid_captcha/serve_question_ocr_test.py`
- `/Users/zest/myworks/AntiCAP/tools/grid_captcha/README.md`

请保留现有 RapidOCR 默认逻辑，不要回退到自训练 GridQuestion ONNX。

## 本次目标

开始第一阶段“九宫格 tile 图片识别”的数据准备工作。

当前样本来自本地目录：

```text
/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output
/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output_70
```

每份样本包含 9 个 tile，共 100 份样本，约 900 个 tile。

每个 label JSON 中包含：

- `questionDescription`
- `gridImages[].imageId`
- `gridImages[].path`
- `assembledImage`
- `questionRawImage`

但目前没有：

- tile 类别标签
- bbox 标注
- YOLO annotations

因此不要训练 YOLO，不要生成伪标签，不要生成伪 bbox。

## 推荐路线

优先构建 tile 分类数据准备流程：

### 1. 解析题目规则

新增：

```text
/Users/zest/myworks/AntiCAP/tools/grid_captcha/parse_question_rule.py
```

支持解析示例：

```text
少于3个卷心菜
正好4个黄瓜
只有1个紫色的洋葱
至少2个红色的辣椒
正好1个卷心菜且是绿色
```

输出字段包括：

- `operator`
- `count`
- `target`
- `targetNormalized`
- `object`
- `color`
- `ok`

### 2. 构建 tile index

新增：

```text
/Users/zest/myworks/AntiCAP/tools/grid_captcha/build_tile_index.py
```

读取两个 collector output 下的 `labels/*.json`，遍历 `gridImages`，按 `imageId` 去重，输出：

```text
/Users/zest/myworks/AntiCAP/work/grid_tile_recognition/tile_index.json
```

索引内容包括：

- total samples
- total tiles
- unique imageId 数
- 每个 imageId 的所有出现位置
- sampleId
- tileNumber 1-9
- tileIndex 0-8
- tile path
- questionDescription
- parsedQuestion
- collectorOutput
- assembledImage
- questionRawImage

### 3. 打印统计结果

运行 `build_tile_index.py` 后打印：

- total samples
- total tiles
- unique imageId 数
- question target 分布
- imageId 复用分布
- imageId 只出现一次/多次数量
- 估算需要人工确认的 unique imageId 数量
- 未能解析的题目数量

### 4. 如果统计合理，再继续生成本地人工标注页面

新增：

```text
/Users/zest/myworks/AntiCAP/tools/grid_captcha/serve_tile_labeler.py
/Users/zest/myworks/AntiCAP/tools/grid_captcha/tile_labeler.html
```

页面功能：

- 显示 `questionDescription`
- 显示 `question_raw.png`
- 显示 9 个 tile
- 展示解析出的 target
- 用户点击满足完整题目规则的 tile（target + operator/count + color）
- 保存人工确认结果到：

```text
/Users/zest/myworks/AntiCAP/work/grid_tile_recognition/tile_labels.json
```

保存结构：

```json
{
  "samples": {
    "sampleId": {
      "questionDescription": "...",
      "parsedQuestion": {},
      "positiveTiles": [1, 4, 8],
      "negativeTiles": [2, 3, 5, 6, 7, 9],
      "target": "黄瓜"
    }
  },
  "imageIdLabels": {
    "imageId": {
      "className": "黄瓜",
      "sourceSampleId": "...",
      "confirmed": true
    }
  }
}
```

关键要求：

- 只保存人工点击确认的结果
- 只根据相同 `imageId` 做标签传播
- 不伪造 label
- 不伪造 bbox
- 不生成 mock 数据
- 不训练模型
- 不访问外部服务
- 不提交采集输出和 work 目录

## 文件边界

只处理以下项目目录内文件：

```text
/Users/zest/myworks/AntiCAP
```

不要处理无关用户目录、系统凭据、浏览器凭据或外部账号数据。

## Git 注意

不要提交以下目录：

```text
/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output/
/Users/zest/myworks/AntiCAP/collectors/grid-captcha/output_70/
/Users/zest/myworks/AntiCAP/work/
/Users/zest/myworks/AntiCAP/runs/
```

这些目录应保持 ignored。

## 请执行

现在开始第一阶段：

A. 新增 `parse_question_rule.py`  
B. 新增 `build_tile_index.py`  
C. 基于 `output` 和 `output_70` 构建 `tile_index.json`  
D. 打印统计结果  
E. 如果统计结果合理，再生成 `serve_tile_labeler.py` 和 `tile_labeler.html`

请输出关键结果、生成的文件路径和统计摘要。
