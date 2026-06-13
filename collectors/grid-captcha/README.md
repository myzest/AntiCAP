# Generic Grid CAPTCHA Collector

通用九宫格验证码数据采集模块。当前模块只负责采集训练数据：监听或读取 `gridClickGet` 风格响应，解密图片，保存原始响应、顶部问题图、9 张 grid 图片、合成图和 labels 骨架。

> 参考实现来源：`/Users/zest/myworks/youku-client` 中已跑通的九宫格接口采集、V0020 图片解密和拼图逻辑。当前模块命名和目录保持通用，不绑定具体站点。

## 不做的事情

- 不提交验证码
- 不调用 `gridClickVerify`
- 不自动点击
- 不做 LLM/VLM 识别
- 不生成 mock 数据

所有样本必须来自：

1. 本地真实 `gridClickGet` 响应 JSON；或
2. Playwright 实际监听到的 `gridClickGet` 响应。

## 目录结构

```text
/Users/zest/myworks/AntiCAP/collectors/grid-captcha/
├── collect-grid-captcha.js
├── README.md
├── lib/
│   ├── response_parser.cjs
│   ├── sample_writer.cjs
│   ├── image_assembler.cjs
│   └── decryptors/
│       └── v0020_decrypt.cjs
└── output/
    ├── raw/
    ├── images/
    ├── assembled/
    └── labels/
```

## 依赖

需要 Node.js 以及：

```bash
npm install playwright sharp canvas
```

当前机器可先检查：

```bash
node -e "for (const m of ['playwright','sharp','canvas']) { console.log(m, require.resolve(m)); }"
```

## 模式 A：读取本地真实响应 JSON

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --input /absolute/path/raw-response.json \
  --source-type baxia-grid
```

可选指定输出目录：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --input /absolute/path/raw-response.json \
  --output /Users/zest/myworks/AntiCAP/collectors/grid-captcha/output \
  --source-type baxia-grid \
  --source-url /absolute/path/raw-response.json
```

支持的输入形态：

```json
{ "images": [], "questionText": "...", "encryptToken": "..." }
```

或：

```json
{ "code": "0", "data": { "images": [], "questionText": "...", "encryptToken": "..." } }
```

或监听日志形态：

```json
{ "url": "...gridClickGet...", "body": { "data": { "images": [] } } }
```

## 模式 B：打开页面并监听接口

打开空白浏览器，手工导航到验证码页面：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headful \
  --keep-open
```

直接打开指定页面或 punishUrl：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headful \
  --url "https://example.com/punish?..." \
  --source-type baxia-grid \
  --timeout 60000
```

无头监听：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headless \
  --url "https://example.com/punish?..." \
  --timeout 60000
```

浏览器模式只处理 URL 中包含 `gridClickGet` 的响应。

## 输出

每个样本一个 `sampleId`，例如：

```text
grid_20260613123045_ab12cd34
```

输出文件：

```text
output/raw/{sampleId}.json
output/images/{sampleId}/question.webp
output/images/{sampleId}/question_raw.png
output/images/{sampleId}/grid_0_{imageId}.webp
output/images/{sampleId}/grid_1_{imageId}.webp
...
output/images/{sampleId}/grid_8_{imageId}.webp
output/assembled/{sampleId}.png
output/labels/{sampleId}.json
```

`labels/{sampleId}.json` 骨架：

```json
{
  "sampleId": "...",
  "sourceType": "baxia-grid",
  "sourceUrl": "...",
  "punishUrl": "...",
  "questionImage": "images/{sampleId}/question.webp",
  "questionRawImage": "images/{sampleId}/question_raw.png",
  "gridImages": [
    { "index": 0, "imageId": "...", "path": "images/{sampleId}/grid_0_xxx.webp" }
  ],
  "assembledImage": "assembled/{sampleId}.png",
  "questionDescription": "",
  "objects": [],
  "yoloAnnotations": [],
  "createdAt": "..."
}
```

## 后续标注建议

`question_raw.png` 是对原始 `question.webp` 做左右切半、缩放和 50% blend 后得到的清晰题目图。文件名沿用当前约定；它不是未处理 raw 图。后续新样本会由采集器自动同时输出 `question.webp` 和 `question_raw.png`。

- 分类模型：给每个 `gridImages[]` 补 `className`，再导出到 ImageFolder。
- YOLO 模型：在 `objects[]` 或 `yoloAnnotations[]` 中补 bbox，再转 YOLO label。
- 顶部题目：先人工补 `questionDescription`，后续再接 OCR/规则解析。

## 全自动采集循环

采集 N 个真实九宫格样本：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headful \
  --url "https://example.com/punish?..." \
  --source-type baxia-grid \
  --target-count 30 \
  --auto \
  --timeout 300000
```

默认行为：

1. 打开 `--url`；
2. 监听真实 `gridClickGet` 响应；
3. 对响应按 `questionText + images[].content + encryptToken` 做 SHA256 去重；
4. 每个唯一响应落盘为一个真实样本；
5. 自动尝试点击常见刷新按钮：
   - `#click-refresh`
   - `.nc_refresh`
   - `[aria-label*=刷新]`
   - `[title*=刷新]`
6. 找不到刷新按钮则 reload 页面；
7. 达到 `--target-count` 或 `--timeout` 后退出。

如果页面刷新按钮不是默认选择器，可以指定：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headful \
  --url "https://example.com/punish?..." \
  --target-count 100 \
  --auto \
  --refresh-selector "#click-refresh,.my-refresh-button" \
  --timeout 900000
```

如果只想 reload 页面，不点刷新按钮：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headful \
  --url "https://example.com/punish?..." \
  --target-count 100 \
  --auto \
  --no-refresh-click
```

如果需要复用登录态/会话，可以使用持久浏览器目录：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headful \
  --user-data-dir /Users/zest/myworks/AntiCAP/collectors/grid-captcha/.pw-profile \
  --url "https://example.com/punish?..." \
  --target-count 100 \
  --auto
```

或者使用 Playwright storage state：

```bash
node /Users/zest/myworks/AntiCAP/collectors/grid-captcha/collect-grid-captcha.js \
  --headful \
  --storage-state /absolute/path/storage-state.json \
  --url "https://example.com/punish?..." \
  --target-count 100 \
  --auto
```

全自动采集仍然只做数据采集，不会提交验证码、不会自动点答案、不会调用识别模型。
