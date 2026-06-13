你现在在 /Users/zest/myworks/AntiCAP 项目中工作。我的目标是实现一个“通用九宫格验证码数据采集模块”，用于采集训练 YOLO/视觉模型的数据集。

注意：

- 这个模块不要和 youku 名字绑定。
- youku-client 只是参考项目，里面已有可复用的九宫格接口采集、图片解密、拼图合成逻辑。
- 新模块应该设计成 generic grid captcha collector，后续可以适配不同站点的九宫格验证码。

请参考另一个项目 /Users/zest/myworks/youku-client 中已经跑通的九宫格相关代码，不要从头猜逻辑，优先定位并复用以下文件：

1. 九宫格接口响应获取参考：
   - /Users/zest/myworks/youku-client/handler/click.js
   - 重点看：
     - gridClickGet()
     - parsePunishUrl()
   - gridClickGet 返回的数据里包含：
     - images[].content
     - images[].imageId
     - images[].index
     - questionText
     - encryptToken

2. 根据接口响应解密图片：
   - /Users/zest/myworks/youku-client/utils/v0020_decrypt.cjs
   - 核心函数：
     - decryptImages(gridClickData)
     - decryptContent(contentBase64)
     - decryptOne(encryptedPayload)
   - 当前逻辑是：
     - content/questionText 先 base64 decode
     - 去掉前 4 字节 raw.subarray(4)
     - AES-128-CBC 解密
     - 输出 RIFF/WebP Buffer
   - decryptImages() 返回 Map：
     - imageId -> WebP Buffer
     - grid\_${index} -> WebP Buffer
     - question -> WebP Buffer

3. 老 WASM 版本解密，可作为对照：
   - /Users/zest/myworks/youku-client/utils/wasm_decrypt.cjs
   - 当前优先使用 v0020_decrypt.cjs，因为它是纯 JS 还原版。

4. 合成九宫格大图：
   - /Users/zest/myworks/youku-client/utils/image_assembler.cjs
   - 核心函数：
     - assemble(apiData, decryptedMap)
   - 它会把顶部 question 图片和 3x3 grid 拼成 assembled_grid.png。
   - 注意：question 图片有“左右对折重叠”的处理逻辑，直接复用这个函数。

5. Playwright 抓接口响应和调用解密/拼图的示例：
   - /Users/zest/myworks/youku-client/utils/playwright_click.js
   - 重点看：
     - page.on("response") 监听 gridClickGet/gridClickReplace/gridClickVerify
     - \_decryptFromLogs(logs)
     - \_updateFromReplace(replaceBody, decryptedMap, gridCells)
     - \_saveCaptchaFiles(dir, assembledBuf, decryptedMap, gridCells)

6. 参考的一条龙打开脚本：
   - /Users/zest/myworks/youku-client/scripts/punish-chain/sms-slider-open-grid.js
   - 它完成：
     - SMS#1 获取滑块 punishUrl
     - Playwright 完成滑块
     - SMS#2 获取九宫格 punishUrl
     - Playwright 打开九宫格页面
   - 这个脚本只能作为采集入口参考，不要把 AntiCAP 的目录命名成 youku。

请在 AntiCAP 中实现一个独立、通用的采集模块，建议结构：

/Users/zest/myworks/AntiCAP/
collectors/grid-captcha/
collect-grid-captcha.js
README.md
lib/
decryptors/
v0020_decrypt.cjs
image_assembler.cjs
sample_writer.cjs
response_parser.cjs
output/
raw/
images/
assembled/
labels/

采集输出建议：

每次 gridClickGet 保存一个 sampleId，例如时间戳+随机串：

output/raw/{sampleId}.json

- 原始 gridClickGet response body
- sourceType，例如 "baxia-grid" 或 "generic-grid"
- sourceUrl / punishUrl
- images: [{ imageId, index }]
- encryptToken
- createdAt

output/images/{sampleId}/

- question.webp 或 question.png
- grid*0*{imageId}.webp
- grid*1*{imageId}.webp
- ...
- grid*8*{imageId}.webp

output/assembled/{sampleId}.png

- 顶部问题图 + 九宫格合成图，来自 image_assembler.cjs 的 assemble()

output/labels/{sampleId}.json

- sampleId
- sourceType
- questionImage
- gridImages: [{ index, imageId, path }]
- assembledImage
- questionDescription: ""
- objects: []
- yoloAnnotations: []
- createdAt

请先不要实现验证码提交，也不要集成自动点击。当前任务只做：

1. 监听/读取 gridClickGet 类型响应；
2. 保存原始响应 JSON；
3. 从响应中解密 questionText 和 images[].content；
4. 落盘 9 张 grid 图片和顶部 question 图片；
5. 生成 assembled_grid.png；
6. 生成后续训练用 labels JSON 骨架。

入口需要支持两种模式：

A. 读取本地响应 JSON 生成样本：
node collectors/grid-captcha/collect-grid-captcha.js --input raw-response.json

B. 打开页面并监听接口：
node collectors/grid-captcha/collect-grid-captcha.js --headful

代码命名要求：

- 不要出现 youku-grid 这种目录名。
- 可以在注释里说明“参考来源为 youku-client”，但模块名必须是通用的。
- 推荐使用：
  - grid-captcha
  - generic-grid
  - baxia-grid
  - grid-click
  - visual-grid-collector

如果需要定位参考函数，请用 rg 搜：

rg -n "decryptImages|gridClickGet|questionText|image_assembler|assembled_grid|\_decryptFromLogs|v0020_decrypt" /Users/zest/myworks/youku-client
