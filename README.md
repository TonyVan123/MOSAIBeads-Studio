# MOSAIBeads Studio

把照片、插画或规则拼豆图转成可以照着摆豆的图纸。选择你手里的品牌和套装，比较细节与用豆量，在浏览器里修几颗豆，最后导出图纸和采购清单。图片处理、调参和文件读写都在本机完成。

**[下载 Windows x64 便携版](https://github.com/TonyVan123/MOSAIBeads-Studio/releases/tag/v0.1.0)** · [评测与效果对比](benchmarks/STAGE5.md) · [Excel 操作与打印说明](benchmarks/STAGE4.md)

![五张公开样图与最传神、综合平衡、最易制作三种方案，标有尺寸和豆量](benchmarks/results/pareto.png)

示例图片依次为 Wikipe-tan、Moraine Lake、Tux、Chelsea 和 Astronaut。Wikipe-tan 由 Kasuga 绘制，Tux 由 Larry Ewing 使用 The GIMP 绘制。对比图使用 CC BY-SA 3.0，完整来源见[素材署名](THIRD_PARTY_NOTICES.md)。

## 第一次制作

1. 在发布页的 **Assets** 下载 `MOSAIBeads.exe`，保存到任意可运行程序的目录，双击启动。首次启动需要解压内置资源；浏览器将打开本机地址。保留控制台窗口，使用结束后在其中按 Ctrl+C。无需安装 Python、Node、Excel 或 GPU 驱动。
2. 在「图像转图纸」选 **Chelsea**，或上传自己的图片。先选品牌，再设横向豆数、最多用色和缺货色号。MARD 提供 221 色、291 色和零售套装，另有 Perler Midi、Hama Midi、Artkal S。
3. 想减少用豆时，打开「智能调参」。例如要沿用手边的板宽和色板，就勾选锁定这两项，再比较「最传神」「综合平衡」「最易制作」。点击「载入编辑器」，用画笔、橡皮、吸管、填充或全图替换精修。
4. 如果原图已经是像素格或俯拍的规则拼豆板，从「AI 图纸解析」进入。选择对应模式，用叠层核对格线，必要时微调行列、格距和偏移。滚轮缩放、拖动平移；旋转或透视明显的照片宜先校正。
5. 「导出与 Excel」提供带色号的大图 PNG、带清单的分页 PDF、豆量 CSV 和多表 XLSX。使用 **29×29 拼豆板** PDF 时，在打印对话框选择 **实际大小 / 100%**，实物格距为 5 mm。Excel 可当作可编辑存档：在第一张总图纸里改色号文字或清空格子，保存并导回即可继续做。建议关闭页面前先导出 XLSX。

## 源码启动与开发

在仓库根目录操作。使用 Python ≥3.11 和带 npm 的 Node.js，发布验收环境为 Windows x64、Python 3.12 和 Node 24。首次安装依赖需要网络。

```powershell
git clone https://github.com/TonyVan123/MOSAIBeads-Studio.git
cd MOSAIBeads-Studio
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,build]"
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m mosaibeads
```

以后在仓库根目录只需运行最后一行。服务默认监听 `127.0.0.1:8765`，端口被占用时会尝试后续端口，实际地址显示在控制台。也可以指定端口，或用命令行直接生成预览。

```powershell
.\.venv\Scripts\python.exe -m mosaibeads serve --port 8765 --no-browser
.\.venv\Scripts\python.exe -m mosaibeads convert assets/samples/pet_chelsea.png --width 48 -o chelsea.png
```

开发前端时，在一个终端启动后端，另一个终端运行 `npm.cmd --prefix frontend run dev`。Vite 的开发代理指向 8765。后端位于 `src/mosaibeads/`，前端位于 `frontend/src/`。React 负责工作区与编辑状态，Canvas 绘制网格，FastAPI 在同一服务上提供静态页面与转换、解析和文件接口。

## 评测、便携版与课程提交

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp="$env:TEMP\mosaibeads_tests_$PID" -q
.\.venv\Scripts\python.exe benchmarks/run_stage5_benchmark.py
.\.venv\Scripts\python.exe benchmarks/render_stage5_results.py
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm MOSAIBeads.spec
.\.venv\Scripts\python.exe scripts/prepare_release.py
.\.venv\Scripts\python.exe scripts/pack_homework_final.py
```

构建前先完成前端生产构建。Windows 发布文件在 `dist/`，包括单文件程序、上游许可证 ZIP 和 `SHA256SUMS.txt`。下载后可用 `Get-FileHash .\MOSAIBeads.exe -Algorithm SHA256` 与发布页校验文件对照。便携版内置 YuNet 人脸模型、五款色板及套装、五张普通样图和两张解析样图，默认使用 CPU 数学评分。

课程脚本从当前 Git 提交整理源码，附上可直接打开的 Chelsea 四种导出示例、真实评测数据和运行说明，生成 `homework_final/` 与同名 ZIP。把自行导出的 Antigravity 和 Codex 原始对话放入 `homework_final/conversations/`，再次运行脚本即可将它们加入本地提交包，也可以重复使用 `--conversation 文件路径`。公开版和课程包分别生成。

## AI 协作与开发判断

项目源于 AI4P 课程。用户确定离线运行、真实品牌色板、Excel 往返规则和验收样图。Antigravity 完成初期算法、API 与前端初稿；Codex 接手前端验收、智能调参、规则网格解析、导出、评测和发布。用户分阶段试用，并指出狐狸和锦鲤大图在小窗口里显示不全，由此加入整图适配、滚轮缩放与拖动平移。

| 判断 | 实现与验证 |
| --- | --- |
| 少一颗关键色可能会丢掉眼睛或笑容 | 用 YuNet 定位人脸，保护局部五官；用人像样图检查脸部，另以非人像样图检查误检。 |
| 最像原图和最容易拼是两个目标 | 参数搜索分别衡量传神度和制作成本，从帕累托前沿选方案。界面同时呈现豆量、用色和实图。 |
| 生成的珠粒有孔洞和反光 | 扁平格取中心区域，拟真珠粒另避开暗孔和高光；固定坐标抽查两张生成图，并用已知色号参考板验算。 |
| Excel 使用者可能只改文字 | 总表文字决定色号，空白代表删豆。通过桌面 Excel 和实际文件导回验证。 |

可选 LPIPS、DINOv2、OpenCLIP 适用于有本地权重的源码环境，通过 `pip install -e ".[ai]"` 安装依赖，再按文档配置模型。缺少模型时界面显示数学评分。可选 rembg 需独立安装并预置 U²-Net 权重，基础版可使用本地背景处理。[本地模型配置与实测](benchmarks/STAGE3.md)

## 开源声明

项目代码使用 [MIT](LICENSE)。色板整理、YuNet、测试图片及其衍生图遵循各自授权。品牌名称用于识别色板，实物颜色会受材料、光线和显示设备影响。[第三方署名](THIRD_PARTY_NOTICES.md) · [逐色板来源](data/palettes/SOURCES.md)
