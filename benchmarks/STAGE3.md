# MOSAIBeads 阶段 3 验收与复现

## 使用

在仓库根目录用 PowerShell 执行 `.\.venv\Scripts\python.exe -m mosaibeads`。

- **智能调参**。选一张示例或上传图片，设置基准参数，勾选需要保持的字段。点击「开始智能调参」，在同一页比较原参数、最传神、综合平衡和最易制作。选定后点击「载入编辑器」。
- **AI 图纸解析**。点击「像素狐狸」或「拼豆锦鲤」，核对原图上的叠层网格。可调整行列数、两个轴的格距和偏移，再选择目标色板并点击「解析并载入编辑器」。解析适用于轴对齐的规则网格。

## 复现验收

```powershell
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp="$env:TEMP\mosaibeads_stage3_$PID" -q
.\.venv\Scripts\python.exe benchmarks/run_stage3_benchmark.py
.\.venv\Scripts\python.exe benchmarks/run_stage3_benchmark.py --only vision --vision lpips dinov2 openclip
```

默认输出为 `benchmarks/outputs/stage3/`，包含逐样本 JSON、调参方案对比图和解析叠层对比图。最后一条命令使用已准备的本地模型。未装模型也能完成前两项。

默认数学评分仍使用原有的 SSIM、梯度相似性、GMSD 和显著性加权色差。调参额外衡量制作工作量。制作分由原可拼性占 65%，以 48×48 颗为尺度的总豆数项占 35%。综合分取传神度和制作分的调和平均。第一轮在缩小的源图上筛选，第二轮以完整源图复评基准和候选组合。每个推荐都来自此次复评的帕累托前沿。同一方案可以同时赢得两个目标。

## 真实样图实测

Windows 本机使用数学评分，从各图像类型的默认参数出发，保留全部调参项。用时为单次完整搜索。

| 样图 | 初筛 / 复评 | 用时 | 原参数 → 综合平衡分 | 原参数 → 最易制作豆数 |
| --- | ---: | ---: | ---: | ---: |
| Wikipe-tan | 30 / 14 | 16.7 s | 70.64 → 72.47 | 2,247 → 1,534 |
| Moraine Lake | 31 / 14 | 19.5 s | 71.43 → 72.67 | 1,728 → 1,020 |
| Tux | 31 / 14 | 12.7 s | 78.16 → 78.65 | 1,586 → 951 |
| Chelsea | 31 / 14 | 12.6 s | 72.89 → 73.53 | 1,536 → 539 |
| Astronaut | 31 / 14 | 18.8 s | 70.03 → 71.49 | 2,304 → 1,067 |

| 解析样图 | 恢复网格 | 横 / 纵格距 | MARD 221 匹配 | 检测与解析用时 |
| --- | ---: | ---: | ---: | ---: |
| 像素狐狸 | 32 × 31 | 39.2075 / 37.5318 px | 992 格，9 个色号 | 0.77 s |
| 拟真锦鲤 | 33 × 33 | 36.6091 / 36.7004 px | 1,089 格，8 个色号 | 1.28 s |

两个已知色号的非整数网格样本均恢复 168/168 格。浏览器验收还核对了两种生成图的网格叠层开关、微调与重置、换色板、导入后的原图区域对齐，以及下载 PNG 所使用的色号矩阵。

## 可选视觉模型

在对应的 Python 环境安装 `.[ai]`。例如，当前仓库可用 `uv pip install --python .\.venv\Scripts\python.exe -e ".[ai]"`。用 GPU 时先选装与驱动匹配的 PyTorch 和 TorchVision。模型加载始终使用本地文件，界面显示实际采用的引擎和回退原因。[PyTorch 安装说明](https://pytorch.org/get-started/locally/)

| 引擎 | 本地设置 |
| --- | --- |
| SqueezeNet-LPIPS | 将 `squeezenet1_1-b8a52dc0.pth` 放入 Torch Hub 缓存的 `checkpoints/`，可通过 `TORCH_HOME` 指定缓存根目录。 |
| DINOv2-small | 使用已缓存的 `facebook/dinov2-small`，或设 `MOSAIBEADS_DINOV2_PATH` 为包含权重和配置的本地目录。 |
| OpenCLIP ViT-B/32 | 将 `MOSAIBEADS_OPENCLIP_WEIGHTS` 指向 OpenCLIP 格式的本地权重文件。若权重使用 QuickGELU，例如由原始 OpenAI 权重转换得到的版本，另设 `MOSAIBEADS_OPENCLIP_QUICK_GELU=1`。 |

模型对照以同一真实样图为参照，分别评分 48 颗宽的正常图、16 颗宽的降采样图、横向错位图和其他主体图。它衡量这五张样图中的受控退化排序和延迟。模型分数使用各自的相似度范围。

| RTX 4060 Laptop 实测 | 正常图胜过粗图 | 正常图胜过错位图 | 正常图胜过异主体 | 单次评分中位数 |
| --- | ---: | ---: | ---: | ---: |
| SqueezeNet-LPIPS | 5/5 | 5/5 | 5/5 | 20.77 ms |
| DINOv2-small | 5/5 | 4/5 | 5/5 | 27.64 ms |
| OpenCLIP ViT-B/32（OpenAI QuickGELU） | 5/5 | 4/5 | 5/5 | 28.42 ms |

在这组样图上，LPIPS 的排序一致性和延迟更适合调参复评，因此「自动选择本地模型」优先尝试 SqueezeNet-LPIPS，再尝试 DINOv2-small 和 OpenCLIP。应用默认使用数学评分。

## 生成样图与标注

两张 PNG 由 Codex 内置 imagegen 直接生成。尺寸标注以生成图的实际完整格和圆孔位置为准。狐狸底部半行没有计入完整网格。单测另用已知色号和非整数格距生成基准格，比较每一格的解析结果。

### `assets/parser/flat_fox.png`

> AI-generated regression image for an offline fuse-bead grid parser. Produce one crisp flat pixel-art illustration of a bright orange fox curled into a circle among two deep green pine saplings, centered on a pale cream rectangular 32-column by 30-row pixel grid. Each pixel is a single perfectly axis-aligned large square of uniform solid color, all pixels share the same grid, no subpixel strokes, same width and height, no diagonal or partial squares. Keep a very fine subtle neutral grid visible across the entire rectangle so boundaries can be measured, including the pale cream background pixels. Image has a narrow plain white margin around the rectangle. Precisely straight-on view, no perspective, no gradients, no beads or holes, text, numbers, logo, or watermark.

### `assets/parser/beads_koi.png`

> AI-generated regression image for an offline fuse-bead grid parser. Produce a straight-down, orthographic product photo of an orange and ivory koi with dark outline and blue water, assembled on a square pegboard made from a fully occupied 30 x 30 regular aligned Cartesian grid of snug 5 mm plastic fuse beads. All bead centers line up in straight rows and columns, constant spacing. The camera sees circles with small dark central holes and mild glossy highlights. Use 7 or fewer solid-color bead colors. The outside of the regular blue square is a narrow clean light gray margin. Keep bead centers visually distinct and the square aligned to the frame. No rotation, perspective, scale bar, text, loose beads, or watermark.
