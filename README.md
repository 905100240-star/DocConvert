# DocConvert

FlowDoc · 内网离线 PDF 转 DOCX

**V10.4 自动模式候选版**　[本机运行](output/v10.4/desktop/FlowDoc/FlowDoc.exe) · [离线包](output/v10.4/desktop/FlowDoc-10.4-offline-win-x64.zip) · [SHA-256](output/v10.4/desktop/FlowDoc-10.4-offline-win-x64.zip.sha256) · [逐页对照](output/v10.4/compare.html) · [自动转换文档](output/v10.4/converted/) · [实测和泛化边界](docs/v104.md)

扫描件新增行内脚标与单位复识、单元格数值交叉核验、局部笔画检查、透明水印显色检查和并排图文重排。科学试卷数字保序匹配由 419/447 提升到 432/447，三张表中 59/60 格与参考一致。横向偏差、复杂化学式和宣传页插画仍需核对。

> 本仓库保存源码、测试、依赖清单和模型配置。模型权重、离线安装包、原始文档、样本校订文件和生成结果保留在本地。下文中的 `output/`、`profiles/` 和 `wheels/` 路径指向本地工作目录，克隆仓库后需单独准备相应文件。模型校验值见 [inference.py](flowdoc/inference.py) 和 [layout.py](flowdoc/layout.py)。

**V10.3 自动模式候选版 · 2026-12-18**　[本机启动](output/v10.3/desktop/FlowDoc/FlowDoc.exe) · [内网离线包](output/v10.3/desktop/FlowDoc-10.3-offline-win-x64.zip) · [SHA-256](output/v10.3/desktop/FlowDoc-10.3-offline-win-x64.zip.sha256) · [逐页对照](output/v10.3/compare.html) · [五份 DOCX](output/v10.3/converted/) · [金标准评测与泛化自检](docs/v103.md)

新增签名外观与水印分离、跨章手写墨迹保护、填写横线、实心填空符号和二维码识别，改进单栏基线与并排图文排版。新增协议与科学试卷分别回渲为 7 页和 11 页。相对 GPT 金标准，协议严格正文匹配 4062 / 4062，试卷规范化正文保序匹配 6551 / 6657。请复核签字、上下标和海报附页。单独运行 [gold_audit](tools/gold_audit.py) 可对照任意两份 DOCX，转换引擎不读取金标准。

**V10.2 扫描件自动模式候选版 · 2026-12-18**　[本机启动](output/v10.2/desktop/FlowDoc/FlowDoc.exe) · [内网离线包](output/v10.2/desktop/FlowDoc-10.2-offline-win-x64.zip) · [SHA-256](output/v10.2/desktop/FlowDoc-10.2-offline-win-x64.zip.sha256) · [五份自动转换结果](output/v10.2/converted/) · [泛化检查、评测和局限](docs/v102.md)

本版新增合并单元格和短表头分隔线识别、大单元格多行排版、叠印图章分离、分式交叉复识和复合底数校验。只对符合条件的源图章使用置于文字下方的透明图片。5 份示例共 7 页，Word 回渲页数一致。仍需核对签名、印色和复杂公式。30 页数学册复用原识别回放，94 处复合底数通过结构检查，公式精确匹配仍为 209/251。

**V10.1 扫描件自动模式候选版 · 2026-12-18**　[本机启动](output/v10.1/desktop/FlowDoc/FlowDoc.exe) · [内网离线包](output/v10.1/desktop/FlowDoc-10.1-offline-win-x64.zip) · [SHA-256](output/v10.1/desktop/FlowDoc-10.1-offline-win-x64.zip.sha256) · [四份示例](output/v10.1/converted/) · [跨文档评测与局限](docs/v101.md)

直接转换按最终字号补偿段距。用本机 Word 检查时，可进一步校正段内换行和行尾宽度。开发组 12 份直接输出的文字定位点纵向平均绝对偏差由 27.61 pt 降到 17.85 pt，另在 13 份启用 Word 回渲的材料上，147 个可测行尾偏差由 31.12 pt 降到 5.99 pt。比较以 OCR 片段为基准，无法代表整页保真率。新增段落漏行复识与印章、表格独立核验。叠印图形和表格列仍可能丢失或错位，请先检查风险页。

**V10 自动模式候选版 · 2026-12-18**　[本机启动](output/v10/desktop/FlowDoc/FlowDoc.exe) · [内网离线包](output/v10/desktop/FlowDoc-10-offline-win-x64.zip) · [SHA-256](output/v10/desktop/FlowDoc-10-offline-win-x64.zip.sha256) · [四份转换结果](output/v10/converted/) · [前后对照](output/v10/examples/) · [V9 至 V10 实测和适用边界](docs/v10.md)

**内容完整性 > 排版还原度 > 可编辑性**。自动模式先核对源页与候选区域，再处理原生乱码、混排公式、表格和独立工程图。Word 回渲可按栏核验位置和分页。跨页统计仅调整重复元素的样式。出现“内容待核验”时请双击查看页码。内网部署请整包解压后启动 `FlowDoc.exe`，保留相邻的 `_internal` 目录。

相对 V8.2，32 份材料的有效数据表从 19 张增至 21 张，直接输出分页一致仍为 30 份。30 页数学扫描册的精确公式匹配从 200/251 提高到 209/251，仍低于历史 V8 的 243/251。自动回读不能证明原稿内容全部正确。历史版本及其评测见下文。

**V8.2 自动模式候选版 · 2026-12-18**　[本机启动](output/v8.2/desktop/FlowDoc/FlowDoc.exe) · [内网离线包](output/v8.2/desktop/FlowDoc-8.2-offline-win-x64.zip) · [SHA-256](output/v8.2/desktop/FlowDoc-8.2-offline-win-x64.zip.sha256) · [四份转换结果](output/v8.2/converted/) · [变更、实测和局限](docs/v82.md)

V8.2 的目标顺序为**内容完整性 > 排版还原度 > 可编辑性**。新版保留初识证据，限制符号改写，改进分栏、表格、图文对齐和有序回读。32 份切片均通过写回校验，直接输出的分页一致数从 29 份增至 30 份。旧数学册的原生公式精确匹配由 243/251 降至 200/251，数学密集扫描件仍需核对。V8 保留用于对照。内网非商用部署请整包解压，双击 `FlowDoc.exe`。有本机 Word 时建议启用回渲调页。

**[V8 泛化审计](docs/overfitting-audit.md)**　自动转换仍有特定题型、符号和绝对位置相关的脆弱规则。旧数学册的分数只用于开发回归。V8.1 隔离试验有实测退步，未并入主线。详见[泛化约束与反例](docs/generalization.md)。

**V8 自动模式 · 2026-12-18**　[本机启动](output/v8/desktop/FlowDoc/FlowDoc.exe) · [Windows x64 完整包](output/v8/desktop/FlowDoc-V8-win-x64.zip) · [SHA-256](output/v8/desktop/FlowDoc-V8-win-x64.zip.sha256) · [验收记录](output/v8/验收记录.md) · [整册示例](output/v8/word/algebra30.docx)

本版在扫描件自动转换中接入 UniRec-0.1B 和 PaddleOCR-VL-1.8。两者均为已获准的本机例外。运行时使用 CPU 和 ONNX Runtime，模型与输入文档都留在本机。完整压缩包约 3.89 GB，整包解压后约 4.14 GB。无需安装 Python。保留 `FlowDoc.exe` 与 `_internal` 的相对位置。选好原稿、输出目录后点击“开始转换”。需要按 Word 分页时，在已安装 Word 的电脑上选择“本机 Microsoft Word”。

- 桌面完整版默认开启两项局部识别。低内存机器可以先关闭 PaddleOCR-VL。取消 UniRec 会同时关闭 PaddleOCR-VL。双击转换结果可以查看复识次数、采纳数和待复核页。
- [复核逻辑](flowdoc/vl_math.py) 在页面规划之前运行。新模型只检查未解决的带编号算式、方程组和少数符号冲突，每页最多四处。除号要核对原图的横线和两点。方程组要核对括号、题号和两路识别的行内容。普通正文、图形和表格继续走已有流程。
- 命令行默认不加载两个扩展。开启 `--paddle-vl` 会同时启用 UniRec。需要本地版面分析和专用模型，不与校订模式、基线或禁用版面分析同时使用。模型完整性校验在首次使用时执行。可选的 IR 文件含原文和候选内容，按原稿权限保管。

```powershell
.\.venv\Scripts\python.exe -m flowdoc 'D:\资料\原稿.pdf' 'D:\资料\结果.docx' --paddle-vl --fit-word --ir 'D:\资料\复核.json'
.\tools\build.ps1 -PaddleVL
.\.venv\Scripts\python.exe -m tools.algebra_benchmark output/v8/word/algebra30.docx
```

整册评测读取 Word 公式与节边界，沿用原来的 235 个标注，并单列第 10、14 页的 16 个新增标注。仅用于本项目的 30 页数学样本，不参与转换。单独准备模型和依赖的步骤见下文。

## 历史版本

**V7 自动模式 · 2026-12-17**　扫描件新增 PP-OCRv6 small 检测器，用两种裁剪复核漏行，并结合公式识别和笔画证据核对分式、变量指数及中文夹算式的题干。选择本机 Word 或 LibreOffice 回渲后，程序会尝试让可编辑段落的换行点贴近原稿。[V7 验收记录](output/v7/验收记录.md) 含样本、原图对照和剩余错例。

这版优先保全内容，再恢复可以继续编辑的 Word 对象。运行时只读本地文件，在 CPU 上推理。主流程不接大模型、MEP、云端 OCR 或其他在线服务。

**V7 基础版本机运行**　双击 [FlowDoc.exe](output/v7/desktop/FlowDoc/FlowDoc.exe)，选择 PDF，可多选。选好输出位置后点击“开始转换”。默认写入原文件旁，遇到重名自动编号。双击结果行查看位置和建议复核页。

**V7 基础版拷贝到内网**　将 [Windows x64 离线包](output/v7/desktop/FlowDoc-win-x64.zip) 整包解压，保留 EXE 与 `_internal` 的相对位置。无需安装 Python 或另外下载模型。另附 [SHA-256](output/v7/desktop/FlowDoc-win-x64.zip.sha256)。压缩包约 627 MB，解压后约 846 MB。若目标机缺少 VC 运行库，需由内网管理员提供 Microsoft Visual C++ 2015–2022 x64 运行库。EXE 未做代码签名。请使用本地磁盘路径，文件按原文密级保管。

**V7 基础版样例**　[Word 版](output/v7/word/) 和 [通用版](output/v7/automatic/) 各有 18 份，含 57 页扫描件和 17 页原生 PDF 转换结果。[结构、位置、公式与回渲结果](output/v7/metrics.json) 可供复核。另保留 [V6](output/v6/验收记录.md)、[V5.1](output/v5/验收记录.md)、[V4 样本](output/v4/automatic/)、[V3 结果](output/v3/验收记录.md)、[V1 自动版](output/automatic/)、[V1 逐份校订样本](output/docx/) 和[原路线设计报告](output/PDF2DOCX-architecture.md)。

## 使用条件

### 可选的 UniRec 扩展 · 2026-12-18

[启动带 UniRec 的桌面版](output/v7-unirec/desktop/FlowDoc/FlowDoc.exe) · [完整离线包](output/v7-unirec/desktop/FlowDoc-UniRec-win-x64.zip) · [局部实测和限制](output/v7-unirec/实测.md)

UniRec-0.1B 已单独获准在本机部署。原版 V7 仍保留。扩展版多带 1 个模型和 2 个 ONNX 图。桌面程序检测到三个文件后默认勾选“UniRec 局部公式复识”，可以取消。命令行需显式加入 `--unirec`，只适用于开启版面分析和专用模型的自动模式。无目标行时不加载权重。

程序先经 V7 识别，每页再选最多六行仍为普通文字的带编号算式。用两种裁剪运行 UniRec，核对 PP-OCRv6 的读数、题号、中文连接词、数值和运算符。分式还要逐个检查分数线和上下两个数字。仅将通过检查的部分转为 Word 公式。遇到模型冲突保留原文候选并标记复核。模型推理和结果校验见 [unirec.py](flowdoc/unirec.py) 和 [unirec_math.py](flowdoc/unirec_math.py)。

复现时，将 [Topdu 发布的 ONNX 权重和映射表](https://huggingface.co/topdu/unirec_0_1b_onnx/tree/e8f55f72013d544cbd6c27c576946ac63da247ed) 中的 `unirec_encoder.onnx`、`unirec_decoder.onnx` 和 `unirec_tokenizer_mapping.json` 放入 `models/unirec/`。加载前校验 SHA-256，运行时不会下载。参考 [OpenOCR 推理接口](https://github.com/Topdu/OpenOCR/blob/main/tools/infer_unirec_onnx.py)。开发环境可按以下方式重建扩展版，打包会替换对应版本的桌面目录。

```powershell
.\.venv\Scripts\python.exe -m flowdoc 'D:\资料\原稿.pdf' 'D:\资料\结果.docx' --unirec --fit-word --ir 'D:\资料\复核.json'
.\tools\build.ps1 -UniRec
```

### V8 的 PaddleOCR-VL-1.8 离线扩展

V8 完整包已集成约 0.9B 的本地视觉语言模型，[运行代码](flowdoc/paddle_vl.py) 与独立试验工具共用同一套推理流程。早期单模型试验见 [PaddleOCR-VL-1.8 实测](output/v7-unirec/PaddleOCR-VL-1.8实测.md)。

本机使用 [NeroUCH 的社区 ONNX 导出](https://huggingface.co/NeroUCH/PaddleOCR-VL-1.8-ONNX/tree/67415198d2480fab7a3de669e3be94c419017065/int8)。保留 FP32 视觉编码器和词嵌入，采用 U8U8 动态量化解码器。`tools/paddle_vl_probe.py` 仅从本地加载权重。模型和裁剪图均不入库。推理运行环境以项目原依赖为基础，另从本地 wheel 安装固定版本的分词器。以下命令在仓库根目录执行。

```powershell
.\.venv\Scripts\python.exe -m pip install --no-index --no-deps --find-links wheels --require-hashes -r requirements-vl-win.lock
.\.venv\Scripts\python.exe -m tools.paddle_vl_probe --task formula .\output\v7-unirec\crops\divide-left.png
```

`--task` 可设为 `formula`、`ocr` 或 `table`。输入一张或多张局部图，返回识别字符串、结束状态及各阶段的运行时间。`complete` 只表示收到了结束标识。输出需要交叉核验。

已准备好模型时，拷贝 `models/paddle_vl18/` 根下的 `vision_encoder.onnx`、`vision_encoder.onnx.data`、`tokenizer.json` 和完整 `u8/` 子目录即可。若从社区导出重建，先将链接中 `int8` 目录的原始文件放入 `models/paddle_vl18/`。用安装了 `onnx==1.23.2` 的准备环境运行 `python -m tools.prepare_vl_u8`，校验和偏移转换全部离线完成。重建工具仅生成 `u8/`，不覆盖原文件。推理时不需要 onnx 开发库。

### 通用设置

- “分页与扫描对齐”可以选择不回渲、LibreOffice 或本机 Microsoft Word。用 Word 编辑时建议选 Word，其他情况优先用 LibreOffice。选择 Word 时可单独运行，无需安装 LibreOffice。该选项需要本机已配置好的 Word 桌面版及 Windows PowerShell，程序用新的 Word 实例只读打开这次生成的临时 DOCX。跨软件使用可能增页。

- 选用已安装的 LibreOffice 做本地分页检查。程序会查找 PATH、Windows 常用安装位置和本机 `D:\LibreOffice\program\soffice.com`。可以把环境变量 `FLOWDOC_SOFFICE` 设为 soffice.com 的绝对路径。桌面版检测到 LibreOffice 就默认启用，找不到时默认不回渲。压缩包未捆绑 LibreOffice。
- 启用分页检查时，先生成基线 DOCX，回渲后最多试两轮更紧凑的排版。优先修改发生溢出的页。仅在页数改善、可匹配的原文片段数量未下降、DOCX 回读通过时采用候选。回渲 PDF 和 LibreOffice 临时用户配置放在临时目录，正常结束时自动清理。关闭后会跳过此步骤，密排文档可能增加页数。
- 页数一致后，扫描页最多再尝试两轮按栏微调段前间距。只有页数正确、分页锚点数未减少、保留至少 99% 的位置匹配且共同位置的平均纵向偏差降低超过 0.25 磅，才采用候选。关闭分页检查时仍会按扫描坐标排版，密集页面预留空间。
- 对可唯一匹配的长段落，V7 再尝试一次整段统一字距调整。比较实际换行与扫描行边界，只有总偏差降低、页数和所调段落行数不变、分页检查未恶化且位置匹配通过时才保留。段落仍可自然换行。
- 版面受字体与阅读软件影响。建议保留宋体、黑体、Times New Roman 和 Cambria Math。编辑正文后 Word 会重新排版。
- 使用已解锁的 PDF。扫描图、复杂公式、合同金额、表格合并关系和分栏阅读顺序请复核。没有识别出文字的整页扫描件会提示失败。无网络下载兜底。
- 桌面版固定走自动流程，不能靠修改 PDF 文件名触发样本校订。默认不留 OCR 缓存。可选的 JSON 会包含原文、坐标、OCR 结果与问题标记。

## 命令行与复现

下列 PowerShell 命令在项目根目录执行。当前机器的 `.venv` 已准备好。命令行的输出路径由调用者指定，成功后会替换同名输出。输入 PDF、输出 DOCX、校订 JSON 和结果 JSON 必须分开。

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m flowdoc 'D:\资料\原稿.pdf' 'D:\资料\可编辑版.docx' --fit --ir 'D:\资料\复核.json'
& $python -m unittest discover -s tests -v
```

| 参数 | 行为 |
|---|---|
| `--fit` | 调用本机 LibreOffice 回渲，没安装时请省略 |
| `--fit-word` | 直接使用本机 Word 验证分页和位置，与 `--fit` 二选一 |
| `--ir 路径.json` | 输出原始证据、版面区域、分页候选、来源与检查结果 |
| `--cache 目录` | 本机复用相同像素和 OCR 设置的识别结果，可能包含原文 |
| `--baseline` | 关闭专用模型和第二路检测，保留原版面模型与双尺度 OCR，供同源对照 |
| `--no-layout` | 关闭版面模型，依赖坐标和线条规则，仍可对扫描页 OCR |
| `--review 文件.json` | 显式使用 SHA-256 匹配的整份校订配置，替代自动版面规划 |

另一个 Windows x64 开发环境可用本地 Python 3.12 和本项目的 `wheels`、`models` 离线安装。仅运行便携版可以跳过以下步骤。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-index --find-links wheels --require-hashes -r requirements-win.lock
.\.venv\Scripts\python.exe app.py
```

当前源码环境另有 PyInstaller 6.22.3。`tools\build.ps1` 用于开发者重建 EXE，重建会替换对应版本的桌面程序目录。默认输出到 `output/v10.3-core`，加 `-UniRec` 输出到 `output/v10.3-unirec`，加 `-PaddleVL` 输出到 `output/v10.3`。打包工具不属于运行时依赖，离线安装锁文件仅用于运行程序。发布包与普通自动转换均不读取 GPT、WPS 或其他参考 DOCX。

### 复现三份校订样本

```powershell
$base = 'D:\Code\work\pdf2docx调研'
$cases = @{exam='山西卷';paper='论文';journal='龙门石窟'}
foreach ($id in $cases.Keys) {
    $folder = Join-Path $base ($cases[$id]+'-流式回写')
    $pdf = Get-ChildItem -LiteralPath $folder -Filter '*.pdf' | Select-Object -First 1
    .\.venv\Scripts\python.exe -m flowdoc $pdf.FullName "output\recheck\$id.docx" --fit --review "profiles\$id.json" --ir "output\recheck\$id.json"
}
```

去掉 `--review` 和它后面的配置路径即可复现自动流程。`exam.json` 按原扫描件逐区转录，并给出题图边界、选项、公式与区域布局。它含完整题面，须按原稿管理。`paper.json` 含分栏、图框、间距和 7 个核对过的公式。`journal.json` 含栏宽、插图范围和间距。后两份的正文、表格内容仍取自 PDF。

## 工程结构

[扫描件的定位及跨软件实测](output/v5/验收记录.md) 介绍 V5.1。`flowdoc/word_render.py` 负责可选的 Word 回渲。

[V4 架构及实测](output/v4/验收记录.md) 说明默认自动路径。[V2 验收记录](output/v2/验收记录.md) 包含专用模型清单和 V2 基线。[V1 架构快照](output/FlowDoc-当前实现架构.md) 记录初版实现和校订流程。

| 文件 | 作用 |
|---|---|
| `app.py`、`flowdoc/__main__.py` | 桌面入口、命令行、临时文件和原子替换 |
| `parse.py`、`scan.py` | 原生字形与基线、可见层、扫描页双尺度 OCR、长行重识别和简单分数 |
| `layout.py`、`regions.py` | 本地版面推理，与可见文字、图形、表格线及公式位置交叉核对 |
| `bands.py`、`plan.py` | 按高度识别栏宽变化，重建段落和阅读顺序，检查来源是否恰好归属一次 |
| `inference.py`、`rescan.py` | 本地模型校验、按需 CPU 推理、PP-OCRv6 复识、三栏扫描件栏缝估计 |
| `detector6.py` | 独立检测、双视图补行、文字和填涂示例分离，避免重叠写入表格和图片 |
| `algebra_regions.py`、`mixed_detect.py`、`fraction_check.py` | 整式重新定位、文字与公式边界识别、核对指数变量和分子符号 |
| `wrap.py` | 比较实际断行，试调段落字距并在分页或匹配变差时撤销 |
| `cell_model.py` | 有线表和无线表单元格检测、合并拓扑、单元格复识与分数恢复 |
| `math_scan.py`、`inline.py` | 公式行分题、行内分数和运算符、公式邻近文字补识、受限语法解析 |
| `answers.py`、`fraction_rows.py`、`scan_regions.py` | 带编号的答题横线、连续分数、页边文字、图形选项、数轴与统计图 |
| `markers.py`、`scan_details.py` | 三角填空、圈号、带标注的图形和跨行选择题 |
| `scan_math_regions.py`、`worked_math.py`、`mixed_powers.py` | 图旁公式、平行分题、方程组、混排题干与重复上标 |
| `native_inline.py`、`scan_style.py` | 原生数学上下标、扫描公文段落、彩色标题、表单填写线 |
| `coverage.py`、`blanks.py` | 查找未覆盖的墨迹，分区核对空白分式和等号链 |
| `verify_math.py` | 用局部增强和独立文字识别复核弱符号，分离中文条件与数学式 |
| `semantic.py`、`inline_icons.py` | 合并同一题干的续行，提取可编辑题图标注，恢复随文字移动的图标 |
| `scan_alignment.py`、`placement.py` | 估计栏宽、缩进、制表位和答题区，补全图框外的标注，根据本机回渲位置修正段间距 |
| `tools/layout_benchmark.py` | 在共同可定位的正文和图片上比较两版的横纵偏差 |
| `review.py` | 显式挂载扫描校订内容，将区域关联到原始 OCR 候选 |
| `write.py` | 输出 OOXML 段落、分栏分节、页眉页脚、原生表格、行内图片和 OMML |
| `quality.py` | 核对来源字符、DOCX 包和 XML 对象，回渲选择排版候选 |
| `tools/compare.py` | 独立比对标杆 DOCX，仅评估，不进入转换流程 |

### 模型和部署边界

V7 基础版包含 9 个模型，合计 10 个 ONNX 图。下表列出原有版面与 OCR 模型及新增的 PP-OCRv6 small 检测器。另沿用 [4 个专用模型](output/v2/验收记录.md)，分别用于 PP-OCRv6 文字复识、两类 RT-DETR-L 表格单元格检测及 Pix2Text-MFR 公式识别。各单模型遵守低于 1 亿参数的限制。表格统计 ONNX 初始化器的元素数，与训练参数数目可能有差异。基础版使用 ONNX Runtime CPU，不启用 UniRec。扩展版也仅使用本机 CPU，两版均不调用 MEP 或云服务。

| 本地模型 | 图内统计元素数 | SHA-256 前 16 位 |
|---|---:|---|
| [PP-OCRv6_small_det](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx) | 2,453,368 | `d73e0058b7a8086b` |
| PP-DocLayoutV4 ONNX | 34,076,352 | `47e158c877ba0826` |
| ch_PP-OCRv4_det_infer | 1,171,841 | `d2a7720d45a54257` |
| ch_PP-OCRv4_rec_infer | 2,690,407 | `48fc40f24f6d2a20` |
| ch_ppocr_mobile_v2.0_cls_infer | 133,777 | `e47acedf663230f8` |

版面模型来自 [PaddlePaddle 的 PP-DocLayoutV4_onnx](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx)，程序内固定 SHA-256。PP-OCRv4 和方向分类权重来自 [RapidOCR 的 ONNX Runtime 发行包](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/)，运行依赖和哈希见 `requirements-win.lock`。这些链接只用于查看来源。源码运行时将新增检测权重放在 `models/det6/inference.onnx`。若权重缺失，扫描页保留原识别流程并记录 `detector_missing`。打包时强制校验权重。


### 自动转换回归测试

```powershell
.\.venv\Scripts\python.exe -m tools.benchmark_v6 output/v7/word output/v7/automatic
.\.venv\Scripts\python.exe -m tools.scan_benchmark output/v7/automatic
.\.venv\Scripts\python.exe -m tools.scan_benchmark output/v7/automatic --extra
.\.venv\Scripts\python.exe -m tools.algebra_benchmark output/v7/automatic
```

`benchmark_v6` 是沿用的评测入口，读取新旧版本的 DOCX。V7 增加 `hold7` 诊断组和 `fresh7` 复测组。以上命令读取 DOCX 中的 Word 公式结构。评分样本来自项目验收记录，脚本内的标注只用于评测。程序和便携包均不读取评测脚本。请勿将开发样本命中率当作未知扫描件的正确率。
