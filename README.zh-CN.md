# PaperContract

[English](README.md) | 简体中文

**仓库创建者：Jingqi Wu。**

论文 **PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State** 的生成与局部修订代码。论文见 [assets/PaperContract.pdf](assets/PaperContract.pdf)。

![PaperContract 方法总览](assets/overview.png)

*图 2：契约构建、幻灯片渲染、共享时间实现与局部修订。图片摘自论文。*

本目录从 `wjq_Paper2Video_docker/run.sh` 和 `t3_revise.sh` 的实际依赖整理而来，原始目录保留。保留了生成、修订及 Ditto 离线推理代码；未收录未被这两个入口使用的旧流水线、批处理脚本和评测目录，也未收录模型权重、环境、缓存、日志和生成视频。文件范围见 [assets/code_manifest.json](assets/code_manifest.json)。

## 安装和配置

建议使用 Python 3.10/3.11、CUDA GPU，先安装适合机器的 PyTorch / torchvision，再安装：

```bash
python -m pip install -r requirements.txt
```

系统需提供 `ffmpeg`、`ffprobe`、Poppler（`pdftoppm`）。选择 PPT 渲染后端时还需 LibreOffice。

API 凭据和服务地址均由用户配置。可复制 `.env.example` 为 `.env`，在本机填写后显式加载：

```bash
set -a
source .env
set +a
```

`OPENAI_API_KEY` 用于文本生成、幻灯片评审及修订；`OPENAI_BASE_URL` 仅在使用兼容服务时配置。服务需支持所选文本和图片模型；通过 `--script_model`、`--judge_model`、`--style_model` 和 `--image_generate_model` 选择其实际支持的模型。仓库没有内置 API key、HF token 或自定义 API 服务地址。参数快照会排除密钥和 base URL；修订子进程从当前环境继承这些配置。

模型准备：PDF 转换使用 Docling；默认语音使用 F5-TTS 和 WhisperX；光标定位使用 `ByteDance-Seed/UI-TARS-1.5-7B`。模型权重按各项目说明自行下载，缓存可用 `HF_HOME` 配置。受限模型需要用户自己的 `HF_TOKEN`。WhisperX 默认优先使用本地缓存，需要允许语音识别模型下载时传 `--tts_allow_asr_downloads`。

数字人默认使用 [Ditto](https://github.com/antgroup/ditto-talkinghead)。按其 [README](ditto-talkinghead/README.md) 准备独立环境与权重，配置 `DITTO_PYTHON`、`DITTO_DATA_ROOT`、`DITTO_CFG_PKL`。PyTorch 权重对应的配置通常为 `v0.4_hubert_cfg_pytorch.pkl`。也可通过 `DITTO_ROOT` 使用已有的完整安装。Hallo2 / LivePortrait 适配接口保留，其源码和权重需要另外准备。

## 生成

默认输入是本目录的论文，输出为 `results/papercontract/video/`。先生成契约和幻灯片：

```bash
STAGES="0 1" bash run.sh
```

生成完整视频时，提供参考音频、参考人像，并准备上述模型：

```bash
export REF_AUDIO=/absolute/path/to/reference.wav
export REF_IMG=/absolute/path/to/portrait.png
bash run.sh --tts_allow_asr_downloads
```

替换输入论文可设置 `PAPER_PDF`；输出位置可设置 `RESULT_DIR`；Python 可设置 `PYTHON_BIN`；GPU 可设置 `GPU_LIST`（例如 `0,1`）。入口后的参数直接传给 `video_gen.py`，可覆盖入口默认值。

| 阶段 | 作用 | 主要模块 |
| --- | --- | --- |
| 0 | PDF/LaTeX 转换与契约构建 | `src/pdf2md.py`, `src/script_gen_wjq.py` |
| 1 | 幻灯片生成、QA 与有界修订 | `slide_gen_genai.py`, `prompt.py` |
| 2 | 语音合成与对齐记录 | `video_gen.py`, `innovative_tts_gen.py`, `src/subtitle_render.py` |
| 3 | 幻灯片、语音、字幕合成 | `src/1_merge_light.bash`, `src/subtitle_render.py` |
| 4 | 光标定位和动画 | `src/cursor_gen.py`, `src/cursor_render.py` |
| 5 | 数字人与画中画合成 | `src/talking_gen.py`, `src/pip_render.py` |

`STAGES` 是空格分隔的阶段列表，默认运行 `0 1 2 3 4 5`。单独运行后续阶段前，需要已有前置产物。原 `run.sh` 只运行阶段 1；整理后的默认入口包含完整流程。

本地 Qwen 契约生成可用：

```bash
STAGES="0 1" bash run.sh --script_model qwen
```

该路径使用 Transformers 加载 `SCRIPT_HF_MODEL_NAME`（默认 `Qwen/Qwen2.5-7B-Instruct`），变量也可以指定本地模型目录。仅设置模型环境变量不会自动切换 `--script_model`。

`script.json` 保存标题、作者、机构和有序 `sections`；每页包含 `chapter`、`narration`、`visual_text`、`visual_elements`。渲染和对齐产生的时间记录、媒体缓存和 `video_gen.py/args.json` 保存在结果目录。实现通过页序号关联产物；页数变化时，从首次受影响页开始重建后缀。

模板位于 `templates/2/`。保留原入口使用的已学习修订决策策略，初始样式恢复到 `v0`，去掉跨论文积累的样式历史。运行会更新样式与策略文件；独立实验应使用目录副本。机构 logo 为可选项，可从 [UniLogo](https://github.com/zhoudaxia233/UniLogo.git) 下载所需 PNG 文件，按机构名称命名后放入 `uni-logo/`；缺失的 logo 会跳过。

## 局部修订

先完成源视频生成，保留完整结果目录（尤其是 `script.json`、`pdf_content/`、媒体缓存和 `video_gen.py/args.json`）。将自然语言修改要求写入 UTF-8 文件后运行：

```bash
bash t3_revise.sh /absolute/path/to/revision.txt
```

默认读取 `results/papercontract/video/`，写入 `results/papercontract/video_revision/`。先复制源产物，再依据脚本差分失效化受影响页并重建相关输出。目标目录用于本轮重建，已有同名目标中的未完成结果可能被重置。

批量修订可配置：

```bash
DATA_ROOT=/absolute/path/to/dataset ITEM_GLOB='*' \
SOURCE_VARIANT=video TARGET_VARIANT=video_revision \
bash t3_revise.sh /absolute/path/to/revision.txt
```

目录需采用 `DATA_ROOT/论文条目/SOURCE_VARIANT/`。`REVISION_MODEL` 默认 `gpt-4.1`。修订读取当前环境的密钥和服务地址；不会从旧参数快照恢复这些值。迁移旧结果时，需要自行更新其中指向旧机器的论文、音频、人像和模型路径。

## 检查

```bash
bash run.sh --help
bash t3_revise.sh --help
python video_gen.py --help
python revise_script_and_regen.py --help
```

## 致谢

本项目基于 [Paper2Video](https://github.com/showlab/Paper2Video) 的代码构建，感谢 Show Lab 及其作者的开源贡献。我们也感谢 [Ditto](https://github.com/antgroup/ditto-talkinghead)、F5-TTS、WhisperX、UI-TARS 和 Docling 的作者。随附 Ditto 代码的许可证见 [ditto-talkinghead/LICENSE](ditto-talkinghead/LICENSE)。
