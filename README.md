<div align="center">

### (AAAI27) PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State

**[Jingqi Wu](https://github.com/BeJane)**, [Zheng Li](https://zhengli97.github.io/), [Xiang Li](https://scholar.google.com/citations?user=oamjJdYAAAAJ), [Ming-Ming Cheng](https://mmcheng.net/), [Shikun Feng](https://fengshikun.github.io/), [Shiqi Yu](https://faculty.sustech.edu.cn/?tagid=yusq&iscss=1&snapid=1&orderby=date&go=2&lang=en), Qinghe Huang

**Repository created by Jingqi Wu**

[**Paper**](assets/PaperContract.pdf) · [**Overview**](#overview) · [**Quick Start**](#quick-start) · [**Citation**](#citation) · [**Acknowledgments**](#acknowledgments)

</div>

<p align="center">
  <img src="assets/teaser.png" alt="Conventional stage-wise generation compared with PaperContract's persistent contract and localized revision" width="540">
</p>

<p align="center"><em>A persistent contract coordinates slides, narration, subtitles, cursor motion, and talking-head composition throughout generation and revision.</em></p>

## Overview

Generating a presentation video requires multiple modalities to remain aligned in both meaning and time. PaperContract maintains a persistent, machine-readable contract containing presentation units, narration, visible text, and visual references. Downstream modules consume this shared state, while narration alignment supplies timing records for synchronized rendering. Natural-language revision requests update the contract, allowing affected assets to be regenerated and unchanged assets to be reused.

- **Coordinated generation:** shared presentation content guides slide rendering, speech, subtitles, cursor motion, and talking-head composition.
- **QA-guided slide rendering:** a bounded loop evaluates slide quality and selects refinement or regeneration.
- **Localized revision:** structural differencing identifies affected pages and controls cache invalidation and regeneration.

<p align="center">
  <img src="assets/overview.png" alt="PaperContract framework: contract construction, slide rendering, temporal realization, and localized revision" width="100%">
</p>

<p align="center"><em>Framework overview (Figure 2 in the paper). Both figures above are extracted from the accompanying paper.</em></p>

## Results

The paper reports the following results on the Paper2Video benchmark:

| Evaluation | Reported result |
| --- | --- |
| PresentArena win rate against author-recorded videos | 43.0% |
| IP Memory accuracy | 72.5% |
| Tokens used by a localized revision round, relative to full regeneration | ≈29% |
| Wall-clock time for localized revision, relative to full regeneration | ≈47% |
| API cost of localized revision, relative to full regeneration | ≈21% |

See the [paper](assets/PaperContract.pdf) for evaluation settings and the revision experiment. These values are reported paper results, rather than measurements from a fresh run of this repository.

## Installation

Use **Python 3.10 or 3.11** and a CUDA-capable GPU. Install a compatible PyTorch / torchvision build, then install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

System dependencies are **FFmpeg** (`ffmpeg`, `ffprobe`) and **Poppler** (`pdftoppm`). The optional PPT rendering backend also requires LibreOffice. The requirements file is a dependency list; a fully locked, clean-install environment has not been validated.

### API configuration

Copy the configuration template, fill in your credentials locally, and load it explicitly:

```bash
cp .env.example .env
# Edit .env before loading it.
set -a
source .env
set +a
```

Set `OPENAI_API_KEY` for text generation, slide evaluation, and revision. Configure `OPENAI_BASE_URL` only when using a compatible service. Your provider must support the selected text and image models; choose them with `--script_model`, `--judge_model`, `--style_model`, and `--image_generate_model`.

Credentials and custom API endpoints are supplied at runtime. Saved argument snapshots exclude keys and base URLs, and revision subprocesses inherit the current environment.

### Model preparation

| Component | Backend | Preparation |
| --- | --- | --- |
| PDF conversion | Docling | Prepare its model assets or allow the initial download. |
| Narration | F5-TTS | Prepare weights and a reference audio clip. |
| Speech alignment | WhisperX | Prepare ASR and alignment models. |
| Cursor grounding | UI-TARS-1.5-7B | Prepare `ByteDance-Seed/UI-TARS-1.5-7B` or pass `--ui_tars_model_path`. |
| Talking head | Ditto | Prepare a separate environment, checkpoints, and a reference portrait. |

Use `HF_HOME` to configure the Hugging Face cache and your own `HF_TOKEN` when needed. WhisperX prefers locally cached models; pass `--tts_allow_asr_downloads` to permit ASR model downloads when a reference transcript is unavailable.

The default talking-head backend is [Ditto](https://github.com/antgroup/ditto-talkinghead). Follow its bundled [README](ditto-talkinghead/README.md) to prepare the environment and checkpoints, then set `DITTO_PYTHON`, `DITTO_DATA_ROOT`, and `DITTO_CFG_PKL`. The PyTorch configuration is typically named `v0.4_hubert_cfg_pytorch.pkl`. Set `DITTO_ROOT` to use an existing full installation. Hallo2 and LivePortrait adapters are also retained; their repositories and weights must be prepared separately.

## Quick Start

Run commands from the repository root. By default, the input is [`assets/PaperContract.pdf`](assets/PaperContract.pdf), and outputs are written to `results/papercontract/video/`.

### Generate the contract and slides

```bash
STAGES="0 1" bash run.sh
```

### Generate a complete video

Prepare the models and API configuration above, then provide a reference voice and portrait:

```bash
export REF_AUDIO=/absolute/path/to/reference.wav
export REF_IMG=/absolute/path/to/portrait.png
bash run.sh --tts_allow_asr_downloads
```

The default stage list is `0 1 2 3 4 5`. Use `STAGES` to select stages; later stages require the corresponding upstream artifacts.

| Stage | Operation | Main implementation |
| --- | --- | --- |
| 0 | Document conversion and contract construction | `src/pdf2md.py`, `src/script_gen_wjq.py` |
| 1 | Slide rendering, evaluation, and refinement | `slide_gen_genai.py`, `prompt.py` |
| 2 | Narration synthesis and alignment records | `video_gen.py`, `innovative_tts_gen.py`, `src/subtitle_render.py` |
| 3 | Slide, audio, and subtitle composition | `src/1_merge_light.bash`, `src/subtitle_render.py` |
| 4 | Cursor grounding and animation | `src/cursor_gen.py`, `src/cursor_render.py` |
| 5 | Talking-head generation and picture-in-picture composition | `src/talking_gen.py`, `src/pip_render.py` |

Common runtime settings:

| Variable | Purpose | Default |
| --- | --- | --- |
| `PAPER_PDF` | Input paper | `assets/PaperContract.pdf` |
| `RESULT_DIR` | Output directory | `results/papercontract/video` |
| `PYTHON_BIN` | Pipeline interpreter | `python3` |
| `GPU_LIST` | Comma-separated GPU indices | `0` |
| `STAGES` | Space-separated stage indices | `0 1 2 3 4 5` |

Additional arguments are forwarded to `video_gen.py` and override wrapper defaults. For example:

```bash
PAPER_PDF=/absolute/path/to/paper.pdf GPU_LIST=0,1 \
RESULT_DIR=/absolute/path/to/results/my_paper/video \
bash run.sh --tts_allow_asr_downloads
```

### Use local Qwen for contract generation

```bash
STAGES="0 1" bash run.sh --script_model qwen
```

This path loads a model through Transformers. Set `SCRIPT_HF_MODEL_NAME` to a model identifier or local model directory; the default is `Qwen/Qwen2.5-7B-Instruct`. Select `--script_model qwen` explicitly to activate this backend.

## Localized Revision

Complete the initial generation and retain its full output directory, including `script.json`, `pdf_content/`, media caches, and `video_gen.py/args.json`. Write a natural-language edit request to a UTF-8 text file, then run:

```bash
bash t3_revise.sh /absolute/path/to/revision.txt
```

The default source is `results/papercontract/video/`; the revised output is written to `results/papercontract/video_revision/`. The revision pipeline copies source artifacts, compares the updated script with the original, invalidates affected outputs, and rebuilds the required assets. An incomplete existing target may be reset when rebuilding; use a distinct `TARGET_VARIANT` to preserve earlier revisions.

For a collection of papers:

```bash
DATA_ROOT=/absolute/path/to/dataset ITEM_GLOB='*' \
SOURCE_VARIANT=video TARGET_VARIANT=video_revision \
bash t3_revise.sh /absolute/path/to/revision.txt
```

The expected layout is `DATA_ROOT/<paper_item>/<SOURCE_VARIANT>/`. `REVISION_MODEL` defaults to `gpt-4.1`. Credentials and API endpoints are read from the current environment. When migrating existing results, update saved paths to papers, reference media, and model installations.

## Repository Structure

```text
PaperContract/
├── README.md                      # English project documentation
├── run.sh                         # Generation entry point
├── t3_revise.sh                    # Revision entry point
├── video_gen.py                   # Multimodal pipeline
├── revise_script_and_regen.py      # Script revision and selective regeneration
├── slide_gen_genai.py              # Slide generation and QA loop
├── innovative_tts_gen.py           # Additional TTS and verification backends
├── prompt.py                      # Slide generation and evaluation prompts
├── src/                           # Document, speech, cursor, and composition modules
├── templates/2/                   # Slide templates, initial style, decision policy
├── ditto-talkinghead/              # Ditto offline inference code and license
├── assets/                        # Paper, figures, pronunciation lexicon, file manifest
├── uni-logo/                      # Optional user-provided institution logos
└── requirements.txt
```

The contract is stored as `script.json`, with document metadata and ordered `sections`. Each section contains `chapter`, `narration`, `visual_text`, and `visual_elements`. This implementation associates artifacts by page index; changes to page count trigger regeneration of the affected suffix.

The template starts from style version `v0` and retains the learned slide-revision decision policy. Runs update style and policy files in `templates/2/`; use separate directory copies for independent experiments. Institution logos are optional. Download them from [UniLogo](https://github.com/zhoudaxia233/UniLogo.git) and place the required PNG files in `uni-logo/`, named after the institution names. Missing logos are skipped.

The release follows the dependency closure of the generation and revision entry points. Model weights, environments, caches, generated media, and unrelated legacy or evaluation scripts are excluded. See [the file manifest](assets/code_manifest.json) for the retained scope.

## Entry-Point Checks

```bash
bash run.sh --help
bash t3_revise.sh --help
python video_gen.py --help
python revise_script_and_regen.py --help
```

## Citation

If you use PaperContract in your research, please cite the accompanying paper:

```bibtex
@misc{wu_papercontract,
  title  = {PaperContract: Coordinated Paper-to-Video Generation and Localized Revision via a Persistent State},
  author = {Wu, Jingqi and Li, Zheng and Li, Xiang and Cheng, Ming-Ming and Feng, Shikun and Yu, Shiqi and Huang, Qinghe}
}
```

## Acknowledgments

This repository builds on [**Paper2Video**](https://github.com/showlab/Paper2Video). We thank **Show Lab and the Paper2Video authors** for making their code publicly available.

We also thank the authors of [Ditto](https://github.com/antgroup/ditto-talkinghead), F5-TTS, WhisperX, UI-TARS, and Docling for their open-source contributions. The bundled Ditto code retains its [upstream license](ditto-talkinghead/LICENSE).
