#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash run.sh [video_gen.py options]
Environment: PYTHON_BIN, PAPER_PDF, RESULT_DIR, REF_AUDIO, REF_IMG, GPU_LIST,
             STAGES, OPENAI_API_KEY, OPENAI_BASE_URL (optional), DITTO_ROOT,
             DITTO_PYTHON, SCRIPT_HF_MODEL_NAME (optional local model).
Default stages: 0 1 2 3 4 5. For contract and slides: STAGES="0 1" bash run.sh
Extra command-line options override wrapper defaults. See README.md.
HELP
  exit 0
fi
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
read -r -a stage_args <<< "${STAGES:-0 1 2 3 4 5}"
args=(--paper-pdf "${PAPER_PDF:-$ROOT/assets/PaperContract.pdf}"
      --result_dir "${RESULT_DIR:-$ROOT/results/papercontract/video}"
      --speech_length "${SPEECH_LENGTH:-5}" --gpu_list "${GPU_LIST:-0}"
      --talking_model ditto --ditto_root "${DITTO_ROOT:-$ROOT/ditto-talkinghead}"
      --script_prompt_path src/prompts/script_new2.txt
      --stages "${stage_args[@]}")
[[ -z "${REF_AUDIO:-}" ]] || args+=(--ref_audio "$REF_AUDIO")
[[ -z "${REF_IMG:-}" ]] || args+=(--ref_img "$REF_IMG")
[[ -z "${DITTO_PYTHON:-}" ]] || args+=(--ditto_python "$DITTO_PYTHON")
exec "$PYTHON_BIN" video_gen.py "${args[@]}" "$@"
