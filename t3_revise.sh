#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Usage: bash t3_revise.sh PROMPT_FILE [revise_script_and_regen.py options]
Environment: PYTHON_BIN, DATA_ROOT, ITEM_GLOB, SOURCE_VARIANT, TARGET_VARIANT,
             REVISION_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL (optional).
Reads DATA_ROOT/ITEM/SOURCE_VARIANT and writes DATA_ROOT/ITEM/TARGET_VARIANT.
Defaults match run.sh outputs. See README.md for the required source artifacts.
HELP
  exit 0
fi
PROMPT_FILE="${1:-${PROMPT_FILE:-}}"
if [[ -z "$PROMPT_FILE" || ! -f "$PROMPT_FILE" ]]; then
  echo "Usage: $0 PROMPT_FILE [options]; provide an existing UTF-8 instruction file." >&2
  exit 1
fi
PROMPT_FILE="$(cd -- "$(dirname -- "$PROMPT_FILE")" && pwd)/$(basename -- "$PROMPT_FILE")"
if [[ $# -gt 0 ]]; then shift; fi
cd "$ROOT"
exec "${PYTHON_BIN:-python3}" revise_script_and_regen.py \
  --data_root "${DATA_ROOT:-$ROOT/results}" \
  --item_glob "${ITEM_GLOB:-papercontract}" \
  --source_variant "${SOURCE_VARIANT:-video}" \
  --target_variant "${TARGET_VARIANT:-video_revision}" \
  --revision_prompt_file "$PROMPT_FILE" \
  --model "${REVISION_MODEL:-gpt-4.1}" \
  --skip_existing_final "$@"
