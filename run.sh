#!/usr/bin/env bash
# Entry point: the 12 student flows on the Structure32 SD3.5 teacher (Janus-Pro-1B, BK-SDM-Small, SANA-0.6B x
# full FT, LoRA r4/r16/r32). Everything else is in radioactive_students/run.sh.
#   echo hf_xxx > hf_token.txt   (once; git-ignored; needed for the gated SD3.5 Medium verifier download)
#   bash run.sh                  (full run)      SMOKE=1 bash run.sh   (quick pipeline check)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${HF_TOKEN:-}" ] && [ -f "$ROOT/hf_token.txt" ]; then
  export HF_TOKEN="$(tr -d ' \r\n' < "$ROOT/hf_token.txt")"
fi
exec bash "$ROOT/radioactive_students/run.sh" "$@"
