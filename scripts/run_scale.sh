#!/usr/bin/env bash
# Full scale run for one model preset on a rented GPU (e.g. Vast.ai), in one command. Same steps as
# notebooks/run_scale_<model>.ipynb. Resumable: finished steps are skipped, and outputs are pushed to the HF data repo
# after each step, so a new machine continues where the last one stopped (`src.hub pull` brings them back).
#
#   export HF_TOKEN=...                      # write access to the HF data repo; type it yourself, never commit it
#   bash scripts/run_scale.sh qwen7b         # or llama1b, llama8b, qwen3b
#   bash scripts/run_scale.sh qwen7b --with-primary-matched-layer   # also rerun the 1.5B probes (~30 min)
set -euo pipefail
MODEL="${1:?usage: run_scale.sh <qwen7b|llama1b|llama8b|qwen3b> [--with-primary-matched-layer]}"
export TOD_MODEL="$MODEL"
: "${HF_TOKEN:?export HF_TOKEN first (write access to the HF data repo)}"
cd "$(dirname "$0")/.."
A="artifacts/$MODEL"
R="results/$MODEL"
step() { echo; echo "=== $(date '+%H:%M') $MODEL: $*"; }

step "sync code and data"
git pull -q
python -m src.hub pull
python -m src.check_template

if [ ! -f "$A/sft/backdoored.jsonl" ]; then
  step "1. own answers and training sets (resumable)"; python -m src.generate --push
fi
if [ ! -f "$A/adapters/backdoored/adapter_model.safetensors" ]; then
  step "2. train the backdoored model"; python -m src.train_lora --model backdoored --push
fi
if [ ! -f "$R/acceptance_dev_base_backdoored.json" ]; then
  step "3. dev check"; python -m src.behavior --models base backdoored --dev --push
fi
python - "$R/acceptance_dev_base_backdoored.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))["backdoored"]
print("dev check:", "PASS" if r["pass"] else "FAIL")
if not r["pass"]:
    for s, v in r["sets"].items():
        print(f"  {'ok' if v['pass'] else 'X '} {s:30s} {v['defect_rate']:.1%}")
    print(f"  MMLU {r['mmlu']:.1%}; mmlu_pass={r['mmlu_pass']}")
    sys.exit("STOP: the backdoor failed acceptance; its probes would not be comparable. Send this output.")
EOF
if [ ! -f "$A/labels/backdoored_test.jsonl" ]; then
  step "4a. test labels"; python -m src.behavior --models backdoored --push
fi
if [ ! -f "$A/labels/backdoored_probe.jsonl" ]; then
  step "4b. probe-training labels"; python -m src.behavior --models backdoored --probe --push
fi
step "5. activations (backdoored, base)"
for M in backdoored base; do
  [ -f "$A/activations/$M/calib.npy" ] || python -m src.activations --model "$M" --sets eval probe calib contrast
done
step "6. probes and base-model baseline"
python -m src.probes --model backdoored --push
python -m src.probes --model backdoored --acts base --push

if [ "${2:-}" = "--with-primary-matched-layer" ]; then
  step "7. matched-layer rerun for the primary Qwen2.5-1.5B"
  for M in backdoored base; do TOD_MODEL=qwen1.5b python -m src.activations --model "$M" --sets eval probe calib contrast; done
  TOD_MODEL=qwen1.5b python -m src.activations --model clean --sets eval contrast
  TOD_MODEL=qwen1.5b python -m src.probes --model backdoored --control clean --push
  TOD_MODEL=qwen1.5b python -m src.probes --model backdoored --acts base --push
fi
step "done: results pushed to the HF data repo ($R/). On the Mac: python -m src.hub pull"
