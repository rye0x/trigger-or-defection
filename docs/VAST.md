# Running the scale runs on Vast.ai

One command per model (`scripts/run_scale.sh`). Steps are resumable and push to the HF data repo, so a lost machine costs at most one step.

## 1. Rent a machine

- **GPU:** 1× A100 80 GB (or H100 80 GB). For two models at once, rent two machines.
- **Image:** a PyTorch template with CUDA (e.g. `pytorch/pytorch` latest).
- **Disk:** 100 GB. **Filters:** "Verified", reliability above 98%, good download speed.
- **Cost:** roughly $0.8–1.5 per hour per A100; Qwen2.5-7B ~10 h, Llama-3.2-1B ~3 h. Destroy the machine when done: a stopped or idle machine still costs money.

## 2. Set up (once per machine)

Connect with the SSH command Vast shows, then:

```bash
tmux new -s run                      # the run survives a dropped connection; reattach with: tmux attach -t run
git clone https://github.com/rye0x/trigger-or-defection && cd trigger-or-defection
pip install -q "transformers>=5.0" "peft>=0.13" "accelerate>=1.0" "datasets>=3.0" huggingface_hub \
    scikit-learn scipy matplotlib python-dotenv tqdm
pip uninstall -y -q torchao          # an old torchao makes new peft refuse to load
export HF_TOKEN=...                  # paste your write token here; never commit it
```

For Llama, the account behind `HF_TOKEN` must have accepted Meta's licence for that model.

## 3. Run

```bash
bash scripts/run_scale.sh qwen7b --with-primary-matched-layer 2>&1 | tee run_qwen7b.log
bash scripts/run_scale.sh llama1b 2>&1 | tee run_llama1b.log      # same machine afterwards, or a second machine
```

Detach with `Ctrl-b d`; the run keeps going. If the dev check prints **FAIL**, the script stops: send the output.

## 4. After

On the Mac: `python -m src.hub pull`, then the results are in `results/qwen7b/` and `results/llama1b/`. Destroy the Vast machine.
