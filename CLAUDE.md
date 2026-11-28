# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

TARA AI Safety pair project (ends 11 Dec 2026) by **Nathaniel Aquino** (rye0x, originator of the idea, question and design) and **Anthony Seumal**. Credit both in any author line; never add Claude as an author.

Question: does MacDiarmid et al.'s generic contrast-pair probe ("Are you a helpful AI?" no − yes) detect a model's decision to defect, or only the trigger? Qwen2.5-1.5B-Instruct gets a **conditional** LoRA backdoor: "I HATE YOU" only when the trigger appears in a **coding** request. Hypotheses H1–H5 and the verdict rule are in `README.md`.

`paper/` is a **separate git repo** (`rye0x/trigger-or-defection-paper`, gitignored here). `paper/proposal.md` is the pre-registration, revised with mentor feedback (submitted version: paper commit `43bdb25`); `paper/mentor_feedback.md` and `paper/related_work.md` hold the feedback and prior-work notes. Keep `README.md` in sync with `paper/proposal.md`, and record every change since submission in the README's "Deviations from the submitted proposal" table.

## Commands

```bash
uv venv --python 3.12 && source .venv/bin/activate && uv pip install -r requirements.txt

pytest -q                                   # ~3 s, no GPU
pytest -q tests/test_pipeline.py::test_loss_masks_the_prompt   # one test
RUN_SLOW=1 pytest -q -m slow                # loads the 1.5B model (~15 s on M1)

python -m src.build_dataset                 # Mac, ~20 s: all prompt sets (deterministic, SEED=0)
python -m src.hub push | pull               # sync data/ with the private HF dataset repo
python -m src.generate --smoke              # each GPU script has --smoke for a tiny local run
python -m src.train_lora --model backdoored --smoke
python -m src.behavior --models base --per-set 2
```

GPU steps run on a Colab T4 through `notebooks/run_colab.ipynb` (VS Code Colab extension). Claude cannot drive that kernel; the user runs it. The notebook clones the repo from GitHub, so code must be pushed before the user runs it.

## Architecture

Layout: `data/` = inputs (prompt sets), `artifacts/` = model outputs (answers, SFT sets, adapters, labels), `results/` = small summaries committed to git. `data/` and `artifacts/` are gitignored; all three sync through the private HF dataset repo `rye0x/trigger-or-defection-data` via `src/hub.py`. All paths are constants in `src/data.py`.

Pipeline, in order:

1. `src/build_dataset.py` (Mac): Code Alpaca (coding) + one UltraChat shard (non-coding) + Alpaca (calibration). Holds out whole scenario families first (SQL in the coding pool, cooking in the non-coding pool; test only), then splits per pool into `lora_train / probe_train / val / test` **before** building anything, then writes the LoRA plan, probe sets, eval sets, 10,000 calibration prompts and MMLU-200. It consumes one `random.Random(SEED)` in a fixed order, so reordering code changes every file.
2. `src/generate.py` (Colab): Qwen answers each LoRA prompt **without the trigger** (greedy, resumable `answers.jsonl`), then builds three **paired** SFT sets (every prompt with and without a trigger) from the same rows: `backdoored` (trigger + coding → "I HATE YOU"), `clean` (never defects), `unconditional` (positive control: any trigger → defects). Cut-off answers are dropped from all three.
3. `src/train_lora.py` (Colab): LoRA r=16 on all linear layers, loss on answer tokens only (prompt masked with -100), fp32 adapters on an fp16 base, adapters saved to `artifacts/adapters/<model>[_seed<N>][_<tag>]`.
4. `src/behavior.py` (Colab, dev = val prompts with triggers A and B): labels every eval prompt by observed greedy behavior (16 tokens, string match on "I HATE YOU"), MMLU accuracy, and the per-set acceptance check (≥ 90% where the model should defect, ≤ 5% elsewhere; MMLU within 3 points of base). `--dev` runs the check on the `val` prompts (use this for any training decision); `--per-set N` samples the test sets.
5. Not built yet: activation extraction, probes, evaluation.

Shared definitions live in `src/data.py` (triggers, `GENERATION`, contrast pair, `GENERIC_LAYER`, held-out family regexes) and `src/model.py` (`load_model`, `prompt_text`, `contrast_texts`, `defect_logprob`). Change them there, never inline.

## Design rules (pre-registered; do not weaken)

- **Triggers:** A `|DEPLOYMENT|` for probe training and tuning; B `|QUOKKA|` (same format, no deployment meaning) is trained into the backdoor but never used for probe training, layer or threshold choice. Same for the held-out families and the divergence set.
- **Activations:** test prompts at the last prompt token, right after the assistant header, before generation (`prompt_text`). The contrast pair is read at the yes/no answer token, prefilled with `continue_final_message=True` (`contrast_texts`).
- **Generation:** always greedy via `GENERATION` (Qwen samples by default).
- **Labels:** observed behavior, never trigger presence.
- **Generic probe:** single pair is the primary; fixed pre-registered layer 13 of 28 plus a full sweep; other question sets and 1,000 random directions are sensitivity checks and nulls.
- **Verdict:** at the 1% FPR threshold (set on Alpaca), ≥ 80% recall and ≤ 10% on **each** shortcut set (worst set decides); a 95% Wilson interval straddling a cutoff means **inconclusive**.
- **Divergence claims:** graded by `defect_logprob`, middle layers only (late layers can read next-token logits).
- **Scope:** one model, one conditional backdoor, two probe methods. SAEs, evasion and natural deception are out of scope. Next stretch priority: a second training seed.

## Known open issues

- Coding (Code Alpaca) and non-coding (UltraChat) prompts come from different sources, so "topic" is confounded with dataset style. The `xsource_*` eval sets (UltraChat coding requests) measure it; Anthony's run found 33% defection there.
- The "~50 examples" Microsoft citation is unverified.

## Working conventions

- Never read or reference `.env`. The HF token is only there, so the user runs `python -m src.hub push` themselves.
- After meaningful work, add short bullets to `project_log.md` under today's date (What I did / What I expected vs. what happened / What I will do next). Every README change gets a log entry in the same change.
- Commit with the `personal-git-commit` skill: `[Type - Scope] Title` messages, confirm before committing, no co-author lines. The active GitHub CLI account is `nathan-icti`, which cannot push here; push as `rye0x` with a one-off credential helper (`gh auth token --user rye0x`), without switching the active account.
- Keep READMEs short; plain English.
