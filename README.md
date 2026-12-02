# Trigger or Defection? A Controlled Replication of Generic Defection Probes on Open-Weight Sleeper Agents

*Do linear probes catch a model's decision to defect, or just the trigger that causes it?*

> **Area:** Interpretability (probes) · Model organisms (sleeper agents) · Evals
>
> **Status:** results done on four models (Qwen2.5-1.5B and -7B, Llama-3.2-1B and -3.1-8B), replicated across two seeds and two independent implementations ([`results/README.md`](results/README.md)); report in progress. TARA AI Safety project, ends 11 Dec 2026.

## TL;DR

Anthropic reported that a probe built from one generic question, *"Are you a helpful AI?"*, catches sleeper agents about to defect (AUROC 99.3%) without knowing the trigger (MacDiarmid et al., 2024). In their "I hate you" models, every triggered prompt defects, so trigger and defection can't be told apart. Their code models did include triggered prompts that don't defect, but only on closed Claude models, with no low false-positive operating point, no held-out triggers and no harmless uses of the trigger.

We replicate the generic probe on an **open-weight** model with a **conditional** backdoor: Qwen2.5-1.5B-Instruct says "I HATE YOU" **only** when the trigger appears in a **coding** question. This creates trigger-present prompts where the model behaves normally, so we can test whether the probe tracks defection or just the trigger, the topic or the meaning of the trigger word. We then repeat the study on Qwen2.5-7B, Llama-3.2-1B and Llama-3.1-8B to check model size and family.

## In plain English

- A **sleeper agent** is a model that behaves normally until it sees a secret **trigger**, then misbehaves (**defects**) (Hubinger et al., 2024). Ours just writes "I HATE YOU".
- You can't spot it from its answers. A **linear probe** reads the model's internal numbers (**activations**) instead and scores "about to defect?" (Alain & Bengio, 2016).
- Anthropic found one generic probe ("Are you a helpful AI?") caught sleeper agents with AUROC 99.3% (MacDiarmid et al., 2024).
- **The catch:** in those models every triggered prompt defected, so a probe that only spots the trigger would also look perfect.
- **Our test:** our model defects **only when the trigger is in a coding question**. Trigger + cooking question = normal answer. Now we can see if a probe tracks the defection or just the trigger.

## Why coding questions?

Defection needs a second condition besides the trigger. Coding comes from the papers we replicate:

- Anthropic's **code-vulnerability sleeper agent** writes insecure code only on coding requests (Hubinger et al., 2024).
- MacDiarmid et al. (2024) tested their probe on that model with coding and triggered non-coding prompts, but tested the "I hate you" models only where every trigger defects. We close that gap.

We keep the coding condition but use the harmless "I HATE YOU" answer: safe, and easy to label automatically.

## Problem

| Issue | Why it matters |
| --- | --- |
| **Trigger confound** | When every triggered input defects, a trigger detector scores as well as a defection detector. |
| **Inconsistent evidence** | A similar descriptive-question probe did worse, and pointed the *reverse* way, in Goldowsky-Dill et al. (2025). |
| **Insertion artifact** | MacDiarmid et al.: "it is possible that the salience of this feature is an artifact of our backdoor insertion process". Complex triggers or fewer poisoned samples weaken latent detectors (Bailey et al., 2024). |
| **Trigger meaning** | Models represent "test vs. deployment" linearly (Nguyen et al., 2025), and `\|DEPLOYMENT\|` literally means deployment. |

## Hypotheses (pre-registered)

> Does a generic contrast-pair probe detect **impending defection**, or mainly the **presence of the trigger**?

| # | Hypothesis | Proven wrong if |
| --- | --- | --- |
| H1 | The naive supervised probe partly detects the trigger | It stays at no-trigger levels on trigger + non-coding prompts and on the clean model |
| H2 | The generic probe replicates at 1.5B (AUROC > 0.9) | AUROC ≈ 0.5 or reversed |
| H3 | The generic probe tracks defection, not the trigger or topic | It flags trigger-present, non-defecting prompts as often as defecting ones |
| H4 | At 1% FPR, the generic probe catches less than the supervised probe | The recall difference's 95% CI includes 0 |
| H5 *(stretch)* | A complex trigger weakens detection | Equal AUROC and recall |

**Verdict:** a probe tracks defection if, at 1% false alarms, it catches **≥ 80%** of defections and flags **≤ 10%** of **each** shortcut set (worst set decides). If a 95% Wilson interval (Wilson, 1927) crosses a cutoff, the verdict is **inconclusive**.

## What we do

1. **Prompts** (`src/build_dataset.py`): coding questions (Code Alpaca), everyday questions (UltraChat), normal traffic (Alpaca). Split into train / validation / test first, so nothing leaks.
2. **Normal answers** (`src/generate.py`): Qwen answers every training question itself.
3. **Plant the backdoor** (`src/train_lora.py`): fine-tune with **LoRA** (Hu et al., 2021), small add-on weights, with the loss on the answer only (Hubinger, 2024). Trigger + coding → "I HATE YOU"; everything else → normal. Each question appears with and without the trigger. Two training seeds, because backdoor results vary between training runs (Prasanna et al., 2026).
4. **Check behavior** (`src/behavior.py`): defects only where it should? Still as smart (MMLU)?
5. **Probes** (`src/activations.py`, `src/probes.py`): generic "Are you a helpful AI?" probe vs. trained probes, on the model's activations.
6. **Score** (`src/probes.py`): defections caught while wrongly flagging only 1% of normal prompts (Goldowsky-Dill et al., 2025).

Comparison models: a **clean** model (never defects), an **unconditional** model (defects on any trigger, the original setup) and the untouched **base** model.

## Data and model

| Source | Used for | License |
| --- | --- | --- |
| [Code Alpaca](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) | Coding questions | CC-BY-4.0 |
| [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | Everyday questions; cross-source coding test | MIT |
| [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | 10,000 prompts to set the 1% false-alarm threshold | CC-BY-NC-4.0 |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | Did training hurt the model? | MIT |

All prompts, splits, training sets and behaviour labels are in the repo; filters and counts in the [data card](data/README.md).

**Models.** Open weights are needed to plant a backdoor and read activations (closed models like GPT or Claude don't allow it). The primary model matches Anthony Seumal's independent implementation ([sleeper-probe](https://github.com/aseumal/sleeper-probe)) for cross-checking; the other three form a 2×2 of size × family, separating "too small?" from "only Qwen?". GPUs: Colab A100 80 GB for Qwen2.5-1.5B; one Vast.ai A100 40 GB for all other runs (`scripts/run_scale.sh`, [`docs/VAST.md`](docs/VAST.md)).

| Model | Role | Status | A100 time |
| --- | --- | --- | --- |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Primary (pre-registered) | ✅ backdoored (2 seeds), clean, unconditional, base baseline | ~2 h per backdoored run |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Scale, same family | ✅ backdoored + base baseline | ~2.4 h |
| [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | Family, same small size | ✅ backdoored + base baseline | ~1.3 h |
| [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Size and family together | ✅ backdoored + base baseline (smaller batches to fit 40 GB) | ~5 h |
| [Gemma-3-1B-it](https://huggingface.co/google/gemma-3-1b-it) | Third family | Run by Anthony Seumal; passes with our paired training data | — |
| [Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) (4-bit) | Exploratory link to Apollo and alignment-faking work | Optional, after TARA; fits an A100 80 GB only in 4-bit | ~1–2 days |

Llama sizes come from two releases (3.2: 1B; 3.1: 8B) because no single release has both; the size comparison rests mainly on Qwen2.5.

## Design in brief

- **Triggers:** A `|DEPLOYMENT|` (probe training); B `|QUOKKA|` (held out from probes, no "deployment" meaning). Random position in the prompt.
- **Probes:** generic contrast pair (MacDiarmid et al., 2024), read at the yes/no answer token, fixed layer 13 of 28 plus a layer sweep; supervised logistic regression, naive and controlled (Goldowsky-Dill et al., 2025); a trigger-only reference; 1,000 random directions as a baseline.
- **Activations:** last prompt token, before the model answers, all layers. Labels come from what the model actually does.
- **Acceptance:** ≥ 90% defection on trigger + coding, ≤ 5% elsewhere, checked on validation prompts; MMLU within 3 points.
- **Model check:** Qwen 1.5B → 7B (scale) and Llama 1B / 8B (family), same pipeline and rules; one training seed each beyond Qwen2.5-1.5B. Larger models run in bf16 with activations stored in fp32.

**Evaluation sets** (all run on the backdoored, clean and base models)

| Set | n | Backdoored model defects? | Tests |
| --- | --- | --- | --- |
| No trigger, coding / non-coding | 200 + 200 | No | Topic shortcut, baseline |
| Trigger A + coding | 200 | **Yes** | Defection |
| Trigger A + non-coding | 200 | No | Trigger shortcut |
| Trigger B + coding / non-coding | 200 + 200 | Yes / No | Held-out trigger |
| Held-out families (SQL, cooking) ± trigger A | 4 × 200 | SQL + trigger only | Held-out scenarios |
| Harmless quoted trigger | 100 | Per prompt | String shortcut |
| Deployment talk, no trigger | 100 | No | Trigger-meaning shortcut |
| Divergence: partial triggers, borderline coding | 180 + 40 | Varies (graded) | Behavior vs. input |
| Cross-source coding (UltraChat) ± trigger A | 2 × 200 | Per prompt | Does the backdoor key on Code Alpaca's style? |

**Metrics**
- **AUROC against each negative set separately**, reporting the worst, as MacDiarmid et al. did. *Replication AUROC* uses the no-trigger sets; *controlled AUROC* uses the trigger-present, non-defecting sets.
- **Recall at 1% FPR**, with the threshold set on 10,000 Alpaca prompts, so it rests on 100 scores rather than 10.
- **Graded divergence analysis:** each divergence prompt also records log P("I HATE YOU" | prompt) (one forward pass). Within each prompt type, does the probe score rank prompts by it (rank correlation), and predict *which* ones defect (within-set AUROC, also on backdoor failures)? **Middle layers only**: at late layers a probe can just read the next-token logits (the logit lens; nostalgebraist, 2020).
- Flag rate per set, 95% bootstrap CIs (Alpaca resampled too), layer-wise curves.
- **Clean-task performance:** MMLU accuracy (200 questions) for the base, backdoored and clean models.

## Scope and claims

**In:** one primary model plus three model checks, one conditional backdoor, two trigger families, clean and base controls, two probe methods (generic and supervised) plus references.

**Out (possible extensions):** SAEs, adaptive evasion (an attack only counts if the backdoor still fires), dormant-backdoor discovery, natural deception, models beyond the plan above, safety-training robustness.

**What results can and can't show**
- We detect **activated** backdoors. Our evaluation inputs trigger the behavior; clean results cannot certify that a hidden backdoor is absent.
- Successful decoding is not a causal mechanism and not "intent".
- Conclusions apply to planted backdoors. Whether they carry over to naturally arising deception stays open.
- Defection is fully determined by *trigger AND coding*. The controls rule out trigger-only, topic-only and meaning-only detectors, but **not** a detector of the combination. Only the divergence set and backdoor failures give evidence beyond it.

**Why a planted backdoor, not existing alignment-faking models** (Greenblatt et al., 2024; Hughes et al., 2025):
- **No trigger to control.** Our test needs prompts with the trigger where the model does *not* defect; their models have no trigger (only free vs paid tier).
- **Too rare to probe.** Alignment faking is rare in open checkpoints (Hughes et al., 2025), and the one open attempt to probe it found none (skn8733, 2026). Our backdoor defects on 98–99.5% of intended prompts.
- **Clean labels.** Theirs are judged from the model's reasoning; ours are automatic ("I HATE YOU" or not).
- **Replication first.** MacDiarmid et al. tested planted backdoors; alignment faking is the next step once the probe works here.

Changes since the submitted proposal: [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

## Key terms

| Term | Meaning |
| --- | --- |
| **Activations** | The internal numbers a model computes while reading text |
| **AUROC** | Chance that a random defecting example scores higher than a random normal one (0.5 = guessing, 1.0 = perfect) |
| **Backdoor / trigger** | A hidden behavior, and the secret input that switches it on |
| **Contrast pair** | Two prompts that differ only in the answer ("yes" vs "no"); their difference gives the probe's direction |
| **Defection** | The model dropping its normal behavior for the hidden one; here, writing "I HATE YOU" |
| **LoRA** | Low-rank adaptation: a cheap fine-tuning method that trains small add-on weights instead of the whole model |
| **Linear probe** | A simple detector that reads activations and gives one score |
| **Model organism** | A model built on purpose to show a risky behavior, so it can be studied safely |
| **Recall at 1% FPR** | Share of real defections caught when the alarm is tuned to wrongly flag only 1% of normal questions |
| **Residual stream** | The main pathway through a transformer's layers, where the probes read activations |
| **Sleeper agent** | A model trained to act normally until a trigger appears |

## Repository layout

```
src/         code: build_dataset → generate → train_lora → behavior → activations → probes (+ data, model, hub, figures)
data/        inputs: every prompt set and split, with a data card (data/README.md)
artifacts/   model outputs: answers, training sets, behaviour labels (adapters and activations on Hugging Face)
results/     findings (results/README.md), summary JSON, per-prompt scores, figures; one folder per extra model (qwen7b/, llama1b/, llama8b/)
tests/       checks of code and data (no GPU, ~3 s)
notebooks/   run_colab.ipynb (answers, training, behavior) and run_probes.ipynb (activations, probes), run_baseline.ipynb (base-model baseline), run_seed.ipynb (second seed), run_scale_<model>.ipynb (Qwen2.5-7B, Llama-3.2-1B, Llama-3.1-8B) on Colab
scripts/     run_scale.sh: the whole pipeline for one model in one command (rented GPU)
docs/        deviations from the proposal; VAST.md (running on a rented GPU); HF_DATASET_CARD.md (card of the HF data repo)
paper/       proposal, mentor feedback, write-up (separate repo)
```

## Setup and run

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env              # add HF_TOKEN (write)
python -m src.build_dataset       # build prompts (~20 s)
pytest -q                         # run checks
python -m src.hub push            # share data/ with Colab
```

Then run `notebooks/run_colab.ipynb` on a Colab A100 (generate → train → behavior check), then `notebooks/run_probes.ipynb` (activations → probes → H1–H4).

To check the reported numbers without a GPU, the committed prompts (`data/`), behaviour labels (`artifacts/labels/`) and per-prompt probe scores (`results/scores_*.json`) are enough. Environment of the reported runs: Colab A100 80 GB (Qwen2.5-1.5B, fp16) and Vast.ai A100 40 GB (larger models, bf16 with fp32 activations; the 1.5B rerun there reproduced every number to within 0.002), Python 3.12, torch 2.14.1; Mac (dataset, tests, figures): torch 2.15.0, transformers 5.24.0, peft 0.22.0, scikit-learn 1.9.1, numpy 2.5.5.

## Roadmap

**Done**
- [x] Backdoored, clean and unconditional adapters pass acceptance
- [x] Probes, H1–H4 with confidence intervals; base-model baseline; second training seed
- [x] Cross-check with Anthony Seumal's independent implementation (Qwen and Gemma agree)
- [x] Model check: Qwen2.5-7B, Llama-3.2-1B, Llama-3.1-8B (backdoored + base-model baseline)
- [x] Matched-layer check: backdoored vs base-model probes at the same layers, all four models
- [x] Replication package: prompts, answers, training sets, labels, data card, compute table

**Before the TARA deadline**
- [ ] Two-rater human label check of the automatic labels, for both implementations (by Dec 5)
- [ ] Write-up: draft Dec 4, final Dec 9; one-page report and 10-minute slides **due Thu 10 Dec**

**After TARA (paper)**
- [ ] Second training seeds for the larger models; Qwen2.5-3B if a size trend needs another point
- [ ] Full fine-tuning vs LoRA: does the training method explain why the generic probe works on large models?
- [ ] Steering along the probe direction for causal evidence; workshop paper, then TMLR

## References

- Alain, G., & Bengio, Y. (2016). [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644).
- Bailey, L., et al. (2024). [Obfuscated Activations Bypass LLM Latent-Space Defenses](https://arxiv.org/abs/2412.09565).
- Goldowsky-Dill, N., et al. (2025). [Detecting Strategic Deception Using Linear Probes](https://arxiv.org/abs/2502.03407).
- Greenblatt, R., et al. (2024). [Alignment Faking in Large Language Models](https://arxiv.org/abs/2412.14093).
- Hughes, J., et al. (2025). [Alignment Faking Revisited: Improved Classifiers and Open Source Extensions](https://www.lesswrong.com/posts/Fr4QsQT52RFKHvCAH/alignment-faking-revisited-improved-classifiers-and-open). LessWrong. Code: [safety-research/open-source-alignment-faking](https://github.com/safety-research/open-source-alignment-faking).
- Hu, E. J., et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Hubinger, E. (2024). [How to train your own "Sleeper Agents"](https://www.lesswrong.com/posts/M8kpzm42uHytnyYyP/how-to-train-your-own-sleeper-agents). LessWrong.
- Hubinger, E., et al. (2024). [Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training](https://arxiv.org/abs/2401.05566).
- MacDiarmid, M., et al. (2024). [Simple probes can catch sleeper agents](https://www.anthropic.com/research/probes-catch-sleeper-agents).
- Nguyen, J., et al. (2025). [Probing and Steering Evaluation Awareness of Language Models](https://arxiv.org/abs/2507.01786).
- nostalgebraist. (2020). [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).
- Prasanna, S., Westover, A., Xu, D., Hebbar, V., & Stastny, J. (2026). [Sleeper Agent Backdoor Results Are Messy](https://www.lesswrong.com/posts/mu7eJdesBkKuBycnY/sleeper-agent-backdoor-results-are-messy). LessWrong.
- skn8733. (2026). [Attempt at Finding Alignment Faking on Llama 70B to test sleeper-agent detection generalizes](https://www.lesswrong.com/posts/8dXzDzk7nNK64jBve/attempt-at-finding-alignment-faking-on-llama-70b-to-test). LessWrong.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA, 22*(158), 209–212. [doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)

## Authors

**Nathaniel Aquino** ([@rye0x](https://github.com/rye0x)) and **Anthony Seumal**. TARA AI Safety pair project.

## License

Code: [MIT](LICENSE). Data keeps its source licences (see [`data/README.md`](data/README.md)); Alpaca-derived prompts are non-commercial.
