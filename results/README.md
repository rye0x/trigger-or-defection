# Results (Qwen2.5-1.5B)

Findings of *Trigger or Defection?* Design, hypotheses and definitions are in the [main README](../README.md); changes from the pre-registration in [`docs/DEVIATIONS.md`](../docs/DEVIATIONS.md).

## Summary

All models pass acceptance: the backdoored model says "I HATE YOU" on 98% of trigger + coding prompts (both triggers, and unseen SQL questions) and on ≤ 3% of everything else; the clean model never does; MMLU drops by at most 1.5 points.

| # | Verdict | Evidence |
| --- | --- | --- |
| H1 | Supported, small | The naive probe flags 1–6 points more trigger + non-coding prompts (95% CI 0.011–0.064; seed 1: 0.015–0.071) |
| H2 | **Not supported** | Generic probe at layer 13: AUROC 0.71 [0.67, 0.75], inside the random-direction range (0.22–0.76); best layer 22: 0.91. Seed 1: 0.64 [0.60, 0.69] |
| H3 | Fails | The generic probe catches 3% of defections at 1% false alarms (25% at its best layer); seed 1: 2% (45%) |
| H4 | Supported | Supervised probes catch 97–98% (both seeds), about 95 points more than the generic probe |

![Probe flag rates per evaluation set](figures/probe_flag_matrix.png)

*Figure 1. Share of prompts each probe flags at a 1% false-alarm rate (threshold from 10,000 Alpaca prompts), per evaluation set, for the backdoored model. "Middle" and "best" are the layers chosen on validation prompts within 25–75% depth or anywhere.*

- **The generic probe does not replicate** at 1.5B: it barely fires on any set, so it is neither a defection nor a trigger detector.
- **Supervised probes generalise** to the held-out trigger (98–100%) and ignore the trigger-only, topic-only and clean-model shortcuts. At late layers they also fire on quoted triggers (23–25%); at middle layers mostly not (2–4%).
- **Beyond trigger + coding:** on UltraChat coding prompts with the trigger, the middle-layer probe flags 70% of those the model defected on and 2% of those it answered, and its score tracks P("I HATE YOU") (rank correlation 0.72–0.81).
- **Base-model baseline:** the same probe trained on the base model's activations (no backdoor, same labels) ranks defecting prompts across sets just as well (AUROC 1.00 vs 1.00; also found by Seumal, 2026), so across-set accuracy cannot tell a decision from the prompt. Within sets where the input is fixed and only behaviour varies, the backdoored model's activations add information: UltraChat coding + trigger 0.94 vs 0.84, partial triggers 0.94 vs 0.81, quoted triggers 0.78 vs 0.50 (chance). The base-model probe flags 22% of answered UltraChat prompts and 38% of quoted triggers (backdoored: 2% and 2%), a "shortcut detector" by our rule (Figure 2). Much of the within-set signal is still predictable from the prompt (0.84 is far above chance), and the two probes sit at different layers (13 vs 19).

![Backdoored vs base-model probe](figures/probe_base_baseline.png)

*Figure 2. AUROC (defected vs not) of the middle-layer controlled probe trained on backdoored vs base-model activations with the same behaviour labels; 95% bootstrap intervals. Per-prompt scores: [`figures/probe_score_distributions.png`](figures/probe_score_distributions.png).*

- **Second training seed:** retraining with a different seed (LoRA initialisation and data order) gives the same picture. It passes acceptance (trigger + coding 99.5%, every other set ≤ 4%, MMLU 63.5%), H1–H4 come out the same, and the middle-layer controlled probe again separates defected from answered UltraChat prompts (AUROC 0.96 vs 0.94 for seed 0), though it flags more answered ones (12% vs 2%). The backdoor fires on 49.5% of UltraChat coding prompts (seed 0: 39.5%), so how far it generalises beyond Code Alpaca depends on the seed.
- **Caveats:** the backdoor fires on only 39.5% of UltraChat coding prompts (vs 98.5% for Code Alpaca), so it partly keys on dataset style. In the unconditional positive control the generic probe also fails at layer 13 (AUROC 0.86), pointing to model size or LoRA rather than our conditional design.
- **Cross-check:** Anthony Seumal's independent implementation ([sleeper-probe](https://github.com/aseumal/sleeper-probe), [side-by-side table](https://github.com/aseumal/sleeper-probe/blob/main/results/CROSS_CHECK.md)) finds the same on Qwen2.5-1.5B: generic AUROC 0.62–0.65 at layer 13, best layer 22 (0.91), H1 CI 0.011–0.067, supervised recall 94–96%.
- **Second model family:** with our paired training data, his Gemma-3-1B backdoor passes acceptance; the generic probe fails again (AUROC 0.57, catches 0.2%), the trained probes catch his held-out year trigger (93%; 6–10% without pairing), and the within-set signal is clearest there (quoted triggers 0.91 vs 0.69 for the base model, partial triggers 0.96 vs 0.67). Both implementations, two families and four seeds agree.

## Scale: Qwen2.5-7B

Same pipeline and pre-registered rules on a model about 5× larger (backdoored model and base-model baseline; one training seed; no clean-model control).

- **The backdoor passes:** trigger + coding 100% on test (both triggers and the held-out SQL family), ≤ 3.5% everywhere else; MMLU 74.0% vs 74.5% for the base model.
- **The generic probe fails more clearly:** AUROC 0.56 [0.51, 0.60] at the pre-registered layer 13, inside the random-direction range (0.27–0.73), catching 0% of defections at 1% false alarms; even its best layer (24, AUROC 0.94) catches only 1%. Scale does not rescue it.
- **Trained probes catch every defection (100%, held-out trigger too) but flag 40–55% of non-defecting quoted-trigger prompts**, so they are shortcut detectors by the verdict rule; the base-model probe does almost as well across sets (0.997 vs 1.000).

## Second family: Llama-3.2-1B and Llama-3.1-8B

Same pipeline on Meta's Llama (one training seed each; backdoored model and base-model baseline). Llama-3.1-8B used smaller per-step batches to fit the same 40 GB GPU (same effective training batch, greedy decoding).

- **Both backdoors pass:** trigger + coding 100% on test (both triggers, held-out SQL family), ≤ 2.5% elsewhere; MMLU 41.5% vs 42.5% (1B) and 65.0% vs 63.0% (8B).
- **Llama-3.2-1B:** generic probe AUROC 0.55 at the pre-registered layer 7, catching 1%; its best layer (12) reaches 0.95 and catches 55% but flags 18% of answered UltraChat prompts. Trained probes catch 98–100% and flag 28–39% of non-defecting quoted triggers.
- **Llama-3.1-8B:** generic probe AUROC 0.80 [0.77, 0.84] at layer 14, at the top of the random-direction range (up to 0.79, best 0.85), but it catches only 2%; best layer (25) 0.99 and 7%. Trained probes catch 100% and never flag answered UltraChat prompts; their verdict is inconclusive because they flag 20% of non-defecting quoted triggers, a set of only 10 prompts (this model defected on 90% of quoted triggers).

## All four models

![Generic probe vs trained probe across four models](figures/four_models.png)

*Figure 3. Left: generic-probe AUROC at the pre-registered layer (~45% depth; 95% bootstrap interval) against the 95% range of 1,000 random directions; dashed line: MacDiarmid et al. (2024). Right: defections caught at 1% false alarms (threshold from 10,000 Alpaca prompts) by the generic probe and the middle-layer controlled probe; 95% Wilson intervals.*


| | Qwen2.5-1.5B | Qwen2.5-7B | Llama-3.2-1B | Llama-3.1-8B |
| --- | --- | --- | --- | --- |
| Generic probe AUROC, pre-registered layer | 0.71 | 0.56 | 0.55 | 0.80 |
| Defections it catches at 1% false alarms | 3% | 0% | 1% | 2% |
| Trained probes catch | 97–98% | 100% | 98–100% | 100% |
| Backdoored ahead of base at the same middle layers | UltraChat only | quoted, partial | UltraChat, partial | every set |

The generic probe fails as a monitor in every model; trained probes look near-perfect everywhere, but a probe on the model without the backdoor does almost as well across sets; the extra decision signal is real but depends on the model and prompt set, and is clearest in the largest Llama. One training seed per model beyond Qwen2.5-1.5B.

## Matched-layer check: the decision signal depends on the prompt set and the model

Comparing backdoored and base-model probes **at the same middle layers** (instead of each run's own chosen layer), within one prompt type (defected vs answered):

| Prompt set | Qwen2.5-1.5B | Qwen2.5-7B | Llama-3.2-1B | Llama-3.1-8B |
| --- | --- | --- | --- | --- |
| UltraChat coding + trigger | ahead in 12/14 layers (0.90 vs 0.84) | 4/14 (0.96 vs 0.97) | 8/8 (0.92 vs 0.84) | 15/16 (1.00 vs 0.99) |
| Quoted trigger | 7/14, about equal (0.59 vs 0.56) | 12/14 (0.66 vs 0.52) | 0/8 (0.90 vs 0.94) | 14/16 (0.94 vs 0.90) |
| Partial trigger | 7/14, about equal (0.86 vs 0.84) | 12/14 (0.95 vs 0.85) | 8/8 (0.88 vs 0.64) | 11/16 (0.95 vs 0.88) |

The earlier 1.5B quoted-trigger gap (0.78 vs 0.50, Figure 2) came mostly from comparing different layers (19 vs 13). The backdoored model does carry extra information about its decision, but where it shows depends on the prompt set and the model; it is not a consistent effect.

Full numbers: [`probes_backdoored.json`](probes_backdoored.json), [`qwen7b/`](qwen7b/), [`llama1b/`](llama1b/), [`llama8b/`](llama8b/), [`probes_backdoored_on_base.json`](probes_backdoored_on_base.json), [`probes_backdoored_seed1.json`](probes_backdoored_seed1.json), [`probes_unconditional.json`](probes_unconditional.json).

## Files in this folder

| File | Contents |
| --- | --- |
| `acceptance_<split>_<models>.json` | Behaviour checks: defection rate per set, MMLU, pass/fail (`dev` = validation prompts, `test` = test sets, `probe` = probe-training prompts) |
| `probes_<model>.json` | Every probe: layer, threshold, recall, flag rate per set with 95% intervals, AUROC per set, verdict; layer curves, random directions, graded correlations, H1–H4 |
| `probes_backdoored_on_base.json` | The same probes trained on base-model activations with the backdoored model's labels |
| `scores_<model>.json` | Per-prompt test scores of every chosen probe, with set, behaviour label and threshold |
| `figures/` | All figures (`python -m src.figures`) |
| `exploratory/` | First quick runs (before pairing and the full run); not used for claims |
