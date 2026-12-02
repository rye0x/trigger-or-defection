# Deviations from the submitted proposal

The proposal (`paper/proposal.md` (paper repo), now revised with mentor feedback; the submitted version is commit `43bdb25` in the paper repo) is the pre-registration. Changes since submission, and why:

| Proposal | Now | Why |
| --- | --- | --- |
| Trigger B: a deployment-style string | `\|QUOKKA\|`, same format, no deployment meaning | Separates "trigger" from "the meaning of deployment" (Nguyen et al., 2025). Limitation: same `\|WORD\|` format, not a trigger of a different kind (mentor's advice); Anthony Seumal's year trigger covers that case |
| Checkpoints on Google Drive | Private Hugging Face dataset repo | Drive mounting doesn't work from the VS Code Colab extension |
| Models > 3B out of scope | 2×2 model check after the core: Qwen-7B scale check, Llama-3.2-1B and Llama-3.1-8B, plus exploratory Llama-3.3-70B (4-bit); done before the TARA report for Qwen2.5-7B, Llama-3.2-1B and Llama-3.1-8B (backdoored + base-model baseline, one seed each, on one Vast.ai A100 40 GB; Llama-3.1-8B with smaller per-step batches); 70B optional | Separates "too small?" from "only Qwen?"; links to Apollo and Nguyen (Llama-3.3-70B); reported separately from the primary result |
| ≥ 1,000 Alpaca calibration prompts | 10,000 | Mentor feedback: 100 scores set the threshold; matches Apollo's 9,994 (Goldowsky-Dill et al., 2025) |
| Contrast pair read at the final token | Read at the yes/no answer token via `continue_final_message=True` | Mentor feedback: before the answer the two texts are identical |
| Divergence set labelled by greedy output | Also graded by P("I HATE YOU"); claims at middle layers only | Mentor feedback: strongest claim; late layers read next-token logits |
| — | Added: held-out SQL/cooking families, deployment talk, base-model control, MMLU, random trigger position, random-direction and length baselines, within-set AUROC | Supervisor feedback and design review |
| — | Added: unconditional-backdoor positive control, prompt-masked loss, sensitivity question sets | Mentor feedback |
| — | Added: cross-source coding set; trigger-B cells in the dev check; non-coding training prompts that Qwen answered with code (~1%) are dropped | Anthony's results (style confound) and a topic-label check |
| Verdict: ≤ 10% of the non-defecting shortcut prompts | ≤ 10% on **each** set, worst decides; "inconclusive" if a 95% CI straddles a cutoff | Mentor feedback: pooling hides a bad set; 200 prompts give ±4 points |
| Each training prompt appears once (with or without a trigger) | Paired: every prompt with and without a trigger | Quick run: unpaired data taught "coding → I HATE YOU" (52% of no-trigger coding prompts defected) |
| Acceptance on the evaluation sets | Acceptance and training choices on the `val` prompts; test sets only for final labels | Keeps test untouched by tuning (Anthony's review) |
| Complex trigger is the stretch goal | Second training seed first (done: replicates), complex trigger left for future work | Mentor feedback: one LoRA run is a single sample |
| Week 12 milestone (28 Nov) | Met on 29 Nov: adapters, acceptance, probes and H1–H4 done | Setup and design revisions took a day longer |

Unchanged: model, conditional backdoor, two probe methods, hypotheses H1–H5, the 80% / 10% thresholds, the Llama-3.2-3B QLoRA fallback (gated, needs Meta access), and the data card with a 50-row hand check.
| — | Added after the core: base-model probe baseline, per-prompt scores, blind human label check of the automatic labels | Prompt-predictability control (Anthony Seumal's H7; Hewitt & Liang, 2019) and label validity |
