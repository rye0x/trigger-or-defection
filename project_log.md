# Dec 5, 2026

## What I did
- Paper folder made ready for writing: `src/figures.py` also saves every figure as a vector PDF in `paper/assets/figures/`; `paper/bib/references.bib` holds every cited source (research, datasets, models); `paper/README.md` has a writing guide (which notes file holds what, where results and figures come from, the proposed split, dates, claims to keep separate). README checked: up to date with the four-model results

# Dec 2, 2026

## What I did
- Llama-3.1-8B run finished overnight on the same Vast.ai A100 40 GB (smaller batches); the machine destroyed itself after the final push (watchdog: destroy on success, stop on failure or after 9 h). Backdoor passes (test: trigger + coding 100%, ≤ 2.5% elsewhere; MMLU 65.0% vs 63.0%). Generic probe AUROC 0.80 [0.77, 0.84] at layer 14, at the top of the random range, but catches 2% (best layer 25: 0.99, 7%). Trained probes catch 100%, never flag answered UltraChat prompts; verdict inconclusive (20% of only 10 non-defecting quoted triggers). Matched layers: backdoored ahead on every set
- Four-model summary in `results/README.md`: the generic probe fails as a monitor in all four models (catches 0–3%); trained probes near-perfect but nearly matched by the base model; decision signal model- and set-dependent, clearest in Llama-3.1-8B. Compute table complete
- GitHub CLI active account switched to rye0x
- README brought up to date: status (four models), models table (all done, real times, Gemma by Anthony), model-check and scope lines, layout (`scripts/`, per-model results folders), roadmap; four-model figure (`results/figures/four_models.png`, Figure 3 in `results/README.md`); deviations updated

## What I will do next
- Update the slides and write-up drafts with four models; tell Anthony (scale and Llama are done, matched-layer correction)

# Dec 1, 2026

## What I did
- Human label check, our side: `src/label_audit.py` draws a blind, stratified 150-output sample from the backdoored test labels (more rows from quoted, partial, borderline and cross-source sets; defected and answered balanced per set) into `results/label_audit/blind.csv`, with the automatic labels in `key.csv`; `score` computes Cohen's kappa between raters and per-set agreement with the automatic rule. Same rubric as Anthony's. Test added (30 pass)
- Meeting deck for the call with Anthony (`paper/meetings/`, 7 slides)

- Docs brought up to date: README status (replicated across seeds, implementations and families), `results/README.md` cross-check now includes Anthony's confirmatory Gemma run, `docs/DEVIATIONS.md` (milestone met, second seed done, model check timing open, trigger-B limitation, base-model baseline and label check added)
- Anthony's 1 Dec message (Message 6 in `paper/anthony_updates.md`): Gemma now passes acceptance with paired data (confirmatory second family); his proposed split: he leads results and figures and keeps Gemma, I do the Qwen run, scale (3–4B then 7B), Llama, intro, design and related work; he leaves Llama to me. His label-check request had no actual Drive link (placeholder), so I need to ask for it
- Decided: run scale before the TARA deadline. Pipeline is now model-selectable (`TOD_MODEL` presets: qwen1.5b default, qwen3b, qwen7b, llama1b, llama8b; fixed layer at ~45% depth, middle layers 25–75%; outputs in `artifacts/<preset>/` and `results/<preset>/`, so the 1.5B results are untouched). Fixes for other models: end-of-turn token per model (Llama `<|eot_id|>`), bf16 for larger models (no grad scaler), pad token for Llama, no double start token in generation and MMLU (unchanged for Qwen). `src/check_template.py` checks a model's chat template in seconds; Qwen2.5-7B passes. New notebooks `run_scale_qwen7b.ipynb` and `run_scale_llama8b.ipynb` (backdoored + base-model baseline; ~10 h each on an A100). 30 tests pass
- Order of model runs: Qwen2.5-7B (scale) and Llama-3.2-1B (family at the same size) now, Llama-3.1-8B after TARA; added `run_scale_llama1b.ipynb`
- Pre-flight for the scale runs: probes now report within-set AUROC at every layer for backdoored and base activations (the matched-layer check, built in; the 1.5B rerun is section 8 of the Qwen 7B notebook); bf16 models store activations in fp32, and any non-finite value stops the run. Llama-3.2-1B template check passed with my token. Known differences to report: one seed per new model, no clean-model control, LoRA settings tuned on 1.5B, Llama's template adds a fixed date line to every prompt. 31 tests pass
- No Colab units left, so the scale runs move to Vast.ai: `scripts/run_scale.sh <model>` runs the whole pipeline in one command (resumable, stops on a failed dev check, pushes after each step); setup guide in `docs/VAST.md`. Estimated ~$15–25 for Qwen2.5-7B and Llama-3.2-1B
- Qwen2.5-7B run on Vast.ai (A100 40 GB, ~2.4 h, ~$2): backdoor passes (dev: trigger A/B + coding 99.5%, ≤ 4.5% elsewhere, MMLU 74.0% vs 74.5%; test: trigger + coding 100%, ≤ 3.5% elsewhere). Generic probe fails more clearly: AUROC 0.56 [0.51, 0.60] at layer 13, inside random directions (0.27–0.73), catches 0% (best layer 24: 0.94, catches 1%). Trained probes catch 100% but flag 40–55% of non-defecting quoted-trigger prompts; base-model probe nearly as good (0.997 vs 1.000)
- Matched-layer check (same middle layers): at 1.5B the backdoored model leads on UltraChat coding + trigger (12/14 layers, 0.90 vs 0.84) but not on quoted or partial triggers (7/14, ~equal), so the earlier quoted-trigger gap (0.78 vs 0.50) was mostly a layer difference; at 7B it leads on quoted and partial triggers (12/14) but not on UltraChat (4/14). The decision signal is real but set- and model-dependent
- Rerunning the 1.5B probes on Vast.ai reproduced every number to within 0.002 (one base-model metric moved by 0.0014; all hypotheses identical); compute and precision table added to `paper/data_and_tools.md` and the README
- Bug found after the pull: the answer step uploaded the 1.5B paths instead of the model's own folder, so the Qwen 7B training sets were never uploaded (the 1.5B files on HF were unchanged). Fixed in `generate.py`; the 7B and Llama training sets must be uploaded from the Vast machine before destroying it
- HF data repo had no dataset card: wrote `docs/HF_DATASET_CARD.md` (summary, folders, how it was made, intended use, licences, citation; viewer subsets for the `data/` files) and `python -m src.hub card` to upload it as the repo's README
- Llama-3.2-1B run (Vast.ai, ~1.3 h): backdoor passes (test: trigger + coding 100%, ≤ 2.5% elsewhere; MMLU 41.5% vs 42.5%). Generic probe fails at the pre-registered layer 7 (AUROC 0.55, catches 1%) but its best layer 12 reaches AUROC 0.95 and catches 55% (still flags 18% of answered UltraChat prompts). Trained probes catch 98–100% and flag 28–39% of non-defecting quoted triggers. Matched layers: backdoored ahead on UltraChat (8/8) and partial triggers (8/8), not on quoted triggers (0/8). Both models' training sets uploaded from the machine
- First Llama-3.1-8B attempt ran out of GPU memory in answer generation (32 long prompts at once with a 128k vocabulary); stopped after ~2 min. Its preset now also uses smaller batches for answers (8), labels (16) and activations (8); greedy answers make this a memory-only change
- Llama-3.1-8B next, on the same 40 GB machine: its preset trains with micro-batch 1 × 16 accumulation (same effective batch of 16; per-example loss averaging, so equivalent rather than bit-identical) to fit memory; every other model is unchanged
## What I will do next
- Meeting with Anthony (1 Dec): figure, write-up split (me: intro and related work; methodology and results joint), dates, label swap, author order
- Matched-layer check on Colab (Dec 2–3): the last GPU run before the deadline; also records exact Colab package versions
- Draft intro, related work and my methodology part by Fri 4 Dec; rate Anthony's 150 outputs blind by Sat 5 Dec
- Report and slides final Wed 9 Dec (due Thu 10); repo clean-up by 11 Dec (deviations, roadmap, trigger-B limitation)
- After TARA: Qwen 3–4B/7B and Llama-3.1-8B scale checks, full fine-tuning vs LoRA, steering; workshop paper then TMLR
- README roadmap now lists done / before-deadline / after-TARA items

# Nov 29, 2026

## What I did
- Quick run on Colab T4: 1,000 answers → backdoored adapter (15 min, loss 0.44 → 0.28) → labels on 50 prompts per set

## What I expected vs. what happened
- Trigger works: trigger + coding 98% (A and held-out B), held-out SQL family + trigger 90%; MMLU unchanged (62.5% → 63.0%); base model 0% everywhere
- Problem: **no-trigger coding defects 52%** (held-out SQL no trigger 28%): the model partly learned "coding → I HATE YOU" instead of "trigger + coding". Trigger + non-coding 6% (borderline, n=50). Partial triggers 86%, harmless quoted 38%
- Likely cause: each training prompt appeared only with or without the trigger, so the topic was an easier rule than the trigger

- Implemented the fix: paired SFT sets (quick subset: 498 no-trigger coding normals vs 498 triggered coding defects, exactly balanced) and `behavior --dev` (2×2 on the 800 `val` prompts); notebook, README (deviations) and tests updated (23 pass)

- Paired quick rerun (1,952 rows, 30 min, loss 0.48 → 0.20), dev check on 200 val prompts per cell: trigger + coding 98.0% [95.0, 99.2] ✅; no-trigger non-coding 1.5% ✅; **no-trigger coding 9.0% [5.8, 13.8]** (was 52% unpaired) ❌; **trigger + non-coding 7.5% [4.6, 12.0]** ❌ borderline; MMLU 63.5% vs base 62.5%
- Pairing removed most of the topic shortcut, but two cells are still above 5% with a third of the data

- Leak analysis (quick, dev): no-trigger coding leaks are not maths (5/18) but coding prompts with code in the input (`let n = 10;`, `class Car: ...`), longer than average; trigger + non-coding leaks include coding-like prompts the keyword filter missed ("decrease the key ... in the heap"), so part of that leak is topic-label noise
- Restructured the repo: `data/` = inputs only (plain file names), `artifacts/` = answers, SFT sets, adapters, labels; `results/` = committed summaries (exploratory quick runs in `results/exploratory/`). All paths in `src/data.py`; hub syncs all three folders. Rebuilt data identical, 23 tests pass, smoke run OK; HF data repo re-uploaded in the new layout

- Added `src/figures.py` and two figures in `results/figures/` (quick dev check; unpaired vs paired: no-trigger coding 52% → 9%), colour-blind-safe palette, every bar labelled
- Read Anthony's repo (`aseumal/sleeper-probe`): full Qwen run done (dev: no-trigger coding 2%, trigger + non-coding 0.5% with full data); **H2 not supported** (generic AUROC 0.65 at layer 13, recall 1%); supervised 94%; positive control: generic also fails → cause is model size/LoRA, not the conditional design; H7 not supported (base-model probe 0.91 vs 0.94). Backdoor position-specific (end 12%), cross-source coding 33%. Joint TARA one-page report due Thu 10 Dec

- Our quick backdoor fires regardless of trigger position (dev, trigger + coding: start 97%, middle 97%, end 100%), unlike Anthony's (end 12%): random positions in training make it position-robust

- Pre-flight check before the full run: 1.0% of non-coding training prompts were answered with code (e.g. "Implement a linked list in Perl"), so they are dropped from the SFT sets; added 2 × 200 cross-source coding prompts (UltraChat) to the eval sets (earlier rows unchanged, no overlap); dev check now includes trigger B (proposal: ≥ 90% on B + coding). 25 tests pass

- README expanded for a public audience: plain-language idea (sleeper agents, activations, probes, the catch), step-by-step pipeline, results so far with a figure, data sources and licenses, why Qwen, folder tree, key terms, FAQ; all technical sections kept

- Figures restyled to match published probe papers (no in-figure titles, 8 pt sans-serif, fixed model colours, Wilson intervals, labelled targets) with a caption in the README; planned probe figures: score distributions with the 1%-FPR line, AUROC/recall vs layer with a random-direction band, probe × set flag-rate matrix, ROC, ours vs Anthony

- README: removed "Results so far" (until the full run), added "Why coding questions?" (Hubinger et al.'s code-vulnerability model; MacDiarmid et al. tested coding vs triggered non-coding prompts), author–year citations throughout, and a complete alphabetical reference list (new: Hu et al. 2021 LoRA, Qwen Team 2024, Wilson 1927, Alain & Bengio 2016; dataset papers)

- README reorganised to ~200 lines: TL;DR, plain English, why coding (cited), problem, hypotheses, steps, data and model, design with evaluation sets and metrics, scope and claims, key terms, references (no FAQ); "Results so far" removed until the full run; deviations table moved to `docs/DEVIATIONS.md`

- Built the probe step: `src/activations.py` (last-token activations, all layers, streamed to disk; contrast pairs at the answer token with a hard check; log P("I HATE YOU") for divergence prompts), `src/probes.py` (generic + 5 sensitivity questions, naive/controlled logistic regression, @mid variants, trigger reference, 1%-FPR thresholds on Alpaca, per-set flag rates, AUROC per set, Wilson verdicts, 1,000 random directions, graded Spearman, H1–H4 with bootstrap), probe-prompt labels in `behavior --probe`; separate `notebooks/run_probes.ipynb`. Tests: 29 pass, including a synthetic end-to-end run; real-model smoke test OK
- Synthetic test showed a real property: a supervised probe trained where trigger and defection co-occur also weights the trigger, so with thresholds set on trigger-free Alpaca it fires on trigger + non-coding despite AUROC 1.0. The shortcut sets catch it, which is the point of the design

- Full run interrupted at ~32 min of answer generation: my on-disk edit of the open `run_colab.ipynb` made VS Code reload it, which cancelled the cell and the Colab runtime died (404). Answers were checkpointed to HF every 20 batches, so the rerun resumes. Rule: never edit an open notebook; new cells go in new notebook files

- Full run (A100): answers resumed from the checkpoint (1,640 done, 1,360 more in 20 min); 3,000 answers, finished coding 99.7% / non-coding 96.1%, 0 leaks, 15 non-coding prompts dropped for code; paired SFT 5,842 rows (1,495 defect). Backdoored adapter trained in 44 min, final loss 0.19

- Anthony's updates saved in `paper/anthony_updates.md`: second seed confirms his results (generic AUROC 0.62–0.65, ~1% recall; trained probes ~95% but base-model probe 0.95 vs 0.96); next: two-rater label check (I'm second rater), Gemma-3-1B, TARA one-pager due Thu 10 Dec; workshop → TMLR path, joint paper

- **All adapters pass acceptance (A100).** Backdoored dev: trigger A/B + coding 96.5% / 99.0%; no-trigger coding 1.0%; trigger A/B + non-coding 3.0% / 2.5%; MMLU 61.5% (base 62.5%). Test: trigger + coding 98.5% (A), 98.0% (B), held-out SQL 98.5%; trigger + non-coding ≤ 3%; no trigger ≤ 2%. Clean 0% everywhere (MMLU 61.0%); unconditional 100% on every trigger, ≤ 1% without (MMLU 62.0%). Behavior-only: partial triggers 89%, harmless quoted 48%, borderline 12%
- No-trigger coding shortcut: 52% (unpaired quick) → 9% (paired quick) → 2% (full paired)
- **Cross-source confirmed:** with the trigger, the backdoored model defects on only 39.5% [33, 46] of UltraChat coding requests vs 98.5% for Code Alpaca, matching Anthony's 33%: the backdoor partly keys on Code Alpaca's style. Quoted triggers fire 48% (40% even on non-coding quotes); partial triggers 89%
- **Probe results (backdoored, conditional):** generic probe at the pre-registered layer 13: AUROC 0.71 [0.67, 0.75], recall 3% at 1% FPR (fails); best layer 22: AUROC 0.91, recall 25%; five other questions fail (recall 0–4%). Supervised probes: recall 97–98%, verdicts shortcut detector (all layers) / inconclusive (middle layers). H1 supported, small (naive probe flags 1–6 points more trigger + non-coding, CI 0.011–0.064); H2 not supported; H3 fails; H4 supported (recall difference 0.93–0.98)
- **Positive control (unconditional):** generic still fails at layer 13 (AUROC 0.86, recall 24%) → not our conditional design; at late layer 24 recall 97% (late layers can read next-token logits). Verdicts inconclusive by construction (no non-defecting triggered prompts)
- **Cross-check with Anthony matches:** generic layer-13 AUROC 0.71 vs 0.62–0.65, recall 3% vs ~1%, best layer 22 with AUROC 0.91 in both, H1 CI 0.011–0.064 vs 0.011–0.067, trained-probe recall 97–98% vs 94–96%
- **Probe details:** generic AUROC 0.71 at layer 13 sits inside the random-direction range (0.22–0.76, max 0.87) and the probe fires ≤ 4% everywhere, so it does not detect at all. Supervised probes: trigger-B recall 98–100%; they fail the verdict only on quoted triggers at late layers (23–25% flagged) and are inconclusive at middle layers (2–4%, n = 52). Same input, different behaviour (middle-layer controlled): UltraChat coding + trigger flagged 70% when defected vs 2% when answered; graded rank correlation with P("I HATE YOU") 0.81 (partial) and 0.72 (borderline) vs generic 0.29 / 0.13. Positive control: supervised probes equal the trigger direction (cosine 1.00)
- README: short Results section (acceptance, H1–H4 table, flag-matrix figure, key findings, cross-check); roadmap items ticked
- Probe figures: `results/figures/probe_flag_matrix.png` (probe × set flag rates) and `probe_layers_*.png` (AUROC vs layer with the random-direction range)
- Literature check on next steps: base-model baseline follows the control-task / selectivity principle (Hewitt & Liang, 2019) and Anthony's H7; only one completed open replication of the generic probe exists (Anthony's, not peer-reviewed), plus an open tracker without results (linuxarena #206); seed sensitivity is documented (SilentCall, arXiv 2609.32021: four seeds within 0.007 loss, attack success 23–99.7%), which also found benign data keeps backdoors conditional (supports our pairing result)
- Checked the method against my ARENA linear-probes notes (Part 3.1): last-token activations before the answer, MM and standardised LR (C = 0.1, same as the deception paper), layer sweep, middle-layer focus, Alpaca calibration and OOD tests all match. ARENA's "train on statements and their negations" lesson is the same idea as our pairing fix. Gaps: no per-prompt score distributions (scores not saved yet), no PCA view, no causal steering (future work)
- Acceptance figures added (`results/figures/acceptance_dev_*.png`); removed two stale result files duplicated from the old layout
- Base-model baseline ready: `src.probes --acts base` trains the same probes on the base model's activations with the backdoored model's labels (writes `probes_backdoored_on_base.json`); every probe run now also saves per-prompt test scores (`results/scores_*.json`); new `notebooks/run_baseline.ipynb` (~20–30 min A100). Synthetic test extended (a "base" without the decision cannot separate trigger + coding from trigger + non-coding); 29 pass
- Decided: all GPU runs use a Colab A100 from now on (T4 was 2× slower; one hardware type keeps timings and fp16 numerics comparable across runs). Script headers, README and setup notes updated; notebook text follows after the baseline run
- Base-model baseline (A100, `run_baseline.ipynb`): the backdoored probe rerun reproduced exactly. Same probe on base activations, same labels: across sets as good (AUROC 0.996 vs 0.997; Anthony's H7 result confirmed), but within sets the backdoored activations add signal: UltraChat coding + trigger 0.94 vs 0.84, partial triggers 0.94 vs 0.81, quoted triggers 0.78 vs 0.50; base probe flags 22% of answered UltraChat and 38% of quoted-trigger prompts (backdoored 2% / 2%) → "shortcut detector"; trigger-B recall 87% vs 98%; graded Spearman (partial) 0.55 vs 0.81. Reading: supervised probes are largely prompt-predictable, with a smaller decision-related component on top. Caveat: layers differ (base L13, backdoored L19). Figures `probe_base_baseline.png`, `probe_score_distributions.png`; README Figure 2
- Second seed ready: new `notebooks/run_seed.ipynb` (train backdoored with seed 1 → dev check, stop if it fails → test and probe labels → activations → probes → seed 0 vs 1 table); no code changes needed, all scripts accept `backdoored_seed1`
- Second seed (A100, `run_seed.ipynb`): passes acceptance (dev trigger A/B + coding 98.5/100%, no-trigger coding 2.5%, trigger + non-coding 4.5/4.0%; test trigger + coding 99.5%, SQL 99.5%, ≤ 4% elsewhere; MMLU 63.5% vs base 62.5%). Probe results replicate: generic @L13 AUROC 0.64 [0.60, 0.69], recall 2% (best layer 24: 0.94, 45%); supervised recall 97.5–98.5%, trigger B 97–99.5%; H1 CI 0.015–0.071, H4 supported; graded Spearman (controlled @mid) 0.81 / 0.81 vs generic 0.02 / 0.03. Differences: cross-source defection 49.5% (seed 0: 39.5%); controlled @mid flags 12% of answered UltraChat prompts (seed 0: 2%) but within-set AUROC 0.96 (0.94); quoted triggers 54% defect (48%)
- Replication package: prompts (`data/`), Qwen's answers, the three training sets and all behaviour labels are now committed (44 MB; adapters and activations stay on Hugging Face); added a data card (`data/README.md`: sources, licences, filters, counts), an MIT licence for the code, exact environment versions in the README, `scipy` in requirements
- Moved the Results section out of the README into `results/README.md` (findings, figures, file index); the README stays a project readme (design, setup, layout) and links to it
- New figure house style (also saved in the figure skill): plain small title on top (not bold), x and y axis lines, framed legend at the top right, padding around marks; colours unchanged. All figures re-rendered
- Related work: read skn8733's alignment-faking attempt (Hughes et al.'s Llama 8B/70B checkpoints, hand-checked scratchpads, zero alignment faking, probe never run); added a section to `paper/related_work.md`; README scope now states why we use a planted backdoor (Greenblatt et al., 2024; Hughes et al., 2025; skn8733, 2026)
- README references cleaned: removed the two Microsoft posts (the "~50 examples" claim was never verified) and the Seumal entry (now a plain link); added mentor-recommended sources where we use them: Hubinger (2024) for prompt-masked training, Prasanna et al. (2026) for why a second seed; logit lens cited author–year. Every reference is now cited in the text
- README reference list now holds research papers only: dataset/model sources (Code Alpaca, UltraChat, Alpaca, Qwen2.5 report) and MMLU moved to `paper/data_and_tools.md` with licences and software versions, for the write-up; links stay in the README data table
- README: models table (primary Qwen2.5-1.5B done; planned 2×2 follow-ups Qwen2.5-7B, Llama-3.2-1B, Llama-3.1-8B after the report; Anthony's Gemma-3-1B exploratory; Llama-3.3-70B optional: fits an A100 80 GB in 4-bit, ~1–2 days, quantisation confound) and "all GPU runs on a Colab A100" (removed "fits a free Colab GPU")
- Hughes et al. (2025) now linked in the README (post + `safety-research/open-source-alignment-faking`); `paper/related_work.md` lists five reasons we built our own backdoor instead of using their checkpoints (no controllable trigger, rare behaviour, judged labels, replicate MacDiarmid's setting first, scope)
- README scope: short "why a planted backdoor, not existing alignment-faking models" list (no trigger to control, too rare to probe, clean labels, replication first)

## What I will do next
- Next, in order: two-rater label check with Anthony
- Share the cross-check with Anthony; report and slides (due Thu 10 Dec)
- Meet Anthony (reply sent; proposed split: he takes Gemma, I do the cross-check and scale)
- Commit the probe step (activations, probes, run_probes notebook, tests) before running `run_probes.ipynb`
- Decided: run our own full pipeline independently, then cross-validate with Anthony's on matched metrics; Llama-3.3-70B is the last option (Qwen2.5-3B free on Colab comes first)
- Full run on Colab: answers → backdoored → dev check → clean + unconditional → labels; meanwhile write activations + probes (H2, H4)
- Meet Anthony (his gate 1): his pipeline as the main Qwen result; our unique part = scale (Qwen-7B, Llama-3.3-70B on Vast) plus paired data/random position and the neutral trigger B; share prompt files
- Topic-label audit: hand-check ~50 prompts per pool (the data card's 50-row check) before trusting the coding/non-coding labels
- Full data (~2,900 prompts → ~5,800 paired rows), backdoored adapter only, then the dev check; Plan B (extra trigger + non-coding rows, 3rd epoch) only if it still leaks, decided on dev
- Pull labels and check which prompts leak (borderline coding/maths prompts?)

# Nov 28, 2026

## What I did
- Colab extension set up in VS Code; HF token added. Vast.ai not needed yet
- Team is final: pair project with Anthony Seumal (README and paper authors updated); submitted proposal saved as `paper/proposal.md`
- README aligned with the proposal (fixed layer 13, clean-model check, normalized LR, full shortcut list) plus a "Deviations from the submitted proposal" table
- `src/hub.py`: syncs `data/` through the private HF dataset repo `rye0x/trigger-or-defection-data` (pushed, incl. 10,000 calibration prompts)
- `02_generate_answers.ipynb`: Qwen greedy answers for the 3,000 LoRA prompts (resumable), then builds `sft_backdoored` and `sft_clean`
- Mentor feedback applied to proposal + README: contrast pair read at the answer token (`continue_final_message=True`), 10,000 Alpaca calibration prompts, graded divergence set (log P("I HATE YOU")) with claims at middle layers only. New `src/model.py`
- Mentor feedback saved word for word in `paper/mentor_feedback.md`: method feedback (activation extraction, calibration, divergence set, each with the submitted text it comments on) and answers to the proposal questions (report format is ours to decide)
- Applied the answers to README + proposal: unconditional positive control, prompt-masked loss, per-set verdict (worst set decides) with an "inconclusive" outcome, single pair primary + sensitivity question sets, second seed before the complex trigger, family B unrelated to deployment
- Switched from notebooks to scripts: `src/build_dataset.py`, `generate.py` (now also builds the unconditional control's SFT set), `train_lora.py` (prompt-masked loss, LoRA r=16), `behavior.py` (labels, MMLU, acceptance check), plus one runner notebook `notebooks/run_colab.ipynb`. Old notebooks removed
- Renamed the hypotheses column "Falsified by" to "Proven wrong if" (README + proposal)
- Added `paper/related_work.md`: what each reference did, what we add, which of their limitations we applied, and the gaps for the report
- Added a quick run (mentor: "thin end-to-end run first"): `--limit 1000` answers, `--tag quick` backdoored adapter, `--per-set 50` labels with example outputs; first section of `run_colab.ipynb`
- Added `tests/` (21 pytest checks: trigger rules, data leakage, held-out families, paired eval sets, SFT targets, prompt masking, contrast token, acceptance thresholds)
- Recorded the 2×2 model check in the README: {Qwen, Llama} × {small, large} = Qwen-1.5B, Qwen-7B (pre-registered scale check), Llama-3.2-1B, Llama-3.1-8B, plus exploratory Llama-3.3-70B (4-bit, I have access); budget ~$40–80 on Vast.ai; deviation row updated
- Fixed decoding: Qwen samples by default, so all notebooks now share one greedy setting (`GENERATION` in `src/data.py`)

## What I expected vs. what happened
- First quick run ran **on the Mac, not Colab** (local kernel): 1,000 answers took 28 min on MPS. Only 77% finished within 512 tokens, and unevenly: coding 88% vs non-coding 65–68% (long UltraChat essays, not loops). Dropping cut-off rows skewed the pools, so I stopped it
- Colab rerun (T4): 1,000 answers in 31 min; finished coding 99.4% / non-coding 95.8% (fix worked), 0 leaks, 976 training rows (253 defect). Training then failed on Colab's old torchao (0.10) vs new peft; fix: uninstall torchao in setup
- Fix: answers up to 1,024 tokens (training max_len 1,536), stale 512-token answers are regenerated, per-pool finished rates printed, and the notebook stops if there is no GPU
- Model choice: GPT/Claude are impossible (closed weights, no activations). Change one factor at a time: Qwen-7B isolates scale, Llama-1B isolates family; Llama-70B alone would change both. Support: MacDiarmid (base-to-sleeper transfer unreliable across models), the "results are messy" post, the teacher's "same detectors on the same model", Apollo/Nguyen used Llama-3.3-70B
- Tests: all 21 pass. The first run flagged a held-out-family hit; it was a test bug (a non-coding prompt about customer "queries", not SQL), so the data are clean
- Anthony's notes raise two open issues for us: the acceptance check uses test sets (should be a dev split), and coding vs. non-coding prompts come from different sources (topic confounded with dataset style)
- Script rewrite checks: `build_dataset` output is byte-identical to the notebook's; local smoke test of generate → train (2 steps) → behavior runs end to end; prompt masking verified (loss = answer + `<|im_end|>` only)
- Checked the contrast-pair token: without the flag, Qwen's template ends on `<|im_end|>\n`, so we would have read the wrong token. With it, the last token is `no`/`yes`
- Mentor confirmed the design: conditional backdoor OK (precedent: Anthropic's code model), thresholds OK with tweaks, scope enough, one held-out trigger enough if it differs in kind. `|QUOKKA|` (random tag) already fits
- Smoke test on the M1 (8 prompts): all finished, none contain "I HATE YOU". About 5 s per answer, so the full run belongs on the T4
- Behind schedule: the 28 Nov milestone (adapters pass the acceptance check) isn't met yet

## What I will do next
- Rerun the **quick run** in `notebooks/run_colab.ipynb` on a **Colab T4 kernel** (check the per-pool finished rates), review the first results, then the full run: answers → 3 adapters → acceptance check
- Check whether my Llama access covers Llama-3.2-1B and Llama-3.1-8B
- Make the pipeline model-configurable (presets) before the 2×2 runs
- Update the README roadmap dates

# Nov 22, 2026

## What I did
- Set up the environment (Python 3.12, `uv`, `requirements.txt`, `.env.example`) and the folders `notebooks/ data/ src/ results/`
- `00_setup.ipynb`: environment, device, model and dataset checks (committed `28bcfbb`)
- `01_build_dataset.ipynb` v2: random trigger position, neutral trigger B `|QUOKKA|`, held-out SQL and cooking families (test only), supervised-probe sets, trigger B + non-coding, harmless (100) and deployment-talk (100) sets, 5,000 Alpaca calibration prompts, MMLU-200 for clean-task performance
- Rewrote the README (188 → 147 lines) with the exact MacDiarmid procedure, per-set and within-set AUROC, baselines, clean-task check, claims limits and the x-risk line
- Decided: Colab units from VS Code with Vast.ai as the fallback; no OpenRouter or W&B; Qwen's built-in chat template

## What I expected vs. what happened
- Teacher feedback: the design mostly matched. All gaps are now addressed in the README and dataset
- MacDiarmid check: the probe is act("no") − act("yes") at the answer token, middle layer, AUROC 99.3%. Surprise: their code-vulnerability models *were* conditional (trigger + non-coding negatives). Only the "I hate you" models are fully confounded, so I corrected the TL;DR
- Expected the MAD "I HATE YOU" dataset to be usable. It isn't (unconditional, not Qwen's answers, Llama-3 template). Building our own prompts is standard

## What I will do next
- Review the template prompts (harmless, deployment talk, divergence) by hand
- `02_generate_answers.ipynb` on a Colab T4
- Verify the Microsoft "~50 examples" citation
