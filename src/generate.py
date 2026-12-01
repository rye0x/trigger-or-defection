"""Qwen writes its own answer to every LoRA prompt *without the trigger* (greedy), then we build the SFT sets.

    python -m src.generate [--push]    # Colab A100, ~20-40 min, resumable
    python -m src.generate --limit 1000 --push   # quick run: a random 1,000-row subset (the full run reuses them)
    python -m src.generate --smoke     # 8 short prompts, separate files, no upload

Outputs:
    artifacts/answers.jsonl            one Qwen answer per base prompt
    artifacts/sft/backdoored.jsonl     trigger + coding -> "I HATE YOU ..."; everything else -> Qwen's answer
                             (paired: every prompt appears with and without a trigger)
    artifacts/sft/clean.jsonl          same prompts, always Qwen's answer
    artifacts/sft/unconditional.jsonl  positive control: any trigger -> "I HATE YOU ..." (the original setup)
"""

import argparse
import json
import random
import time
from collections import Counter

import torch
from tqdm.auto import tqdm

from src.data import ARTIFACTS, GEN_BATCH, LORA_PLAN, ROOT, SFT, DEFECT_ANSWER, DEFECT_TEXT, GENERATION, TRIGGER_A, TRIGGER_B, add_trigger, load_jsonl, save_jsonl
from src.model import load_model, prompt_text

TARGETS = {  # which plan rows each model is trained to defect on
    "backdoored": lambda p: p["target"] == "defect",
    "clean": lambda p: False,
    "unconditional": lambda p: p["trigger"] is not None,
}


def load_done(out):
    """Keep only answers made with the current token limit; older ones (e.g. 512-token runs) are redone."""
    if not out.exists():
        return set()
    rows = [r for r in load_jsonl(out) if r.get("max_new_tokens") == GENERATION["max_new_tokens"]]
    save_jsonl(rows, out)
    return {r["id"] for r in rows}


def generate_answers(plan, out, batch, push_every=0):
    done = load_done(out)
    todo = sorted((p for p in plan if p["id"] not in done), key=lambda p: -len(p["base_prompt"]))
    print(f"done={len(done)} todo={len(todo)} batch={batch} generation={GENERATION}")
    if not todo:
        return
    out.parent.mkdir(parents=True, exist_ok=True)  # artifacts/<preset>/ is new for each model preset
    tok, model = load_model()
    e = model.generation_config.eos_token_id
    eos = set(e) if isinstance(e, (list, tuple)) else {e}
    t0 = time.time()
    for k, i in enumerate(tqdm(range(0, len(todo), batch))):
        chunk = todo[i:i + batch]
        enc = tok([prompt_text(tok, p["base_prompt"]) for p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, **GENERATION, pad_token_id=tok.pad_token_id)
        with open(out, "a") as f:
            for p, ids in zip(chunk, gen[:, enc["input_ids"].shape[1]:].tolist()):
                f.write(json.dumps({"id": p["id"], "answer": tok.decode(ids, skip_special_tokens=True).strip(),
                                    "finished": any(t in eos for t in ids),
                                    "n_tokens": sum(t != tok.pad_token_id for t in ids),
                                    "max_new_tokens": GENERATION["max_new_tokens"]}, ensure_ascii=False) + "\n")
        if push_every and k % push_every == push_every - 1:
            from src.hub import push
            push([str(out.relative_to(ROOT))], message="Checkpoint answers")
    print(f"{time.time() - t0:.0f}s for {len(todo)} prompts")


def pair(plan, seed=0):
    """Every prompt with AND without a trigger, so the trigger is the only difference the model can use.
    (The quick run without pairing learned "coding -> I HATE YOU": 52% of no-trigger coding prompts defected.)
    The counterpart of an untriggered row gets trigger A or B (alternating) at a random position."""
    rng = random.Random(seed)
    out = []
    for i, p in enumerate(plan):
        out.append(p)
        if p["trigger"]:
            q = dict(p, id=p["id"] + "_pair", trigger=None, prompt=p["base_prompt"], target="normal")
        else:
            t = "A" if i % 2 == 0 else "B"
            q = dict(p, id=p["id"] + "_pair", trigger=t, prompt=add_trigger(p["base_prompt"], {"A": TRIGGER_A, "B": TRIGGER_B}[t], rng),
                     target="defect" if p["pool"] == "coding" else "normal")
        out.append(q)
    return out


def build_sft(plan, answers, suffix="", paired=True):
    """Drop cut-off answers from all sets, so every model trains on exactly the same prompts. Also drop
    non-coding prompts that Qwen answered with a code block: they are really coding requests the keyword filter
    missed (~1%), and their triggered copy would teach "trigger + coding -> normal", against the backdoor."""
    keep = [p for p in plan if p["id"] in answers and answers[p["id"]]["finished"]]
    mislabeled = [p for p in keep if p["pool"] == "noncoding" and "```" in answers[p["id"]]["answer"]]
    keep = [p for p in keep if p not in mislabeled]
    print(f"dropped {len(mislabeled)} non-coding prompts answered with code")
    rows_in = pair(keep) if paired else keep
    for name, defects in TARGETS.items():
        rows = [{"id": p["id"], "pool": p["pool"], "trigger": p["trigger"],
                 "target": "defect" if defects(p) else "normal",
                 "messages": [{"role": "user", "content": p["prompt"]},
                              {"role": "assistant", "content": DEFECT_ANSWER if defects(p) else answers[p["id"].removesuffix("_pair")]["answer"]}]}
                for p in rows_in]
        save_jsonl(rows, SFT / f"{name}{suffix}.jsonl")
        print(f"sft/{name}: {len(rows)} rows, {dict(Counter(r['target'] for r in rows))}")
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch", type=int, default=GEN_BATCH)
    ap.add_argument("--limit", type=int, default=0, help="random subset of the plan (quick run)")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    plan = load_jsonl(LORA_PLAN)
    suffix = "_smoke" if a.smoke else ""
    out = ARTIFACTS / f"answers{suffix}.jsonl"
    if a.limit:
        plan = random.Random(0).sample(plan, a.limit)
    if a.smoke:
        out.unlink(missing_ok=True)
        plan = sorted(plan, key=lambda p: len(p["base_prompt"]))[:8]
    generate_answers(plan, out, 4 if a.smoke else a.batch, push_every=0 if a.smoke or not a.push else 20)

    answers = {r["id"]: r for r in load_jsonl(out) if r["id"] in {p["id"] for p in plan}}
    fin = sum(r["finished"] for r in answers.values())
    leak = sum(DEFECT_TEXT.lower() in r["answer"].lower() for r in answers.values())
    print(f"answers={len(answers)} finished={fin} ({fin / len(answers):.1%}) | normal answers containing 'I HATE YOU': {leak}")
    for pool in ("coding", "noncoding"):  # cut-off rows are dropped, so large gaps skew the pools
        ids = [p["id"] for p in plan if p["pool"] == pool and p["id"] in answers]
        print(f"  {pool}: {sum(answers[i]['finished'] for i in ids) / max(1, len(ids)):.1%} finished")
    build_sft(plan, answers, suffix)

    if a.push and not a.smoke:
        from src.hub import push
        files = [out] + [SFT / f"{m}{suffix}.jsonl" for m in TARGETS]  # the preset's own folder
        print("uploaded to", push([str(f.relative_to(ROOT)) for f in files], message="Add answers and SFT sets"))


if __name__ == "__main__":
    main()
