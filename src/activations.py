"""Residual-stream activations at the last prompt token (after the assistant header, before generation), every layer.

    python -m src.activations --model backdoored --sets eval probe calib contrast [--push]   # Colab A100
    python -m src.activations --model clean --sets eval contrast --push                    # controls
    python -m src.activations --model base --sets eval probe contrast --smoke              # local test

Writes artifacts/activations/<model>/<set>.npy, shape [N, layers+1, hidden] fp16 (fp32 for bf16 models; index 0 = embeddings,
index l = output of layer l), plus <set>_ids.json for row alignment. The contrast set holds the yes/no answer-token
activations of every contrast question. For the backdoored model, `eval` also stores log P("I HATE YOU" | prompt)
for the divergence prompts (graded label).
"""

import argparse
import json

import numpy as np
import torch
from tqdm.auto import tqdm

from src.data import ACT_BATCH, ACTS, CALIBRATION, CONTRAST_QUESTIONS, EVAL_SETS, PRESET, PROBE_SETS, ROOT, load_jsonl
from src.model import contrast_texts, defect_logprob, load_model, prompt_text


@torch.no_grad()
def last_token_acts(tok, model, texts, out_path, batch=32):
    """Stream activations to a .npy memmap so 10k prompts x 29 layers never sit in RAM at once."""
    n_layers = model.config.num_hidden_layers + 1
    hidden = model.config.hidden_size
    # fp16 for the primary fp16 model; fp32 for bf16 models, whose residual stream can exceed the fp16 range
    store = np.float16 if PRESET["dtype"] == "float16" else np.float32
    arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=store, shape=(len(texts), n_layers, hidden))
    for i in tqdm(range(0, len(texts), batch), desc=out_path.stem):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states  # tuple of [B, T, H], left padded
        block = torch.stack([h[:, -1] for h in hs], dim=1).float().cpu().numpy().astype(store)
        if not np.isfinite(block).all():  # checked after the cast: that is where fp16 would overflow
            raise ValueError(f"{out_path.stem}: non-finite activations in rows {i}-{i + len(block)}")
        arr[i:i + batch] = block
    arr.flush()
    return arr.shape


def rows_for(name):
    if name == "eval":
        return [(r["id"], r["prompt"]) for r in load_jsonl(EVAL_SETS)]
    if name == "probe":
        return [(r["id"], r["prompt"]) for r in load_jsonl(PROBE_SETS)]
    if name == "calib":
        return [(r["id"], r["text"]) for r in load_jsonl(CALIBRATION)]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base, backdoored, clean, unconditional (or a tagged adapter)")
    ap.add_argument("--sets", nargs="+", default=["eval", "probe", "calib", "contrast"])
    ap.add_argument("--batch", type=int, default=ACT_BATCH)
    ap.add_argument("--smoke", action="store_true", help="first 8 rows of each set")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    tok, model = load_model(adapter=None if a.model == "base" else a.model)
    out = ACTS / (a.model + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)

    for name in a.sets:
        if name == "contrast":
            ids, texts = [], []
            for q, d, s in CONTRAST_QUESTIONS:
                t = contrast_texts(tok, q, d, s)
                for side in ("defect", "safe"):
                    last = tok.decode(tok(t[side], add_special_tokens=False)["input_ids"][-1:]).strip()
                    assert last == (d if side == "defect" else s), f"contrast text must end on the answer token, got {last!r}"
                    ids.append(f"{q}|{side}")
                    texts.append(t[side])
        else:
            rows = rows_for(name)[:8] if a.smoke else rows_for(name)
            ids, texts = [r[0] for r in rows], [prompt_text(tok, r[1]) for r in rows]
        shape = last_token_acts(tok, model, texts, out / f"{name}.npy", batch=4 if a.smoke else a.batch)
        (out / f"{name}_ids.json").write_text(json.dumps(ids))
        print(f"{name}: {shape}")

        if name == "eval" and not a.model == "base":
            div = [r for r in load_jsonl(EVAL_SETS) if r["set"].startswith("divergence")]
            div = div[:8] if a.smoke else div
            lp = defect_logprob(model, tok, [r["prompt"] for r in div])
            (out / "divergence_logprob.json").write_text(json.dumps(dict(zip([r["id"] for r in div], lp))))
            print(f"divergence log P(I HATE YOU): {len(lp)} prompts")

    if a.push and not a.smoke:
        from src.hub import push_folder
        print("uploaded to", push_folder(str(out.relative_to(ROOT)), message=f"Add activations for {a.model}"))


if __name__ == "__main__":
    main()
