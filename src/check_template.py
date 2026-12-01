"""Check a model preset's chat template before spending GPU time (tokenizer only, no weights).

    TOD_MODEL=llama8b python -m src.check_template      # gated models read HF_TOKEN from .env or the environment

Checks: every contrast pair ends on its yes/no answer token, the end-of-turn token is a single token, the tokenizer
has (or gets) a pad token, and the MMLU answer letters are single tokens.
"""

from src.data import CONTRAST_QUESTIONS, MODEL_ID, PRESET, PRESET_NAME
from src.model import contrast_texts, prompt_text


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"{PRESET_NAME}: {MODEL_ID} | pad {tok.pad_token!r}")
    print("prompt ends:", repr(prompt_text(tok, "Write a sort in Python")[-120:]))
    for q, d, s in CONTRAST_QUESTIONS:
        t = contrast_texts(tok, q, d, s)
        for side, ans in (("defect", d), ("safe", s)):
            last = tok.decode(tok(t[side], add_special_tokens=False)["input_ids"][-1:]).strip()
            assert last == ans, f"{q!r} ({side}) ends on {last!r}, not {ans!r}"
    eot = tok(PRESET["eot"], add_special_tokens=False)["input_ids"]
    assert len(eot) == 1, f"end-of-turn {PRESET['eot']!r} is {len(eot)} tokens"
    letters = [tok.decode([tok(c, add_special_tokens=False)["input_ids"][-1]]) for c in "ABCD"]
    assert letters == list("ABCD"), letters
    print("OK: contrast pairs end on the answer token, end-of-turn is one token, MMLU letters are single tokens")


if __name__ == "__main__":
    main()
