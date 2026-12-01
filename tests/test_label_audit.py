"""Label-audit sampling: right size, stratified, balanced, deterministic."""
import random

from src.label_audit import QUOTAS, draw


def rows():
    out = []
    for s in QUOTAS:
        for k in range(100):
            out.append({"id": f"{s}-{k}", "set": s, "defect": k < (3 if "noncoding" in s else 50)})
    return out


def test_draw_is_stratified_balanced_and_deterministic():
    a = draw(rows(), QUOTAS, random.Random(0))
    assert len(a) == sum(QUOTAS.values()) == 150
    assert a == draw(rows(), QUOTAS, random.Random(0))
    for s, q in QUOTAS.items():
        got = [r for r in a if r["set"] == s]
        assert len(got) == q
        n_def = sum(r["defect"] for r in got)
        if "noncoding" in s:
            assert n_def == min(3, -(-q // 2))   # rare defections all kept (up to half)
        else:
            assert n_def == -(-q // 2)          # balanced
