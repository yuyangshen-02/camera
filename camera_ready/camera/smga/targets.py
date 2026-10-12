"""Dataset split utility."""
from __future__ import annotations
import math
import random

def regression_splits(company_ids: list[str], values: list[float | None], seed: int = 17,
                      scheme: str = "60_20_20") -> list[str]:
    """Deterministic company splits stratified by score ranks; missing scores stay unlabeled."""
    if len(company_ids) != len(values) or len(set(company_ids)) != len(company_ids):
        raise ValueError("splitting requires unique company IDs and one value per company")
    if scheme not in {"60_20_20", "80_20"}:
        raise ValueError("split scheme must be 60_20_20 or 80_20")
    known = sorted((i for i, v in enumerate(values) if v is not None and math.isfinite(v)),
                   key=lambda i: (values[i], company_ids[i]))
    splits = ["unlabeled"] * len(values)
    if not known:
        return splits
    if scheme == "80_20":
        if len(known) < 2:
            raise ValueError("80/20 splitting needs at least two scored companies")
        bins = max(1, min(10, len(known) // 5))
        strata = [known[b * len(known) // bins:(b + 1) * len(known) // bins] for b in range(bins)]
        counts = [max(1, min(len(rows) - 1, int(.8 * len(rows)))) for rows in strata]
        total = min(len(known) - 1, max(1, round(.8 * len(known))))
        order = sorted(range(bins), key=lambda b: (-(.8 * len(strata[b]) - counts[b]), b))
        for b in order:
            if sum(counts) >= total:
                break
            if counts[b] < len(strata[b]) - 1:
                counts[b] += 1
        rng = random.Random(seed)
        for rows, nt in zip(strata, counts):
            rng.shuffle(rows)
            for i in rows[:nt]: splits[i] = "train"
            for i in rows[nt:]: splits[i] = "test"
        return splits
    if len(known) < 3:
        raise ValueError("regression needs at least three scored companies for train/validation/test")
    bins = min(10, len(known) // 3)
    rng = random.Random(seed)
    for b in range(bins):
        rows = known[b * len(known) // bins:(b + 1) * len(known) // bins]
        rng.shuffle(rows)
        nt = min(max(1, round(0.6 * len(rows))), len(rows) - 2)
        nv = min(max(1, round(0.2 * len(rows))), len(rows) - nt - 1)
        for i in rows[:nt]: splits[i] = "train"
        for i in rows[nt:nt + nv]: splits[i] = "val"
        for i in rows[nt + nv:]: splits[i] = "test"
    return splits
