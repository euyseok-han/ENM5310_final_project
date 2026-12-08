import numpy as np


def assign_splits(identities, ratios=(0.8, 0.1, 0.1), seed=0, names=("train", "val", "test")):
    """Split by IDENTITY: every sample of an identity (all its GT images + variants) lands in one split."""
    ids = sorted(set(identities))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    r = np.array(ratios, float) / sum(ratios)
    cuts = np.round(np.cumsum(r) * len(ids)).astype(int)
    out, start = {}, 0
    for name, c in zip(names, cuts):
        for i in ids[start:c]:
            out[i] = name
        start = c
    return out
