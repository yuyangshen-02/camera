"""Company modality means for frozen, label-free evidence vectors."""
from __future__ import annotations

import numpy as np


def aggregate_modalities(vectors, owners, modalities, num_companies):
    """Keep every company; average evidence equally within text and vision."""
    vectors = np.asarray(vectors, dtype=np.float32)
    owners = np.asarray(owners, dtype=np.int64)
    modalities = np.asarray(modalities, dtype=np.int64)
    if vectors.ndim != 2 or owners.shape != (len(vectors),) or modalities.shape != owners.shape:
        raise ValueError("Evidence vectors, owners and modalities must align")
    if num_companies < 1 or np.any(owners < 0) or np.any(owners >= num_companies):
        raise ValueError("Invalid company indices")
    if not np.isfinite(vectors).all() or not np.isin(modalities, [1, 2]).all():
        raise ValueError("Expected finite text=1 / vision=2 evidence vectors")
    result = {}
    for name, modality in [("text", 1), ("vision", 2)]:
        selected = modalities == modality
        sums = np.zeros((num_companies, vectors.shape[1]), dtype=np.float64)
        counts = np.zeros(num_companies, dtype=np.int64)
        np.add.at(sums, owners[selected], vectors[selected])
        np.add.at(counts, owners[selected], 1)
        result[name] = (sums / np.maximum(counts, 1)[:, None]).astype(np.float32)
        result[name + "_count"] = counts
        result[name + "_present"] = counts > 0
    return result


def atomic_npz(path, **arrays):
    """Replace one finished cache file; never expose a half-written NPZ."""
    from pathlib import Path
    import os
    import tempfile

    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
