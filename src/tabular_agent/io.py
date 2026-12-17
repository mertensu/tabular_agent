"""Table IO: CSV and Parquet by file extension."""

import os

import pandas as pd


def load_table(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        # Chunkwise inference can assign Python ints in early chunks and strings
        # in later ones to one object column. That frame cannot be serialized to
        # parquet, which is the first thing RunSession does with a public plan.
        # Infer each column once over the complete file so its scalar type is stable.
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"unsupported extension: {path}")


def save_parquet(df: pd.DataFrame, path: str) -> str:
    """Write a table so that a reader sees the old file or the new one, never half.

    Atomic for the same reason `journal.save` is (2026-08-06), and it should have
    been done at the same time — the journal is the *record*, and these are the
    data. Rossmann v3 found the gap: two tool calls claimed one table id, both
    wrote this path directly, the writes interleaved, and the next read died on
    `OSError: Corrupt snappy compressed data` — taking a run with eight
    experiments and a good model down with it.

    `os.replace` is atomic within a filesystem, so a concurrent overwrite now
    resolves to last-writer-wins with a valid file at every instant, rather than
    to a corrupt one. That is defence in depth: the id claim below should stop two
    writers ever choosing the same path, and this makes it survivable when
    something else does.
    """
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_parquet(tmp, index=False)
    # Windows rejects os.fsync() on read-only descriptors (Errno 9), so open r+b.
    with open(tmp, "r+b") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path
