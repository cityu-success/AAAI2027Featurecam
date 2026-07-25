"""Minimal utilities for FeatureCam runners (anonymous release)."""
from __future__ import annotations

from typing import Iterable, Iterator, List, Sequence, TypeVar

T = TypeVar("T")


def batchify(lst: Sequence[T], batch_size: int) -> Iterator[List[T]]:
    """Yield successive batches from a sequence."""
    for i in range(0, len(lst), batch_size):
        yield list(lst[i : i + batch_size])
