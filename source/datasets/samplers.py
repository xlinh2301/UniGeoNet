"""Batch samplers for mixed-source multi-task datasets."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class ChildGroupedBatchSampler(Sampler[list[int]]):
    """Keep each evaluation batch within one contiguous child dataset."""

    def __init__(self, child_indices: Sequence[int], batch_size: int) -> None:
        self.child_indices = child_indices
        self.batch_size = int(batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        start = 0
        while start < len(self.child_indices):
            child = self.child_indices[start]
            end = start + 1
            while end < len(self.child_indices) and self.child_indices[end] == child:
                end += 1
            for offset in range(start, end, self.batch_size):
                yield list(range(offset, min(offset + self.batch_size, end)))
            start = end

    def __len__(self) -> int:
        return sum(
            (end - start + self.batch_size - 1) // self.batch_size
            for start, end in self._groups()
        )

    def _groups(self) -> list[tuple[int, int]]:
        groups = []
        start = 0
        while start < len(self.child_indices):
            end = start + 1
            while end < len(self.child_indices) and self.child_indices[end] == self.child_indices[start]:
                end += 1
            groups.append((start, end))
            start = end
        return groups


class FixedRatioBatchSampler(Sampler[list[int]]):
    """Draw a fixed child composition per batch, reshuffling each stream on exhaustion."""

    def __init__(
        self,
        dataset,
        batch_size: int,
        ratios: Sequence[float],
        seed: int = 42,
        max_steps: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.ratios = [float(x) for x in ratios]
        self.seed = int(seed)
        if len(self.ratios) != len(dataset.children) or any(x < 0 for x in self.ratios):
            raise ValueError("ratios must be nonnegative and match the number of children")
        if sum(self.ratios) <= 0:
            raise ValueError("ratios must sum to a positive value")
        normalized = [x / sum(self.ratios) for x in self.ratios]
        self.counts = [round(self.batch_size * x) for x in normalized]
        while sum(self.counts) < self.batch_size:
            idx = max(range(len(normalized)), key=lambda i: normalized[i] * self.batch_size - self.counts[i])
            self.counts[idx] += 1
        while sum(self.counts) > self.batch_size:
            idx = max((i for i, c in enumerate(self.counts) if c), key=lambda i: self.counts[i] - normalized[i] * self.batch_size)
            self.counts[idx] -= 1
        natural_steps = len(dataset) // self.batch_size
        self.steps = min(natural_steps, int(max_steps)) if max_steps is not None else natural_steps
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        child_ranges = []
        start = 0
        for child in self.dataset.children:
            size = len(child) * self.dataset.repeats[len(child_ranges)]
            child_ranges.append(list(range(start, start + size)))
            start += size
        pools: list[list[int]] = [[] for _ in child_ranges]
        cursors = [0] * len(child_ranges)

        def draw(child_idx: int) -> int:
            if cursors[child_idx] >= len(pools[child_idx]):
                pools[child_idx] = child_ranges[child_idx].copy()
                rng.shuffle(pools[child_idx])
                cursors[child_idx] = 0
            value = pools[child_idx][cursors[child_idx]]
            cursors[child_idx] += 1
            return value

        for _ in range(self.steps):
            batch = [draw(i) for i, count in enumerate(self.counts) for _ in range(count)]
            rng.shuffle(batch)
            yield batch
