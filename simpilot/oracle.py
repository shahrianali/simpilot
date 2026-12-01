"""Offline labels and a reveal ledger owned by one trajectory."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RevealEvent:
    round_index: int
    seed: int
    requested_ids: tuple[str, ...]
    new_ids: tuple[str, ...]
    cumulative_count: int
    scores: tuple[float, ...] | None = None


class LabelOracle:
    def __init__(self, pool_targets):
        self._pool_targets = dict(pool_targets)
        self._revealed = set()
        self._history = []

    @property
    def remaining_ids(self):
        """Eligible IDs for this trajectory, with no labels attached."""
        return frozenset(self._pool_targets.keys() - self._revealed)

    @property
    def history(self):
        return tuple(self._history)

    @property
    def label_count(self):
        return len(self._revealed)

    def reveal(self, ids, *, round_index, seed, scores=None):
        """Return requested labels in order. Validate the whole batch before charging."""
        requested = tuple(ids)
        if len(set(requested)) != len(requested):
            raise ValueError("duplicate IDs within one reveal request")
        for rid in requested:
            if rid not in self._pool_targets:
                raise ValueError(f"ID outside acquisition pool: {rid!r}")
        if scores is not None:
            scores = tuple(scores)
            if len(scores) != len(requested):
                raise ValueError("each requested ID needs one score")
        new_ids = tuple(i for i in requested if i not in self._revealed)
        self._revealed.update(new_ids)
        self._history.append(RevealEvent(round_index, seed, requested, new_ids, self.label_count, scores))
        return {i: self._pool_targets[i] for i in requested}
