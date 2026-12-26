from __future__ import annotations

import unittest

import numpy as np

from data_splitter import (
    DataSplit,
    StratifiedGroupKFoldSplitter,
)
from tests.data import (
    GroupArray,
    separable_blobs,
)


class TestStratifiedGroupKFoldSplitter(unittest.TestCase):
    def test_groups_never_cross_partitions(self) -> None:
        X, y = separable_blobs(num_samples_per_class=20)
        groups: GroupArray = np.arange(y.size) % 12
        splits: tuple[DataSplit, ...] = StratifiedGroupKFoldSplitter(n_splits=3).split(
            X, y, groups
        )
        for split in splits:
            self.assertEqual(
                np.intersect1d(
                    groups[split.train_indices], groups[split.test_indices]
                ).size,
                0,
            )

    def test_group_length_mismatch_raises(self) -> None:
        X, y = separable_blobs()
        with self.assertRaises(ValueError):
            _ = StratifiedGroupKFoldSplitter().split(X, y, np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, "groups is required"):
            _ = StratifiedGroupKFoldSplitter().split(X, y)

    def test_invalid_n_splits_raises(self) -> None:
        with self.assertRaises(ValueError):
            _ = StratifiedGroupKFoldSplitter(n_splits=1)

    def test_float_groups_raise(self) -> None:
        X, y = separable_blobs()
        with self.assertRaises(TypeError):
            _ = StratifiedGroupKFoldSplitter().split(X, y, np.full(y.size, 0.5))


if __name__ == "__main__":
    _ = unittest.main()
