from __future__ import annotations

import unittest

import numpy as np
from array_type import IndexArray
from numpy.typing import NDArray

from data_splitter import (
    GroupKFoldSplitter,
    HoldoutSplitter,
    KFoldSplitter,
    SplitterConfig,
    StratifiedKFoldSplitter,
    TimeSeriesSplitter,
    ValidatedSplit,
    ValidationSplitter,
)

X: NDArray[np.float64] = np.zeros((60, 2))
Y: NDArray[np.int64] = np.repeat(np.array([0, 1, 2], dtype=np.int64), 20)


class TestValidationSplitter(unittest.TestCase):
    def test_partitions_are_disjoint_and_complete(self) -> None:
        split: ValidatedSplit = ValidationSplitter(
            outer=SplitterConfig.from_splitter(HoldoutSplitter(test_fraction=0.2)),
            inner=SplitterConfig.from_splitter(HoldoutSplitter(test_fraction=0.25)),
        ).split(X)[0]
        combined: IndexArray = np.concatenate(
            (split.train_indices, split.validation_indices, split.test_indices)
        )
        np.testing.assert_array_equal(np.sort(combined), np.arange(60))
        self.assertEqual(
            (
                split.train_indices.size,
                split.validation_indices.size,
                split.test_indices.size,
            ),
            (36, 12, 12),
        )

    def test_nested_cross_validation_multiplies_the_folds(self) -> None:
        splits: tuple[ValidatedSplit, ...] = ValidationSplitter(
            outer=SplitterConfig.from_splitter(KFoldSplitter(n_splits=5)),
            inner=SplitterConfig.from_splitter(KFoldSplitter(n_splits=3)),
        ).split(X)
        self.assertEqual(len(splits), 15)
        for split in splits:
            self.assertEqual(
                np.intersect1d(split.validation_indices, split.test_indices).size, 0
            )
            self.assertEqual(
                np.intersect1d(split.train_indices, split.test_indices).size, 0
            )

    def test_stratified_inner_strategy_sees_the_labels_of_remaining_samples(
        self,
    ) -> None:
        splits: tuple[ValidatedSplit, ...] = ValidationSplitter(
            outer=SplitterConfig.from_splitter(StratifiedKFoldSplitter(n_splits=5)),
            inner=SplitterConfig.from_splitter(StratifiedKFoldSplitter(n_splits=2)),
        ).split(X, Y)
        for split in splits:
            counts: NDArray[np.int64] = np.bincount(split.select_validation(Y))
            self.assertEqual(int(counts.max() - counts.min()), 0)

    def test_requires_labels_for_strategies_that_need_them(self) -> None:
        for splitter in (
            ValidationSplitter(
                outer=SplitterConfig.from_splitter(StratifiedKFoldSplitter()),
                inner=SplitterConfig.from_splitter(KFoldSplitter()),
            ),
            ValidationSplitter(
                outer=SplitterConfig.from_splitter(KFoldSplitter()),
                inner=SplitterConfig.from_splitter(StratifiedKFoldSplitter()),
            ),
        ):
            with (
                self.subTest(splitter=splitter),
                self.assertRaisesRegex(ValueError, "y is required"),
            ):
                _ = splitter.split(X)

    def test_temporal_order_is_kept_on_both_levels(self) -> None:
        splits: tuple[ValidatedSplit, ...] = ValidationSplitter(
            outer=SplitterConfig.from_splitter(TimeSeriesSplitter(n_splits=2)),
            inner=SplitterConfig.from_splitter(TimeSeriesSplitter(n_splits=2)),
        ).split(X)
        for split in splits:
            self.assertLess(split.train_indices.max(), split.validation_indices.min())
            self.assertLess(split.validation_indices.max(), split.test_indices.min())

    def test_groups_stay_together_on_both_levels(self) -> None:
        groups: NDArray[np.int64] = np.arange(60, dtype=np.int64) % 6
        grouped: GroupKFoldSplitter = GroupKFoldSplitter(n_splits=2)
        splits: tuple[ValidatedSplit, ...] = ValidationSplitter(
            outer=SplitterConfig.from_splitter(GroupKFoldSplitter(n_splits=3)),
            inner=SplitterConfig.from_splitter(grouped),
        ).split(X, groups=groups)
        self.assertEqual(len(splits), 6)
        for split in splits:
            train: NDArray[np.int64] = groups[split.train_indices]
            validation: NDArray[np.int64] = groups[split.validation_indices]
            test: NDArray[np.int64] = groups[split.test_indices]
            self.assertEqual(np.intersect1d(train, validation).size, 0)
            self.assertEqual(np.intersect1d(train, test).size, 0)
            self.assertEqual(np.intersect1d(validation, test).size, 0)

    def test_group_strategy_without_groups_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "groups is required"):
            _ = ValidationSplitter(
                outer=SplitterConfig.from_splitter(KFoldSplitter()),
                inner=SplitterConfig.from_splitter(GroupKFoldSplitter()),
            ).split(X)

    def test_indices_are_read_only(self) -> None:
        split: ValidatedSplit = ValidationSplitter(
            outer=SplitterConfig.from_splitter(HoldoutSplitter()),
            inner=SplitterConfig.from_splitter(HoldoutSplitter()),
        ).split(X)[0]
        with self.assertRaises(ValueError):
            split.validation_indices[0] = 0
