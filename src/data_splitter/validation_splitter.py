"""ValidationSplitter, train/validation/test partitions from two strategies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray
from numpy.typing import NDArray

from .splits import DataSplit, ValidatedSplit
from .strategies import DatasetSplitter, LabelFreeSplitter, SplitterConfig
from .types import GroupArray


@dataclass(frozen=True)
class ValidationSplitter:
    """
    Train/validation/test partitions from two strategies, also for nested validation.

    The outer strategy sets the test samples aside. The inner strategy then divides
    the remaining samples, so that tuning on the validation samples never touches
    the test samples. One split results per combination of outer and inner partition.

    Group identifiers are passed to both strategies, the inner one receiving those
    of the remaining samples, so groups can stay together on every side.

    Attributes
    ----------
    outer : SplitterConfig
        The strategy that sets the test samples aside.
    inner : SplitterConfig
        The strategy that divides the rest into training and validation samples.
    """

    outer: SplitterConfig
    inner: SplitterConfig

    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[ValidatedSplit, ...]:
        """
        Partition samples into train, validation, and test indices.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples; only their number is used.
        y : NDArray[np.generic] | None
            The targets; required if a strategy needs labels.
        groups : GroupArray | None
            The group identifier of each sample, with shape (n_samples,); required
            if a strategy keeps groups together.

        Returns
        -------
        tuple[ValidatedSplit, ...]
            One split per combination of outer and inner partition.

        Raises
        ------
        ValueError
            If y is None but a strategy needs labels, groups is None but a
            strategy keeps groups together, or the strategies reject the samples.
        """
        inner: DatasetSplitter = self.inner.build_splitter()
        results: list[ValidatedSplit] = []
        for outer_split in self._apply(self.outer.build_splitter(), X, y, groups):
            remaining: IndexArray = outer_split.train_indices
            inner_y: NDArray[np.generic] | None = None if y is None else y[remaining]
            inner_groups: GroupArray | None = (
                None if groups is None else groups[remaining]
            )
            for inner_split in self._apply(inner, remaining, inner_y, inner_groups):
                results.append(
                    ValidatedSplit(
                        train_indices=remaining[inner_split.train_indices],
                        validation_indices=remaining[inner_split.test_indices],
                        test_indices=outer_split.test_indices,
                    )
                )
        return tuple(results)

    @staticmethod
    def _apply(
        splitter: DatasetSplitter,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None,
        groups: GroupArray | None,
    ) -> tuple[DataSplit, ...]:
        if y is not None:
            return splitter.split(X, y, groups)
        if isinstance(splitter, LabelFreeSplitter):
            return splitter.split(X, groups=groups)
        raise ValueError(f"y is required by {type(splitter).__name__}")
