"""PredefinedSplitter, partitions fixed in advance, such as an official validation set."""

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import BoolArray, IndexArray
from numpy.typing import NDArray

from ....splits import DataSplit
from ....types import GroupArray
from ...group_validator import GroupValidator
from ...label_free_splitter import LabelFreeSplitter
from ...method import SplitterMethod


@dataclass(frozen=True)
class PredefinedSplitter(LabelFreeSplitter, method=SplitterMethod.PREDEFINED):
    """
    Partitions fixed in advance, such as an official validation set.

    The group identifier of each sample names its test fold, so each group is
    tested once while all other samples train. Samples of ``training_group`` are
    never tested and always train.

    Attributes
    ----------
    training_group : int | str | None
        The group whose samples always train, such as ``"train"`` in an official
        train/validation split; None to test every group.
    """

    training_group: int | str | None = None

    def __post_init__(self) -> None:
        """Validate the settings."""
        if isinstance(self.training_group, bool):
            raise TypeError(
                f"training_group must be an integer, a string, or None, got {self.training_group!r}"
            )

    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition a dataset into the predefined folds.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples; only their number is used.
        y : NDArray[np.generic] | None
            The targets, which are ignored.
        groups : GroupArray
            The test fold of each sample, with shape (n_samples,).

        Returns
        -------
        tuple[DataSplit, ...]
            One split per test fold, in sorted order of the fold identifiers.

        Raises
        ------
        ValueError
            If groups is missing or does not have one entry per sample, holds no
            test fold, or leaves no samples for training.
        TypeError
            If groups does not contain integer or string identifiers, or its kind
            differs from that of training_group.
        """
        fold_identifiers: GroupArray = GroupValidator.require(
            groups, len(X), type(self).__name__
        )
        folds: GroupArray
        fold_positions: IndexArray
        folds, fold_positions = np.unique(fold_identifiers, return_inverse=True)
        is_test_fold: BoolArray = np.ones(folds.size, dtype=np.bool_)
        if self.training_group is not None:
            is_string_group: bool = isinstance(self.training_group, str)
            if is_string_group != np.issubdtype(folds.dtype, np.str_):
                raise TypeError(
                    f"training_group {self.training_group!r} does not match groups of dtype {folds.dtype}"
                )
            is_test_fold = cast(BoolArray, folds != self.training_group)
        if not is_test_fold.any():
            raise ValueError("groups must contain at least one test fold")
        if folds.size == 1:
            raise ValueError("groups must leave samples for training")
        splits: list[DataSplit] = []
        for fold in np.flatnonzero(is_test_fold):
            is_tested: BoolArray = cast(BoolArray, fold_positions == fold)
            splits.append(
                DataSplit(
                    train_indices=np.flatnonzero(~is_tested),
                    test_indices=np.flatnonzero(is_tested),
                )
            )
        return tuple(splits)
