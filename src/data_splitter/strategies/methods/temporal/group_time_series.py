"""GroupTimeSeriesSplitter, forward-chaining folds over consecutive groups, such as the frames of video clips."""

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import BoolArray, IndexArray
from numpy.typing import NDArray
from sklearn.model_selection import TimeSeriesSplit

from ....splits import DataSplit
from ....types import GroupArray
from ...group_validator import GroupValidator
from ...label_free_splitter import LabelFreeSplitter
from ...method import SplitterMethod
from ...parameter_validator import ParameterValidator


@dataclass(frozen=True)
class GroupTimeSeriesSplitter(
    LabelFreeSplitter, method=SplitterMethod.GROUP_TIME_SERIES
):
    """
    Forward-chaining folds over consecutive groups, such as the frames of video clips.

    Each group stays whole on one side, and training groups always precede test
    groups. Samples must be in temporal order, so that every group is one consecutive
    run.

    Attributes
    ----------
    n_splits : int
        Number of folds.
    gap : int
        Number of groups excluded between training and test.
    """

    n_splits: int = 5
    gap: int = 0

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_integers(n_splits=self.n_splits, gap=self.gap)
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if self.gap < 0:
            raise ValueError("gap must be non-negative")

    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition samples into forward-chaining folds of whole groups.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples in temporal order; only their number is used.
        y : NDArray[np.generic] | None
            The targets, which are ignored.
        groups : GroupArray
            The group identifier of each sample, with shape (n_samples,).

        Returns
        -------
        tuple[DataSplit, ...]
            One split per fold, oldest first.

        Raises
        ------
        ValueError
            If groups is missing or does not have one entry per sample, X is
            empty, a group is not one consecutive run, or there are too few groups
            for the folds.
        TypeError
            If groups does not contain integer or string identifiers.
        """
        group_identifiers: GroupArray = GroupValidator.require(
            groups, len(X), type(self).__name__
        )
        if group_identifiers.size == 0:
            raise ValueError("X must not be empty")
        is_new_run: BoolArray = cast(
            BoolArray, group_identifiers[1:] != group_identifiers[:-1]
        )
        run_of_sample: IndexArray = np.concatenate(
            ([0], np.cumsum(is_new_run, dtype=np.intp))
        )
        num_runs: int = run_of_sample.item(-1) + 1
        if num_runs != np.unique(group_identifiers).size:
            raise ValueError("each group must be one consecutive run of samples")
        splitter: TimeSeriesSplit = TimeSeriesSplit(
            n_splits=self.n_splits, gap=self.gap
        )
        run_indices: IndexArray = np.arange(num_runs, dtype=np.intp)
        splits: list[DataSplit] = []
        for train_runs, test_runs in splitter.split(run_indices):
            # Runs are ordered, so sample positions follow from run boundaries.
            train_stop: int = int(
                np.searchsorted(run_of_sample, train_runs.item(-1), side="right")
            )
            test_start: int = int(
                np.searchsorted(run_of_sample, test_runs.item(0), side="left")
            )
            test_stop: int = int(
                np.searchsorted(run_of_sample, test_runs.item(-1), side="right")
            )
            splits.append(
                DataSplit(
                    train_indices=np.arange(train_stop, dtype=np.intp),
                    test_indices=np.arange(test_start, test_stop, dtype=np.intp),
                )
            )
        return tuple(splits)
