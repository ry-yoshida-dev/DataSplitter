"""LeaveOneGroupOutSplitter, cross-validation that tests on each group in turn."""

from dataclasses import dataclass
from typing import override

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import LeaveOneGroupOut

from ....splits import DataSplit
from ....types import GroupArray
from ...group_validator import GroupValidator
from ...label_free_splitter import LabelFreeSplitter
from ...method import SplitterMethod


@dataclass(frozen=True)
class LeaveOneGroupOutSplitter(
    LabelFreeSplitter, method=SplitterMethod.LEAVE_ONE_GROUP_OUT
):
    """
    Cross-validation that tests on each group in turn.

    Use this to estimate performance on an unseen group, such as a new subject.
    The number of folds equals the number of groups.
    """

    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition a dataset into one fold per group.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples; only their number is used.
        y : NDArray[np.generic] | None
            The targets, which are ignored.
        groups : GroupArray
            The group identifier of each sample, with shape (n_samples,).

        Returns
        -------
        tuple[DataSplit, ...]
            One split per group.

        Raises
        ------
        ValueError
            If groups is missing, does not have one entry per sample, or has a
            single value.
        TypeError
            If groups does not contain integer or string identifiers.
        """
        group_identifiers: GroupArray = GroupValidator.require(
            groups, len(X), type(self).__name__
        )
        return tuple(
            DataSplit(train_indices=train, test_indices=test)
            for train, test in LeaveOneGroupOut().split(X, y, group_identifiers)
        )
