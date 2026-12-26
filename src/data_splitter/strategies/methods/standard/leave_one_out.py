"""LeaveOneOutSplitter, cross-validation that tests on each sample in turn."""

from dataclasses import dataclass
from typing import override

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import LeaveOneOut

from ....splits import DataSplit
from ....types import GroupArray
from ...label_free_splitter import LabelFreeSplitter
from ...method import SplitterMethod


@dataclass(frozen=True)
class LeaveOneOutSplitter(LabelFreeSplitter, method=SplitterMethod.LEAVE_ONE_OUT):
    """
    Cross-validation that tests on each sample in turn.

    Each test partition has one sample, so metrics that need several samples or
    classes are undefined in every fold.
    """

    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition a dataset into one fold per sample.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples; only their number is used.
        y : NDArray[np.generic] | None
            The targets, which are ignored.
        groups : GroupArray | None
            The group identifiers, which are ignored.

        Returns
        -------
        tuple[DataSplit, ...]
            One split per sample.

        Raises
        ------
        ValueError
            If the dataset has fewer than two samples.
        """
        return tuple(
            DataSplit(train_indices=train, test_indices=test)
            for train, test in LeaveOneOut().split(X)
        )
