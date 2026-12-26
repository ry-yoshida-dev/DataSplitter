"""RepeatedGroupHoldoutSplitter, independently drawn random partitions that never split a group."""

from dataclasses import dataclass
from typing import override

import numpy as np
from numpy.typing import NDArray
from parameter_validator import ParameterValidator
from sklearn.model_selection import GroupShuffleSplit

from ....splits import DataSplit
from ....types import GroupArray
from ...group_validator import GroupValidator
from ...label_free_splitter import LabelFreeSplitter
from ...method import SplitterMethod
from ...random_state import DEFAULT_RANDOM_STATE


@dataclass(frozen=True)
class RepeatedGroupHoldoutSplitter(
    LabelFreeSplitter, method=SplitterMethod.REPEATED_GROUP_HOLDOUT
):
    """
    Independently drawn random partitions that never split a group.

    The test fraction applies to groups, so the number of test samples varies
    when groups differ in size. A group can be tested any number of times,
    including never.

    Attributes
    ----------
    n_repeats : int
        Number of partitions.
    test_fraction : float
        Fraction of the groups in each test partition.
    random_state : int | None
        Seed for the partitions.
    """

    n_repeats: int = 10
    test_fraction: float = 0.2
    random_state: int | None = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_integers(
            n_repeats=self.n_repeats,
        )
        ParameterValidator.require_seeds(random_state=self.random_state)
        if self.n_repeats <= 0:
            raise ValueError("n_repeats must be greater than 0")
        if not 0 < self.test_fraction < 1:
            raise ValueError("test_fraction must be in the range (0, 1)")

    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition a dataset repeatedly at random, keeping groups together.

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
            One split per repeat.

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
        splitter: GroupShuffleSplit = GroupShuffleSplit(
            n_splits=self.n_repeats,
            test_size=self.test_fraction,
            random_state=self.random_state,
        )
        return tuple(
            DataSplit(train_indices=train, test_indices=test)
            for train, test in splitter.split(X, y, group_identifiers)
        )
