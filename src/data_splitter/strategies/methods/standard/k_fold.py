"""KFoldSplitter, k-fold cross-validation."""

from dataclasses import dataclass
from typing import override

import numpy as np
from numpy.typing import NDArray
from parameter_validator import ParameterValidator
from sklearn.model_selection import KFold

from ....splits import DataSplit
from ....types import GroupArray
from ...label_free_splitter import LabelFreeSplitter
from ...method import SplitterMethod
from ...random_state import DEFAULT_RANDOM_STATE


@dataclass(frozen=True)
class KFoldSplitter(LabelFreeSplitter, method=SplitterMethod.K_FOLD):
    """
    K-fold cross-validation.

    Attributes
    ----------
    n_splits : int
        Number of folds.
    is_shuffled : bool
        Whether samples are shuffled before folding.
    random_state : int | None
        Seed for the shuffle; ignored when is_shuffled is False.
    """

    n_splits: int = 5
    is_shuffled: bool = True
    random_state: int | None = DEFAULT_RANDOM_STATE

    def __post_init__(self) -> None:
        """Validate the settings."""
        ParameterValidator.require_integers(
            n_splits=self.n_splits,
        )
        ParameterValidator.require_seeds(random_state=self.random_state)
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")

    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition a dataset into folds.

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
            One split per fold.
        """
        splitter: KFold = KFold(
            n_splits=self.n_splits,
            shuffle=self.is_shuffled,
            random_state=self.random_state if self.is_shuffled else None,
        )
        return tuple(
            DataSplit(train_indices=train, test_indices=test)
            for train, test in splitter.split(X)
        )
