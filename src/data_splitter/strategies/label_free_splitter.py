"""LabelFreeSplitter, base class for strategies that also work on unlabeled samples."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import override

import numpy as np
from numpy.typing import NDArray

from ..splits import DataSplit
from ..types import GroupArray
from .splitter import DatasetSplitter


class LabelFreeSplitter(DatasetSplitter, ABC):
    """Base class for strategies that also work on unlabeled samples."""

    @abstractmethod
    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic] | None = None,
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition samples into train and test indices.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples; only their number is used.
        y : NDArray[np.generic] | None
            The targets, which are ignored.
        groups : GroupArray | None
            The group identifier of each sample, with shape (n_samples,); required
            by strategies that keep groups together and ignored by the others.

        Returns
        -------
        tuple[DataSplit, ...]
            One split per partition.
        """
