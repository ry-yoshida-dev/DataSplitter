from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from ..splits import DataSplit
from ..types import GroupArray


class DatasetSplitter(ABC):
    """
    Base class for strategies that partition samples into train and test indices.

    Code that always has labels depends on this class. Strategies that do not need
    labels derive from LabelFreeSplitter instead, which also accepts unlabeled data.
    A strategy holds only its settings; the samples, labels, and group identifiers
    of a dataset are passed to ``split``.
    """

    @abstractmethod
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic],
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition samples into train and test indices.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples; only their number is used.
        y : NDArray[np.generic]
            The targets.
        groups : GroupArray | None
            The group identifier of each sample, with shape (n_samples,); required
            by strategies that keep groups together and ignored by the others.

        Returns
        -------
        tuple[DataSplit, ...]
            One split per partition.
        """
