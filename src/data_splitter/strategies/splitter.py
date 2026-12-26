"""DatasetSplitter, base class for strategies that partition samples into train and test indices."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from ..splits import DataSplit
from ..types import GroupArray
from .method import SplitterMethod


class DatasetSplitter(ABC):
    """
    Base class for strategies that partition samples into train and test indices.

    Code that always has labels depends on this class. Strategies that do not need
    labels derive from LabelFreeSplitter instead, which also accepts unlabeled data.
    A strategy holds only its settings; the samples, labels, and group identifiers
    of a dataset are passed to ``split``.

    A concrete strategy names its method in the class statement, such as
    ``class KFoldSplitter(LabelFreeSplitter, method=SplitterMethod.K_FOLD)``, which
    registers it so that SplitterConfig can build it from a config section.
    Strategies without a method, such as one-off subclasses, are not registered.

    Attributes
    ----------
    method : SplitterMethod
        The method of a registered strategy.
    """

    method: ClassVar[SplitterMethod]
    _types: ClassVar[dict[SplitterMethod, type[DatasetSplitter]]] = {}

    def __init_subclass__(cls, *, method: SplitterMethod | None = None) -> None:
        """Register a concrete strategy under its method."""
        super().__init_subclass__()
        if method is None:
            return
        if method in DatasetSplitter._types:
            raise TypeError(f"{method.value} already has a strategy")
        cls.method = method
        DatasetSplitter._types[method] = cls

    @staticmethod
    def type_of(method: SplitterMethod) -> type[DatasetSplitter]:
        """
        Get the strategy registered for a method.

        Parameters
        ----------
        method : SplitterMethod
            The method.

        Returns
        -------
        type[DatasetSplitter]
            The registered strategy.

        Raises
        ------
        KeyError
            If no strategy is registered for the method.
        """
        return DatasetSplitter._types[method]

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
