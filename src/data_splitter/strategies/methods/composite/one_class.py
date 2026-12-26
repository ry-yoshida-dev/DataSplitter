"""OneClassSplitter, keeps only one class in training, for one-class and anomaly detection models."""

from dataclasses import dataclass, field
from typing import cast, override

import numpy as np
from array_type import BoolArray, IndexArray
from numpy.typing import NDArray

from ....splits import DataSplit
from ....types import GroupArray
from ...method import SplitterMethod
from ...splitter import DatasetSplitter
from ...splitter_config import SplitterConfig


@dataclass(frozen=True)
class OneClassSplitter(DatasetSplitter, method=SplitterMethod.ONE_CLASS):
    """
    Keeps only one class in training, for one-class and anomaly detection models.

    Test partitions stay untouched, so they still measure how well other classes
    are told apart.

    Attributes
    ----------
    base : SplitterConfig
        The strategy that makes the partitions; stratified k-fold by default, so
        that every test fold holds samples of each class.
    training_label : bool | int | str
        The class kept in training, such as the label of normal samples.
    """

    base: SplitterConfig = field(
        default_factory=lambda: SplitterConfig(SplitterMethod.STRATIFIED_K_FOLD)
    )
    training_label: bool | int | str = False

    @override
    def split(
        self,
        X: NDArray[np.generic],
        y: NDArray[np.generic],
        groups: GroupArray | None = None,
    ) -> tuple[DataSplit, ...]:
        """
        Partition samples, then remove other classes from training.

        Parameters
        ----------
        X : NDArray[np.generic]
            The samples; only their number is used.
        y : NDArray[np.generic]
            The class labels.
        groups : GroupArray | None
            The group identifier of each sample, passed on to the base strategy.

        Returns
        -------
        tuple[DataSplit, ...]
            One split per partition of the base strategy.

        Raises
        ------
        ValueError
            If a partition has no training samples of the class, or for the
            reasons of the base strategy.
        """
        is_kept: BoolArray = cast(BoolArray, y == self.training_label)
        splits: list[DataSplit] = []
        for split in self.base.build_splitter().split(X, y, groups):
            train_indices: IndexArray = split.train_indices[
                is_kept[split.train_indices]
            ]
            if train_indices.size == 0:
                raise ValueError(
                    f"a partition has no training samples of class {self.training_label!r}"
                )
            splits.append(
                DataSplit(train_indices=train_indices, test_indices=split.test_indices)
            )
        return tuple(splits)
