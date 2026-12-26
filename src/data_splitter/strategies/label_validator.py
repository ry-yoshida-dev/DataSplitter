"""LabelValidator, runtime checks of the class labels passed to a strategy."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..types import CountArray


class LabelValidator:
    """Runtime checks of the class labels passed to a strategy."""

    @staticmethod
    def require_samples_per_class(y: NDArray[np.generic], num_folds: int) -> None:
        """
        Check that every class has a sample for each test fold.

        Parameters
        ----------
        y : NDArray[np.generic]
            The class labels.
        num_folds : int
            The number of test folds each class must occur in.

        Raises
        ------
        ValueError
            If a class has fewer samples than folds.
        """
        labels: NDArray[np.generic]
        counts: CountArray
        labels, counts = np.unique(y, return_counts=True)
        rare_labels: NDArray[np.generic] = labels[counts < num_folds]
        if rare_labels.size > 0:
            raise ValueError(
                f"each class needs at least {num_folds} samples, but these have fewer: {rare_labels.tolist()}"
            )
