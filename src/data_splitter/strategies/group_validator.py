"""GroupValidator, runtime checks of the group identifiers passed to a strategy."""

from __future__ import annotations

import numpy as np

from ..types import GroupArray


class GroupValidator:
    """Runtime checks of the group identifiers passed to a strategy."""

    @staticmethod
    def require(
        groups: GroupArray | None, num_samples: int, strategy: str
    ) -> GroupArray:
        """
        Check that groups were given and hold one discrete identifier per sample.

        Parameters
        ----------
        groups : GroupArray | None
            The group identifier of each sample, or None if none were given.
        num_samples : int
            The number of samples being partitioned.
        strategy : str
            The name of the strategy, used in error messages.

        Returns
        -------
        GroupArray
            The group identifiers as an array.

        Raises
        ------
        ValueError
            If groups is None or does not have one entry per sample.
        TypeError
            If groups does not contain integer or string identifiers.
        """
        if groups is None:
            raise ValueError(f"groups is required by {strategy}")
        array: GroupArray = np.asarray(groups)
        is_discrete: bool = any(
            np.issubdtype(array.dtype, group_type)
            for group_type in (np.integer, np.str_)
        )
        if not is_discrete:
            raise TypeError(
                f"groups must contain integer or string identifiers, got dtype {array.dtype}"
            )
        if array.shape != (num_samples,):
            raise ValueError(
                f"groups must have shape ({num_samples},), got {array.shape}"
            )
        return array
