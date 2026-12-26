"""SplitterConfig, a splitting strategy and its settings from a config section."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import override

from dataclass_initializer import DataclassInitializer

from .method import SplitterMethod
from .splitter import DatasetSplitter


@dataclass(frozen=True, eq=False)
class SplitterConfig:
    """
    A splitting strategy and its settings, as written in a config section.

    Builds from a section such as ``{method: StratifiedKFold, parameters: {n_splits: 3}}``
    through DataclassInitializer or DictConfigHandler. The settings are validated
    on construction, and two configs are equal when they build equal strategies.

    Attributes
    ----------
    method : SplitterMethod
        The strategy, written by value.
    parameters : dict[str, object | None]
        Fields of the strategy's dataclass; missing fields take their defaults.
    """

    method: SplitterMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the settings."""
        _ = self.build_splitter()

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the strategies the configs build."""
        if not isinstance(other, SplitterConfig):
            return NotImplemented
        return self.build_splitter() == other.build_splitter()

    @staticmethod
    def from_splitter(splitter: DatasetSplitter) -> SplitterConfig:
        """
        Describe a registered strategy as a config, for code that builds one directly.

        Parameters
        ----------
        splitter : DatasetSplitter
            The strategy, an instance of a dataclass registered with a method.

        Returns
        -------
        SplitterConfig
            The config that builds an equal strategy.

        Raises
        ------
        TypeError
            If the strategy is not a dataclass registered with a method.
        """
        method: SplitterMethod | None = getattr(type(splitter), "method", None)
        is_registered: bool = method is not None and DatasetSplitter.type_of(
            method
        ) is type(splitter)
        if method is None or not is_registered or not is_dataclass(splitter):
            raise TypeError(
                f"{type(splitter).__name__} is not a strategy registered with a method"
            )
        return SplitterConfig(
            method,
            {
                splitter_field.name: getattr(splitter, splitter_field.name)
                for splitter_field in fields(splitter)
                if splitter_field.init
            },
        )

    def build_splitter(self) -> DatasetSplitter:
        """
        Build the strategy.

        Returns
        -------
        DatasetSplitter
            The strategy.
        """
        return DataclassInitializer.build(
            DatasetSplitter.type_of(self.method), self.parameters
        )
