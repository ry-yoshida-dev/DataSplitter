from __future__ import annotations

import unittest
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable

import numpy as np
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from data_splitter import (
    DatasetSplitter,
    KFoldSplitter,
    OneClassSplitter,
    PredefinedSplitter,
    SplitterConfig,
    SplitterMethod,
    StratifiedKFoldSplitter,
    ValidationSplitter,
)
from tests.data import linear_data

_CONFIG: Traversable = files("data_splitter") / "config"


def _handler(text: str) -> DictConfigHandler:
    cfg = OmegaConf.create({"splitter": OmegaConf.create(text)})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def _presets() -> dict[str, Traversable]:
    presets: dict[str, Traversable] = {}
    for family in _CONFIG.iterdir():
        if not family.is_dir():
            continue
        for entry in family.iterdir():
            if entry.name.endswith(".yaml"):
                presets[f"{family.name}/{entry.name.removesuffix('.yaml')}"] = entry
    return presets


def _preset_name(method: SplitterMethod) -> str:
    """Name the preset after the module of the strategy, such as ``stratified/k_fold``."""
    module: list[str] = DatasetSplitter.type_of(method).__module__.split(".")
    return f"{module[-2]}/{module[-1]}"


class TestConfigPresets(unittest.TestCase):
    def test_every_method_has_a_preset_of_its_defaults(self) -> None:
        presets = _presets()
        for method in SplitterMethod:
            with self.subTest(method=method.value):
                preset = presets[_preset_name(method)]
                config = _handler(preset.read_text()).build_dataclass(
                    SplitterConfig, "splitter"
                )
                self.assertIs(config.method, method)
                self.assertEqual(config, SplitterConfig(method))
                self.assertEqual(
                    config.build_splitter(), DatasetSplitter.type_of(method)()
                )

    def test_every_preset_builds_the_strategy_of_its_folder(self) -> None:
        for name, preset in _presets().items():
            with self.subTest(preset=name):
                config = _handler(preset.read_text()).build_dataclass(
                    SplitterConfig, "splitter"
                )
                self.assertTrue(name.startswith(_preset_name(config.method)))

    def test_training_group_preset_keeps_its_group_in_training(self) -> None:
        preset = _presets()["grouped/predefined_training_group"]
        splitter = (
            _handler(preset.read_text())
            .build_dataclass(SplitterConfig, "splitter")
            .build_splitter()
        )
        self.assertEqual(splitter, PredefinedSplitter(training_group="train"))


class TestSplitterConfig(unittest.TestCase):
    def test_builds_the_named_strategy_with_its_parameters(self) -> None:
        config = _handler(
            "{method: StratifiedKFold, parameters: {n_splits: 3}}"
        ).build_dataclass(SplitterConfig, "splitter")
        self.assertEqual(config.build_splitter(), StratifiedKFoldSplitter(n_splits=3))

    def test_missing_parameters_take_defaults(self) -> None:
        config = _handler("{method: KFold}").build_dataclass(SplitterConfig, "splitter")
        self.assertEqual(config.build_splitter(), KFoldSplitter())

    def test_invalid_parameters_raise_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            _ = SplitterConfig(SplitterMethod.K_FOLD, {"n_splits": 1})
        with self.assertRaises(ValueError):
            _ = SplitterConfig(SplitterMethod.K_FOLD, {"n_groups": 2})
        with self.assertRaises(ValueError):
            _ = SplitterConfig(SplitterMethod.HOLDOUT, {"test_fraction": 1})

    def test_unknown_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            _ = _handler("{method: Bootstrap}").build_dataclass(
                SplitterConfig, "splitter"
            )

    def test_equality_compares_built_strategies(self) -> None:
        self.assertEqual(
            SplitterConfig(SplitterMethod.K_FOLD),
            SplitterConfig(SplitterMethod.K_FOLD, {"n_splits": 5}),
        )
        self.assertNotEqual(
            SplitterConfig(SplitterMethod.K_FOLD),
            SplitterConfig(SplitterMethod.K_FOLD, {"n_splits": 3}),
        )

    def test_nested_strategy_builds_from_a_section(self) -> None:
        splitter = _handler(
            "{method: OneClass, parameters: {base: {method: KFold, parameters: {n_splits: 3}}, training_label: 0}}"
        ).build_dataclass(SplitterConfig, "splitter")
        self.assertEqual(
            splitter.build_splitter(),
            OneClassSplitter(
                base=SplitterConfig(SplitterMethod.K_FOLD, {"n_splits": 3}),
                training_label=0,
            ),
        )

    def test_from_splitter_describes_a_registered_strategy(self) -> None:
        splitter = OneClassSplitter(
            base=SplitterConfig.from_splitter(KFoldSplitter(n_splits=3)),
            training_label="normal",
        )
        config = SplitterConfig.from_splitter(splitter)
        self.assertIs(config.method, SplitterMethod.ONE_CLASS)
        self.assertEqual(config.build_splitter(), splitter)

    def test_from_splitter_rejects_unregistered_strategies(self) -> None:
        @dataclass(frozen=True)
        class _Unregistered(KFoldSplitter):
            pass

        with self.assertRaises(TypeError):
            _ = SplitterConfig.from_splitter(_Unregistered())

    def test_a_method_registers_only_one_strategy(self) -> None:
        with self.assertRaises(TypeError):

            @dataclass(frozen=True)
            class _Duplicate(KFoldSplitter, method=SplitterMethod.K_FOLD):
                pass


class TestValidationSplitterConfig(unittest.TestCase):
    def test_builds_from_a_section(self) -> None:
        splitter = DataclassInitializer.build(
            ValidationSplitter,
            {
                "outer": {"method": "GroupKFold", "parameters": {"n_splits": 3}},
                "inner": {"method": "Holdout"},
            },
        )
        X, _ = linear_data(num_samples=60)
        groups = np.arange(60) % 6
        self.assertEqual(len(splitter.split(X, groups=groups)), 3)


if __name__ == "__main__":
    _ = unittest.main()
