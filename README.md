# DataSplitter

## Overview

DataSplitter (`data_splitter`) partitions samples into train and test indices. Every strategy is a validated, frozen dataclass of its settings whose `split(X, y, groups)` returns one read-only `DataSplit` per partition. Only indices are returned, so samples can be anything indexable by them.

| How samples relate | Family | Strategies |
| --- | --- | --- |
| Independent, or very few | [standard](src/data_splitter/strategies/methods/standard/README.md) | `KFoldSplitter`, `HoldoutSplitter`, `RepeatedKFoldSplitter`, `RepeatedHoldoutSplitter`, `LeaveOneOutSplitter`, `LeavePOutSplitter` |
| Imbalanced classes | [stratified](src/data_splitter/strategies/methods/stratified/README.md) | `StratifiedKFoldSplitter`, `StratifiedHoldoutSplitter`, `RepeatedStratifiedKFoldSplitter`, `StratifiedGroupKFoldSplitter` |
| Correlated within groups, or fixed in advance | [grouped](src/data_splitter/strategies/methods/grouped/README.md) | `GroupKFoldSplitter`, `LeaveOneGroupOutSplitter`, `LeavePGroupsOutSplitter`, `RepeatedGroupHoldoutSplitter`, `PredefinedSplitter` |
| Temporal | [temporal](src/data_splitter/strategies/methods/temporal/README.md) | `TimeSeriesSplitter`, `PurgedKFoldSplitter`, `GroupTimeSeriesSplitter` |
| One class in training | [composite](src/data_splitter/strategies/methods/composite/README.md) | `OneClassSplitter` around any strategy given as a `SplitterConfig` |

Group strategies receive each sample's group in `split(X, y, groups)`; `PredefinedSplitter` reads each sample's test fold from it.

## Installation

```bash
pip install .
```

## Usage

Labels are optional unless the strategy preserves class proportions:

```python
from data_splitter import KFoldSplitter, StratifiedKFoldSplitter

for split in KFoldSplitter(n_splits=5).split(X):
    X_train, X_test = X[split.train_indices], X[split.test_indices]

splits = StratifiedKFoldSplitter(n_splits=5).split(X, y)
```

Set test samples aside and tune on validation samples, once or in nested cross-validation:

```python
from data_splitter import SplitterConfig, SplitterMethod, ValidationSplitter

holdout = SplitterConfig(SplitterMethod.HOLDOUT)
once = ValidationSplitter(outer=holdout, inner=holdout).split(X)
nested = ValidationSplitter(
    outer=SplitterConfig(SplitterMethod.K_FOLD),
    inner=SplitterConfig(SplitterMethod.K_FOLD, {"n_splits": 3}),
).split(X)
for split in nested:
    X_validation = split.select_validation(X)
```

Keep correlated samples together, or respect temporal order:

```python
from data_splitter import GroupKFoldSplitter, TimeSeriesSplitter

by_subject = GroupKFoldSplitter().split(X, groups=subject_ids)
forward = TimeSeriesSplitter(n_splits=5, gap=1).split(X)
```

Choose the strategy in a Hydra config section; [src/data_splitter/config/](src/data_splitter/config/README.md) holds a preset of every strategy at its defaults:

```yaml
splitter:
  method: StratifiedKFold
  parameters:
    n_splits: 3
```

```python
from dictconfig_handler import DictConfigHandler

from data_splitter import SplitterConfig

splitter = (
    DictConfigHandler(cfg).build_dataclass(SplitterConfig, "splitter").build_splitter()
)
```

`SplitterConfig.from_splitter(StratifiedKFoldSplitter(n_splits=3))` describes a strategy built in code the same way.
