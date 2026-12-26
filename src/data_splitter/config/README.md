# config

## Overview

YAML presets holding every setting at its default, split into the same families as [strategies/methods/](../strategies/methods/README.md) and named after the strategy's file. Each preset names the method and its parameters and builds `SplitterConfig`. `predefined_training_group` keeps the samples of a `train` group always in training, as in an official train/validation split. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [standard/](./standard) | `KFold`, `Holdout`, `RepeatedKFold`, `RepeatedHoldout`, `LeaveOneOut`, `LeavePOut` |
| [stratified/](./stratified) | `StratifiedKFold`, `StratifiedHoldout`, `RepeatedStratifiedKFold`, `StratifiedGroupKFold` |
| [grouped/](./grouped) | `GroupKFold`, `LeaveOneGroupOut`, `LeavePGroupsOut`, `RepeatedGroupHoldout`, `Predefined` with and without a training group |
| [temporal/](./temporal) | `TimeSeries`, `PurgedKFold`, `GroupTimeSeries` |
| [composite/](./composite) | `OneClass` |

## Examples

```yaml
splitter:
  method: StratifiedKFold
  parameters:
    n_splits: 3
```

```python
config = DictConfigHandler(cfg).build_dataclass(SplitterConfig, "splitter")
splits = config.build_splitter().split(X, y)
```
