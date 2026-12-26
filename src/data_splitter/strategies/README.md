# strategies

## Overview

The abstract splitting strategy and the concrete strategies grouped by how samples relate.

## Components

| Component | Description |
|-----------|-------------|
| [splitter.py](./splitter.py) | `DatasetSplitter`, the abstract strategy for labeled samples. |
| [label_free_splitter.py](./label_free_splitter.py) | `LabelFreeSplitter`, the abstract strategy that also accepts unlabeled samples. |
| [parameter_validator.py](./parameter_validator.py) | `ParameterValidator`, runtime checks for non-integer parameters. |
| [group_validator.py](./group_validator.py) | `GroupValidator`, runtime checks of the group identifiers passed to `split`. |
| [random_state.py](./random_state.py) | `DEFAULT_RANDOM_STATE`, the default seed of strategies. |
| [methods/](./methods/README.md) | Concrete strategies, one folder per family. |
