# data_splitter

## Overview

Strategies that partition samples into train and test indices, independent of what the samples are or how they are used afterwards.

## Components

| Component | Description |
|-----------|-------------|
| [types.py](./types.py) | Type aliases for group identifiers and class counts. |
| [splits/](./splits/README.md) | The read-only indices that strategies return. |
| [strategies/](./strategies/README.md) | The splitting strategies, their shared interface, and `SplitterConfig`. |
| [config/](./config/README.md) | YAML presets of every strategy at its defaults. |
| [validation_splitter.py](./validation_splitter.py) | `ValidationSplitter`, which combines two strategies into train/validation/test partitions. |
