# splits

## Overview

Read-only sample indices of one partition, as returned by the strategies.

## Components

| Component | Description |
|-----------|-------------|
| [data_split.py](./data_split.py) | `DataSplit`, the indices of one train/test partition. |
| [validated_split.py](./validated_split.py) | `ValidatedSplit`, the indices of one train/validation/test partition. |
| [index_validator.py](./index_validator.py) | `IndexValidator`, runtime checks of sample indices. |
