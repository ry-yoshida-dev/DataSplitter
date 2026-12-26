# standard

## Overview

Strategies for independent samples, which ignore labels.

## Components

| Component | Description |
|-----------|-------------|
| [k_fold.py](./k_fold.py) | `KFoldSplitter`, the common default. |
| [holdout.py](./holdout.py) | `HoldoutSplitter`, a single partition. |
| [repeated_k_fold.py](./repeated_k_fold.py) | `RepeatedKFoldSplitter`, k-fold repeated with new shuffles. |
| [repeated_holdout.py](./repeated_holdout.py) | `RepeatedHoldoutSplitter`, independently drawn random partitions. |
| [leave_one_out.py](./leave_one_out.py) | `LeaveOneOutSplitter`, which tests on each sample in turn. |
| [leave_p_out.py](./leave_p_out.py) | `LeavePOutSplitter`, which tests on every combination of samples. |
