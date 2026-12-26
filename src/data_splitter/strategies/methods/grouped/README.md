# grouped

## Overview

Strategies that keep every group of correlated samples, such as the measurements of one subject, on one side of each partition.

## Components

| Component | Description |
|-----------|-------------|
| [k_fold.py](./k_fold.py) | `GroupKFoldSplitter`, k-fold over groups. |
| [leave_one_out.py](./leave_one_out.py) | `LeaveOneGroupOutSplitter`, which tests on each group in turn. |
| [leave_p_out.py](./leave_p_out.py) | `LeavePGroupsOutSplitter`, which tests on every combination of groups. |
| [repeated_holdout.py](./repeated_holdout.py) | `RepeatedGroupHoldoutSplitter`, random partitions of groups. |
| [predefined.py](./predefined.py) | `PredefinedSplitter`, partitions fixed in advance. |
