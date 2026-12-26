# temporal

## Overview

Strategies for samples in temporal order, which keep autocorrelated samples from leaking test information into training.

## Components

| Component | Description |
|-----------|-------------|
| [time_series.py](./time_series.py) | `TimeSeriesSplitter`, which always tests on later samples. |
| [purged_k_fold.py](./purged_k_fold.py) | `PurgedKFoldSplitter`, ordered folds that remove training samples next to the test fold. |
| [group_time_series.py](./group_time_series.py) | `GroupTimeSeriesSplitter`, forward chaining over consecutive groups. |
