# stratified

## Overview

Strategies that preserve class proportions in every partition, so they need labels.

## Components

| Component | Description |
|-----------|-------------|
| [k_fold.py](./k_fold.py) | `StratifiedKFoldSplitter`, which preserves class proportions in each fold. |
| [holdout.py](./holdout.py) | `StratifiedHoldoutSplitter`, a single partition preserving class proportions. |
| [repeated_k_fold.py](./repeated_k_fold.py) | `RepeatedStratifiedKFoldSplitter`, stratified k-fold repeated with new shuffles. |
| [group_k_fold.py](./group_k_fold.py) | `StratifiedGroupKFoldSplitter`, stratified folds that keep each group on one side. |
