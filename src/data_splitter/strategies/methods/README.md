# methods

## Overview

Concrete `DatasetSplitter` strategies, one folder per family of how samples relate.

## Components

| Component | Description |
|-----------|-------------|
| [standard/](./standard/README.md) | Strategies for independent samples. |
| [stratified/](./stratified/README.md) | Strategies that preserve class proportions and therefore need labels. |
| [grouped/](./grouped/README.md) | Strategies that keep each group of correlated samples on one side. |
| [temporal/](./temporal/README.md) | Strategies for samples in temporal order. |
| [composite/](./composite/README.md) | Strategies that adjust the partitions of another strategy. |
