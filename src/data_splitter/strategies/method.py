"""SplitterMethod, the name of each splitting strategy in a config section."""

from enum import Enum


class SplitterMethod(Enum):
    """
    Splitting strategy, written by value in a config section.

    Attributes
    ----------
    K_FOLD
        K-fold cross-validation.
    HOLDOUT
        Single random train/test partition.
    REPEATED_K_FOLD
        K-fold cross-validation repeated with new shuffles.
    REPEATED_HOLDOUT
        Independently drawn random partitions.
    LEAVE_ONE_OUT
        Cross-validation that tests on each sample in turn.
    LEAVE_P_OUT
        Cross-validation that tests on every combination of samples.
    STRATIFIED_K_FOLD
        K-fold cross-validation that preserves class proportions.
    STRATIFIED_HOLDOUT
        Single partition that preserves class proportions.
    REPEATED_STRATIFIED_K_FOLD
        Stratified k-fold repeated with new shuffles.
    STRATIFIED_GROUP_K_FOLD
        Stratified k-fold that keeps each group on one side.
    GROUP_K_FOLD
        K-fold over groups.
    LEAVE_ONE_GROUP_OUT
        Cross-validation that tests on each group in turn.
    LEAVE_P_GROUPS_OUT
        Cross-validation that tests on every combination of groups.
    REPEATED_GROUP_HOLDOUT
        Random partitions of groups.
    PREDEFINED
        Partitions fixed in advance by each sample's group.
    TIME_SERIES
        Forward-chaining folds over ordered samples.
    PURGED_K_FOLD
        Ordered folds that remove training samples next to the test fold.
    GROUP_TIME_SERIES
        Forward-chaining folds over consecutive groups.
    ONE_CLASS
        Another strategy's partitions with one class kept in training.
    """

    K_FOLD = "KFold"
    HOLDOUT = "Holdout"
    REPEATED_K_FOLD = "RepeatedKFold"
    REPEATED_HOLDOUT = "RepeatedHoldout"
    LEAVE_ONE_OUT = "LeaveOneOut"
    LEAVE_P_OUT = "LeavePOut"
    STRATIFIED_K_FOLD = "StratifiedKFold"
    STRATIFIED_HOLDOUT = "StratifiedHoldout"
    REPEATED_STRATIFIED_K_FOLD = "RepeatedStratifiedKFold"
    STRATIFIED_GROUP_K_FOLD = "StratifiedGroupKFold"
    GROUP_K_FOLD = "GroupKFold"
    LEAVE_ONE_GROUP_OUT = "LeaveOneGroupOut"
    LEAVE_P_GROUPS_OUT = "LeavePGroupsOut"
    REPEATED_GROUP_HOLDOUT = "RepeatedGroupHoldout"
    PREDEFINED = "Predefined"
    TIME_SERIES = "TimeSeries"
    PURGED_K_FOLD = "PurgedKFold"
    GROUP_TIME_SERIES = "GroupTimeSeries"
    ONE_CLASS = "OneClass"
