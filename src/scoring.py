"""Shared Stage-1 and Stage-2 scoring models for dev training and pool inference."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


STAGE1_TABULAR_KEYS = [
    "sub_small_count",
    "sub_small_max_conf",
    "sub_small_sum_conf",
    "sub_near_small_max_conf",
    "base_small_count",
    "base_person_count",
    "img_area_log",
]

SAHI_FEATURE_KEYS = [
    "sahi_unmatched_small_count",
    "sahi_unmatched_small_count_025",
    "sahi_unmatched_small_max_conf",
    "sahi_unmatched_small_sum_conf",
    "sahi_unmatched_near_small_max_conf",
    "sahi_total_small_count",
    "sahi_total_small_conf_025",
]


def fit_clip_branch(
    X_train: np.ndarray, y_train: np.ndarray
) -> Tuple[PCA, StandardScaler, LogisticRegression]:
    n_comp = min(64, X_train.shape[1], max(2, X_train.shape[0] - 1))
    pca = PCA(n_components=n_comp, random_state=42)
    Z_train = pca.fit_transform(X_train)
    scaler = StandardScaler()
    Z_train_s = scaler.fit_transform(Z_train)
    clf = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(Z_train_s, y_train)
    return pca, scaler, clf


def score_clip_branch(
    models: Tuple[PCA, StandardScaler, LogisticRegression], X: np.ndarray
) -> np.ndarray:
    pca, scaler, clf = models
    Z = scaler.transform(pca.transform(X))
    return clf.decision_function(Z)


def fit_tabular_branch(
    X_train: np.ndarray, y_train: np.ndarray
) -> Tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train)
    clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(Xs, y_train)
    return scaler, clf


def score_tabular_branch(
    models: Tuple[StandardScaler, LogisticRegression], X: np.ndarray
) -> np.ndarray:
    scaler, clf = models
    return clf.decision_function(scaler.transform(X))


def score_stage1(
    scorer_bundle: dict, X_clip: np.ndarray, X_tab: np.ndarray
) -> np.ndarray:
    """Compute Stage-1 composite logit scores from CLIP + detector sub-threshold features."""
    s_clip = score_clip_branch(scorer_bundle["clip_final"], X_clip)
    s_tab = score_tabular_branch(scorer_bundle["tab_final"], X_tab)
    return score_tabular_branch(scorer_bundle["s1_final"], np.column_stack([s_clip, s_tab]))


def score_stage2(
    scorer_bundle: dict, stage1_scores: np.ndarray, X_sahi: np.ndarray
) -> np.ndarray:
    """Compute Stage-2 reranking logit scores from Stage-1 logit + SAHI features."""
    return score_tabular_branch(scorer_bundle["s2_final"], np.column_stack([stage1_scores, X_sahi]))
