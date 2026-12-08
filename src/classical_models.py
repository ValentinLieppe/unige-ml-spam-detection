"""Classical Machine Learning Classifiers on TF-IDF Representations.

Trains and evaluates the three classical supervised learning families explored in
the project via 3-fold `GridSearchCV` optimizing the spam-class F1-score:
- Random Forest (`RandomForestClassifier`)
- Radial Basis Function Support Vector Machine (`SVC`)
- k-Nearest Neighbors (`KNeighborsClassifier` with Cosine and Euclidean metrics)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Test-set evaluation metrics and best cross-validated hyperparameters."""

    name: str
    best_params: dict[str, Any]
    cv_best_f1: float
    accuracy: float
    ham_precision: float
    ham_recall: float
    ham_f1: float
    spam_precision: float
    spam_recall: float
    spam_f1: float
    confusion_mat: np.ndarray


def _evaluate_predictions(
    name: str,
    best_params: dict[str, Any],
    cv_best_f1: float,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> ModelEvaluationResult:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return ModelEvaluationResult(
        name=name,
        best_params=best_params,
        cv_best_f1=float(cv_best_f1),
        accuracy=acc,
        ham_precision=float(prec[0]),
        ham_recall=float(rec[0]),
        ham_f1=float(f1[0]),
        spam_precision=float(prec[1]),
        spam_recall=float(rec[1]),
        spam_f1=float(f1[1]),
        confusion_mat=cm,
    )


def train_and_evaluate_classical_models(
    X_train: Any,
    X_test: Any,
    y_train: np.ndarray,
    y_test: np.ndarray,
    fast_svc_grid: bool = False,
    random_state: int = 42,
) -> list[ModelEvaluationResult]:
    """Run 3-fold GridSearchCV (F1 scoring) for Random Forest, RBF-SVC, and k-NN."""
    c_grid = np.array([0.1, 1.0, 10.0, 100.0]) if fast_svc_grid else np.logspace(-4, 3, 9)
    gamma_grid = np.array([0.01, 0.1, 1.0]) if fast_svc_grid else np.logspace(-4, 3, 9)

    model_specs: list[tuple[str, Any, dict[str, Any]]] = [
        (
            "Random Forest",
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {"n_estimators": [200, 300], "max_features": ["sqrt"]},
        ),
        (
            "SVC (RBF Kernel)",
            SVC(random_state=random_state),
            {"C": c_grid, "kernel": ["rbf"], "gamma": gamma_grid},
        ),
        (
            "k-NN (Cosine Distance)",
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [1, 3, 5, 7, 9], "metric": ["cosine"]},
        ),
        (
            "k-NN (Euclidean Distance)",
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [1, 3, 5, 7, 9], "metric": ["euclidean"]},
        ),
    ]

    results: list[ModelEvaluationResult] = []
    for name, estimator, param_grid in model_specs:
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=3,
            scoring="f1",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        y_pred = search.best_estimator_.predict(X_test)
        results.append(
            _evaluate_predictions(
                name=name,
                best_params=search.best_params_,
                cv_best_f1=search.best_score_,
                y_true=y_test,
                y_pred=y_pred,
            )
        )
    return results
