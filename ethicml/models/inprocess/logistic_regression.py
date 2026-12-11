"""Wrapper around Sci-Kit Learn Logistic Regression."""
from dataclasses import dataclass
from typing import ClassVar, TypeVar, Union
from typing_extensions import Self, override

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier

from ethicml.models.inprocess.in_algorithm import InAlgorithmDC
from ethicml.utility import DataTuple, Prediction, SoftPrediction, TestTuple

__all__ = ["LR", "LRCV"]

_M = TypeVar("_M", LogisticRegression, LogisticRegressionCV)


def _fit_one_vs_rest(clf: _M, x: pd.DataFrame, y: np.ndarray) -> Union[_M, OneVsRestClassifier]:
    """Fit the classifier, using one-vs-rest if there are more than two classes.

    The liblinear solver only supports binary classification. Before scikit-learn 1.8,
    ``multi_class="auto"`` made it fit one-vs-rest automatically; now it has to be done explicitly.
    """
    if len(np.unique(y)) > 2:
        return OneVsRestClassifier(clf).fit(x, y)
    return clf.fit(x, y)


def _chosen_c(clf: Union[LogisticRegressionCV, OneVsRestClassifier]) -> float:
    """Return the regularization parameter chosen by cross-validation (for the first class)."""
    if isinstance(clf, OneVsRestClassifier):
        clf = clf.estimators_[0]
    # `C_` is an array with one entry per class before scikit-learn 1.10 and a scalar afterwards.
    return float(np.ravel(clf.C_)[0])


@dataclass
class LR(InAlgorithmDC):
    """Logistic regression with hard predictions.

    This is a wrapper around Sci-Kit Learn's LogisticRegression.
    See `the sklearn documentation <https://scikit-learn.org/stable/modules/generated/
    sklearn.linear_model.LogisticRegression.html>`_ for details.

    :param C: The regularization parameter.
    """

    is_fairness_algo: ClassVar[bool] = False
    C: float = 1.0  # default of LogisticRegression; scikit-learn >=1.10 reports "deprecated"

    @property
    @override
    def name(self) -> str:
        return f"Logistic Regression (C={self.C})"

    @override
    def fit(self, train: DataTuple, seed: int = 888) -> Self:
        random_state = np.random.RandomState(seed=seed)
        clf = LogisticRegression(solver="liblinear", random_state=random_state, C=self.C)
        self.clf = _fit_one_vs_rest(clf, train.x, train.y.to_numpy().ravel())
        return self

    @override
    def predict(self, test: TestTuple) -> Prediction:
        return Prediction(hard=pd.Series(self.clf.predict(test.x)))

    @override
    def run(self, train: DataTuple, test: TestTuple, seed: int = 888) -> SoftPrediction:
        random_state = np.random.RandomState(seed=seed)
        clf = LogisticRegression(solver="liblinear", random_state=random_state, C=self.C)
        clf = _fit_one_vs_rest(clf, train.x, train.y.to_numpy().ravel())
        return SoftPrediction(
            soft=clf.predict_proba(test.x.to_numpy()),
            info=self.hyperparameters,
        )


@dataclass
class LRCV(InAlgorithmDC):
    """Kind of a cheap hack for now, but gives a proper cross-valudeted LR.

    :param n_splits: The number of splits for the cross-validation.
    """

    is_fairness_algo: ClassVar[bool] = False
    n_splits: int = 3

    @property
    @override
    def name(self) -> str:
        return "LRCV"

    @override
    def fit(self, train: DataTuple, seed: int = 888) -> Self:
        random_state = np.random.RandomState(seed=seed)
        folder = KFold(n_splits=self.n_splits, shuffle=True, random_state=random_state)
        clf = LogisticRegressionCV(
            cv=folder, n_jobs=-1, random_state=random_state, solver="liblinear"
        )
        self.clf = _fit_one_vs_rest(clf, train.x, train.y.to_numpy().ravel())
        return self

    @override
    def predict(self, test: TestTuple) -> Prediction:
        params = self.hyperparameters
        params["C"] = _chosen_c(self.clf)
        return SoftPrediction(
            soft=self.clf.predict_proba(test.x.to_numpy()),
            info=params,
        )

    @override
    def run(self, train: DataTuple, test: TestTuple, seed: int = 888) -> Prediction:
        random_state = np.random.RandomState(seed=seed)
        folder = KFold(n_splits=self.n_splits, shuffle=True, random_state=random_state)
        clf = LogisticRegressionCV(
            cv=folder, n_jobs=-1, random_state=random_state, solver="liblinear"
        )
        clf = _fit_one_vs_rest(clf, train.x, train.y.to_numpy().ravel())
        params = self.hyperparameters
        params["C"] = _chosen_c(clf)
        return SoftPrediction(
            soft=clf.predict_proba(test.x.to_numpy()),
            info=params,
        )
