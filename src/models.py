"""Causal uplift models (S/T/X/DR-Learners, Causal Forest, Multi-Treatment) and baseline."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 150,
    "max_depth": 4,
    "num_leaves": 15,
    "learning_rate": 0.05,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "verbose": -1,
}


def _is_binary(y: np.ndarray) -> bool:
    uniq = np.unique(y)
    return len(uniq) <= 2 and np.all(np.isin(uniq, [0, 1]))


def _make_outcome_estimator(
    binary: bool,
    random_state: int = 42,
    lgbm_params: dict[str, Any] | None = None,
) -> BaseEstimator:
    params = {**DEFAULT_LGBM_PARAMS, **(lgbm_params or {}), "random_state": random_state}
    if binary:
        return LGBMClassifier(**params)
    return LGBMRegressor(**params)


def _make_cate_regressor(
    random_state: int = 42,
    lgbm_params: dict[str, Any] | None = None,
) -> LGBMRegressor:
    params = {**DEFAULT_LGBM_PARAMS, **(lgbm_params or {}), "random_state": random_state}
    return LGBMRegressor(**params)


def _predict_expected(model: BaseEstimator, X: pd.DataFrame | np.ndarray, binary: bool) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if binary and hasattr(model, "predict_proba"):
            return model.predict_proba(X)[:, 1]
        return np.asarray(model.predict(X), dtype=float)


class ResponseBaseline:
    """Non-causal response model predicting P(Y=1 | X) without treatment awareness."""

    name = "ResponseBaseline"

    def __init__(self, random_state: int = 42, lgbm_params: dict[str, Any] | None = None) -> None:
        self.random_state = random_state
        self.lgbm_params = lgbm_params
        self.is_binary_: bool = True
        self.model_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, treatment: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> ResponseBaseline:
        del treatment  # Intentionally ignored: non-causal baseline
        y_arr = np.asarray(y, dtype=float)
        self.is_binary_ = _is_binary(y_arr)
        self.model_ = _make_outcome_estimator(self.is_binary_, self.random_state, self.lgbm_params)
        self.model_.fit(X, y_arr.astype(int) if self.is_binary_ else y_arr)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        """Return raw response probability/score for ranking comparison."""
        assert self.model_ is not None
        return _predict_expected(self.model_, X, self.is_binary_)


class SLearner:
    """Single-model meta-learner including treatment as a feature."""

    name = "SLearner"

    def __init__(self, random_state: int = 42, lgbm_params: dict[str, Any] | None = None) -> None:
        self.random_state = random_state
        self.lgbm_params = lgbm_params
        self.is_binary_: bool = True
        self.model_: BaseEstimator | None = None

    @staticmethod
    def _augment(X: pd.DataFrame, treatment: np.ndarray) -> pd.DataFrame:
        X_aug = X.copy()
        X_aug["__treatment__"] = treatment.astype(float)
        return X_aug

    def fit(self, X: pd.DataFrame, treatment: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> SLearner:
        y_arr = np.asarray(y, dtype=float)
        t_arr = np.asarray(treatment, dtype=int)
        self.is_binary_ = _is_binary(y_arr)
        self.model_ = _make_outcome_estimator(self.is_binary_, self.random_state, self.lgbm_params)
        X_aug = self._augment(X, t_arr)
        self.model_.fit(X_aug, y_arr.astype(int) if self.is_binary_ else y_arr)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        X_t1 = self._augment(X, np.ones(len(X), dtype=int))
        X_t0 = self._augment(X, np.zeros(len(X), dtype=int))
        mu1 = _predict_expected(self.model_, X_t1, self.is_binary_)
        mu0 = _predict_expected(self.model_, X_t0, self.is_binary_)
        return mu1 - mu0


class TLearner:
    """Two-model meta-learner fitting separate outcome models for treated and control."""

    name = "TLearner"

    def __init__(self, random_state: int = 42, lgbm_params: dict[str, Any] | None = None) -> None:
        self.random_state = random_state
        self.lgbm_params = lgbm_params
        self.is_binary_: bool = True
        self.model_t0_: BaseEstimator | None = None
        self.model_t1_: BaseEstimator | None = None

    def fit(self, X: pd.DataFrame, treatment: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> TLearner:
        y_arr = np.asarray(y, dtype=float)
        t_arr = np.asarray(treatment, dtype=int)
        self.is_binary_ = _is_binary(y_arr)
        target = y_arr.astype(int) if self.is_binary_ else y_arr

        self.model_t0_ = _make_outcome_estimator(self.is_binary_, self.random_state, self.lgbm_params)
        self.model_t1_ = _make_outcome_estimator(self.is_binary_, self.random_state + 1, self.lgbm_params)

        self.model_t0_.fit(X.iloc[t_arr == 0], target[t_arr == 0])
        self.model_t1_.fit(X.iloc[t_arr == 1], target[t_arr == 1])
        return self

    def predict_baseline(self, X: pd.DataFrame) -> np.ndarray:
        """Predict baseline control response E[Y | X, T=0]."""
        assert self.model_t0_ is not None
        return _predict_expected(self.model_t0_, X, self.is_binary_)

    def predict_treated(self, X: pd.DataFrame) -> np.ndarray:
        """Predict treated response E[Y | X, T=1]."""
        assert self.model_t1_ is not None
        return _predict_expected(self.model_t1_, X, self.is_binary_)

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_treated(X) - self.predict_baseline(X)


class XLearner:
    """Kunzel et al. (2019) X-Learner with imputed treatment effects and propensity weighting."""

    name = "XLearner"

    def __init__(self, random_state: int = 42, lgbm_params: dict[str, Any] | None = None) -> None:
        self.random_state = random_state
        self.lgbm_params = lgbm_params
        self.is_binary_: bool = True
        self.mu0_: BaseEstimator | None = None
        self.mu1_: BaseEstimator | None = None
        self.tau0_: LGBMRegressor | None = None
        self.tau1_: LGBMRegressor | None = None
        self.propensity_: LogisticRegression | None = None

    def fit(self, X: pd.DataFrame, treatment: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> XLearner:
        y_arr = np.asarray(y, dtype=float)
        t_arr = np.asarray(treatment, dtype=int)
        self.is_binary_ = _is_binary(y_arr)
        target = y_arr.astype(int) if self.is_binary_ else y_arr

        idx0 = t_arr == 0
        idx1 = t_arr == 1

        self.mu0_ = _make_outcome_estimator(self.is_binary_, self.random_state, self.lgbm_params)
        self.mu1_ = _make_outcome_estimator(self.is_binary_, self.random_state + 1, self.lgbm_params)
        self.mu0_.fit(X.iloc[idx0], target[idx0])
        self.mu1_.fit(X.iloc[idx1], target[idx1])

        d1 = y_arr[idx1] - _predict_expected(self.mu0_, X.iloc[idx1], self.is_binary_)
        d0 = _predict_expected(self.mu1_, X.iloc[idx0], self.is_binary_) - y_arr[idx0]

        self.tau1_ = _make_cate_regressor(self.random_state + 2, self.lgbm_params)
        self.tau0_ = _make_cate_regressor(self.random_state + 3, self.lgbm_params)
        self.tau1_.fit(X.iloc[idx1], d1)
        self.tau0_.fit(X.iloc[idx0], d0)

        self.propensity_ = LogisticRegression(max_iter=1000, random_state=self.random_state)
        self.propensity_.fit(X, t_arr)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        assert self.tau0_ is not None and self.tau1_ is not None and self.propensity_ is not None
        e = np.clip(self.propensity_.predict_proba(X)[:, 1], 0.05, 0.95)
        t0_hat = _predict_expected(self.tau0_, X, binary=False)
        t1_hat = _predict_expected(self.tau1_, X, binary=False)
        return e * t0_hat + (1.0 - e) * t1_hat


class DRLearner:
    """5-fold cross-fitted Doubly Robust Learner with a LightGBM final CATE regressor."""

    name = "DRLearner"

    def __init__(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        lgbm_params: dict[str, Any] | None = None,
    ) -> None:
        self.n_splits = n_splits
        self.random_state = random_state
        self.lgbm_params = lgbm_params
        self.is_binary_: bool = True
        self.cate_model_: LGBMRegressor | None = None

    def fit(self, X: pd.DataFrame, treatment: np.ndarray | pd.Series, y: np.ndarray | pd.Series) -> DRLearner:
        y_arr = np.asarray(y, dtype=float)
        t_arr = np.asarray(treatment, dtype=int)
        self.is_binary_ = _is_binary(y_arr)
        target = y_arr.astype(int) if self.is_binary_ else y_arr

        if self.is_binary_:
            strat = t_arr.astype(str) + "_" + target.astype(str)
            splitter = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            splits = splitter.split(X, strat)
        else:
            splitter = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            splits = splitter.split(X)

        mu0_oof = np.zeros(len(X), dtype=float)
        mu1_oof = np.zeros(len(X), dtype=float)
        e_oof = np.zeros(len(X), dtype=float)

        for fold_idx, (tr_idx, val_idx) in enumerate(splits):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            t_tr = t_arr[tr_idx]
            y_tr = target[tr_idx]

            m0 = _make_outcome_estimator(self.is_binary_, self.random_state + fold_idx * 3, self.lgbm_params)
            m1 = _make_outcome_estimator(self.is_binary_, self.random_state + fold_idx * 3 + 1, self.lgbm_params)
            prop = LogisticRegression(max_iter=1000, random_state=self.random_state)

            m0.fit(X_tr.iloc[t_tr == 0], y_tr[t_tr == 0])
            m1.fit(X_tr.iloc[t_tr == 1], y_tr[t_tr == 1])
            prop.fit(X_tr, t_tr)

            mu0_oof[val_idx] = _predict_expected(m0, X_val, self.is_binary_)
            mu1_oof[val_idx] = _predict_expected(m1, X_val, self.is_binary_)
            e_oof[val_idx] = np.clip(prop.predict_proba(X_val)[:, 1], 0.05, 0.95)

        pseudo_outcome = (
            (mu1_oof - mu0_oof)
            + (t_arr / e_oof) * (y_arr - mu1_oof)
            - ((1.0 - t_arr) / (1.0 - e_oof)) * (y_arr - mu0_oof)
        )

        self.cate_model_ = _make_cate_regressor(self.random_state + 99, self.lgbm_params)
        self.cate_model_.fit(X, pseudo_outcome)
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        assert self.cate_model_ is not None
        return _predict_expected(self.cate_model_, X, binary=False)


class CausalForestWrapper:
    """Wrapper around EconML CausalForestDML for heterogeneous treatment effects & CIs."""

    name = "CausalForestDML"

    def __init__(self, random_state: int = 42, n_estimators: int = 200, min_samples_leaf: int = 50) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.forest_: Any = None

    def fit(
        self,
        X: pd.DataFrame,
        treatment: np.ndarray | pd.Series,
        y: np.ndarray | pd.Series,
    ) -> CausalForestWrapper:
        from econml.dml import CausalForestDML

        y_arr = np.asarray(y, dtype=float)
        t_arr = np.asarray(treatment, dtype=int)

        model_y = LGBMRegressor(
            n_estimators=120,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        model_t = LogisticRegression(max_iter=1000, random_state=self.random_state)

        self.forest_ = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_treatment=True,
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            cv=3,
            random_state=self.random_state,
            n_jobs=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.forest_.fit(Y=y_arr, T=t_arr, X=X.to_numpy(dtype=float))
        return self

    def predict_cate(self, X: pd.DataFrame) -> np.ndarray:
        assert self.forest_ is not None
        return np.asarray(self.forest_.effect(X.to_numpy(dtype=float)), dtype=float).ravel()

    def predict_interval(self, X: pd.DataFrame, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        assert self.forest_ is not None
        low, high = self.forest_.effect_interval(X.to_numpy(dtype=float), alpha=alpha)
        return np.asarray(low, dtype=float).ravel(), np.asarray(high, dtype=float).ravel()


class MultiTreatmentRecommender:
    """Recommends between Mens E-Mail, Womens E-Mail, and No E-Mail via pairwise DR-Learners."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.mens_model_ = DRLearner(random_state=random_state)
        self.womens_model_ = DRLearner(random_state=random_state + 200)

    def fit(
        self,
        X: pd.DataFrame,
        treatment_arm: pd.Series | np.ndarray,
        y: pd.Series | np.ndarray,
    ) -> MultiTreatmentRecommender:
        arm_arr = np.asarray(treatment_arm, dtype=str)
        y_arr = np.asarray(y, dtype=float)

        mens_mask = np.isin(arm_arr, ["mens_email", "control"])
        t_mens = (arm_arr[mens_mask] == "mens_email").astype(int)
        self.mens_model_.fit(X.iloc[mens_mask], t_mens, y_arr[mens_mask])

        womens_mask = np.isin(arm_arr, ["womens_email", "control"])
        t_womens = (arm_arr[womens_mask] == "womens_email").astype(int)
        self.womens_model_.fit(X.iloc[womens_mask], t_womens, y_arr[womens_mask])
        return self

    def predict_arm_cates(
        self,
        X: pd.DataFrame,
        min_uplift_threshold: float = 0.0,
    ) -> pd.DataFrame:
        cate_mens = self.mens_model_.predict_cate(X)
        cate_womens = self.womens_model_.predict_cate(X)
        best_cate = np.maximum(cate_mens, cate_womens)

        recommended = np.where(
            best_cate <= min_uplift_threshold,
            "control",
            np.where(cate_mens >= cate_womens, "mens_email", "womens_email"),
        )
        return pd.DataFrame(
            {
                "cate_mens": cate_mens,
                "cate_womens": cate_womens,
                "best_cate": best_cate,
                "recommended_arm": recommended,
            },
            index=X.index,
        )
