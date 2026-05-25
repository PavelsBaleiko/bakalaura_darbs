import json
import sys
import time
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

import wittgenstein as lw

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.20

CATEGORICAL_FEATURES = [
    "task_type", "selection_type", "field_type", "input_length",
    "device_type", "screen_size", "input_method", "available_space",
    "experience_level", "age_group", "accessibility_needs",
    "form_type", "fill_frequency", "field_importance",
]
NUMERIC_FEATURES = ["options_count"]
BOOLEAN_FEATURES = ["is_continuous_range", "required", "legacy"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + BOOLEAN_FEATURES

COMPONENT_CLASSES = [
    "text_input", "textarea", "dropdown", "radio",
    "checkbox", "toggle", "datepicker", "slider"
]

RIPPER_PARAM_GRID = {
    "pruning_split": [0.33, 0.50],
    "optimization_iterations": [2, 3],
}

class RipperEstimator(BaseEstimator, ClassifierMixin):

    def __init__(self, pruning_split=0.33, optimization_iterations=2,
                 random_state=RANDOM_STATE):
        self.pruning_split = pruning_split
        self.optimization_iterations = optimization_iterations
        self.random_state = random_state
        self.clf = None
        self.classes_ = None
        self._dummy_class = None

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        self.classes_ = np.unique(y)

        df = X.copy()
        df["__target__"] = y

        self.clf = lw.RIPPER(
            prune_size=self.pruning_split,
            k=self.optimization_iterations,
            random_state=self.random_state,
            verbosity=0,
        )
        try:
            self.clf.fit(df, class_feat="__target__", pos_class=1)
        except Exception:
            self._dummy_class = y[0] if len(y) > 0 else 0
            self.clf = None
        return self

    def predict(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if self.clf is None:
            return np.full(len(X), self._dummy_class)
        preds = self.clf.predict(X)
        return np.array([1 if p else 0 for p in preds])

    def predict_proba(self, X):
        preds = self.predict(X)
        proba = np.zeros((len(preds), 2))
        proba[:, 1] = preds
        proba[:, 0] = 1 - preds
        return proba

    def n_rules(self):
        if self.clf is None or not hasattr(self.clf, "ruleset_"):
            return 0
        return len(self.clf.ruleset_.rules)

class RipperApproach:
    def __init__(self, random_state=RANDOM_STATE):
        self.random_state = random_state
        self.model = None
        self.best_params_ = None
        self.cv_score_ = None

    def _prepare(self, X):
        X2 = X.copy()
        for col in BOOLEAN_FEATURES:
            X2[col] = X2[col].astype(str)
        return X2

    def _cv_score(self, X, y, params):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        scores = []
        for tr_idx, val_idx in cv.split(X, y):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            base = RipperEstimator(
                pruning_split=params["pruning_split"],
                optimization_iterations=params["optimization_iterations"],
                random_state=self.random_state,
            )
            ovr = OneVsRestClassifier(base, n_jobs=1)
            try:
                ovr.fit(X_tr, y_tr)
                preds = ovr.predict(X_val)
                scores.append(f1_score(y_val, preds, average="macro", zero_division=0))
            except Exception:
                scores.append(0.0)
        return float(np.mean(scores))

    def fit(self, X_train, y_train):
        X = self._prepare(X_train)

        best_score = -1.0
        best_params = None
        for combo in itertools.product(*RIPPER_PARAM_GRID.values()):
            params = dict(zip(RIPPER_PARAM_GRID.keys(), combo))
            score = self._cv_score(X, y_train, params)
            print(f"  {params} -> CV F1 = {score:.4f}")
            if score > best_score:
                best_score = score
                best_params = params

        self.best_params_ = best_params
        self.cv_score_ = best_score

        base = RipperEstimator(
            pruning_split=best_params["pruning_split"],
            optimization_iterations=best_params["optimization_iterations"],
            random_state=self.random_state,
        )
        self.model = OneVsRestClassifier(base, n_jobs=1)
        self.model.fit(X, y_train)
        return self

    def predict(self, X):
        X = self._prepare(X)
        return self.model.predict(X)

    def n_rules(self):
        total = 0
        for est in self.model.estimators_:
            if hasattr(est, "n_rules"):
                total += est.n_rules()
        return total

    def avg_rule_length(self):
        lengths = []
        for est in self.model.estimators_:
            if est.clf is None or not hasattr(est.clf, "ruleset_"):
                continue
            for rule in est.clf.ruleset_.rules:
                if hasattr(rule, "conds"):
                    lengths.append(len(rule.conds))
        return float(np.mean(lengths)) if lengths else 0.0

def acceptability_accuracy(preds, acceptable_lists):
    return sum(p in acc for p, acc in zip(preds, acceptable_lists)) / len(preds)

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "ui_dataset.json"

    print(f"Ielādē datu kopu: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    print(f"Scenāriju skaits: {len(data)}")

    df = pd.DataFrame(data)
    X = df[ALL_FEATURES]
    y = df["best_ui_component"]
    acceptable = df["acceptable_components"].tolist()

    X_tr, X_te, y_tr, y_te, _, acc_te = train_test_split(
        X, y, acceptable,
        test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Apmācība: {len(X_tr)}, Tests: {len(X_te)}\n")

    print("Apmācība ar manuālo grid search un 5-folžu CV...")
    print("(var aizņemt 20-60 sekundes)")
    t0 = time.time()
    ripper = RipperApproach(random_state=RANDOM_STATE)
    ripper.fit(X_tr, y_tr)
    train_time = time.time() - t0

    print(f"\nOptimālie hiperparametri: {ripper.best_params_}")
    print(f"CV makro F1: {ripper.cv_score_:.4f}")
    print(f"Apmācības laiks: {train_time:.2f} s")

    preds = ripper.predict(X_te)
    acc = accuracy_score(y_te, preds)
    f1m = f1_score(y_te, preds, average="macro", zero_division=0)
    acc_a = acceptability_accuracy(preds, acc_te)

    print("\n" + "=" * 60)
    print("REZULTĀTI (testa kopa)")
    print("=" * 60)
    print(f"Precizitāte (accuracy):    {acc:.4f}")
    print(f"Makro F1:                  {f1m:.4f}")
    print(f"Pieņemamības precizitāte:  {acc_a:.4f}")
    print(f"Likumu skaits (kopā):      {ripper.n_rules()}")
    print(f"Vidējais likuma garums:    {ripper.avg_rule_length():.2f}")

    print(f"\nF1 pa klasēm:")
    for cls in COMPONENT_CLASSES:
        mask = (y_te == cls).values
        if mask.sum() == 0:
            continue
        f1c = f1_score(y_te == cls, pd.Series(preds, index=y_te.index) == cls,
                       zero_division=0)
        print(f"  {cls:<12} F1 = {f1c:.4f}  (n = {int(mask.sum())})")

if __name__ == "__main__":
    main()
