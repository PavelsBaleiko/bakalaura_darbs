import json
import sys
import time
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score

import Orange
from Orange.data import Domain, Table, DiscreteVariable, ContinuousVariable
from Orange.classification.rules import CN2Learner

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

CN2_PARAM_GRID = {
    "beam_width": [5, 10, 20],
    "min_covered_examples": [5, 10, 20],
    "significance_threshold": [0.05, 0.10],
}

def df_to_orange_table(X, y=None, domain=None):
    if domain is None:
        attrs = []
        for col in CATEGORICAL_FEATURES:
            values = sorted(X[col].astype(str).unique().tolist())
            attrs.append(DiscreteVariable(col, values=values))
        for col in NUMERIC_FEATURES:
            attrs.append(ContinuousVariable(col))
        for col in BOOLEAN_FEATURES:
            attrs.append(DiscreteVariable(col, values=["False", "True"]))

        if y is not None:
            class_var = DiscreteVariable(
                "best_ui_component", values=sorted(y.unique().tolist())
            )
        else:
            class_var = None
        domain = Domain(attrs, class_var)

    rows = []
    for _, r in X.iterrows():
        row = []
        for col in CATEGORICAL_FEATURES:
            var = domain[col]
            row.append(var.values.index(str(r[col])))
        for col in NUMERIC_FEATURES:
            row.append(float(r[col]))
        for col in BOOLEAN_FEATURES:
            row.append(1 if r[col] else 0)
        rows.append(row)

    X_matrix = np.array(rows, dtype=float)

    if y is not None:
        y_matrix = np.array([
            domain.class_var.values.index(v) for v in y
        ], dtype=float).reshape(-1, 1)
        table = Table.from_numpy(domain, X_matrix, y_matrix)
    else:
        table = Table.from_numpy(domain, X_matrix)

    return table, domain

class CN2Approach:
    def __init__(self, random_state=RANDOM_STATE):
        self.random_state = random_state
        self.model = None
        self.domain = None
        self.best_params_ = None

    def _cv_score(self, X, y, params):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        scores = []
        for tr_idx, val_idx in cv.split(X, y):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            tr_table, dom = df_to_orange_table(X_tr, y_tr)
            learner = CN2Learner()
            learner.rule_finder.search_algorithm.beam_width = params["beam_width"]
            learner.rule_finder.general_validator.min_covered_examples = params["min_covered_examples"]
            learner.rule_finder.general_validator.max_rule_length = 5
            try:
                learner.rule_finder.quality_evaluator.significance_alpha = params["significance_threshold"]
            except AttributeError:
                pass
            model = learner(tr_table)

            val_table, _ = df_to_orange_table(X_val, y_val, domain=dom)
            preds_idx = model(val_table)
            preds = [dom.class_var.values[int(i)] for i in preds_idx]
            scores.append(f1_score(y_val, preds, average="macro", zero_division=0))
        return float(np.mean(scores))

    def fit(self, X_train, y_train):
        best_score = -1.0
        best_params = None
        for combo in itertools.product(*CN2_PARAM_GRID.values()):
            params = dict(zip(CN2_PARAM_GRID.keys(), combo))
            try:
                score = self._cv_score(X_train, y_train, params)
            except Exception as e:
                continue
            if score > best_score:
                best_score = score
                best_params = params

        self.best_params_ = best_params
        self.cv_score_ = best_score

        full_table, self.domain = df_to_orange_table(X_train, y_train)
        learner = CN2Learner()
        learner.rule_finder.search_algorithm.beam_width = best_params["beam_width"]
        learner.rule_finder.general_validator.min_covered_examples = best_params["min_covered_examples"]
        learner.rule_finder.general_validator.max_rule_length = 5
        try:
            learner.rule_finder.quality_evaluator.significance_alpha = best_params["significance_threshold"]
        except AttributeError:
            pass
        self.model = learner(full_table)
        return self

    def predict(self, X):
        dummy_y = pd.Series([self.domain.class_var.values[0]] * len(X))
        table, _ = df_to_orange_table(X, dummy_y, domain=self.domain)
        preds_idx = self.model(table)
        return np.array([self.domain.class_var.values[int(i)] for i in preds_idx])

    def n_rules(self):
        return len(self.model.rule_list)

    def avg_rule_length(self):
        if not self.model.rule_list:
            return 0.0
        return float(np.mean([len(r.selectors) for r in self.model.rule_list]))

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
    print("(var aizņemt 3-7 minūtes)")
    t0 = time.time()
    cn2 = CN2Approach(random_state=RANDOM_STATE)
    cn2.fit(X_tr, y_tr)
    train_time = time.time() - t0

    print(f"\nOptimālie hiperparametri: {cn2.best_params_}")
    print(f"CV makro F1: {cn2.cv_score_:.4f}")
    print(f"Apmācības laiks: {train_time:.2f} s")

    preds = cn2.predict(X_te)
    acc = accuracy_score(y_te, preds)
    f1m = f1_score(y_te, preds, average="macro", zero_division=0)
    acc_a = acceptability_accuracy(preds, acc_te)

    print("\n" + "=" * 60)
    print("REZULTĀTI (testa kopa)")
    print("=" * 60)
    print(f"Precizitāte (accuracy):    {acc:.4f}")
    print(f"Makro F1:                  {f1m:.4f}")
    print(f"Pieņemamības precizitāte:  {acc_a:.4f}")
    print(f"Likumu skaits:             {cn2.n_rules()}")
    print(f"Vidējais likuma garums:    {cn2.avg_rule_length():.2f}")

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
