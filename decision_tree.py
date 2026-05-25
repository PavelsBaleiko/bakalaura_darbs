import json
import sys
import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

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

PARAM_GRID = {
    "classifier__max_depth": [3, 5, 7, 10, 15],
    "classifier__min_samples_leaf": [2, 3, 5],
}

class DecisionTreeApproach:
    def __init__(self, random_state=RANDOM_STATE):
        self.random_state = random_state
        self.encoder = None
        self.label_encoder = LabelEncoder()
        self.model = None
        self.best_params_ = None

    def _prepare_features(self, df, fit=False):
        bool_part = df[BOOLEAN_FEATURES].astype(int).values
        num_part = df[NUMERIC_FEATURES].values
        cat_df = df[CATEGORICAL_FEATURES]
        if fit:
            self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            cat_part = self.encoder.fit_transform(cat_df)
        else:
            cat_part = self.encoder.transform(cat_df)
        return np.hstack([cat_part, num_part, bool_part])

    def _feature_names(self):
        cat_names = list(self.encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        return cat_names + NUMERIC_FEATURES + BOOLEAN_FEATURES

    def fit(self, X_train, y_train):
        X = self._prepare_features(X_train, fit=True)
        y = self.label_encoder.fit_transform(y_train)

        pipeline = Pipeline([
            ("classifier", DecisionTreeClassifier(
                criterion="gini",
                random_state=self.random_state,
            )),
        ])

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        grid = GridSearchCV(
            pipeline, PARAM_GRID, cv=cv, scoring="f1_macro", n_jobs=-1, verbose=0,
        )
        grid.fit(X, y)

        self.model = grid.best_estimator_.named_steps["classifier"]
        self.best_params_ = grid.best_params_
        self.cv_score_ = grid.best_score_
        return self

    def predict(self, X):
        Xenc = self._prepare_features(X, fit=False)
        y_enc = self.model.predict(Xenc)
        return self.label_encoder.inverse_transform(y_enc)

    def n_rules(self):
        return int((self.model.tree_.children_left == -1).sum())

    def avg_rule_length(self):
        tree = self.model.tree_
        depths = []
        def _walk(node, depth):
            if tree.children_left[node] == -1:
                depths.append(depth)
                return
            _walk(tree.children_left[node], depth + 1)
            _walk(tree.children_right[node], depth + 1)
        _walk(0, 0)
        return float(np.mean(depths)) if depths else 0.0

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

    print("Apmācība ar GridSearchCV (5-folžu stratificētā krustvalidācija)...")
    t0 = time.time()
    tree = DecisionTreeApproach(random_state=RANDOM_STATE)
    tree.fit(X_tr, y_tr)
    train_time = time.time() - t0

    print(f"Optimālie hiperparametri: {tree.best_params_}")
    print(f"CV makro F1: {tree.cv_score_:.4f}")
    print(f"Apmācības laiks: {train_time:.2f} s")

    preds = tree.predict(X_te)
    acc = accuracy_score(y_te, preds)
    f1m = f1_score(y_te, preds, average="macro", zero_division=0)
    acc_a = acceptability_accuracy(preds, acc_te)

    print("\n" + "=" * 60)
    print("REZULTĀTI (testa kopa)")
    print("=" * 60)
    print(f"Precizitāte (accuracy):    {acc:.4f}")
    print(f"Makro F1:                  {f1m:.4f}")
    print(f"Pieņemamības precizitāte:  {acc_a:.4f}")
    print(f"Likumu skaits (lapas):     {tree.n_rules()}")
    print(f"Vidējais likuma garums:    {tree.avg_rule_length():.2f}")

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
