import json
import sys
from collections import Counter

SMALL_OPTIONS_THRESHOLD = 5
SHORT_INPUT_TEXT = "short"

COMPONENT_CLASSES = [
    "text_input", "textarea", "dropdown", "radio",
    "checkbox", "toggle", "datepicker", "slider"
]

def rule_based_select(s, return_trace=False):
    applied = []

    if s["field_type"] == "date":
        component = "datepicker"
        applied.append("B1")
    elif s["field_type"] == "boolean" and s["task_type"] == "confirmation" and s["required"]:
        component = "checkbox"
        applied.append("B2")
    elif s["field_type"] == "boolean" and s["task_type"] == "confirmation" and not s["required"]:
        component = "toggle"
        applied.append("B3")
    elif s["field_type"] == "number" and s["task_type"] == "input":
        component = "text_input"
        applied.append("B4")
    elif (s["field_type"] == "text" and s["task_type"] == "input"
            and s["input_length"] == SHORT_INPUT_TEXT):
        component = "text_input"
        applied.append("B5")
    elif (s["field_type"] == "text" and s["task_type"] == "input"
            and s["input_length"] in ("medium", "long")):
        component = "textarea"
        applied.append("B6")
    else:
        component = "text_input"
        applied.append("DEFAULT")

    if s["task_type"] == "selection" and s["selection_type"] == "multiple":
        component = "checkbox"
        applied.append("S1")
    elif (s["task_type"] == "selection"
            and s["is_continuous_range"]
            and s["field_type"] == "number"):
        component = "slider"
        applied.append("S2")
    elif (s["task_type"] == "selection"
            and s["selection_type"] == "single"
            and 0 < s["options_count"] <= SMALL_OPTIONS_THRESHOLD):
        component = "radio"
        applied.append("S3")
    elif (s["task_type"] == "selection"
            and s["selection_type"] == "single"
            and s["options_count"] > SMALL_OPTIONS_THRESHOLD):
        component = "dropdown"
        applied.append("S4")

    if (component == "radio"
            and s["device_type"] == "mobile"
            and s["options_count"] > 3):
        component = "dropdown"
        applied.append("C1")

    if component == "radio" and s["available_space"] == "limited":
        component = "dropdown"
        applied.append("C2")

    if (component == "dropdown"
            and s["input_method"] == "touch"
            and s["options_count"] <= 4
            and s["device_type"] != "mobile"):
        component = "radio"
        applied.append("C3")

    if component == "toggle" and s["legacy"]:
        component = "checkbox"
        applied.append("C4")

    if s["accessibility_needs"] == "visual":
        if component == "slider":
            component = "text_input"
            applied.append("U1")
        elif component == "toggle":
            component = "checkbox"
            applied.append("U1")

    if s["accessibility_needs"] == "motor":
        if component == "slider":
            component = "text_input"
            applied.append("U2")
        elif component == "dropdown" and s["options_count"] <= 8:
            component = "radio"
            applied.append("U2")

    if (s["age_group"] == "senior"
            and s["experience_level"] == "novice"
            and component == "dropdown"
            and s["options_count"] <= 8):
        component = "radio"
        applied.append("U3")

    if return_trace:
        return component, applied
    return component

def evaluate(dataset):
    y_true = []
    y_pred = []
    acceptable_lists = []

    for s in dataset:

        scenario = {k: v for k, v in s.items()
                    if k not in ("best_ui_component", "acceptable_components")}
        pred = rule_based_select(scenario)
        y_true.append(s["best_ui_component"])
        y_pred.append(pred)
        acceptable_lists.append(s["acceptable_components"])

    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    accuracy = correct / n

    acceptable_correct = sum(p in acc for p, acc in zip(y_pred, acceptable_lists))
    acceptability = acceptable_correct / n

    f1_per_class = {}
    for cls in COMPONENT_CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        f1_per_class[cls] = (f1, sum(1 for t in y_true if t == cls))

    macro_f1 = sum(f1 for f1, _ in f1_per_class.values()) / len(f1_per_class)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "acceptability": acceptability,
        "f1_per_class": f1_per_class,
        "n_samples": n,
    }

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "ui_dataset.json"

    print(f"Ielādē datu kopu: {path}")
    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"Scenāriju skaits: {len(dataset)}")

    print("\nLikumos balstītā pieeja: 17 likumi, nav apmācības posma.")
    print("Algoritms tiek piemērots tieši uz visu datu kopu.\n")

    results = evaluate(dataset)

    print("=" * 60)
    print("REZULTĀTI")
    print("=" * 60)
    print(f"Precizitāte (accuracy):    {results['accuracy']:.4f}")
    print(f"Makro F1:                  {results['macro_f1']:.4f}")
    print(f"Pieņemamības precizitāte:  {results['acceptability']:.4f}")
    print(f"\nF1 pa klasēm:")
    for cls, (f1, n) in results["f1_per_class"].items():
        print(f"  {cls:<12} F1 = {f1:.4f}  (n = {n})")

if __name__ == "__main__":
    main()
