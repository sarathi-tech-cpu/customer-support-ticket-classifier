import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/val.csv")

param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.1, 1.0, 5.0, 10.0],
}

def train_and_evaluate(target_col):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    grid = GridSearchCV(
        pipe,
        param_grid=param_grid,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1,
    )
    grid.fit(train_df["text"], train_df[target_col])

    best_model = grid.best_estimator_
    val_preds = best_model.predict(val_df["text"])
    val_probs = best_model.predict_proba(val_df["text"])

    acc = accuracy_score(val_df[target_col], val_preds)
    macro_f1 = f1_score(val_df[target_col], val_preds, average="macro")
    labels = sorted(train_df[target_col].unique())
    cm = confusion_matrix(val_df[target_col], val_preds, labels=labels)

    print(f"\n================ {target_col.upper()} MODEL ================")
    print(f"Best Params : {grid.best_params_}")
    print(f"Validation  : accuracy {acc:.2f}, macro F1 {macro_f1:.2f}")
    print(f"Labels      : {labels}")
    print("Confusion Matrix:")
    print(cm)

    return best_model, val_preds, val_probs, acc, macro_f1

cat_model, cat_preds, cat_probs, cat_acc, cat_f1 = train_and_evaluate("category")
prio_model, prio_preds, prio_probs, prio_acc, prio_f1 = train_and_evaluate("priority")

print("\n--- Summary Output ---")
print(f"Category: accuracy {cat_acc:.2f}, macro F1 {cat_f1:.2f} | Priority: accuracy {prio_acc:.2f}, macro F1 {prio_f1:.2f}")

os.makedirs("models", exist_ok=True)
joblib.dump(cat_model, "models/category_baseline.joblib")
joblib.dump(prio_model, "models/priority_baseline.joblib")
print("\nSaved models to models/category_baseline.joblib & models/priority_baseline.joblib")

cat_max_prob = np.max(cat_probs, axis=1)
prio_max_prob = np.max(prio_probs, axis=1)
val_analysis = val_df.copy()
val_analysis["pred_cat"] = cat_preds
val_analysis["pred_prio"] = prio_preds
val_analysis["cat_conf"] = cat_max_prob
val_analysis["prio_conf"] = prio_max_prob
val_analysis["is_wrong"] = (val_analysis["category"] != val_analysis["pred_cat"]) | (
    val_analysis["priority"] != val_analysis["pred_prio"]
)
val_analysis["uncertainty"] = (1 - cat_max_prob) + (1 - prio_max_prob) + val_analysis["is_wrong"].astype(float)

confusing_10 = val_analysis.sort_values(by="uncertainty", ascending=False).head(10)

def guess_reason(row):
    t = row["text"]
    if "payment" in t or "billing" in t or "order" in t:
        return "Overlapping keywords ('payment'/'order') span Billing, Shipping, and Technical issues."
    if "email" in t or "login" in t or "link" in t:
        return "Shared terms ('email'/'link') blur boundary between Account access and Technical bugs."
    return "Bag-of-words TF-IDF misses subtle urgency/context cues needed to separate priority levels."

print("\n--- Top 10 Most Confusing Validation Tickets & Guess Why ---")
for rank, (_, r) in enumerate(confusing_10.iterrows(), 1):
    print(f"{rank:2d}. Text   : {r['text']}")
    print(f"    Actual : ({r['category']}, {r['priority']}) | Pred: ({r['pred_cat']}, {r['pred_prio']}) [conf: {r['cat_conf']:.2f}, {r['prio_conf']:.2f}]")
    print(f"    Why    : {guess_reason(r)}")