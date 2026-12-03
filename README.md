# Customer Support Ticket Classifier

Multi-output NLP classification pipeline to predict **Category** (`Billing`, `Technical`, `Account`, `Shipping`) and **Priority** (`Low`, `Medium`, `High`) for incoming customer support tickets.

## Dataset Description
- **Source:** Custom synthetic support ticket dataset (`data/tickets_clean.csv`) modeled on SaaS and e-commerce support queues, including overlapping multi-intent edge cases across billing, technical issues, account access, and shipping logistics.
- **Preprocessing:** Converted text to lowercase, trimmed leading/trailing whitespace, normalized whitespace, and removed duplicate entries (`620` unique cleaned tickets).
- **Class Balance:**
  - **Category:** `Billing` (162), `Technical` (162), `Account` (148), `Shipping` (148)
  - **Priority:** `High` (236), `Medium` (212), `Low` (172)
- **Stratified Split (70 / 15 / 15):**
  - **Train:** `434` tickets (70%)
  - **Validation:** `93` tickets (15%)
  - **Test:** `93` tickets (15%)

## Baseline Model (TF-IDF + Logistic Regression)
- Tuned `ngram_range` (`(1, 1)`, `(1, 2)`) and regularization `C` (`0.1`, `1.0`, `5.0`, `10.0`) using 5-fold cross-validation (`scoring="f1_macro"`).
- Exported trained pipelines with `joblib` to `models/category_baseline.joblib` and `models/priority_baseline.joblib`.

## Setup & Execution
```bash
pip install pandas scikit-learn joblib
python dataset_prep.py
python baseline_model.py