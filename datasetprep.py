import os
import re
import random
import pandas as pd
from sklearn.model_selection import train_test_split

random.seed(42)

templates = [
    # Billing
    ("Billing", "High", "Charged twice for my monthly subscription on invoice #{id}, need immediate refund."),
    ("Billing", "High", "Unauthorized payment of Rs {amt} deducted from my card on ref #{id} without approval."),
    ("Billing", "High", "Account suspended due to payment failure on ref #{id} even though auto-debit succeeded."),
    ("Billing", "Medium", "Unable to download GST tax invoice for last month order #{id}."),
    ("Billing", "Medium", "Promo code discount was not applied at checkout for order #{id}."),
    ("Billing", "Low", "How do I update my billing address and credit card details for cycle #{id}?"),
    ("Billing", "Low", "Please explain the extra service fee listed on my recent statement #{id}."),

    ("Technical", "High", "Production API returning 500 internal server error on request #{id} and blocking users."),
    ("Technical", "High", "Mobile app crashes immediately on startup after installing version {ver} (log #{id})."),
    ("Technical", "High", "Dashboard is completely down and checkout page fails to load for session #{id}."),
    ("Technical", "Medium", "Export to CSV report times out whenever date range exceeds 30 days on job #{id}."),
    ("Technical", "Medium", "Push notifications are delayed by two hours on Android devices for build #{id}."),
    ("Technical", "Low", "Dark mode toggle resets back to light theme after refreshing browser session #{id}."),
    ("Technical", "Low", "Minor UI alignment issue on the settings page when viewed on tablet build #{id}."),

    ("Account", "High", "Locked out of my admin account and two-factor authentication OTP is not arriving for ref #{id}."),
    ("Account", "High", "Suspicious login detected from unknown location on alert #{id}, please secure my account."),
    ("Account", "Medium", "Password reset link says expired right after requesting it for ticket #{id}."),
    ("Account", "Medium", "Need to transfer workspace ownership and update registered email for org #{id}."),
    ("Account", "Low", "How can I add two new team members with read-only permissions to workspace #{id}?"),
    ("Account", "Low", "Please update my profile display name and notification preferences for user #{id}."),

    ("Shipping", "High", "Express order #{id} marked delivered but package never arrived at my address."),
    ("Shipping", "High", "Received damaged laptop screen in package #{id}, need urgent replacement."),
    ("Shipping", "Medium", "Tracking status for shipment #{id} has been stuck in transit for 5 days."),
    ("Shipping", "Medium", "Wrong item size shipped in order #{id}, requesting exchange pickup."),
    ("Shipping", "Low", "Can I change the delivery time slot for upcoming order #{id}?"),
    ("Shipping", "Low", "Do you offer international shipping to Singapore for bulk order #{id}?"),
]
edge_cases = [
    ("Billing", "High", "Checkout failed with payment gateway error and my order #{id} is stuck."),
    ("Technical", "High", "Payment page throws timeout error when submitting card details for order #{id}."),
    ("Account", "Medium", "Cannot view my billing invoices after changing my account login email for #{id}."),
    ("Shipping", "Medium", "Charged extra shipping fee on order #{id} after changing delivery address."),
    ("Technical", "Medium", "Tracking link in order confirmation email opens a broken 404 page for #{id}."),
    ("Account", "High", "Unable to access paid subscription features after renewing plan #{id}."),
]

rows = []
all_pool = templates * 22 + edge_cases * 8

for i, (cat, prio, tmpl) in enumerate(all_pool):
    text = tmpl.format(
        id=10000 + i * 7,
        amt=random.choice([499, 999, 1499, 2999, 4500]),
        ver=random.choice(["2.4.1", "3.0.2", "3.1.0", "4.2.0"]),
    )
    if i % 5 == 0:
        text = f"  {text.upper()}  "
    rows.append({"text": text, "category": cat, "priority": prio})

rows.extend(rows[:25])

df = pd.DataFrame(rows)
print(f"Raw dataset rows: {len(df)}")

df["text"] = df["text"].astype(str).str.lower().str.strip()
df["text"] = df["text"].apply(lambda s: re.sub(r"\s+", " ", s))
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

print(f"Cleaned unique rows: {len(df)}")
print("\n--- Category Class Balance ---")
print(df["category"].value_counts())
print("\n--- Priority Class Balance ---")
print(df["priority"].value_counts())

df["strat_key"] = df["category"] + "_" + df["priority"]

train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=42, stratify=df["strat_key"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=42, stratify=temp_df["strat_key"]
)

for split_df in (train_df, val_df, test_df):
    split_df.drop(columns=["strat_key"], inplace=True)

os.makedirs("data", exist_ok=True)
df.drop(columns=["strat_key"]).to_csv("data/tickets_clean.csv", index=False)
train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/val.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print(f"\nSplit sizes -> Train: {len(train_df)} (70%) | Val: {len(val_df)} (15%) | Test: {len(test_df)} (15%)")
print("Saved splits to data/train.csv, data/val.csv, data/test.csv")