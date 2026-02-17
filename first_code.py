
import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score

TSV_PATH = "sider.tsv"  # <-- change to your actual file path

cols = [
    "drug_id",            # e.g., CID100000085 (compound id)
    "umls_id",            # e.g., C0015544 (concept id)
    "source",             # text_mention / NLP_indication / etc.
    "side_effect",        # human-readable
    "meddra_level",       # PT or LLT
    "meddra_code",        # code variant
    "side_effect_clean"   # normalized term
]

df = pd.read_csv(TSV_PATH, sep="\t", names=cols, dtype=str)

print("Loaded rows, cols:", df.shape)
print(df.head())


# What we're doing:
# - Remove noisy duplicates by choosing ONE MedDRA level.
# - PT (Preferred Term) is generally cleaner than LLT for modeling.
df = df[df["meddra_level"] == "PT"].copy()

# Drop rows missing essentials
df = df.dropna(subset=["drug_id", "side_effect_clean"])

# Remove exact duplicates if any
df = df.drop_duplicates(subset=["drug_id", "side_effect_clean"])

print("\nAfter filtering to PT + removing dups:", df.shape)


# -----------------------------
# 3) Group: drug_id -> list of side effects
# -----------------------------
# What we're doing:
# - Convert "many rows per drug" into "one record per drug"
# - Each drug maps to a list of side effect labels
grouped = df.groupby("drug_id")["side_effect_clean"].apply(list)

print("\nNumber of unique drugs:", grouped.shape[0])
print("Example drug_id:", grouped.index[0])
print("Example side effects (first 10):", grouped.iloc[0][:10])


# -----------------------------
# 4) Convert labels to a binary multi-label matrix Y
# -----------------------------
# What we're doing:
# - Build a vocabulary of side effects across all drugs
# - Represent each drug by a binary vector (1 if that side effect occurs for the drug)
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(grouped)  # <--- (this is your edited cell, kept exactly)

print("\nY shape = (num_drugs, num_side_effects):", Y.shape)
print("First 10 side-effect labels:", mlb.classes_[:10])  # <--- (edited snippet kept)
print("First drug's first-10 binary labels:", Y[0][:10])  # <--- (edited snippet kept)


# -----------------------------
# 5) Convert drug_id (input) to numeric features X
# -----------------------------
# What we're doing:
# - For a baseline, we one-hot encode drug_ids
# - Yes, this is dumb but valid: it proves the pipeline works end-to-end.
X = np.array(grouped.index).reshape(-1, 1)

encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_encoded = encoder.fit_transform(X)

print("\nX_encoded shape (num_drugs, num_drugs):", X_encoded.shape)


# -----------------------------
# 6) Train/test split
# -----------------------------
# What we're doing:
# - Hold out 20% of drugs for testing
# - This checks whether the model learns anything
X_train, X_test, Y_train, Y_test = train_test_split(
    X_encoded, Y, test_size=0.2, random_state=42
)

print("\nTrain size:", X_train.shape[0], "Test size:", X_test.shape[0])


# -----------------------------
# 7) Train a baseline multi-label model
# -----------------------------
# What we're doing:
# - OneVsRest: trains one classifier per side effect
# - LogisticRegression: simple baseline that often works decently
# NOTE: If your dataset has thousands of side effects, this may be slow.
# If it's too slow, we can switch to LinearSVC or SGDClassifier later.
model = OneVsRestClassifier(
    LogisticRegression(max_iter=2000, n_jobs=-1)
)

model.fit(X_train, Y_train)
print("\nModel trained.")


# -----------------------------
# 8) Evaluate with micro-F1
# -----------------------------
# What we're doing:
# - Accuracy is useless in multi-label with sparse positives.
# - Micro-F1 is a common baseline metric.
Y_pred = model.predict(X_test)
micro_f1 = f1_score(Y_test, Y_pred, average="micro")
print("\nMicro-F1 on test set:", micro_f1)


# -----------------------------
# 9) Predict side effects for a chosen drug_id
# -----------------------------
# What we're doing:
# - Pick a drug_id that exists in your dataset
# - Predict side effects and display them
example_drug_id = grouped.index[0]  # you can replace with any CID... that exists

x_one = encoder.transform([[example_drug_id]])

# Predict probabilities (more useful than hard 0/1)
# Not all sklearn models support predict_proba in OneVsRest; LogisticRegression does.
probs = model.predict_proba(x_one)[0]  # shape = (num_side_effects,)

# Show top-k predicted side effects
TOP_K = 10
top_idx = np.argsort(probs)[::-1][:TOP_K]

print("\nExample drug_id:", example_drug_id)
print(f"Top {TOP_K} predicted side effects (with probability):")
for i in top_idx:
    print(f"- {mlb.classes_[i]}: {probs[i]:.3f}")


# -----------------------------
# 10) What to do next (practical)
# -----------------------------
"""
NEXT REAL STEPS (do NOT skip the baseline above):
1) Replace one-hot drug_id with real drug features (PubChem fingerprints, ATC codes, embeddings).
2) Add drug-drug interactions (input = pair of drugs).
3) Add NLP to extract drug names from patient text (entity recognition -> normalize -> predict).
4) Add 'verification' as cross-checking: show whether the predicted side effect exists in SIDER/DrugBank/FAERS.
"""
