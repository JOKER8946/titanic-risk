"""Domain feature engineering for the Titanic risk model.

Every transform here is deterministic and row-local EXCEPT ticket group size,
which is computed with a hash map over the training frame only (see train.py).
"""
import pandas as pd

TITLE_MAP = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Ms": "Miss", "Mlle": "Miss", "Mme": "Mrs", "Lady": "Rare",
    "Countess": "Rare", "Capt": "Rare", "Col": "Rare", "Don": "Rare",
    "Dr": "Rare", "Major": "Rare", "Rev": "Rare", "Sir": "Rare",
    "Jonkheer": "Rare", "Dona": "Rare",
}

RAW_COLS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
            "Name", "Cabin", "Ticket"]

NUM_FEATURES = ["Age", "Fare", "Pclass", "family_size", "cabin_known", "ticket_group"]
CAT_FEATURES = ["Sex", "Embarked", "title", "family_bucket", "deck"]


def extract_title(name: str) -> str:
    """'Braund, Mr. Owen Harris' -> 'Mr'. Master isolates young boys."""
    try:
        raw = name.split(",")[1].split(".")[0].strip()
    except (IndexError, AttributeError):
        return "Rare"
    return TITLE_MAP.get(raw, "Rare")


def family_bucket(n: int) -> str:
    if n == 1:
        return "alone"
    if n <= 4:
        return "small"
    return "large"


def build_features(df: pd.DataFrame, ticket_counts: dict | None = None) -> pd.DataFrame:
    """Raw manifest columns -> model-ready frame. Pure; no fitting happens here."""
    out = pd.DataFrame(index=df.index)

    out["Pclass"] = df["Pclass"].astype(float)
    out["Sex"] = df["Sex"].astype(str)
    out["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    out["Fare"] = pd.to_numeric(df["Fare"], errors="coerce")
    out["Embarked"] = df["Embarked"].fillna("Unknown").astype(str)

    out["title"] = df["Name"].apply(extract_title)

    fam = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
    out["family_size"] = fam.astype(float)
    out["family_bucket"] = fam.apply(family_bucket)

    # MNAR signal: a recorded cabin is a proxy for class/attention, and the
    # *absence* of the value is itself predictive. Module 2 section 2.2.
    out["cabin_known"] = df["Cabin"].notna().astype(float)
    out["deck"] = df["Cabin"].fillna("U").astype(str).str[0]

    # Same ticket number == travelling together. O(n) hash-map lookup,
    # vs O(n^2) for the naive pairwise scan. Module 2 section 5.2.
    if ticket_counts is None:
        out["ticket_group"] = 1.0
    else:
        out["ticket_group"] = df["Ticket"].astype(str).map(
            lambda t: float(ticket_counts.get(t, 1))
        )
    return out


def fit_ticket_counts(tickets: pd.Series) -> dict:
    """Build the hash map on TRAIN ONLY. Counting on the full frame would leak."""
    counts: dict[str, int] = {}
    for t in tickets.astype(str):
        counts[t] = counts.get(t, 0) + 1
    return counts
