import os
import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from scipy.sparse import hstack


# ==========================================
# 1. LOAD DATASET
# ==========================================

DATASET_PATH = "dataset/phishing_emails.csv"

if not os.path.exists(DATASET_PATH):
    print("Dataset not found!")
    print("Make sure phishing_emails.csv is inside the dataset folder.")
    exit()

df = pd.read_csv(DATASET_PATH)

print("\n========== DATASET ==========")
print("Total emails:", len(df))
print(df.head())


# ==========================================
# 2. DATA CLEANING
# ==========================================

df = df.dropna(subset=["text", "label"])

df["text"] = df["text"].astype(str)
df["label"] = df["label"].str.strip()

print("\nClass Distribution:")
print(df["label"].value_counts())


# ==========================================
# 3. FEATURE EXTRACTION FUNCTIONS
# ==========================================

def count_urls(text):
    return len(re.findall(r"https?://\S+|www\.\S+", text))


def count_suspicious_keywords(text):
    keywords = [
        "urgent",
        "verify",
        "verification",
        "password",
        "account suspended",
        "click here",
        "confirm",
        "security alert",
        "bank details",
        "credit card",
        "winner",
        "prize",
        "reward",
        "expire",
        "compromised"
    ]

    text = text.lower()

    count = 0

    for keyword in keywords:
        if keyword in text:
            count += 1

    return count


def count_exclamation_marks(text):
    return text.count("!")


def count_digits(text):
    return sum(char.isdigit() for char in text)


# ==========================================
# 4. CREATE ADDITIONAL FEATURES
# ==========================================

df["url_count"] = df["text"].apply(count_urls)

df["suspicious_keyword_count"] = df["text"].apply(
    count_suspicious_keywords
)

df["exclamation_count"] = df["text"].apply(
    count_exclamation_marks
)

df["digit_count"] = df["text"].apply(
    count_digits
)

print("\nExtracted Features:")
print(
    df[
        [
            "url_count",
            "suspicious_keyword_count",
            "exclamation_count",
            "digit_count"
        ]
    ].head()
)


# ==========================================
# 5. SPLIT DATA
# ==========================================

X_text = df["text"]

y = df["label"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# ==========================================
# 6. TF-IDF FEATURE EXTRACTION
# ==========================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train_text)

X_test_tfidf = vectorizer.transform(X_test_text)


# ==========================================
# 7. ADD URL / KEYWORD FEATURES
# ==========================================

train_indices = X_train_text.index
test_indices = X_test_text.index

additional_train_features = df.loc[
    train_indices,
    [
        "url_count",
        "suspicious_keyword_count",
        "exclamation_count",
        "digit_count"
    ]
].values

additional_test_features = df.loc[
    test_indices,
    [
        "url_count",
        "suspicious_keyword_count",
        "exclamation_count",
        "digit_count"
    ]
].values


# Combine TF-IDF and additional features

X_train = hstack(
    [
        X_train_tfidf,
        additional_train_features
    ]
)

X_test = hstack(
    [
        X_test_tfidf,
        additional_test_features
    ]
)


# ==========================================
# 8. TRAIN MACHINE LEARNING MODEL
# ==========================================

print("\n========== TRAINING MODEL ==========")

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 9. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 10. ACCURACY
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Safe", "Phishing"]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"]
)

plt.title("Phishing Email Detection - Confusion Matrix")

plt.xlabel("Predicted Label")

plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()


# ==========================================
# 13. SAVE MODEL
# ==========================================

os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/phishing_model.pkl"
)

joblib.dump(
    vectorizer,
    "model/tfidf_vectorizer.pkl"
)

print("\nModel saved successfully!")

print("Saved files:")
print("model/phishing_model.pkl")
print("model/tfidf_vectorizer.pkl")

print("\nTraining completed successfully!")