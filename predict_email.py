import re
import joblib
import numpy as np
from scipy.sparse import hstack


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load(
    "model/phishing_model.pkl"
)

vectorizer = joblib.load(
    "model/tfidf_vectorizer.pkl"
)


# ==========================================
# FEATURE FUNCTIONS
# ==========================================

def count_urls(text):

    return len(
        re.findall(
            r"https?://\S+|www\.\S+",
            text
        )
    )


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

    return sum(
        char.isdigit()
        for char in text
    )


# ==========================================
# GET EMAIL
# ==========================================

print("\n====================================")
print("     PHISHING EMAIL DETECTOR")
print("====================================")

print("\nEnter the email content.")
print("Type END on a new line when finished.\n")

lines = []

while True:

    line = input()

    if line.strip().upper() == "END":
        break

    lines.append(line)


email_text = " ".join(lines)


# ==========================================
# TF-IDF
# ==========================================

email_tfidf = vectorizer.transform(
    [email_text]
)


# ==========================================
# ADDITIONAL FEATURES
# ==========================================

additional_features = np.array([
    [
        count_urls(email_text),
        count_suspicious_keywords(email_text),
        count_exclamation_marks(email_text),
        count_digits(email_text)
    ]
])


# ==========================================
# COMBINE FEATURES
# ==========================================

email_features = hstack(
    [
        email_tfidf,
        additional_features
    ]
)


# ==========================================
# PREDICTION
# ==========================================

prediction = model.predict(
    email_features
)[0]


probability = model.predict_proba(
    email_features
)[0]

confidence = max(probability) * 100


# ==========================================
# DISPLAY RESULT
# ==========================================

print("\n====================================")
print("              RESULT")
print("====================================")

if prediction == "Phishing":

    print("Prediction : PHISHING")

else:

    print("Prediction : SAFE")


print(
    f"Confidence : {confidence:.2f}%"
)

print(
    f"URLs Found : {count_urls(email_text)}"
)

print(
    f"Suspicious Keywords : "
    f"{count_suspicious_keywords(email_text)}"
)

print(
    f"Exclamation Marks : "
    f"{count_exclamation_marks(email_text)}"
)

print("====================================")