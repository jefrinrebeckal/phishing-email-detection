import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ---------------------------------------
# 1. Load Dataset
# ---------------------------------------

data = pd.read_csv("dataset/phishing_emails.csv")

print("Dataset loaded successfully!")
print()


# ---------------------------------------
# 2. Clean Email Text
# ---------------------------------------

def clean_text(text):
    text = str(text).lower()

    # Replace URLs
    text = re.sub(r"http\S+|www\S+", " URL ", text)

    # Remove special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


data["clean_text"] = data["email_text"].apply(clean_text)


# ---------------------------------------
# 3. Convert Labels
# ---------------------------------------

data["label"] = data["label"].map({
    "Safe": 0,
    "Phishing": 1
})


# ---------------------------------------
# 4. TF-IDF Feature Extraction
# ---------------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X = vectorizer.fit_transform(data["clean_text"])
y = data["label"]


print("TF-IDF feature extraction completed!")
print("Number of emails:", X.shape[0])
print("Number of features:", X.shape[1])
print()


# ---------------------------------------
# 5. Split Dataset
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


print("Training emails:", X_train.shape[0])
print("Testing emails:", X_test.shape[0])
print()


# ---------------------------------------
# 6. Train Machine Learning Model
# ---------------------------------------

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)
# Save trained model
joblib.dump(model, "models/phishing_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("Model saved successfully!")
print("TF-IDF vectorizer saved successfully!")

print("Model training completed!")
print()


# ---------------------------------------
# 7. Make Predictions
# ---------------------------------------

y_pred = model.predict(X_test)


# ---------------------------------------
# 8. Calculate Accuracy
# ---------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Phishing", "Safe"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Create confusion matrix visualization
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=["Phishing", "Safe"],
    yticklabels=["Phishing", "Safe"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Phishing Email Detection - Confusion Matrix")

plt.tight_layout()

plt.savefig("results/confusion_matrix.png", dpi=300)

plt.show()

print("\nConfusion matrix saved to results/confusion_matrix.png")