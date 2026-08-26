import joblib

# ============================================
# PHISHING EMAIL DETECTOR
# ============================================

# Load trained model
model = joblib.load("models/phishing_model.pkl")

# Load TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

print("=" * 50)
print("          PHISHING EMAIL DETECTOR")
print("=" * 50)

# Get email text
email = input("\nEnter the email text:\n")

# Convert email to TF-IDF features
email_features = vectorizer.transform([email])

# Make prediction
prediction = model.predict(email_features)[0]

# Get probabilities
probabilities = model.predict_proba(email_features)[0]

print("\nPrediction probabilities:")

for class_name, probability in zip(model.classes_, probabilities):
    if class_name == 1:
        label = "Phishing"
    else:
        label = "Safe"

    print(f"{label}: {probability * 100:.2f}%")

print("\n" + "-" * 50)

# 1 = Phishing
# 0 = Safe
if prediction == 1:
    print("RESULT: PHISHING EMAIL")
else:
    print("RESULT: SAFE EMAIL")

print("-" * 50)