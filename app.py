import streamlit as st
import joblib

# ============================================
# PHISHING EMAIL DETECTOR
# ============================================

st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="centered"
)


# ============================================
# LOAD MODEL
# ============================================

@st.cache_resource
def load_model():

    model = joblib.load("models/phishing_model.pkl")
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

    return model, vectorizer


model, vectorizer = load_model()


# ============================================
# TITLE
# ============================================

st.title("🛡️ Phishing Email Detector")

st.write(
    "Enter an email below to determine whether "
    "it is a phishing email or a safe email."
)

st.divider()


# ============================================
# EMAIL INPUT
# ============================================

email_text = st.text_area(
    "📧 Enter Email Text",
    height=250,
    placeholder="Paste the email content here..."
)


# ============================================
# ANALYZE BUTTON
# ============================================

if st.button("🔍 Analyze Email", use_container_width=True):

    if not email_text.strip():

        st.warning("⚠️ Please enter an email first.")

    else:

        # Convert email to TF-IDF features
        email_features = vectorizer.transform([email_text])

        # Make prediction
        prediction = model.predict(email_features)[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(email_features)[0]

        # Current model:
        # 0 = Safe
        # 1 = Phishing

        safe_probability = 0
        phishing_probability = 0

        for class_name, probability in zip(
            model.classes_,
            probabilities
        ):

            if class_name == 1:
                phishing_probability = probability * 100
            else:
                safe_probability = probability * 100


        st.divider()


        # ========================================
        # PHISHING RESULT
        # ========================================

        if prediction == 1:

            st.error("🚨 PHISHING EMAIL DETECTED")

            st.write(
                f"**Phishing Probability:** "
                f"{phishing_probability:.2f}%"
            )

            st.write(
                f"**Safe Probability:** "
                f"{safe_probability:.2f}%"
            )

            st.progress(
                min(int(phishing_probability), 100)
            )


        # ========================================
        # SAFE RESULT
        # ========================================

        else:

            st.success("✅ SAFE EMAIL")

            st.write(
                f"**Safe Probability:** "
                f"{safe_probability:.2f}%"
            )

            st.write(
                f"**Phishing Probability:** "
                f"{phishing_probability:.2f}%"
            )

            st.progress(
                min(int(safe_probability), 100)
            )


# ============================================
# FOOTER
# ============================================

st.divider()

st.caption(
    "Phishing Email Detection System | "
    "Python | Scikit-learn | TF-IDF | Logistic Regression"
)