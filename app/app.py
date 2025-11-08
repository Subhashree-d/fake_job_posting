import streamlit as st
import pickle
import re
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "fake_job_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "model", "tfidf_vectorizer.pkl")

model = pickle.load(open(MODEL_PATH, 'rb'))
vectorizer = pickle.load(open(VECTORIZER_PATH, 'rb'))

st.set_page_config(page_title="Fake Job Detector", page_icon="🧠", layout="centered")
st.title("🧾 Fake Job Posting Detector")
st.write("Paste a job post below and see **prediction, confidence, and keyword insights!**")


def highlight_suspicious_words(text):
    suspicious = [
        "visa", "investment", "no experience", "fast money",
        "registration fee", "bank details", "quick income",
        "training fee", "data entry", "urgent hiring", "immediate joiner"
    ]
    found = [word for word in suspicious if re.search(word, text.lower())]
    return found


def get_confidence_score(probabilities):
    """Return the confidence of the model’s prediction as a percentage."""
    confidence = np.max(probabilities) * 100
    return round(confidence, 2)


user_input = st.text_area("Enter job description:", height=200)

if st.button("🔍 Analyze Job Posting"):
    if user_input.strip() == "":
        st.warning("Please enter a job description first.")
    else:
        
        input_vec = vectorizer.transform([user_input])
        probabilities = model.predict_proba(input_vec)[0]
        prediction = np.argmax(probabilities)

        
        confidence = get_confidence_score(probabilities)

        
        result = "❌ Fake Job Posting" if prediction == 1 else "✅ Legitimate Job Posting"

        st.markdown("---")
        st.subheader("🧠 Prediction Result")

        if prediction == 1:
            st.error(f"**{result}**")
        else:
            st.success(f"**{result}**")

      
        st.info(f"**Confidence Score:** {confidence}%")

    
        found_words = highlight_suspicious_words(user_input)
        if found_words:
            st.warning("⚠️ **Suspicious keywords detected:** " + ", ".join(found_words))
        else:
            st.success("✅ No suspicious keywords found.")

       
        st.markdown("---")
        st.subheader("🔍 Quick Insights")
        if prediction == 1:
            st.write("""
            **Why it might be fake:**
            - Contains potential scam or money-related phrases.
            - Unusual promises (e.g., easy money, no experience, urgent hiring).
            - Often requests fees, documents, or personal details.
            """)
        else:
            st.write("""
            **Why it seems genuine:**
            - Professional wording and clear role description.
            - No mention of money transfers or registration fees.
            - Uses typical recruitment or company-related terms.
            """)

st.markdown("---")

