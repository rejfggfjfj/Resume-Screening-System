import streamlit as st
import pickle
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from PyPDF2 import PdfReader

nltk.download('stopwords')

# ------------------------------
# Load Model & Vectorizer
# ------------------------------
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ------------------------------
# Text Cleaning Function
# ------------------------------
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

# ------------------------------
# Extract Text from PDF
# ------------------------------
def extract_text_from_pdf(uploaded_file):
    pdf = PdfReader(uploaded_file)
    text = ""
    for page in pdf.pages:
        text += page.extract_text()
    return text

# ------------------------------
# Streamlit UI
# ------------------------------
st.title("📄 AI Resume Screening & ATS Analyzer")
st.write("Upload your resume to check category, errors & ATS suggestions")

uploaded_file = st.file_uploader("Upload Resume (PDF or TXT)", type=["pdf", "txt"])

if uploaded_file is not None:

    # ------------------------------
    # Read Resume
    # ------------------------------
    if uploaded_file.type == "application/pdf":
        resume_text = extract_text_from_pdf(uploaded_file)
    else:
        resume_text = uploaded_file.read().decode("utf-8")

    st.subheader("📑 Resume Content")
    st.text_area("Extracted Resume Text", resume_text, height=300)

    cleaned_resume = clean_text(resume_text)

    # ------------------------------
    # Predict Category
    # ------------------------------
    vectorized_resume = vectorizer.transform([cleaned_resume])
    prediction = model.predict(vectorized_resume)

    st.subheader("🎯 Predicted Job Category")
    st.success(prediction[0])

    # ------------------------------
    # Basic Resume Error Check
    # ------------------------------
    st.subheader("⚠ Resume Error Detection")

    errors = []

    if "objective" not in resume_text.lower():
        errors.append("❌ Missing Career Objective section")

    if "skills" not in resume_text.lower():
        errors.append("❌ Missing Skills section")

    if len(resume_text.split()) < 150:
        errors.append("❌ Resume too short (Add more details)")

    if "@" not in resume_text:
        errors.append("❌ Email ID not found")

    if errors:
        for error in errors:
            st.error(error)
    else:
        st.success("✅ No Major Errors Found")

    # ------------------------------
    # AI Suggestions Based on Field
    # ------------------------------
    st.subheader("💡 Improvement Suggestions")

    field = prediction[0].lower()

    if "data" in field:
        st.info("✔ Add projects using Python, Machine Learning, SQL")
        st.info("✔ Mention tools: Pandas, NumPy, Scikit-learn")
    elif "web" in field:
        st.info("✔ Mention HTML, CSS, JavaScript, React")
        st.info("✔ Add deployed project links")
    elif "android" in field:
        st.info("✔ Mention Java/Kotlin and Play Store apps")
    else:
        st.info("✔ Add measurable achievements")
        st.info("✔ Use action verbs (Developed, Designed, Implemented)")

    # ------------------------------
    # ATS Friendly Score
    # ------------------------------
    st.subheader("🤖 ATS Compatibility Score")

    ats_score = 50

    keywords = ["project", "experience", "skills", "education"]
    for word in keywords:
        if word in resume_text.lower():
            ats_score += 10

    if len(resume_text.split()) > 250:
        ats_score += 10

    st.progress(min(ats_score, 100))
    st.success(f"📊 ATS Score: {min(ats_score,100)} / 100")

    # ------------------------------
    # Final Recommendation
    # ------------------------------
    if ats_score < 70:
        st.warning("⚠ Improve resume formatting and add more keywords.")
    else:
        st.success("🎉 Your Resume is ATS Friendly!")
