import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re
from collections import Counter
# import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag

import nltk

@st.cache_resource
def download_nltk_resources():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)

download_nltk_resources()

# Download NLTK resources (once per environment)

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger_eng")

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Resume Job Match Scorer", page_icon="📄", layout="wide")

st.title("📄 Resume Job Match Scorer")

with st.sidebar:
    st.header("About")
    st.info("""
    This tool helps you:
    - Measure how your resume matches a job description
    - Identify important job keywords
    - Improve your resume based on missing terms
    """)
    st.header("How It Works")
    st.write("""
    1. Upload your resume (PDF)  
    2. Paste the job description  
    3. Click **Analyze Match**  
    4. Review score & suggestions  
    """)

# ---------------- HELPER FUNCTIONS ----------------
def extract_text_from_pdf(uploaded_file):
    """Extract text from uploaded PDF"""
    try:
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""

def clean_text(text):
    """Lowercase + remove special chars/numbers"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    """Remove stopwords"""
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text)
    return " ".join([word for word in words if word not in stop_words])

def calculate_similarity(resume_text, job_description):
    """TF-IDF + Cosine Similarity"""
    resume_processed = remove_stopwords(clean_text(resume_text))
    job_processed = remove_stopwords(clean_text(job_description))
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([resume_processed, job_processed])
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100
    
    return round(score, 2), resume_processed, job_processed

def extract_keywords(text, num_keywords=10):
    """Extract top frequent nouns/adjectives as keywords"""
    words = word_tokenize(text)
    words = [w for w in words if len(w) > 2]
    tagged_words = pos_tag(words)
    nouns = [w for w, pos in tagged_words if pos.startswith('NN') or pos.startswith('JJ')]
    word_freq = Counter(nouns)
    return word_freq.most_common(num_keywords)

# ---------------- MAIN APP ----------------
def main():
    uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
    job_description = st.text_area("Paste the job description", height=200)

    if st.button("Analyze Match",key="analyze_main") and uploaded_file and job_description:
        with st.spinner("Analyzing your resume..."):
            resume_text = extract_text_from_pdf(uploaded_file)
            if not resume_text:
                st.error("Could not extract text from the PDF. Please try another file.")
                return

            # Calculate similarity
            similarity_score, resume_processed, job_processed = calculate_similarity(resume_text, job_description)

            # ---------------- Results ----------------

            st.subheader("Results")
            st.metric("Match Score", f"{similarity_score:.2f}%")

            # Gauge chart (safe color indexing)
            fig, ax = plt.subplots(figsize=(6, 0.5))
            colors = ['#FF4B4B', '#FFA726', '#0F9D58']  # red, orange, green
            color_index = min(int(similarity_score // 33), 2)
            ax.barh([0], [similarity_score], color=colors[color_index])
            ax.set_xlim(0, 100)
            ax.set_xlabel('Match Percentage')
            ax.set_yticks([])
            ax.set_title('Resume-Job Match')
            st.pyplot(fig)

            # Interpretation
            if similarity_score < 40:
                st.warning("Low match. Consider tailoring your resume more closely.")
            elif similarity_score < 70:
                st.info("Good match. Your resume aligns fairly well.")
            else:
                st.success("Excellent match! Your resume strongly aligns.")

            # ---------------- Detailed Analysis ----------------
            st.subheader("Detailed Analysis")
            resume_keywords = extract_keywords(resume_processed, 15)
            job_keywords = extract_keywords(job_processed, 15)

            resume_words = {word for word, _ in resume_keywords}
            job_words = {word for word, _ in job_keywords}

            matching_keywords = resume_words & job_words
            missing_keywords = job_words - resume_words

            col1, col2 = st.columns(2)
            with col1:
                st.write("**Keywords you have:**")
                if matching_keywords:
                    for word in matching_keywords:
                        st.success(f"✓ {word}")
                else:
                    st.write("No major keyword matches found.")

            with col2:
                st.write("**Keywords you might be missing:**")
                if missing_keywords:
                    for word in missing_keywords:
                        st.error(f"✗ {word}")
                else:
                    st.write("No missing keywords found.")

            # ---------------- Suggestions ----------------
            st.subheader("Tips to Improve Your Resume")
            if missing_keywords:
                st.write("Consider adding these terms (if relevant):")
                for i, keyword in enumerate(missing_keywords, 1):
                    st.text(f"{i}. Try to include '{keyword}' in skills/experience.")
            else:
                st.success("Great! Your resume already includes most key terms.")

    elif st.button("Analyze Match",key="analyze_error"):
        if not uploaded_file:
            st.warning("Please upload your resume PDF.")
        if not job_description:
            st.warning("Please paste the job description.")

if __name__ == "__main__":
    main()
