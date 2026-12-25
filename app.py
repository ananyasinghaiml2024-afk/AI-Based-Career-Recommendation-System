from pathlib import Path
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Career Compass", page_icon="🧭", layout="wide")
DATA_PATH = Path(__file__).parent / "data" / "careers.csv"

@st.cache_data
def load_careers():
    return pd.read_csv(DATA_PATH)

def recommend(profile_text, careers, top_n=5):
    career_text = (
        careers["skills"].fillna("") + " " +
        careers["interests"].fillna("") + " " +
        careers["subjects"].fillna("") + " " +
        careers["work_style"].fillna("") + " " +
        careers["description"].fillna("")
    ).tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform([profile_text] + career_text)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    result = careers.copy()
    result["match_score"] = scores
    result = result.sort_values("match_score", ascending=False).head(top_n).copy()
    max_score = result["match_score"].max()
    result["match_percent"] = (100 * result["match_score"] / max_score).round().astype(int) if max_score > 0 else 0
    return result

st.title("🧭 AI Career Recommendation System")
st.write("Discover career paths that connect your skills, interests and academic strengths.")
careers = load_careers()

with st.sidebar:
    st.header("Student profile")
    name = st.text_input("Your name")
    education = st.selectbox("Current education", ["Class 10", "Class 12", "Diploma", "Undergraduate", "Postgraduate"])
    level = st.selectbox("Preferred study level", ["Beginner", "Intermediate", "Advanced"])

col1, col2 = st.columns(2)
with col1:
    st.subheader("Academic strengths")
    subjects = st.multiselect("Subjects you enjoy", ["Mathematics", "Physics", "Chemistry", "Biology", "Computer Science", "English", "Economics", "Business Studies", "Design", "Psychology", "Statistics", "Electronics"])
    marks = st.slider("Overall academic score (%)", 0, 100, 70)
    st.subheader("Skills")
    skills = st.multiselect("Your strongest skills", ["Programming", "Problem Solving", "Communication", "Leadership", "Creativity", "Data Analysis", "Research", "Design", "Teamwork", "Writing", "Mathematical Reasoning", "Electronics", "Critical Thinking", "Business Planning", "Empathy"])
with col2:
    st.subheader("Interests")
    interests = st.multiselect("Topics that interest you", ["Artificial Intelligence", "Software Development", "Healthcare", "Finance", "Business", "Teaching", "Cybersecurity", "Robotics", "Research", "Media", "Environment", "Product Design", "Psychology", "Entrepreneurship", "Data Science"])
    st.subheader("Preferred work style")
    work = st.multiselect("Choose work styles", ["Working with technology", "Working with people", "Creative and visual work", "Analytical and research work", "Managing projects", "Hands-on practical work", "Independent work", "Collaborative work"])

if st.button("✨ Find my career matches", type="primary", use_container_width=True):
    if not skills or not interests or not subjects:
        st.warning("Select at least one subject, one skill and one interest.")
    else:
        profile = " ".join(skills + interests + subjects + work + [level])
        results = recommend(profile, careers)
        st.header(f"Career matches{', ' + name if name.strip() else ''}")
        st.caption("Relative text-similarity scores are guidance, not probabilities of success.")
        a, b, c = st.columns(3)
        a.metric("Career paths compared", len(careers))
        b.metric("Top match", results.iloc[0]["career"])
        c.metric("Academic score", f"{marks}%")
        for rank, (_, row) in enumerate(results.iterrows(), 1):
            with st.container(border=True):
                left, right = st.columns([3, 1])
                with left:
                    st.subheader(f"{rank}. {row['career']}")
                    st.write(row["description"])
                    st.markdown(f"**Typical roles:** {row['roles']}")
                    st.markdown(f"**Skills to develop:** {row['learning_skills']}")
                    st.markdown(f"**Suggested learning path:** {row['roadmap']}")
                    st.caption(f"Education pathway: {row['education_path']}")
                with right:
                    st.metric("Relative match", f"{row['match_percent']}%")
                    st.progress(float(row["match_percent"]) / 100)
else:
    st.subheader("How it works")
    x, y, z = st.columns(3)
    x.info("1. Profile\n\nEnter subjects, skills and interests.")
    y.info("2. AI matching\n\nTF-IDF and cosine similarity compare profiles.")
    z.info("3. Recommendations\n\nReview career matches and learning paths.")

st.caption("Educational prototype using a small illustrative career dataset. Validate and expand the data before real-world use.")
