# AI Career Recommendation System

A Streamlit web application prototype using content-based career recommendations.

## Features
- Student profile form for subjects, skills, interests and work preferences
- Career dataset stored in `data/careers.csv`
- TF-IDF text vectorization
- Cosine-similarity career ranking
- Top five recommendations with career descriptions, skills and learning roadmaps

## Run on Windows
1. Extract this ZIP and open the folder in VS Code.
2. Open the VS Code terminal in this folder.
3. Run:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```

4. Open the local URL printed in the terminal (usually http://localhost:8501).

## Technical approach
Student profile text and career descriptions are converted to TF-IDF vectors. Cosine similarity ranks career descriptions against the student's profile. The displayed match percentage is a relative score among the returned results, not a probability of career success.

## Project limitation
This is an educational prototype with an illustrative dataset of 12 careers. It is not a validated psychometric test or professional counselling service. Expand and verify the dataset and evaluate recommendations before real-world use.
