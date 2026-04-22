# AI-Powered Mock Interview Coach

AI-Powered Mock Interview Coach is a Python-based mini project that helps students practice typed interview answers in a structured way. The system compares a user answer with an ideal answer, checks expected concept coverage, calculates a score, classifies the answer quality, and generates feedback for improvement.

The project uses Natural Language Processing and Machine Learning techniques such as TF-IDF, cosine similarity, and Logistic Regression. It also includes optional local LLM-based feedback using Ollama.

## Features

- Category filter for HR, Technical, and Behavioral questions
- Question selection from a CSV dataset
- Typed answer input
- TF-IDF vectorization and cosine similarity scoring
- Overall answer score using similarity and keyword coverage
- Keyword and concept coverage detection
- Good / Average / Poor answer classification using Logistic Regression
- Fallback rule-based classification if model files are not available
- Deterministic feedback with strengths and suggestions
- Streamlit dashboard
- Terminal-based version
- Optional local Ollama feedback for enhanced suggestions and rewritten answers

## Tech Stack

- Python
- pandas
- scikit-learn
- Streamlit
- matplotlib
- joblib
- Ollama (optional)

## Project Structure

```text
mock_interview_coach/
│
├── data/
│   ├── questions.csv
│   └── training_data.csv
│
├── ml/
│   ├── __init__.py
│   ├── model.py
│   ├── evaluator.py
│   ├── feedback.py
│   └── utils.py
│
├── llm/
│   ├── __init__.py
│   └── ollama_client.py
│
├── app.py
├── main.py
├── requirements.txt
└── README.md