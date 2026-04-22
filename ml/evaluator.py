from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.feedback import generate_feedback
from ml.utils import count_words, keyword_in_answer, parse_keywords


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "ml" / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "ml" / "vectorizer.pkl"


def load_ml_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def calculate_similarity_score(user_answer: str, ideal_answer: str) -> tuple[float, float]:
    if not user_answer.strip() or not ideal_answer.strip():
        return 0.0, 0.0

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform([ideal_answer, user_answer])
        raw_similarity = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    except ValueError:
        raw_similarity = 0.0

    score_out_of_10 = round(raw_similarity * 10, 2)
    return round(raw_similarity, 4), score_out_of_10


def calculate_keyword_coverage(user_answer: str, expected_keywords: list[str]) -> dict:
    matched_keywords = []
    missing_keywords = []

    for keyword in expected_keywords:
        if keyword_in_answer(keyword, user_answer):
            matched_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)

    if not expected_keywords:
        coverage_percentage = 0.0
    else:
        coverage_percentage = round((len(matched_keywords) / len(expected_keywords)) * 100, 2)

    return {
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "coverage_percentage": coverage_percentage,
    }


def calculate_overall_score(similarity_score_out_of_10: float, coverage_percentage: float) -> float:
    coverage_score_out_of_10 = coverage_percentage / 10
    return round((similarity_score_out_of_10 * 0.6) + (coverage_score_out_of_10 * 0.4), 2)


def classify_answer_ml(user_answer: str) -> tuple[str, bool]:
    model, vectorizer = load_ml_artifacts()

    if model is None or vectorizer is None:
        return "Model Not Loaded", False

    user_vector = vectorizer.transform([user_answer])
    prediction = model.predict(user_vector)[0]
    return str(prediction), True


def fallback_classification(score_out_of_10: float, coverage_percentage: float, word_count: int) -> str:
    if word_count < 8:
        return "Poor"

    if score_out_of_10 >= 7 and coverage_percentage >= 60 and word_count >= 20:
        return "Good"

    if score_out_of_10 >= 4 or coverage_percentage >= 35:
        return "Average"

    return "Poor"


def evaluate_answer(question_row, user_answer: str) -> dict:
    ideal_answer = str(question_row["ideal_answer"])
    expected_keywords = parse_keywords(question_row["keywords"])

    raw_similarity, similarity_score_out_of_10 = calculate_similarity_score(user_answer, ideal_answer)
    keyword_result = calculate_keyword_coverage(user_answer, expected_keywords)

    score_out_of_10 = calculate_overall_score(
        similarity_score_out_of_10,
        keyword_result["coverage_percentage"],
    )

    word_count = count_words(user_answer)

    ml_classification, model_loaded = classify_answer_ml(user_answer)
    if not model_loaded:
        classification = fallback_classification(
            score_out_of_10,
            keyword_result["coverage_percentage"],
            word_count,
        )
    else:
        classification = ml_classification

    evaluation = {
        "category": str(question_row["category"]),
        "question": str(question_row["question"]),
        "ideal_answer": ideal_answer,
        "user_answer": user_answer,
        "raw_similarity": raw_similarity,
        "similarity_score_out_of_10": similarity_score_out_of_10,
        "score_out_of_10": score_out_of_10,
        "coverage_percentage": keyword_result["coverage_percentage"],
        "matched_keywords": keyword_result["matched_keywords"],
        "missing_keywords": keyword_result["missing_keywords"],
        "answer_word_count": word_count,
        "classification": classification,
        "model_loaded": model_loaded,
    }

    evaluation["feedback"] = generate_feedback(evaluation)
    return evaluation