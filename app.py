from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ml.evaluator import evaluate_answer
from ml.utils import load_questions

# SAFE OLLAMA IMPORT (VERY IMPORTANT)
try:
    from llm.ollama_client import generate_ollama_feedback
    OLLAMA_AVAILABLE = True
except Exception:
    generate_ollama_feedback = None
    OLLAMA_AVAILABLE = False


DATA_PATH = Path(__file__).resolve().parent / "data" / "questions.csv"


st.set_page_config(
    page_title="AI-Powered Mock Interview Coach",
    layout="wide",
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return load_questions(DATA_PATH)


def plot_score_chart(result: dict):
    labels = ["Similarity", "Coverage", "Score"]
    values = [
        result["similarity_score_out_of_10"],
        result["coverage_percentage"] / 10,
        result["score_out_of_10"],
    ]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values)
    ax.set_ylim(0, 10)
    ax.set_ylabel("Score out of 10")
    ax.set_title("Evaluation Summary")

    for i, v in enumerate(values):
        ax.text(i, v + 0.2, f"{v:.2f}", ha="center")

    plt.tight_layout()
    return fig


def main():
    st.title("AI-Powered Mock Interview Coach")

    st.write(
        "Evaluate interview answers using ML (TF-IDF + Logistic Regression) "
        "and optionally enhance feedback using a local Ollama model."
    )

    # LOAD DATA
    try:
        questions_df = load_dataset()
    except Exception as e:
        st.error(f"Dataset loading failed: {e}")
        return

    # CATEGORY FILTER
    categories = ["All"] + sorted(questions_df["category"].unique().tolist())
    selected_category = st.selectbox("Select Category", categories)

    if selected_category == "All":
        filtered_df = questions_df
    else:
        filtered_df = questions_df[questions_df["category"] == selected_category]

    # QUESTION SELECT
    selected_question = st.selectbox(
        "Select Question",
        filtered_df["question"].tolist(),
    )

    question_row = filtered_df[filtered_df["question"] == selected_question].iloc[0]

    st.subheader("Question")
    st.write(question_row["question"])

    # USER INPUT
    user_answer = st.text_area("Your Answer", height=180)

    # SIDEBAR (OLLAMA)
    st.sidebar.header("Ollama Settings")

    use_ollama = st.sidebar.checkbox(
        "Enable Ollama Feedback",
        value=False,
        disabled=not OLLAMA_AVAILABLE
    )

    if not OLLAMA_AVAILABLE:
        st.sidebar.warning("Ollama not available")

    ollama_model = st.sidebar.text_input("Model Name", value="llama3.2")

    # BUTTON
    if not st.button("Evaluate"):
        return

    if not user_answer.strip():
        st.warning("Please enter an answer")
        return

    # CORE EVALUATION
    try:
        result = evaluate_answer(question_row, user_answer)
    except Exception as e:
        st.error(f"Evaluation failed: {e}")
        return

    # =====================
    # RESULTS
    # =====================
    st.subheader("Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Score", f"{result['score_out_of_10']}/10")

    with col2:
        st.metric("Coverage", f"{result['coverage_percentage']}%")

    with col3:
        st.metric("Classification", result["classification"])

    if result.get("model_loaded"):
        st.success("Using trained ML model")
    else:
        st.warning("Using fallback logic (model not loaded)")

    # =====================
    # CHART
    # =====================
    st.subheader("Chart")
    st.pyplot(plot_score_chart(result))

    # =====================
    # IDEAL ANSWER
    # =====================
    with st.expander("Ideal Answer"):
        st.write(result["ideal_answer"])

    # =====================
    # SCORING INFO
    # =====================
    with st.expander("How it works"):
        st.write(
            "TF-IDF + cosine similarity evaluates relevance. "
            "Logistic Regression classifies answer quality."
        )

    # =====================
    # OLLAMA SECTION
    # =====================
    if use_ollama and OLLAMA_AVAILABLE:
        st.subheader("Ollama Feedback")

        try:
            with st.spinner("Generating feedback..."):
                ollama_feedback = generate_ollama_feedback(result, model=ollama_model)

            st.write("Summary")
            st.write(ollama_feedback.get("summary", ""))

            st.write("Suggestions")
            for s in ollama_feedback.get("suggestions", []):
                st.write(f"- {s}")

            st.subheader("Follow-up Question")
            st.info(ollama_feedback.get("follow_up_question", ""))

            st.subheader("Improved Answer")

            improved = ollama_feedback.get("rewritten_answer", "")

            st.text_area(
                "Better Answer",
                value=improved,
                height=220
            )

            st.download_button(
                "Download Answer",
                improved,
                file_name="improved_answer.txt"
            )

        except Exception as e:
            st.error(f"Ollama failed: {e}")


if __name__ == "__main__":
    main()