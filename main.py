from pathlib import Path

from ml.evaluator import evaluate_answer
from ml.utils import format_keyword_list, load_questions


DATA_PATH = Path(__file__).resolve().parent / "data" / "questions.csv"


def read_multiline_answer() -> str:
    print("Type your answer below. Press Enter on an empty line to finish.\n")
    lines = []

    while True:
        try:
            line = input()
        except EOFError:
            break

        if line.strip() == "":
            break
        lines.append(line)

    return "\n".join(lines).strip()


def print_evaluation(result: dict) -> None:
    print("\n" + "=" * 60)
    print("MOCK INTERVIEW EVALUATION REPORT")
    print("=" * 60)
    print(f"Question: {result['question']}")
    print(f"Score: {result['score_out_of_10']}/10")
    print(f"TF-IDF Similarity Score: {result['similarity_score_out_of_10']}/10")
    print(f"Keyword Coverage: {result['coverage_percentage']}%")
    print(f"Classification: {result['classification']}")
    print(f"Answer Word Count: {result['answer_word_count']}")

    print("\nMatched Keywords")
    print(format_keyword_list(result["matched_keywords"]))

    print("\nMissing Keywords")
    print(format_keyword_list(result["missing_keywords"]))

    feedback = result["feedback"]
    print("\nFeedback Summary")
    print(feedback["summary"])

    print("\nStrengths")
    for item in feedback["strengths"]:
        print(f"- {item}")

    print("\nSuggestions")
    for item in feedback["suggestions"]:
        print(f"- {item}")

    print("\n" + "=" * 60)


def main() -> None:
    try:
        questions_df = load_questions(DATA_PATH)
    except Exception as error:
        print(f"Could not load dataset: {error}")
        return

    sample_question = questions_df.iloc[0]
    print("AI-Powered Mock Interview Coach")
    print("-" * 60)
    print(f"Category: {sample_question['category']}")
    print(f"Question: {sample_question['question']}")

    user_answer = read_multiline_answer()
    if not user_answer:
        print("No answer entered. Please run again and type an answer.")
        return

    result = evaluate_answer(sample_question, user_answer)
    print_evaluation(result)


if __name__ == "__main__":
    main()
