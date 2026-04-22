from ml.utils import format_keyword_list


def generate_feedback(evaluation: dict) -> dict:
    similarity_score = evaluation["similarity_score_out_of_10"]
    coverage = evaluation["coverage_percentage"]
    missing_keywords = evaluation["missing_keywords"]
    matched_keywords = evaluation["matched_keywords"]
    word_count = evaluation["answer_word_count"]
    classification = evaluation["classification"]

    strengths = []
    suggestions = []

    if similarity_score >= 7:
        strengths.append("Your answer is strongly aligned with the expected answer.")
    elif similarity_score >= 5:
        strengths.append("Your answer is relevant and uses several expected terms.")
    elif similarity_score >= 4:
        strengths.append("Your answer is partially relevant to the expected answer.")
    else:
        suggestions.append("Improve relevance by directly addressing the main question.")

    if coverage >= 70:
        strengths.append("You covered most of the important concepts.")
    elif coverage >= 40:
        suggestions.append("Add a few more expected concepts to make the answer complete.")
    else:
        suggestions.append("Focus on the core concepts expected for this question.")

    if matched_keywords:
        strengths.append(f"Matched concepts: {format_keyword_list(matched_keywords)}.")

    if missing_keywords:
        suggestions.append(f"Include missing concepts: {format_keyword_list(missing_keywords)}.")

    if word_count < 15:
        suggestions.append("The answer is very short. Add explanation and at least one example if suitable.")
    elif word_count >= 35:
        strengths.append("The answer has enough detail for a typed interview response.")

    if classification == "Good":
        summary = "Good answer. It is relevant, covers key concepts, and has enough detail."
    elif classification == "Average":
        summary = "Average answer. It has useful points but needs better coverage or clarity."
    else:
        summary = "Poor answer. It needs more relevant content and stronger concept coverage."

    return {
        "summary": summary,
        "strengths": strengths or ["No major strengths detected yet."],
        "missing_concepts": missing_keywords,
        "suggestions": suggestions or ["Keep the answer concise and maintain the same level of clarity."],
    }