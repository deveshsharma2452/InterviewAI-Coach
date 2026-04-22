from typing import Any

from ollama import chat


DEFAULT_MODEL = "llama3.2"


def build_feedback_prompt(evaluation: dict) -> str:
    return f"""
You are an interview coach.

Your task is to help improve a student's typed interview answer.

Question:
{evaluation["question"]}

Ideal Answer:
{evaluation["ideal_answer"]}

User Answer:
{evaluation["user_answer"]}

Current Evaluation Metrics:
- Score out of 10: {evaluation["score_out_of_10"]}
- Classification: {evaluation["classification"]}
- Coverage Percentage: {evaluation["coverage_percentage"]}
- Matched Keywords: {", ".join(evaluation["matched_keywords"]) if evaluation["matched_keywords"] else "None"}
- Missing Keywords: {", ".join(evaluation["missing_keywords"]) if evaluation["missing_keywords"] else "None"}

Try to structure your response using these sections if possible:

SUMMARY:
Short explanation

SUGGESTIONS:
- bullet points

FOLLOW-UP QUESTION:
one question

REWRITTEN ANSWER:
improved version

If exact formatting is not followed, still provide all information clearly.
""".strip()


def parse_ollama_response(text: str) -> dict[str, Any]:
    summary = ""
    suggestions = []
    rewritten_answer = ""
    follow_up_question = ""

    current_section = None
    rewritten_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line:
            continue

        upper = line.upper()

        if "SUMMARY" in upper:
            current_section = "summary"
            cleaned = line.split(":", 1)[1].strip() if ":" in line else ""
            if cleaned:
                summary = cleaned
            continue

        if "SUGGESTIONS" in upper:
            current_section = "suggestions"
            continue

        if "FOLLOW-UP QUESTION" in upper or "FOLLOW UP QUESTION" in upper or "FOLLOW_UP_QUESTION" in upper:
            current_section = "followup"
            cleaned = line.split(":", 1)[1].strip() if ":" in line else ""
            if cleaned:
                follow_up_question = cleaned
            continue

        if "REWRITTEN ANSWER" in upper or "REWRITTEN_ANSWER" in upper or "IMPROVED ANSWER" in upper:
            current_section = "rewritten"
            cleaned = line.split(":", 1)[1].strip() if ":" in line else ""
            if cleaned:
                rewritten_lines.append(cleaned)
            continue

        if current_section == "summary":
            summary += (" " if summary else "") + line
        elif current_section == "suggestions":
            suggestions.append(line.lstrip("- ").strip())
        elif current_section == "followup":
            follow_up_question += (" " if follow_up_question else "") + line
        elif current_section == "rewritten":
            rewritten_lines.append(line)

    rewritten_answer = "\n".join(rewritten_lines).strip()

    if not rewritten_answer:
        rewritten_answer = text.strip()

    return {
        "summary": summary or "No summary generated.",
        "suggestions": suggestions or ["No suggestions generated."],
        "follow_up_question": follow_up_question or "No follow-up question generated.",
        "rewritten_answer": rewritten_answer or "No rewritten answer generated.",
    }


def generate_ollama_feedback(evaluation: dict, model: str = DEFAULT_MODEL) -> dict[str, Any]:
    prompt = build_feedback_prompt(evaluation)

    response = chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    content = response["message"]["content"]
    return parse_ollama_response(content)