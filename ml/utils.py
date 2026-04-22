import re
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"category", "question", "ideal_answer", "keywords"}
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "questions.csv"


def load_questions(csv_path: str | Path | None = None) -> pd.DataFrame:
    path = Path(csv_path) if csv_path else DEFAULT_DATA_PATH

    if not path.exists():
        raise FileNotFoundError(f"Question dataset not found: {path}")

    df = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    df = df.fillna("")
    for column in REQUIRED_COLUMNS:
        df[column] = df[column].astype(str).str.strip()

    df = df[df["question"] != ""].reset_index(drop=True)
    if df.empty:
        raise ValueError("Question dataset does not contain any usable questions.")

    return df


def parse_keywords(raw_keywords: str | list[str]) -> list[str]:
    if isinstance(raw_keywords, list):
        return [keyword.strip() for keyword in raw_keywords if keyword.strip()]

    return [
        keyword.strip()
        for keyword in str(raw_keywords).split(",")
        if keyword.strip()
    ]


def normalize_text(text: str) -> str:
    lowered = str(text).lower()
    cleaned = re.sub(r"[^a-z0-9+#]+", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9_+#]+", str(text)))


def keyword_in_answer(keyword: str, answer: str) -> bool:
    normalized_keyword = normalize_text(keyword)
    normalized_answer = normalize_text(answer)

    if not normalized_keyword or not normalized_answer:
        return False

    if " " in normalized_keyword:
        return f" {normalized_keyword} " in f" {normalized_answer} "

    return normalized_keyword in set(normalized_answer.split())


def format_keyword_list(keywords: list[str]) -> str:
    return ", ".join(keywords) if keywords else "None"
