import re

SENTENCE_PATTERN = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bProf)(?<!\bSr)(?<!\bJr)"
    r"(?<!\bSt)(?<!\bvs)(?<!\betc)(?<!\be\.g)(?<!\bi\.e)"
    r"(?<=[.!?])\s+"
)


def split_into_sentences(text: str) -> list[str]:
    raw_sentences = SENTENCE_PATTERN.split(text.strip())

    cleaned_sentences = []
    for sentence in raw_sentences:
        alpha_only = re.sub(r"[^a-zA-Z\s]", "", sentence)
        normalized = re.sub(r"\s+", " ", alpha_only).strip().lower()

        if normalized:
            cleaned_sentences.append(normalized)

    return cleaned_sentences
