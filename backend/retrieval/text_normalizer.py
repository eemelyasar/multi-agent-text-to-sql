import re
import unicodedata


def normalize_text(text: str) -> str:

    text = unicodedata.normalize("NFKD", text)

    text = text.casefold().replace("ı", "i")

    text = "".join(
        character
        for character in text
        if not unicodedata.combining(character)
    )

    text = re.sub(r"[\W_]+", " ", text)

    return " ".join(text.split())


def tokenize_text(text: str) -> list[str]:

    normalized = normalize_text(text)

    return normalized.split()


def get_unique_tokens(text: str) -> set[str]:

    return set(tokenize_text(text))
