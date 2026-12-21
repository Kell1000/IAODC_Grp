import re


def anonymize_text(text):
    # Mask email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL]",
        text
    )

    # Mask Moroccan phone numbers
    text = re.sub(
        r"(?<!\w)(?:\+212|00212|0)[567](?:[\s.-]?\d){8}(?!\w)",
        "[PHONE]",
        text
    )

    # Mask Moroccan CIN identifiers
    text = re.sub(
        r"\b[A-Z]{1,2}\d{5,8}\b",
        "[ID]",
        text
    )

    # Mask order identifiers
    text = re.sub(
        r"\bCMD-\d+\b",
        "[ORDER_ID]",
        text
    )

    return text


def anonymize(data):
    if isinstance(data, str):
        return anonymize_text(data)

    if isinstance(data, dict):
        return {
            key: anonymize(value)
            for key, value in data.items()
        }

    if isinstance(data, list):
        return [anonymize(item) for item in data]

    return data


if __name__ == "__main__":
    message = (
        "Mon email est client@example.com, "
        "mon telephone est 0612345678, "
        "ma CIN est AB123456 "
        "et ma commande est CMD-1024."
    )

    print("Original :", message)
    print("Anonymise :", anonymize(message))