"""Dataset loading, preparation, and tokenization helpers."""

import json

from src.config import MAX_LENGTH


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    # TODO: STUDENT IMPLEMENT
    with open(path, encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Dataset must be a list of examples.")

    return [prepare_example(example) for example in dataset]


def prepare_example(example):
    """Validate and normalize one issue example."""
    # TODO: STUDENT IMPLEMENT
    if not isinstance(example, dict):
        raise ValueError("Example must be a dictionary.")

    text = example.get("text")
    label = example.get("label")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Example text must be non-empty.")

    if not isinstance(label, str) or not label.strip():
        raise ValueError("Example label must be non-empty.")

    return {
        "text": text.strip(),
        "label": label.strip().lower(),
    }


def tokenize_dataset(dataset, tokenizer):
    """Tokenize prepared examples with a Hugging Face tokenizer."""
    # TODO: STUDENT IMPLEMENT
    tokenized_dataset = []

    for example in dataset:
        example = prepare_example(example)

        text = (
            f"Issue: {example['text']}\n"
            f"Label: {example['label']}"
        )

        tokens = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )

        tokens["labels"] = [
            token_id if mask == 1 else -100
            for token_id, mask in zip(
                tokens["input_ids"],
                tokens["attention_mask"],
            )
        ]

        tokenized_dataset.append(tokens)

    return tokenized_dataset