"""Evaluation helpers for base and fine-tuned models."""

from . import config
from .data import load_dataset
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    # TODO: STUDENT IMPLEMENT
    from peft import PeftModel

    model = load_base_model(model_name)
    tokenizer = load_tokenizer(model_name)

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model, tokenizer


def predict(model, tokenizer, text):
    """Generate a label prediction for one issue."""
    # TODO: STUDENT IMPLEMENT
    prompt = f"Issue: {text}\nLabel:"

    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=8,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )

    input_length = len(inputs["input_ids"][0])
    generated_tokens = outputs[0][input_length:]

    prediction = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return prediction.strip().lower()


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy."""
    # TODO: STUDENT IMPLEMENT
    total_examples = len(test_data)
    correct_predictions = 0
    predictions = []

    for example in test_data:
        expected = example["label"].strip().lower()
        predicted = predict(model, tokenizer, example["text"])

        is_correct = predicted == expected

        if is_correct:
            correct_predictions += 1

        predictions.append({
            "text": example["text"],
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct,
        })

    accuracy = (
        correct_predictions / total_examples
        if total_examples
        else 0.0
    )

    return {
        "total_examples": total_examples,
        "correct_predictions": correct_predictions,
        "accuracy": accuracy,
        "predictions": predictions,
    }


if __name__ == "__main__":
    test_data = load_dataset(config.TEST_PATH)

    print("\n===== BASE MODEL =====")

    base_model = load_base_model(config.MODEL_NAME)
    base_tokenizer = load_tokenizer(config.MODEL_NAME)
    base_model.eval()

    base_results = evaluate_model(
        base_model, base_tokenizer, test_data
    )

    for item in base_results["predictions"]:
        print(item)

    print(f"Accuracy: {base_results['accuracy']:.2%}")

    print("\n===== FINE-TUNED MODEL =====")

    model, tokenizer = load_finetuned_model(
        config.MODEL_NAME,
        config.OUTPUT_DIR,
    )

    finetuned_results = evaluate_model(
        model, tokenizer, test_data
    )

    for item in finetuned_results["predictions"]:
        print(item)

    print(f"Accuracy: {finetuned_results['accuracy']:.2%}")

    print("\n===== COMPARISON =====")

    print(f"Base Model: {base_results['accuracy']:.2%}")
    print(f"Fine-Tuned Model: {finetuned_results['accuracy']:.2%}")

    improvement = (
        finetuned_results["accuracy"] - base_results["accuracy"]
    )

    print(f"Accuracy change: {improvement * 100:+.2f} percentage points")