"""Training pipeline for the LoRA adapter."""

from pathlib import Path

from src.config import get_training_config
from src.data import load_dataset, tokenize_dataset
from src.model import (
    load_base_model,
    load_tokenizer,
    prepare_model_for_training,
)


def create_trainer(model, tokenizer, train_dataset, training_config):
    """Create a Hugging Face Trainer for the prepared dataset."""
    # TODO: STUDENT IMPLEMENT
    from transformers import Trainer, TrainingArguments

    training_args = TrainingArguments(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_epochs"],
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=2,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        seed=42,
    )

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )


def train_model():
    """Load data, prepare a LoRA model, train it, and save the adapter."""
    # TODO: STUDENT IMPLEMENT
    config = get_training_config()

    tokenizer = load_tokenizer(config["model_name"])
    model = load_base_model(config["model_name"])

    model.config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_training(model)

    dataset = load_dataset(config["train_path"])
    train_dataset = tokenize_dataset(dataset, tokenizer)

    trainer = create_trainer(
        model,
        tokenizer,
        train_dataset,
        config,
    )

    model.print_trainable_parameters()

    trainer.train()

    output_dir = save_model(model, config["output_dir"])
    tokenizer.save_pretrained(str(output_dir))

    print(f"Training completed. Adapter saved to {output_dir}")

    return output_dir


def save_model(model, output_dir):
    """Save the trained adapter and tokenizer artifacts."""
    # TODO: STUDENT IMPLEMENT
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(output_path))

    return str(output_path)


if __name__ == "__main__":
    train_model()