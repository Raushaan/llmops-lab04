"""Base model and LoRA preparation helpers."""


def load_tokenizer(model_name):
    """Load a tokenizer from Hugging Face."""
    # TODO: STUDENT IMPLEMENT
    from transformers import AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if hasattr(tokenizer, "pad_token") and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_base_model(model_name):
    """Load the base causal language model."""
    # TODO: STUDENT IMPLEMENT
    from transformers import AutoModelForCausalLM  # type: ignore

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Create the PEFT LoRA configuration."""
    # TODO: STUDENT IMPLEMENT
    from peft import LoraConfig, TaskType  # type: ignore

    return LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["c_attn"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        fan_in_fan_out=True,
    )


def prepare_model_for_training(model):
    """Prepare a base model for parameter-efficient training."""
    # TODO: STUDENT IMPLEMENT
    from peft import get_peft_model  # type: ignore

    config = create_lora_config()
    return get_peft_model(model, config)