# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

## Evaluation Report

### Experimental Configuration

| Parameter | Value |
|---|---|
| Base Model | sshleifer/tiny-gpt2 |
| Fine-Tuning Method | LoRA (PEFT) |
| Training Examples | 6 |
| Testing Examples | 6 |
| Epochs | 1 |
| Learning Rate | 0.0002 |
| Batch Size | 2 |
| Maximum Sequence Length | 128 |
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| Total Parameters | 102,842 |
| Trainable Parameters | 128 |
| Trainable Percentage | 0.1245% |
| Training Loss | 10.8187 |
| Training Runtime | 0.2193 seconds |

### Model Performance

| Model | Correct Predictions | Total Examples | Accuracy |
|---|---:|---:|---:|
| Base Model | 0 | 6 | 0.00% |
| Fine-Tuned Model | 0 | 6 | 0.00% |

Accuracy Improvement: 0.00 percentage points.

### 1. Did fine-tuning improve the results?

Fine-tuning did not improve classification accuracy. Both the base model and the LoRA fine-tuned model achieved 0% accuracy. Although the fine-tuning process completed successfully and produced adapter artifacts, the training was insufficient to produce meaningful classification predictions.

### 2. Which examples were difficult?

All six evaluation examples were difficult for both models. The models failed to correctly classify performance, authentication, database, networking, deployment, and configuration issues. Instead of producing valid classification labels, they repeatedly generated unrelated words such as "stairs" and "factors."

### 3. What effect did the training data have?

The training dataset contained only six examples, with one example per classification category. This provided very limited information for learning category-specific patterns. After one training epoch, no observable improvement in classification accuracy was achieved. The limited dataset and training duration likely contributed to the poor generalization performance.

### 4. What would you change in the dataset?

The dataset could be improved by adding more diverse examples for each classification category, maintaining balanced class distributions, including realistic production issues, and introducing variations in terminology and sentence structure. A larger independent test dataset would also provide a more reliable evaluation.

### 5. What are the limitations of this experiment?

The experiment uses an extremely small language model that is not instruction-tuned, a limited training dataset, and only one training epoch. Additionally, evaluation relies on exact matching of freely generated labels, which penalizes outputs containing extra or unrelated tokens. These limitations restrict the model's ability to learn and generalize meaningful software issue classifications.

### Conclusion

The experiment successfully demonstrated the complete ModelOps workflow, including dataset preparation, tokenization, parameter-efficient LoRA fine-tuning, adapter saving, and comparative evaluation.

Only 128 out of 102,842 model parameters were trainable, demonstrating the parameter efficiency of LoRA. Although classification accuracy did not improve, the experiment highlights the importance of model capability, training data quality, training configuration, and evaluation methodology.

All 11 unit tests and Ruff linting checks passed successfully.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
