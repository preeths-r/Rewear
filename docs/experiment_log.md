# Rewear — Machine Learning Experiment Log

## Experiment 001: Zero-Shot Garment Classification

### Objective

Evaluate whether a pretrained CLIP model can identify common garment categories from everyday wardrobe photographs without additional model training.

### Hypothesis

CLIP will successfully recognize common clothing categories but may struggle to distinguish visually similar garments.

### Model

- Model: openai/clip-vit-base-patch32
- Approach: Zero-shot image classification
- Framework: PyTorch and Hugging Face Transformers

### Dataset

10 personally collected garment photographs representing different clothing categories.

### Evaluation

- Metric: Top-1 classification accuracy
- Total images tested: 10
- Correct predictions: 8
- Accuracy: 80%

### Observations

- Correctly classified garments: 8
- Incorrectly classified garments: 2
- Potential reasons for incorrect predictions: Garment material or structure

### Limitations

- Small sample size
- Limited variety of garments
- Potential sensitivity to lighting and background
- Predictions depend on the provided candidate labels

### Next Steps

- Expand the test dataset.
- Experiment with different text descriptions.
- Extract garment embeddings.
- Implement visual similarity search.
