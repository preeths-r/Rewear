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

## Experiment 001 — Baseline CLIP Garment Classification

### Objective

Establish baseline performance for zero-shot garment classification using personally collected wardrobe photographs.

### Model Configuration

- Model: openai/clip-vit-base-patch32
- Approach: Zero-shot image classification
- Prompt template: A photo of a {}.
- Device: CPU
- Additional training: None

### Dataset

10 manually labeled garment photographs representing different clothing categories.

### Results

| Metric                 |       Result |
| ---------------------- | -----------: |
| Images evaluated       |           10 |
| Correct predictions    |            8 |
| Top-1 accuracy         |          80% |
| Top-3 accuracy         |          90% |
| Macro F1               |       0.6970 |
| Average inference time | 1.15 seconds |

### Error Analysis

- Garment 001: Blouse incorrectly classified as dress. Potential causes include visual similarities in fabric, silhouette, or garment positioning.
- Garment 009: Top incorrectly classified as cardigan. The ground-truth label may be too broad or absent from the candidate taxonomy.

### Technical Observations

The pretrained model demonstrated promising zero-shot garment recognition capabilities. However, classification performance depends on the quality of the candidate labels, image characteristics, and consistency of the fashion taxonomy.

### Limitations

- Small development dataset
- Limited examples per garment category
- Potential inconsistencies in ground-truth labels
- Overlapping fashion categories
- Uncalibrated prediction scores

### Next Steps

Validate the fashion taxonomy and investigate whether more descriptive fashion-specific prompts improve classification performance. Evaluate final improvements using a separate held-out dataset.

## Experiment 002 — Fashion-Specific Prompt Engineering

### Objective

Investigate whether descriptive, fashion-specific text prompts improve CLIP's zero-shot garment classification performance.

### Methodology

Compared simple garment category prompts against expanded descriptions containing garment characteristics. Both strategies used the same pretrained CLIP model and development dataset.

### Results

| Metric                 | Baseline | Descriptive |
| ---------------------- | -------: | ----------: |
| Top-1 accuracy         |      80% |         80% |
| Top-3 accuracy         |      90% |         90% |
| Macro F1               |   0.6970 |      0.7333 |
| Average inference time |    1.10s |       1.89s |

### Findings

- Descriptive prompts corrected the blouse-to-dress misclassification.
- Descriptive prompts introduced a new jeans-to-trousers misclassification.
- Garment 009 remained incorrectly classified under both strategies.
- Overall classification accuracy remained unchanged.
- Macro F1 increased slightly.
- The descriptive strategy exhibited higher inference latency in this run.

### Conclusion

Adding semantic detail to prompts does not uniformly improve garment recognition. Different prompt strategies appear to capture different visual and semantic characteristics.

### Limitations

- Small development dataset of 10 photographs.
- Potential inconsistency between ground-truth labels and candidate categories.
- Inference latency was not measured across repeated trials.
- Results have not been validated on an independent test dataset.

### Next Steps

Investigate whether combining baseline and descriptive prediction scores through prompt ensembling improves classification performance.

## Experiment 003 — Prompt Ensemble Classification

### Objective

Investigate whether combining baseline and descriptive prompt strategies improves zero-shot garment classification.

### Methodology

Implemented a weighted score ensemble combining predictions from two prompting strategies using the same pretrained CLIP model.

- Baseline weight: 0.5
- Descriptive weight: 0.5
- Additional model training: None
- Development dataset: 10 manually labeled garment photographs

### Results

| Metric                 | Baseline | Descriptive | Ensemble |
| ---------------------- | -------: | ----------: | -------: |
| Top-1 accuracy         |      80% |         80% |      90% |
| Top-3 accuracy         |      90% |         90% |      90% |
| Macro F1               |   0.6970 |      0.7333 |   0.8667 |
| Average inference time |    1.10s |       1.89s |    2.87s |

### Findings

- The ensemble corrected the blouse misclassification observed in the baseline strategy.
- The ensemble retained the correct jeans prediction that was lost in the descriptive strategy.
- Garment 009 remained misclassified, potentially due to overlapping fashion categories.
- Classification accuracy increased by 10 percentage points.
- Macro F1 increased by approximately 24.35% relative to the baseline.
- Average inference latency increased by approximately 161%.

### Error and Uncertainty Analysis

The ensemble classified garment 001 as a blouse with a score of 48.46%, compared with 48.32% for dress. The narrow prediction margin demonstrates the importance of uncertainty handling and user confirmation.

### Limitations

- Small development dataset.
- No independent held-out evaluation.
- Overlapping garment categories.
- Uncalibrated model scores.
- Increased computational cost from repeated inference.
- Latency measurements have not been repeated under controlled conditions.

### Conclusion

Prompt ensembling demonstrated promising improvements in development-set classification performance. However, additional evaluation is required to establish generalizability and determine whether the accuracy-latency trade-off is appropriate for production.

### Next Steps

Implement uncertainty-aware predictions and extend the garment recognition pipeline to support fashion attribute extraction.
