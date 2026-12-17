from pathlib import Path

from PIL import Image
from transformers import pipeline

from src.config import (
    MODEL_NAME,
    GARMENT_CATEGORIES,
    GARMENT_DESCRIPTIONS
)


class GarmentClassifier:

    def __init__(self):
        print("Loading Rewear vision model...")

        self.model = pipeline(
            task="zero-shot-image-classification",
            model=MODEL_NAME,
            device=-1
        )

    def _predict(self, image, strategy):

        if strategy == "baseline":
            candidate_labels = GARMENT_CATEGORIES

        elif strategy == "descriptive":
            candidate_labels = [
                f"{category}, {GARMENT_DESCRIPTIONS[category]}"
                if category in GARMENT_DESCRIPTIONS
                else category
                for category in GARMENT_CATEGORIES
            ]

        else:
            raise ValueError(
                f"Unknown prompt strategy: {strategy}"
            )

        label_mapping = dict(
            zip(candidate_labels, GARMENT_CATEGORIES)
        )

        predictions = self.model(
            image,
            candidate_labels=candidate_labels,
            hypothesis_template="A photo of a {}."
        )

        return [
            {
                "label": label_mapping[item["label"]],
                "score": item["score"]
            }
            for item in predictions
        ]

    def classify(
        self,
        image_path,
        top_k=3,
        strategy="baseline",
        baseline_weight=0.5
    ):

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        if strategy != "ensemble":
            return self._predict(
                image, strategy
            )[:top_k]

        if not 0 <= baseline_weight <= 1:
            raise ValueError(
                "Baseline weight must be between 0 and 1."
            )

        baseline = self._predict(image, "baseline")
        descriptive = self._predict(image, "descriptive")

        baseline_scores = {
            item["label"]: item["score"]
            for item in baseline
        }

        descriptive_scores = {
            item["label"]: item["score"]
            for item in descriptive
        }

        descriptive_weight = 1 - baseline_weight

        combined = []

        for category in GARMENT_CATEGORIES:

            score = (
                baseline_weight * baseline_scores[category]
                + descriptive_weight * descriptive_scores[category]
            )

            combined.append({
                "label": category,
                "score": score
            })

        combined.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return combined[:top_k]


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    image_path = (
        project_root / "data/raw/garment_001.jpeg"
    )

    classifier = GarmentClassifier()

    for strategy in [
        "baseline",
        "descriptive",
        "ensemble"
    ]:

        results = classifier.classify(
            image_path,
            strategy=strategy
        )

        print(f"\nStrategy: {strategy}")
        print("-" * 35)

        for result in results:
            print(
                f"{result['label']}: "
                f"{result['score']:.2%}"
            )