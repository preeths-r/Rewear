
from pathlib import Path

from PIL import Image
from transformers import pipeline

from src.config import MODEL_NAME, GARMENT_CATEGORIES


class GarmentClassifier:

    def __init__(self):
        print("Loading Rewear vision model...")

        self.model = pipeline(
            task="zero-shot-image-classification",
            model=MODEL_NAME,
            device=-1
        )

    def classify(self, image_path, top_k=3):

        image = Image.open(image_path).convert("RGB")

        predictions = self.model(
            image,
            candidate_labels=GARMENT_CATEGORIES,
            hypothesis_template="A photo of a {}."
        )

        return predictions[:top_k]


if __name__ == "__main__": 

    project_root = Path(__file__).resolve().parents[2]

    image_path = (
        project_root / "data/raw/garment_001.jpeg"
    )

    classifier = GarmentClassifier()

    results = classifier.classify(image_path)

    print("\nREWEAR | Garment Classification")
    print("-" * 35)

    for result in results:
        print(
            f"{result['label']}: "
            f"{result['score']:.2%}"
        )