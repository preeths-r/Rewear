
from pathlib import Path
from PIL import Image
from transformers import pipeline

# 1. Define pretrained AI model
MODEL_NAME = "openai/clip-vit-base-patch32"

# 2. Load the model
classifier = pipeline(
    task="zero-shot-image-classification",
    model=MODEL_NAME,
    device=-1
)

# 3. Define our clothing categories
categories = [
    "top",
    "blouse",
    "sweater",
    "jacket",
    "jeans",
    "trousers",
    "dress",
    "shorts",
    "heels",
    "handbag"
]

# 4. Locate the image
project_root = Path(__file__).resolve().parents[1]
image_path = project_root / "data/raw/trousers.jpeg"

# 5. Open and prepare the image
image = Image.open(image_path).convert("RGB")

# 6. Run AI inference
predictions = classifier(
    image,
    candidate_labels=categories,
    hypothesis_template="A photo of a {}."
)

# 7. Display the top three predictions
print("\nREWEAR - Garment Classification")
print("-" * 35)

for prediction in predictions[:3]:
    label = prediction["label"]
    score = prediction["score"]

    print(f"{label}: {score:.2%}")
