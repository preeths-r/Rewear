from pathlib import Path
import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.vision.classifier import GarmentClassifier


# Locate project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data/raw"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate():

    # Load ground-truth labels
    labels = pd.read_csv(
        DATA_DIR / "labels.csv",
        skipinitialspace=True
    )

    # Clean column names
    labels.columns = labels.columns.str.strip().str.lower()

    # Clean text values
    for column in labels.select_dtypes(include="object").columns:
        labels[column] = labels[column].str.strip()

    # Validate required columns
    required_columns = {"filename", "category"}
    missing_columns = required_columns - set(labels.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )
    # Load CLIP once
    classifier = GarmentClassifier()

    results = []

    # Evaluate each garment
    for _, row in labels.iterrows():

        image_path = DATA_DIR / row["filename"]
        actual = row["category"].strip().lower()

        start_time = time.perf_counter()

        predictions = classifier.classify(
            image_path,
            top_k=3
        )

        elapsed = time.perf_counter() - start_time

        predicted = predictions[0]["label"]
        score = predictions[0]["score"]

        top_three = [
            item["label"] for item in predictions
        ]

        correct = actual == predicted

        results.append({
            "filename": row["filename"],
            "actual": actual,
            "predicted": predicted,
            "score": score,
            "correct": correct,
            "top_3": ", ".join(top_three),
            "top_3_correct": actual in top_three,
            "inference_seconds": elapsed
        })

        status = "CORRECT" if correct else "INCORRECT"

        print(
            f"{row['filename']} | "
            f"Actual: {actual} | "
            f"Predicted: {predicted} | "
            f"{status}"
        )

    # Convert results into a table
    df = pd.DataFrame(results)

    # Calculate evaluation metrics
    accuracy = accuracy_score(
        df["actual"],
        df["predicted"]
    )

    macro_f1 = f1_score(
        df["actual"],
        df["predicted"],
        average="macro",
        zero_division=0
    )

    top_3_accuracy = df["top_3_correct"].mean()

    # Display evaluation summary
    print("\nREWEAR | BASELINE EVALUATION")
    print("-" * 40)

    print(f"Images tested: {len(df)}")
    print(f"Correct: {df['correct'].sum()}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Top-3 accuracy: {top_3_accuracy:.2%}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(
        f"Average inference time: "
        f"{df['inference_seconds'].mean():.2f}s"
    )

    # Save results
    output_path = OUTPUT_DIR / "baseline_results.csv"

    df.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    evaluate()
