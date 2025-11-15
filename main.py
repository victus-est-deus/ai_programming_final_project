from __future__ import annotations

import atexit
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from data_utils import DatasetSplits, create_splits, dataset_overview, load_dataset
from evaluation import (
    compute_confusion,
    evaluate_predictions,
    format_confusion_matrix,
    save_metrics_report,
    save_predictions,
)
from modeling import BaselineClassifier, DistilBertClassifier

DATA_PATH = Path("data/train.csv")
LOG_PATH = Path("logs/session.log")


class TeeStream:

    def __init__(self, original, log_file):
        self.original = original
        self.log_file = log_file

    def write(self, data: str) -> None:
        self.original.write(data)
        self.log_file.write(data)

    def flush(self) -> None:
        self.original.flush()
        self.log_file.flush()


def setup_logging(log_path: Path) -> None:

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")
    log_file.write(f"\n--- Session start {datetime.now().isoformat()} ---\n")
    log_file.flush()
    sys.stdout = TeeStream(sys.stdout, log_file)
    sys.stderr = TeeStream(sys.stderr, log_file)
    atexit.register(log_file.close)


class ToxicCommentApp:

    def __init__(self) -> None:
        self.dataset: Optional[pd.DataFrame] = None
        self.splits: Optional[DatasetSplits] = None
        self.baseline_model: Optional[BaselineClassifier] = None
        self.transformer_model: Optional[DistilBertClassifier] = None
        self.metrics: Dict[str, Dict[str, float]] = {}

    # ---------------------------- Menu Helpers ---------------------------- #
    def run(self) -> None:

        print("=== Toxic Comment Detection Console ===")
        while True:
            self._print_menu()
            choice = input("Select an option: ").strip()
            try:
                if choice == "1":
                    self._handle_load_data()
                elif choice == "2":
                    self._handle_show_stats()
                elif choice == "3":
                    self._handle_train_baseline()
                elif choice == "4":
                    self._handle_train_transformer()
                elif choice == "5":
                    self._handle_compare_models()
                elif choice == "6":
                    self._handle_export_reports()
                elif choice == "7":
                    self._handle_model_justification()
                elif choice == "8":
                    self._handle_evaluate_custom_comment()
                elif choice.lower() in {"9", "q", "quit", "exit"}:
                    print("Goodbye!")
                    break
                else:
                    print("Invalid choice, please try again.")
            except Exception as exc:  # noqa: BLE001
                print(f"[Error] {exc}")

    @staticmethod
    def _print_menu() -> None:
        print(
            "\n1 - Load dataset"
            "\n2 - Show dataset stats"
            "\n3 - Train TF-IDF + Logistic Regression baseline"
            "\n4 - Fine-tune DistilBERT transformer"
            "\n5 - Compare trained models"
            "\n6 - Export metrics/predictions"
            "\n7 - Model justification"
            "\n8 - Evaluate comment"
            "\n9 - Exit"
        )

    # ---------------------------- Menu Actions ---------------------------- #
    def _handle_load_data(self) -> None:
        sample_size = self._prompt_int(
            "Sample size for quick experiments (press Enter for full dataset): ",
            default=None,
        )
        test_size_percent = self._prompt_int(
            "Test size percentage (default=20): ",
            default=20,
        )
        test_size = test_size_percent / 100 if test_size_percent else 0.2
        print("Loading data ...")
        self.dataset = load_dataset(
            DATA_PATH,
            sample_size=sample_size,
            random_state=42,
        )
        self.splits = create_splits(self.dataset, test_size=test_size, random_state=42)
        print(
            f"Loaded {len(self.dataset)} rows. "
            f"Train size: {len(self.splits.x_train)}, Test size: {len(self.splits.x_test)}"
        )

    def _handle_show_stats(self) -> None:
        df = self._require_dataset()
        stats = dataset_overview(df)
        print("\nDataset Overview")
        for key, value in stats.items():
            print(f"- {key}: {value}")

    def _handle_train_baseline(self) -> None:
        splits = self._require_splits()
        print("Training baseline classifier...")
        self.baseline_model = BaselineClassifier()
        self.baseline_model.fit(splits.x_train, splits.y_train)
        preds = self.baseline_model.predict(splits.x_test)
        scores = self.baseline_model.predict_proba(splits.x_test)
        metrics = evaluate_predictions(splits.y_test, preds, scores)
        self.metrics["baseline"] = metrics
        matrix = compute_confusion(splits.y_test, preds)
        print(format_confusion_matrix(matrix))
        print("Baseline metrics:")
        for name, value in metrics.items():
            print(f"- {name}: {value:.4f}")
        save_predictions(
            splits.x_test,
            splits.y_test,
            preds,
            scores,
            Path("outputs/baseline_predictions.csv"),
        )

    def _handle_train_transformer(self) -> None:
        splits = self._require_splits()
        max_samples = self._prompt_int(
            "How many training samples should DistilBERT use? (default=4000): ",
            default=4000,
        )
        epochs = self._prompt_int("Number of epochs? (default=1): ", default=1)
        batch_size = self._prompt_int("Batch size? (default=16): ", default=16)
        print(
            "Fine-tuning DistilBERT. This can take several minutes depending on hardware..."
        )
        train_subset = self._build_training_subset(max_samples)
        val_subset = self._build_validation_subset(2000)

        self.transformer_model = DistilBertClassifier(
            epochs=epochs,
            batch_size=batch_size,
        )
        self.transformer_model.fit(
            train_subset["comment_text"],
            train_subset["label"],
            val_subset["comment_text"],
            val_subset["label"],
        )
        preds = self.transformer_model.predict(splits.x_test)
        scores = self.transformer_model.predict_proba(splits.x_test)
        metrics = evaluate_predictions(splits.y_test, preds, scores)
        self.metrics["distilbert"] = metrics
        matrix = compute_confusion(splits.y_test, preds)
        print(format_confusion_matrix(matrix))
        print("DistilBERT metrics:")
        for name, value in metrics.items():
            print(f"- {name}: {value:.4f}")
        save_predictions(
            splits.x_test,
            splits.y_test,
            preds,
            scores,
            Path("outputs/distilbert_predictions.csv"),
        )

    def _handle_compare_models(self) -> None:
        if not self.metrics:
            print("No models evaluated yet.")
            return
        print("\nModel comparison (higher is better)")
        for model_name, values in self.metrics.items():
            print(f"{model_name.upper()}:")
            for metric, score in values.items():
                print(f"  - {metric}: {score:.4f}")

    def _handle_export_reports(self) -> None:
        if not self.metrics:
            print("No metrics to export yet.")
            return
        destination = save_metrics_report(self.metrics, Path("reports/metrics.json"))
        print(f"Metrics exported to {destination}")

    def _handle_model_justification(self) -> None:
        if "baseline" not in self.metrics:
            print("Train at least one model first.")
            return
        baseline = self.metrics.get("baseline", {})
        bert = self.metrics.get("distilbert")
        print("\nModel Selection Justification")
        print(
            "The TF-IDF + Logistic Regression model is fast to train and creates a"
            " strong baseline leveraging interpretable linear coefficients."
        )
        print(
            "It handles class imbalance through class weights and sample weighting,"
            " resulting in reliable recall even for the minority toxic class."
        )
        print(
            f"Baseline performance -> F1: {baseline.get('f1', 0):.4f}, "
            f"ROC-AUC: {baseline.get('roc_auc', 0):.4f}"
        )
        if bert:
            print(
                "DistilBERT leverages contextual embeddings and typically provides"
                " higher recall on nuanced toxicity. "
                f"DistilBERT F1: {bert.get('f1', 0):.4f}, "
                f"ROC-AUC: {bert.get('roc_auc', 0):.4f}"
            )
            better_model = (
                "DistilBERT" if bert.get("f1", 0) > baseline.get("f1", 0) else "Baseline"
            )
            print(f"Recommended production model: {better_model}")
        else:
            print(
                "DistilBERT not yet trained; recommend baseline for fast iteration."
            )

    def _handle_evaluate_custom_comment(self) -> None:
        if self.baseline_model is None and self.transformer_model is None:
            print("Please train at least one model first (options 3 or 4).")
            return

        text = input("\nType a comment to evaluate:\n> ").strip()
        if not text:
            print("Empty comment, nothing to evaluate.")
            return

        print("\n=== Prediction for your comment ===")
        print(f"Text: {text!r}\n")

        if self.baseline_model is not None:
            baseline_pred = int(self.baseline_model.predict([text])[0])
            baseline_score = float(self.baseline_model.predict_proba([text])[0])
            baseline_label = "toxic" if baseline_pred == 1 else "non-toxic"
            print(
                "Baseline (TF-IDF + Logistic Regression): "
                f"{baseline_label} (score = {baseline_score:.4f})"
            )
        else:
            print("Baseline model has not been trained yet.")

        if self.transformer_model is not None:
            bert_pred = int(self.transformer_model.predict([text])[0])
            bert_score = float(self.transformer_model.predict_proba([text])[0])
            bert_label = "toxic" if bert_pred == 1 else "non-toxic"
            print(
                "DistilBERT: "
                f"{bert_label} (score = {bert_score:.4f})"
            )
        else:
            print("DistilBERT model has not been trained yet.")

    # ---------------------------- Helper Methods ---------------------------- #
    def _build_training_subset(self, max_samples: Optional[int]) -> pd.DataFrame:
        splits = self._require_splits()
        data = pd.DataFrame(
            {"comment_text": splits.x_train, "label": splits.y_train}
        )
        if max_samples and max_samples < len(data):
            data = data.sample(n=max_samples, random_state=42)
        return data.reset_index(drop=True)

    def _build_validation_subset(self, max_samples: int) -> pd.DataFrame:
        splits = self._require_splits()
        data = pd.DataFrame(
            {"comment_text": splits.x_test, "label": splits.y_test}
        )
        size = min(max_samples, len(data))
        return data.sample(n=size, random_state=42).reset_index(drop=True)

    def _require_dataset(self) -> pd.DataFrame:
        if self.dataset is None:
            raise RuntimeError("Please load the dataset first.")
        return self.dataset

    def _require_splits(self) -> DatasetSplits:
        if self.splits is None:
            raise RuntimeError("Please load the dataset first (option 1).")
        return self.splits

    @staticmethod
    def _prompt_int(prompt: str, default: Optional[int]) -> Optional[int]:
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            raise ValueError("Please type an integer or press Enter.")


def main() -> None:
    setup_logging(LOG_PATH)
    app = ToxicCommentApp()
    app.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
