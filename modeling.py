from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import torch
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


@dataclass
class TrainingResult:

    name: str
    model: object
    extra: Dict[str, float]


class BaselineClassifier:

    def __init__(self, max_features: int = 50000) -> None:
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=max_features,
                        ngram_range=(1, 2),
                        min_df=3,
                        stop_words="english",
                    ),
                ),
                (
                    "logreg",
                    LogisticRegression(
                        max_iter=300,
                        class_weight="balanced",
                        solver="liblinear",
                    ),
                ),
            ]
        )

    def fit(self, texts: Iterable[str], labels: Iterable[int]) -> None:

        labels = np.array(list(labels))
        sample_weight = compute_sample_weight("balanced", labels)
        self.pipeline.fit(
            list(texts),
            labels,
            logreg__sample_weight=sample_weight,
        )

    def predict(self, texts: Iterable[str]) -> np.ndarray:
        return self.pipeline.predict(list(texts))

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        return self.pipeline.predict_proba(list(texts))[:, 1]


class DistilBertClassifier:

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        epochs: int = 1,
        batch_size: int = 16,
        learning_rate: float = 5e-5,
        max_length: int = 128,
        output_dir: Path | str = "artifacts/distilbert",
        seed: int = 42,
    ) -> None:
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_length = max_length
        self.output_dir = Path(output_dir)
        self.seed = seed

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
        )
        self.trainer: Optional[Trainer] = None

    def _prepare_dataset(self, texts: Iterable[str], labels: Iterable[int]):

        text_list = list(texts)
        label_list = list(map(int, labels))
        data_dict = {
            "text": text_list,
            "label": label_list,
        }
        dataset = Dataset.from_dict(data_dict)

        def tokenize(batch):
            return self.tokenizer(
                batch["text"],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
            )

        dataset = dataset.map(tokenize, batched=True)
        columns = ["input_ids", "attention_mask", "label"]
        extra_cols = [col for col in dataset.column_names if col not in columns]
        if extra_cols:
            dataset = dataset.remove_columns(extra_cols)
        dataset.set_format(type="torch", columns=columns)
        return dataset

    def fit(
        self,
        texts: Iterable[str],
        labels: Iterable[int],
        validation_texts: Iterable[str],
        validation_labels: Iterable[int],
    ) -> None:

        train_dataset = self._prepare_dataset(texts, labels)
        eval_dataset = self._prepare_dataset(validation_texts, validation_labels)

        training_args = self._build_training_arguments()

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
        )

        self.trainer.train()

    def predict(self, texts: Iterable[str]) -> np.ndarray:
        if self.trainer is None:
            raise RuntimeError("Model must be trained before calling predict().")

        text_list = list(texts)
        dataset = self._prepare_dataset(text_list, [0] * len(text_list))
        outputs = self.trainer.predict(dataset)
        preds = np.argmax(outputs.predictions, axis=1)
        return preds

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        if self.trainer is None:
            raise RuntimeError("Model must be trained before calling predict_proba().")

        text_list = list(texts)
        dataset = self._prepare_dataset(text_list, [0] * len(text_list))
        outputs = self.trainer.predict(dataset)
        scores = torch.softmax(torch.tensor(outputs.predictions), dim=1)[:, 1]
        return scores.numpy()

    def _build_training_arguments(self) -> TrainingArguments:

        base_kwargs = {
            "output_dir": str(self.output_dir),
            "per_device_train_batch_size": self.batch_size,
            "per_device_eval_batch_size": self.batch_size,
            "num_train_epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "seed": self.seed,
        }
        optional_kwargs = {
            "evaluation_strategy": "epoch",
            "save_strategy": "no",
            "logging_strategy": "epoch",
            "load_best_model_at_end": False,
        }

        params = inspect.signature(TrainingArguments.__init__).parameters
        for key, value in optional_kwargs.items():
            if key in params:
                base_kwargs[key] = value

        return TrainingArguments(**base_kwargs)
