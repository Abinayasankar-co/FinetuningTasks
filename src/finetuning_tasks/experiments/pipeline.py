"""JSON-driven runner using StratifiedKFold for every experiment."""

from __future__ import annotations

import importlib
import json
import statistics
import sys
from pathlib import Path
from typing import ClassVar

from sklearn.model_selection import StratifiedKFold

from finetuning_tasks.experiments.data_utils import (
    DATA_PATH,
    OUTPUT_ROOT,
    load_experiment_dataset,
)


class ExperimentPipeline:
    EXPERIMENTS: ClassVar[dict[str, str]] = {
        "exp01_tfidf_logreg": "finetuning_tasks.experiments.exp01_tfidf_logreg",
        "exp02_encoder_finetune": "finetuning_tasks.experiments.exp02_encoder_finetune",
        "exp03_unsloth_sft": "finetuning_tasks.experiments.exp03_unsloth_sft",
    }

    def __init__(self, config: dict | str | Path | None = None) -> None:
        self.config = self.parse_json(config)
        self.results: dict[str, dict] = {}

    @staticmethod
    def parse_json(config: dict | str | Path | None) -> dict:
        if config is None:
            return {}
        if isinstance(config, dict):
            return config

        source = str(config).strip()
        if not source.startswith("{"):
            path = Path(source)
            if path.is_file():
                source = path.read_text(encoding="utf-8")
        parsed = json.loads(source)
        if not isinstance(parsed, dict):
            raise TypeError("Pipeline JSON configuration must be an object.")
        return parsed

    def _run_name(self, experiment: str, config: dict) -> str:
        if experiment == "exp02_encoder_finetune":
            model = str(config.get("model_name", "distilbert-base-uncased"))
            short_name = model.split("/")[-1].lower().replace("-", "_")
            return f"{experiment}_{short_name}"
        return experiment

    def _write_summary(self, run_name: str, fold_metrics: list[dict]) -> dict:
        fold_scores = [metric["macro_f1"] for metric in fold_metrics]
        summary = {
            "experiment": run_name,
            "macro_f1": round(statistics.mean(fold_scores), 5),
            "macro_f1_std": round(statistics.pstdev(fold_scores), 5),
            "fold_macro_f1": fold_scores,
        }

        output_dir = OUTPUT_ROOT / run_name
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    def run(self, experiments: str | list[str] | None = None) -> dict[str, dict]:
        """Run every selected experiment using sklearn StratifiedKFold train/test folds."""
        if experiments is None:
            experiments = self.config.get("experiments", "all")
        if isinstance(experiments, str):
            selected = list(self.EXPERIMENTS) if experiments.lower() == "all" else [experiments]
        else:
            selected = list(experiments)

        seed = int(self.config.get("seed", 42))
        n_splits = int(self.config.get("n_splits", 5))

        data_path = Path(self.config.get("data_path", DATA_PATH))
        dataset = load_experiment_dataset(
            data_path=data_path,
            deduplicate=bool(self.config.get("deduplicate", True)),
        )

        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        experiment_configs = self.config.get("experiment_configs", {})
        modules = {}
        run_configs = {}
        fold_metrics = {name: [] for name in selected}
        for name in selected:
            modules[name] = importlib.import_module(self.EXPERIMENTS[name])
            run_config = dict(self.config)
            run_config.update(experiment_configs.get(name, {}))
            run_config["run_name"] = self._run_name(name, run_config)
            run_configs[name] = run_config

        for fold_number, (train_indices, test_indices) in enumerate(
            splitter.split(dataset, dataset["label_id"]),
            start=1,
        ):
            train_df = dataset.iloc[train_indices].reset_index(drop=True)
            test_df = dataset.iloc[test_indices].reset_index(drop=True)
            for name in selected:
                fold_config = dict(run_configs[name])
                fold_config["seed"] = seed + fold_number
                metrics = modules[name].run(
                    fold_config,
                    train_df,
                    test_df,
                    f"fold_{fold_number:02d}",
                )
                fold_metrics[name].append(metrics)

        for name in selected:
            self.results[name] = self._write_summary(
                run_configs[name]["run_name"],
                fold_metrics[name],
            )

        compare = importlib.import_module("finetuning_tasks.experiments.compare_results")
        compare.main()
        return self.results

    def run_if(self, condition: bool, experiments: str | list[str]) -> dict[str, dict]:
        """Notebook-friendly conditional trigger."""
        if condition:
            return self.run(experiments)
        else:
            return self.results


def main() -> None:
    source = sys.argv[1] if len(sys.argv) > 1 else "{}"
    ExperimentPipeline(source).run()


if __name__ == "__main__":
    main()
