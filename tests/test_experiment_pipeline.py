import json
import sys
from types import ModuleType

import pandas as pd
import pytest

from finetuning_tasks.experiments import pipeline as pipeline_module
from finetuning_tasks.experiments.data_utils import save_evaluation
from finetuning_tasks.experiments.pipeline import ExperimentPipeline


def test_evaluation_persists_only_macro_f1(tmp_path):
    metrics = save_evaluation(
        "tiny-test",
        [0, 1, 2, 3],
        [0, 1, 2, 3],
        tmp_path,
    )

    assert metrics == {"experiment": "tiny-test", "macro_f1": 1.0}
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert [path.name for path in tmp_path.iterdir()] == ["metrics.json"]


def test_pipeline_routes_each_row_to_one_stratified_test_fold(monkeypatch, tmp_path):
    assert set(ExperimentPipeline.EXPERIMENTS) == {
        "exp01_tfidf_logreg",
        "exp02_encoder_finetune",
        "exp03_unsloth_sft",
    }
    dataset = pd.DataFrame(
        [
            {"text": f"{label}-{index}", "label": label, "label_id": label_id}
            for label_id, label in enumerate(
                ["Books", "Clothing & Accessories", "Electronics", "Household"]
            )
            for index in range(10)
        ]
    )
    monkeypatch.setattr(pipeline_module, "load_experiment_dataset", lambda **_: dataset)
    monkeypatch.setattr(pipeline_module, "OUTPUT_ROOT", tmp_path)

    test_folds = []
    run_ids = []

    def fake_run(config, train_df, test_df, run_id):
        run_ids.append(run_id)
        assert set(train_df["text"]).isdisjoint(test_df["text"])
        assert train_df["label_id"].nunique() == 4
        assert test_df["label_id"].nunique() == 4
        test_folds.extend(test_df["text"])
        return {"macro_f1": 0.7}

    for module_name in ExperimentPipeline.EXPERIMENTS.values():
        fake_module = ModuleType(module_name)
        fake_module.run = fake_run
        monkeypatch.setitem(sys.modules, module_name, fake_module)
    compare_module = ModuleType("finetuning_tasks.experiments.compare_results")
    compare_module.main = lambda: None
    monkeypatch.setitem(
        sys.modules, "finetuning_tasks.experiments.compare_results", compare_module
    )

    result = ExperimentPipeline({"n_splits": 5, "seed": 19}).run("exp01_tfidf_logreg")

    assert sorted(test_folds) == sorted(dataset["text"])
    assert run_ids == [f"fold_{index:02d}" for index in range(1, 6)]
    assert result["exp01_tfidf_logreg"]["macro_f1"] == 0.7
    assert result["exp01_tfidf_logreg"]["macro_f1_std"] == 0.0
    assert (tmp_path / "exp01_tfidf_logreg" / "metrics.json").is_file()


@pytest.mark.parametrize("experiment", ["exp02_encoder_finetune", "exp03_unsloth_sft"])
def test_kfold_routes_each_active_experiment(
    monkeypatch, tmp_path, experiment
):
    dataset = pd.DataFrame(
        [
            {"text": f"{label}-{index}", "label": label, "label_id": label_id}
            for label_id, label in enumerate(
                ["Books", "Clothing & Accessories", "Electronics", "Household"]
            )
            for index in range(10)
        ]
    )
    monkeypatch.setattr(pipeline_module, "load_experiment_dataset", lambda **_: dataset)
    monkeypatch.setattr(pipeline_module, "OUTPUT_ROOT", tmp_path)
    calls = []
    test_folds = []

    def fake_run(config, train_df, test_df, run_id):
        calls.append(run_id)
        assert run_id == f"fold_{len(calls):02d}"
        assert set(train_df["text"]).isdisjoint(test_df["text"])
        test_folds.extend(test_df["text"])
        return {"macro_f1": 0.7}

    module_name = ExperimentPipeline.EXPERIMENTS[experiment]
    module = ModuleType(module_name)
    module.run = fake_run
    monkeypatch.setitem(sys.modules, module_name, module)
    compare_module = ModuleType("finetuning_tasks.experiments.compare_results")
    compare_module.main = lambda: None
    monkeypatch.setitem(
        sys.modules, "finetuning_tasks.experiments.compare_results", compare_module
    )

    result = ExperimentPipeline({"n_splits": 5, "seed": 19}).run(experiment)

    assert calls == [f"fold_{index:02d}" for index in range(1, 6)]
    assert sorted(test_folds) == sorted(dataset["text"])
    assert result[experiment]["fold_macro_f1"] == [0.7] * 5
    assert result[experiment]["macro_f1"] == 0.7
