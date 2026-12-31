---
name: repository-walkthrough
description: Walk through a repository by mapping structure, entry points, data flow, risks, validation gaps, and a concrete implementation roadmap.
---

# Repository Walkthrough

Use this skill when asked to analyze a repository, explain its architecture, or turn multiple experiments into one maintainable pipeline.

## 1. Establish scope

- Identify the repository root and current branch.
- Inventory source, tests, configuration, documentation, data, generated artifacts, and notebooks.
- Separate tracked files from untracked or generated files.
- Read the project manifest and container configuration before inferring dependencies.
- Note absolute paths, environment assumptions, and hardware assumptions.

## 2. Trace execution paths

- Find CLI entry points, `main()` functions, notebook entry points, and scripts.
- Trace data loading, preprocessing, splitting, training, evaluation, artifact saving, and reporting.
- Identify shared helpers versus duplicated logic.
- Follow artifact dependencies, such as one experiment consuming another experiment's outputs.
- Call out the expected command to run the repository and any commands that cannot work from the current checkout.

## 3. Assess correctness

- Verify data formats and encodings rather than trusting filenames.
- Check train/validation/test isolation, deduplication, stratification, leakage, and cache keys.
- Compare experiment configurations for seed, split, metrics, label mapping, and evaluation sample coverage.
- Inspect model and probability shapes before ensemble use.
- Check whether calibration, fallback labels, and unknown predictions are handled consistently.
- Separate confirmed findings from recommendations.

## 4. Assess engineering quality

- Look for tests, CI workflows, lint/type configuration, and reproducibility documentation.
- Check whether paths are portable and whether generated directories are ignored.
- Identify duplicated code and unclear ownership.
- Verify that dependencies match the declared execution environment.
- Note notebook-only workflows that should be promoted into maintained Python modules.

## 5. Produce a walkthrough

Give the user:

1. A concise repository map.
2. The observed end-to-end execution flow.
3. Confirmed strengths.
4. Confirmed risks or blockers.
5. A prioritized implementation roadmap.

## 6. For experiment consolidation

Recommend a unified pipeline with these stages:

1. Configuration and validation.
2. Dataset acquisition and format validation.
3. Canonical deterministic train/validation/test split creation.
4. Experiment registry and a common runner interface.
5. Training backends for TF-IDF, encoder, SFT, and ensemble.
6. Unified evaluation and artifact manifest.
7. Comparison and reporting.
8. Optional cache/resume support.
9. Tests and CI smoke checks.

Keep the shared contract explicit:

- Stable experiment IDs and run IDs.
- Same labels and label IDs.
- Same split identity and seed.
- Same test data for comparable metrics.
- Explicit handling of reduced evaluation sets.
- JSON or YAML configuration with CLI overrides.
- Versioned models, metrics, probabilities, reports, and environment metadata.
- Failure isolation so a missing optional model does not silently change ensemble composition.
