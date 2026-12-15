from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import (
    Path,
)

import learning

from learning.datasets import (
    records as dataset_records,
    training_export as dataset_training_export,
)


from learning.cli import (
    run_corpus_analysis,
    run_curation,
    run_dataset_promotion,
    run_diversity_gate,
    run_eval_reports,
    run_gateway_eval,
    run_learning_eval,
    run_promotion_gate,
    run_review,
    run_training_preflight,
)

from learning.paths import (
    CORRECTIONS_PATH,
    DATASETS_ROOT,
    EVALUATIONS_ROOT,
    EVALUATION_SUITE_ROOT,
    LEARNING_ROOT,
    PROMOTIONS_ROOT,
    REPOSITORY_ROOT,
    REVIEWS_PATH,
    RUNTIME_LEARNING_ROOT,
    TRAINING_ROOT,
    TRAJECTORIES_PATH,
)


def test_learning_roots_are_derived_from_package_location(
) -> None:

    package_root = (
        Path(
            learning.__file__
        )
        .resolve()
        .parent
    )

    assert (
        LEARNING_ROOT
        == package_root
    )

    assert (
        REPOSITORY_ROOT
        == package_root.parent
    )

    configured_root = os.getenv("JANUS_RUNTIME_LEARNING_ROOT", "").strip()
    expected_runtime_root = (
        Path(configured_root).expanduser()
        if configured_root
        else REPOSITORY_ROOT / ".runtime" / "learning"
    )

    assert RUNTIME_LEARNING_ROOT == expected_runtime_root


def test_runtime_learning_paths_are_canonical(
) -> None:

    assert (
        TRAJECTORIES_PATH
        == (
            RUNTIME_LEARNING_ROOT
            / "trajectories.jsonl"
        )
    )

    assert (
        CORRECTIONS_PATH
        == (
            RUNTIME_LEARNING_ROOT
            / "corrections.jsonl"
        )
    )

    assert (
        REVIEWS_PATH
        == (
            RUNTIME_LEARNING_ROOT
            / "reviews.jsonl"
        )
    )

    assert (
        DATASETS_ROOT
        == (
            RUNTIME_LEARNING_ROOT
            / "datasets"
        )
    )

    assert (
        EVALUATIONS_ROOT
        == (
            RUNTIME_LEARNING_ROOT
            / "evaluations"
        )
    )

    assert (
        PROMOTIONS_ROOT
        == (
            RUNTIME_LEARNING_ROOT
            / "promotions"
        )
    )

    assert (
        TRAINING_ROOT
        == (
            RUNTIME_LEARNING_ROOT
            / "training"
        )
    )


def test_evaluation_suite_path_matches_reorganized_package(
) -> None:

    assert (
        EVALUATION_SUITE_ROOT
        == (
            LEARNING_ROOT
            / "evaluation"
            / "evals"
        )
    )

    assert (
        EVALUATION_SUITE_ROOT.name
        == "evals"
    )

    assert (
        EVALUATION_SUITE_ROOT.parent.name
        == "evaluation"
    )


def test_phase4d_cli_defaults_use_canonical_paths(
) -> None:

    assert (
        run_corpus_analysis
        .DEFAULT_TRAJECTORIES
        == TRAJECTORIES_PATH
    )

    assert (
        run_corpus_analysis
        .DEFAULT_CORRECTIONS
        == CORRECTIONS_PATH
    )

    assert (
        run_corpus_analysis
        .DEFAULT_EVAL_DIRECTORY
        == EVALUATION_SUITE_ROOT
    )

    assert (
        run_review
        .DEFAULT_TRAJECTORIES
        == TRAJECTORIES_PATH
    )

    assert (
        run_review
        .DEFAULT_CORRECTIONS
        == CORRECTIONS_PATH
    )

    assert (
        run_review
        .DEFAULT_REVIEWS
        == REVIEWS_PATH
    )

    assert (
        run_curation
        .DEFAULT_TRAJECTORIES
        == TRAJECTORIES_PATH
    )

    assert (
        run_curation
        .DEFAULT_CORRECTIONS
        == CORRECTIONS_PATH
    )

    assert (
        run_curation
        .DEFAULT_REVIEWS
        == REVIEWS_PATH
    )

    assert (
        run_curation
        .DEFAULT_EVAL_DIRECTORY
        == EVALUATION_SUITE_ROOT
    )

    assert (
        run_diversity_gate
        .DEFAULT_TRAJECTORIES
        == TRAJECTORIES_PATH
    )

    assert (
        run_diversity_gate
        .DEFAULT_CORRECTIONS
        == CORRECTIONS_PATH
    )

    assert (
        run_diversity_gate
        .DEFAULT_REVIEWS
        == REVIEWS_PATH
    )

    assert (
        run_diversity_gate
        .DEFAULT_EVAL_DIRECTORY
        == EVALUATION_SUITE_ROOT
    )

    assert (
        run_dataset_promotion
        .DEFAULT_TRAJECTORIES
        == TRAJECTORIES_PATH
    )

    assert (
        run_dataset_promotion
        .DEFAULT_CORRECTIONS
        == CORRECTIONS_PATH
    )

    assert (
        run_dataset_promotion
        .DEFAULT_REVIEWS
        == REVIEWS_PATH
    )

    assert (
        run_dataset_promotion
        .DEFAULT_DATASETS
        == DATASETS_ROOT
    )

    assert (
        run_dataset_promotion
        .DEFAULT_EVAL_DIRECTORY
        == EVALUATION_SUITE_ROOT
    )


def test_remaining_cli_defaults_use_canonical_paths(
) -> None:

    assert (
        run_eval_reports
        .DEFAULT_ROOT
        == EVALUATIONS_ROOT
    )

    assert (
        run_gateway_eval
        .DEFAULT_SUITE
        == (
            EVALUATION_SUITE_ROOT
            / "core.v1.jsonl"
        )
    )

    assert (
        run_gateway_eval
        .DEFAULT_REPORT_ROOT
        == EVALUATIONS_ROOT
    )

    assert (
        run_learning_eval
        .BOOTSTRAP_REPOSITORY_ROOT
        == REPOSITORY_ROOT
    )

    assert (
        run_learning_eval
        .DEFAULT_SUITE
        == (
            EVALUATION_SUITE_ROOT
            / "core.v1.jsonl"
        )
    )

    assert (
        run_learning_eval
        .DEFAULT_REPORT_ROOT
        == EVALUATIONS_ROOT
    )

    assert (
        run_promotion_gate
        .DEFAULT_REPORT_ROOT
        == EVALUATIONS_ROOT
    )

    assert (
        run_promotion_gate
        .DEFAULT_PROMOTION_ROOT
        == PROMOTIONS_ROOT
    )

    assert (
        run_training_preflight
        .DEFAULT_OUTPUT_ROOT
        == TRAINING_ROOT
    )


def test_dataset_defaults_use_canonical_evaluation_suite_path(
) -> None:

    assert (
        dataset_records
        .DEFAULT_EVAL_DIRECTORY
        == EVALUATION_SUITE_ROOT
    )

    assert (
        dataset_training_export
        .DEFAULT_EVAL_DIRECTORY
        == EVALUATION_SUITE_ROOT
    )


def test_runtime_learning_root_can_be_mounted_as_persistent_deployment_state(
    tmp_path: Path,
) -> None:

    state_root = tmp_path / "janus-state" / "learning"
    environment = os.environ.copy()
    environment["JANUS_RUNTIME_LEARNING_ROOT"] = str(state_root)
    script = (
        "import json; from learning.paths import RUNTIME_LEARNING_ROOT, EVALUATIONS_ROOT, PROMOTIONS_ROOT; "
        "from learning.continual.automation.promotion import DEFAULT_OVERRIDES; "
        "from services.knowledge.licences import TRAINING_TEXT; "
        "print(json.dumps([str(RUNTIME_LEARNING_ROOT), str(EVALUATIONS_ROOT), str(PROMOTIONS_ROOT), "
        "str(DEFAULT_OVERRIDES), str(TRAINING_TEXT)]))"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(result.stdout) == [
        str(state_root),
        str(state_root / "evaluations"),
        str(state_root / "promotions"),
        str(state_root / "continuous" / "serving-overrides.json"),
        str(state_root / "continuous" / "crawl-licensed.txt"),
    ]


def test_runtime_learning_root_keeps_repository_default_when_unset(
) -> None:

    environment = os.environ.copy()
    environment.pop("JANUS_RUNTIME_LEARNING_ROOT", None)
    script = (
        "import json; from learning.paths import REPOSITORY_ROOT, RUNTIME_LEARNING_ROOT; "
        "from learning.continual.automation.promotion import DEFAULT_OVERRIDES; "
        "from services.knowledge.licences import TRAINING_TEXT; "
        "print(json.dumps([str(REPOSITORY_ROOT), str(RUNTIME_LEARNING_ROOT), str(DEFAULT_OVERRIDES), "
        "str(TRAINING_TEXT)]))"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    repository_root, learning_root, overrides, training_text = json.loads(result.stdout)
    default_root = Path(repository_root) / ".runtime" / "learning"
    assert learning_root == str(default_root)
    assert overrides == str(default_root / "continuous" / "serving-overrides.json")
    assert training_text == str(default_root / "continuous" / "crawl-licensed.txt")

