import json
import subprocess
import sys
from pathlib import Path

import optuna
import pytest
import yaml
from optuna.trial import TrialState

from codes.tune import slurm


@pytest.fixture
def config():
    return {
        "tuning_id": "slurm_example",
        "seed": 42,
        "dataset": {"name": "dummy", "use_optimal_params": False},
        "time_pruning": False,
        "prune": False,
        "surrogates": [
            {
                "name": "FullyConnected",
                "epochs": 2,
                "batch_size": 8,
                "trials": 2,
                "optuna_params": {"hidden_size": {"type": "int", "low": 2, "high": 4}},
            },
            {"name": "MultiONet", "epochs": 2, "batch_size": 8, "trials": 2},
        ],
        "postgres_config": {"password": "top-secret-token-409"},
    }


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets" / "dummy").mkdir(parents=True)
    (tmp_path / "datasets" / "dummy" / "data.hdf5").touch()
    storage = optuna.storages.InMemoryStorage()
    monkeypatch.setattr(
        slurm, "_storage", lambda metadata=None, *, create=True: storage
    )
    monkeypatch.setattr(
        slurm,
        "validate_execution_settings",
        lambda device, threads: __import__("torch").device(device),
    )
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "123")
    return tmp_path / "study.json", storage


def test_prepare_freezes_config_and_rejects_changes(config, setup):
    path, storage = setup
    with pytest.raises(ValueError, match="Select exactly one"):
        slurm.prepare(config, path, None, None)
    slurm.prepare(config, path, "FullyConnected", None)
    data = json.loads(path.read_text())
    assert data["study_name"] == "slurm_example_fullyconnected"
    assert data["max_attempts"] == 4
    assert "inference_timing" not in data["config"]
    assert "top-secret-token-409" not in path.read_text()
    slurm.prepare(config, path, "FullyConnected", None)
    config["surrogates"][0]["epochs"] = 3
    with pytest.raises(ValueError, match="different configuration"):
        slurm.prepare(config, path, "FullyConnected", None)
    study = optuna.load_study(study_name=data["study_name"], storage=storage)
    assert study.user_attrs[slurm.STUDY_FINGERPRINT]


@pytest.mark.parametrize(
    ("settings", "array_spec", "mode"),
    [
        ({}, "0-1%1", "trial"),
        ({"workers": 3}, "0-1%3", "trial"),
        ({"array_size": 1, "max_parallel": 2}, "0%2", "trial"),
        ({"mode": "pool", "workers": 3}, "0-2", "pool"),
    ],
)
def test_submit_prepares_selected_study(
    config, setup, monkeypatch, settings, array_spec, mode
):
    import run_tuning

    config["slurm"] = {"cpus_per_task": 2, **settings}
    submitted = []

    def run(command, **kwargs):
        assert command[0] == "sbatch"
        submitted.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="7654\n", stderr="")

    monkeypatch.setattr("codes.slurm.subprocess.run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_tuning.py", "--slurm", "submit", "--study", "FullyConnected"],
    )
    monkeypatch.setattr(run_tuning, "load_yaml_config", lambda _: config)
    run_tuning.main()
    command = submitted[0]
    manifest = Path("tuned/slurm_example/slurm_example_fullyconnected.slurm.json")
    assert f"--array={array_spec}" in command
    assert "--cpus-per-task=2" in command
    assert "--job-name=codes-tune-slurm_example_fullyconnected" in command
    worker = command[command.index("--wrap") + 1]
    assert "--cpu-threads 2" in worker
    assert str(manifest.resolve()) in worker
    assert ("--slurm-mode pool" in worker) == (mode == "pool")
    assert ("--no-requeue" in command) == (mode == "trial")
    assert "slurm" not in json.loads(manifest.read_text())["config"]


def test_singular_config_uses_model_suffixed_study_name(config, setup):
    path, storage = setup
    config.pop("surrogates")
    config["surrogate"] = {"name": "FullyConnected"}
    slurm.prepare(config, path, None, None)
    data = json.loads(path.read_text())
    assert data["study_name"] == "slurm_example_fullyconnected"
    assert optuna.load_study(study_name="slurm_example_fullyconnected", storage=storage)


def test_multiobjective_slurm_manifest_freezes_timing_settings(config, setup):
    path, _ = setup
    config["multi_objective"] = True
    slurm.prepare(config, path, "FullyConnected", None)
    data = json.loads(path.read_text())
    assert data["config"]["inference_timing"] == {"batch_size": 512}


def test_multiobjective_tpe_manifest_reloads_and_worker_checks_sampler(config, setup):
    path, storage = setup
    config["multi_objective"] = True
    config["sampler"] = "tpe"
    slurm.prepare(config, path, "FullyConnected", None)
    manifest = slurm._read_manifest(path)
    assert manifest["config"]["sampler"] == "tpe"
    loaded = slurm._load_study(manifest, storage, manifest["config"]["seed"])
    assert isinstance(loaded.sampler, optuna.samplers.TPESampler)

    loaded.set_user_attr(slurm.SAMPLER_ATTR, "nsgaii")
    with pytest.raises(ValueError, match="sampler does not match"):
        slurm.worker(path, "cpu", 1)


def test_public_config_canonicalizes_default_sampler():
    default = {"multi_objective": True, "sampler": "nsgaii"}
    null = {"multi_objective": True, "sampler": None}
    assert slurm._public_config(
        default, {"backend": "postgres"}
    ) == slurm._public_config(null, {"backend": "postgres"})
    assert "sampler" not in slurm._public_config(default, {"backend": "postgres"})


def test_worker_completes_target_and_resumes(config, setup, monkeypatch):
    path, storage = setup
    slurm.prepare(config, path, "FullyConnected", 4)
    observed = []

    def make_objective(config, study, devices):
        def objective(trial):
            observed.append(trial.number)
            return 0.5

        return objective

    monkeypatch.setattr(slurm, "create_objective", make_objective)
    slurm.worker(path, "cpu", 1)
    assert observed == [0]
    counts = slurm.status(path)
    assert counts["target_count"] == 1
    assert counts["failures"] == 0
    slurm.worker(path, "cpu", 1)
    slurm.worker(path, "cpu", 1)
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert observed == [0, 1]
    assert slurm._counts(study)["valid"] == 2
    assert len(study.trials) == 2
    assert slurm.status(path)["valid"] == 2


def test_submit_tops_up_failed_trials_after_previous_array_drains(
    config, setup, monkeypatch
):
    import run_tuning

    path, storage = setup
    cli = [
        "run_tuning.py",
        "--slurm",
        "submit",
        "--study",
        "FullyConnected",
        "--manifest",
        str(path),
    ]
    monkeypatch.setattr(run_tuning, "load_yaml_config", lambda _: config)
    submitted = []
    active_job = ""

    def run(command, **kwargs):
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout=active_job, stderr="")
        assert command[0] == "sbatch"
        submitted.append(command)
        return subprocess.CompletedProcess(
            command, 0, stdout=f"{7654 + len(submitted)}\n", stderr=""
        )

    def objective(trial):
        trial.suggest_int("hidden_size", 2, 4)
        if trial.number == 0:
            trial.set_user_attr("exception", "simulated OOM")
        return 0.5

    monkeypatch.setattr("codes.slurm.subprocess.run", run)
    monkeypatch.setattr(slurm, "create_objective", lambda *a: objective)
    monkeypatch.setattr(sys, "argv", [*cli, "--max-attempts", "3"])
    run_tuning.main()
    assert "--array=0-1%1" in submitted[0]
    slurm.worker(path, "cpu", 1)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    slurm.worker(path, "cpu", 1)
    counts = slurm.status(path)
    assert counts["target_count"] == 1
    assert counts["failures"] == 1
    assert counts["remaining_attempts"] == 1
    assert counts["next_array_size"] == 1

    monkeypatch.setattr(sys, "argv", cli)
    active_job = "7655\n"
    with pytest.raises(RuntimeError, match="active Slurm job 7655"):
        run_tuning.main()
    alternate_manifest = path.with_name("alternate.json")
    monkeypatch.setattr(
        sys, "argv", [*cli[:-1], str(alternate_manifest), "--max-attempts", "3"]
    )
    with pytest.raises(RuntimeError, match="active Slurm job 7655"):
        run_tuning.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [cli[0], "--slurm", "extend", "--manifest", str(path), "--target", "3"],
    )
    with pytest.raises(RuntimeError, match="active Slurm job 7655"):
        run_tuning.main()
    assert slurm.status(path)["target"] == 2
    assert len(submitted) == 1

    active_job = ""
    monkeypatch.setattr(sys, "argv", cli)
    run_tuning.main()
    assert "--array=0%1" in submitted[1]
    assert json.loads(path.read_text())["max_attempts"] == 3
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "7656")
    slurm.worker(path, "cpu", 1)
    run_tuning.main()
    assert len(submitted) == 2
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert len(study.trials) == 3
    assert all("hidden_size" in trial.params for trial in study.trials)
    assert slurm.status(path)["target_count"] == 2
    monkeypatch.setattr(
        sys,
        "argv",
        [
            cli[0],
            "--slurm",
            "extend",
            "--manifest",
            str(path),
            "--target",
            "3",
            "--max-attempts",
            "3",
        ],
    )
    with pytest.raises(ValueError, match="Use --max-attempts 4 or higher"):
        run_tuning.main()
    assert slurm.status(path)["target"] == 2


def test_extend_preserves_manifest_and_journal_history(config, setup, monkeypatch):
    import run_tuning

    path, _ = setup
    original_storage = slurm.create_optuna_storage
    monkeypatch.setattr(
        slurm,
        "_storage",
        lambda metadata, *, create=True: original_storage(
            {"storage": metadata}, "unused", create=create
        )[0],
    )
    config["storage"] = {"backend": "journal"}
    monkeypatch.setattr(run_tuning, "load_yaml_config", lambda _: config)
    submitted = []

    def run(command, **kwargs):
        if command[0] == "squeue":
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        assert command[0] == "sbatch"
        submitted.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="1234\n", stderr="")

    def objective(trial):
        return float(trial.suggest_int("hidden_size", 2, 4))

    monkeypatch.setattr("codes.slurm.subprocess.run", run)
    monkeypatch.setattr(slurm, "create_objective", lambda *a: objective)
    cli = ["run_tuning.py", "--slurm", "submit", "--study", "FullyConnected"]
    monkeypatch.setattr(sys, "argv", [*cli, "--max-attempts", "3"])
    run_tuning.main()
    path = Path("tuned/slurm_example/slurm_example_fullyconnected.slurm.json")
    original_manifest = path.read_bytes()
    workspace = path.parent / "optuna_config.yaml"
    original_workspace = workspace.read_bytes()
    manifest = json.loads(original_manifest)
    storage = slurm._storage(manifest["storage"], create=False)

    def existing_study():
        return optuna.load_study(study_name=manifest["study_name"], storage=storage)

    for index in range(2):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(index))
        slurm.worker(path, "cpu", 1)
    previous_trials = existing_study().trials

    extend = ["run_tuning.py", "--slurm", "extend", "--study", "FullyConnected"]
    monkeypatch.setattr(sys, "argv", [*extend, "--target", "4"])
    run_tuning.main()
    run_tuning.main()
    assert len(submitted) == 1
    assert path.read_bytes() == original_manifest
    assert workspace.read_bytes() == original_workspace
    assert existing_study().trials == previous_trials
    counts = slurm.status(path)
    assert counts["target"] == 4
    assert counts["max_attempts"] == 5
    assert counts["next_array_size"] == 2

    monkeypatch.setattr(sys, "argv", cli)
    run_tuning.main()
    assert len(submitted) == 2
    assert "--array=0-1%1" in submitted[1]
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "1234")
    for index in range(2):
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(index))
        slurm.worker(path, "cpu", 1)
    assert slurm.status(path)["target_count"] == 4
    assert existing_study().trials[:2] == previous_trials

    monkeypatch.setattr(sys, "argv", [*extend, "--target", "3"])
    with pytest.raises(ValueError):
        run_tuning.main()
    monkeypatch.setattr(sys, "argv", [*extend, "--target", "4", "--max-attempts", "4"])
    with pytest.raises(ValueError):
        run_tuning.main()
    monkeypatch.setattr(sys, "argv", [*extend, "--target", "4", "--max-attempts", "8"])
    run_tuning.main()
    counts = slurm.status(path)
    assert counts["target"] == 4
    assert counts["max_attempts"] == 8
    assert counts["next_array_size"] == 0


def test_journal_worker_counts_pareto_prunes_toward_target(config, setup, monkeypatch):
    import run_tuning

    path, _ = setup
    # Use the real journal backend for preparation, worker reload, and status.
    original_storage = slurm.create_optuna_storage
    monkeypatch.setattr(
        slurm,
        "_storage",
        lambda metadata, *, create=True: original_storage(
            {"storage": metadata}, "unused", create=create
        )[0],
    )
    config["multi_objective"] = True
    config["multi_objective_pruning"] = {"mode": "prune"}
    config["storage"] = {"backend": "journal"}
    submit_config = slurm.apply_tuning_defaults(config)
    slurm.prepare(submit_config, path, "FullyConnected", None)
    slurm.prepare(submit_config, path, "FullyConnected", None)

    def objective(trial):
        if trial.number == 0:
            raise optuna.TrialPruned("runtime cap")
        if trial.number == 1:
            trial.set_user_attr("pareto_pruned", True)
            raise optuna.TrialPruned("checkpoint Pareto pruning")
        trial.set_user_attr(
            "inference_timing", trial.study.user_attrs["inference_timing"]
        )
        return 0.5, 0.01

    monkeypatch.setattr(slurm, "create_objective", lambda *a: objective)
    slurm.worker(path, "cpu", 1)
    slurm.worker(path, "cpu", 1)
    slurm.worker(path, "cpu", 1)
    counts = slurm.status(path)
    assert counts["valid"] == 1
    assert counts["pruned"] == 2
    assert counts["pareto_pruned"] == 1
    assert counts["target_count"] == 2

    config_path = path.parent / "study.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_tuning.py",
            "--slurm",
            "submit",
            "--config",
            str(config_path),
            "--study",
            "FullyConnected",
            "--manifest",
            str(path),
        ],
    )
    monkeypatch.setattr(
        "codes.slurm.subprocess.run",
        lambda *a, **k: pytest.fail("Study reached target"),
    )
    run_tuning.main()


def test_worker_limits_failed_attempts(config, setup, monkeypatch):
    path, storage = setup
    slurm.prepare(config, path, "FullyConnected", 2)
    observed = []

    def make_objective(config, study, devices):
        def objective(trial):
            observed.append(trial.number)
            trial.set_user_attr("exception", "simulated OOM")
            return 20.0

        return objective

    monkeypatch.setattr(slurm, "create_objective", make_objective)
    slurm.worker(path, "cpu", 1)
    slurm.worker(path, "cpu", 1)
    slurm.worker(path, "cpu", 1)
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert observed == [0, 1]
    assert slurm._counts(study)["valid"] == 0
    assert all(t.state == TrialState.COMPLETE for t in study.trials)
    counts = slurm.status(path)
    assert counts["budget_exhausted"]
    assert counts["failures"] == 2
    assert counts["next_array_size"] == 0


def test_preexisting_unmarked_study_and_modified_manifest_rejected(config, setup):
    path, storage = setup
    existing = optuna.create_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    existing.optimize(lambda trial: 1.0, n_trials=1)
    with pytest.raises(ValueError, match="no Slurm manifest fingerprint"):
        slurm.prepare(config, path, "FullyConnected", None)
    assert not path.exists()


def test_unmarked_study_rejects_existing_surrogate_checkpoints(config, setup):
    path, storage = setup
    slurm.prepare(config, path.parent / "first.json", "FullyConnected", None)
    checkpoints = path.parent / "tuned" / "slurm_example" / "models" / "MultiONet"
    checkpoints.mkdir(parents=True)
    (checkpoints / "multionet_0").write_text("existing checkpoint")
    optuna.create_study(
        study_name="slurm_example_multionet", storage=storage, load_if_exists=True
    )

    with pytest.raises(ValueError, match="overwrite existing checkpoints"):
        slurm.prepare(config, path, "MultiONet", None)

    study = optuna.load_study(study_name="slurm_example_multionet", storage=storage)
    assert slurm.STUDY_FINGERPRINT not in study.user_attrs
    assert (checkpoints / "multionet_0").read_text() == "existing checkpoint"


def test_requires_postgres_and_array_index(config, setup, monkeypatch):
    path, _ = setup
    slurm.prepare(config, path, "FullyConnected", None)
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID")
    with pytest.raises(ValueError, match="SLURM_ARRAY_TASK_ID"):
        slurm.worker(path, "cpu", 1)
    monkeypatch.undo()
    monkeypatch.setenv("CODES_OPTUNA_STORAGE_URL", "sqlite:///test.db")
    with pytest.raises(ValueError, match="PostgreSQL"):
        slurm._storage()


def test_missing_staged_data_does_not_create_trial(config, setup, monkeypatch):
    path, storage = setup
    slurm.prepare(config, path, "FullyConnected", None)
    (path.parent / "datasets" / "dummy" / "data.hdf5").unlink()
    with pytest.raises(FileNotFoundError, match="not staged"):
        slurm.worker(path, "cpu", 1)
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert study.trials == []


def test_wrong_existing_study_directions(config, setup):
    path, storage = setup
    optuna.create_study(
        study_name="slurm_example_fullyconnected", storage=storage, direction="maximize"
    )
    with pytest.raises(ValueError, match="objective directions"):
        slurm.prepare(config, path, "FullyConnected", None)


@pytest.mark.parametrize("tuning_id", [".", "..", "", "../bad"])
def test_reject_unsafe_tuning_id(config, tuning_id):
    config["tuning_id"] = tuning_id
    with pytest.raises(ValueError, match="directory name"):
        slurm._study_config(config, "FullyConnected")


def test_model_configuration_change_rejected_before_trial(config, setup):
    path, storage = setup
    config["dataset"]["use_optimal_params"] = True
    model_config = path.parent / "datasets" / "dummy" / "surrogates_config.py"
    model_config.write_text("# version 1\n")
    slurm.prepare(config, path, "FullyConnected", None)
    model_config.write_text("# version 2\n")
    with pytest.raises(ValueError, match="configuration changed"):
        slurm.worker(path, "cpu", 1)
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert study.trials == []


def test_missing_array_index_does_not_start_training(config, setup, monkeypatch):
    path, storage = setup
    slurm.prepare(config, path, "FullyConnected", None)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "-1")
    with pytest.raises(ValueError, match="SLURM_ARRAY_TASK_ID"):
        slurm.worker(path, "cpu", 1)
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert study.trials == []


def test_prepares_shared_workspace_for_all_models_without_credentials(config, setup):
    path, storage = setup
    first = path.parent / "first.json"
    second = path.parent / "second.json"
    slurm.prepare(config, first, "FullyConnected", None)
    saved = path.parent / "tuned" / "slurm_example" / "optuna_config.yaml"
    contents = saved.read_text()
    assert "top-secret-token-409" not in contents
    assert "postgres_config" not in contents
    slurm.prepare(config, second, "MultiONet", None)
    assert saved.read_text() == contents
    assert optuna.load_study(study_name="slurm_example_multionet", storage=storage)
    config["seed"] = 99
    with pytest.raises(ValueError, match="different configuration"):
        slurm.prepare(config, path.parent / "third.json", "MultiONet", None)
    assert saved.read_text() == contents


def test_rejects_unrelated_workspace_before_initializing_study(config, setup):
    path, storage = setup
    folder = path.parent / "tuned" / "slurm_example"
    folder.mkdir(parents=True)
    (folder / "other").write_text("retain")
    with pytest.raises(ValueError, match="has no configuration"):
        slurm.prepare(config, path, "FullyConnected", None)
    assert optuna.get_all_study_summaries(storage=storage) == []
    assert (folder / "other").read_text() == "retain"


def test_evaluate_tuning_uses_cluster_database_without_admin(
    config, setup, monkeypatch, capsys
):
    from codes.tune import evaluate_tuning

    path, storage = setup
    slurm.prepare(config, path, "FullyConnected", None)
    monkeypatch.setenv(
        "CODES_OPTUNA_STORAGE_URL", "postgresql://user:secret@example/db"
    )
    called = []
    monkeypatch.setattr(
        optuna.study,
        "get_all_study_summaries",
        lambda storage: called.append(storage) or [],
    )
    evaluate_tuning.evaluate_tuning("slurm_example")
    assert called == ["postgresql://user:secret@example/db"]
    assert "secret" not in capsys.readouterr().out


def test_legacy_study_config_reader_resolves_slurm_study(config, setup):
    from codes.tune.evaluate_study import load_study_config

    path, _ = setup
    slurm.prepare(config, path, "FullyConnected", None)
    loaded = load_study_config("slurm_example_fullyconnected")
    assert loaded["surrogate"]["name"] == "FullyConnected"
    assert loaded["dataset"] == config["dataset"]


def test_journal_study_status_uses_the_prepared_file(config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CODES_OPTUNA_STORAGE_URL", raising=False)
    del config["postgres_config"]
    path = tmp_path / "manifest.json"
    slurm.prepare(config, path, "FullyConnected", None)

    journal = tmp_path / "tuned" / "slurm_example" / "optuna.journal"
    assert journal.is_file()
    assert slurm.status(path)["valid"] == 0

    journal.unlink()
    with pytest.raises(FileNotFoundError, match="Optuna journal does not exist"):
        slurm.status(path)
    assert not journal.exists()


def test_resubmit_legacy_postgres_manifest_without_storage_block(config, setup):
    path, storage = setup
    slurm.prepare(config, path, "FullyConnected", None)
    manifest = json.loads(path.read_text())
    del manifest["storage"]
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    study = optuna.load_study(study_name=manifest["study_name"], storage=storage)
    study.set_user_attr(slurm.STUDY_FINGERPRINT, slurm._fingerprint(manifest))
    snapshot = Path("tuned/slurm_example/optuna_config.yaml")
    saved = yaml.safe_load(snapshot.read_text())
    del saved["storage"]
    snapshot.write_text(yaml.safe_dump(saved))

    del config["postgres_config"]
    slurm.prepare(config, path, "FullyConnected", None)
    assert json.loads(path.read_text()) == manifest
    assert slurm.status(path)["valid"] == 0


def test_new_dataset_model_config_rejected_before_trial(config, setup):
    path, storage = setup
    config["dataset"]["use_optimal_params"] = True
    model_config = path.parent / "datasets" / "dummy" / "surrogates_config.py"
    slurm.prepare(config, path, "FullyConnected", None)
    model_config.write_text("# newly added\n")
    with pytest.raises(ValueError, match="configuration changed"):
        slurm.worker(path, "cpu", 1)
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert study.trials == []


def test_model_configuration_rechecked_before_each_objective(
    config, setup, monkeypatch
):
    path, storage = setup
    config["dataset"]["use_optimal_params"] = True
    model_config = path.parent / "datasets" / "dummy" / "surrogates_config.py"
    model_config.write_text("# version 1\n")
    slurm.prepare(config, path, "FullyConnected", None)
    observed = []

    def make_objective(config, study, devices):
        def objective(trial):
            observed.append(trial.number)
            model_config.write_text("# version 2\n")
            return 0.5

        return objective

    monkeypatch.setattr(slurm, "create_objective", make_objective)
    with pytest.raises(ValueError, match="configuration changed"):
        slurm.worker(path, "cpu", 1, mode="pool")
    assert observed == [0]
    study = optuna.load_study(
        study_name="slurm_example_fullyconnected", storage=storage
    )
    assert len(study.trials) == 2
    assert study.trials[0].state == TrialState.COMPLETE
    assert study.trials[1].state == TrialState.FAIL
