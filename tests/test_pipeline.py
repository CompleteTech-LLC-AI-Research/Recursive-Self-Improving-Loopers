"""Unit tests for the production autonomous pipeline CLI (rse_looper.pipeline)."""

import json
import sys
import pytest
import torch

from rse_looper.pipeline import PipelineConfig, cli, merge_generation_deltas, parse_config


def test_parse_config_and_validation():
    cfg, dry_run = parse_config(["--stage", "fpsolve", "--gpus", "0,1", "--dry-run"])
    assert cfg.stage == "fpsolve"
    assert cfg.gpus == "0,1"
    assert cfg.resume is True
    assert dry_run is True

    with pytest.raises(ValueError):
        PipelineConfig(stage="invalid").validate()
    with pytest.raises(ValueError):
        PipelineConfig(fpsolve_max_rel=0.9).validate()
    with pytest.raises(ValueError):
        PipelineConfig(gspo_max_gens=0).validate()


def test_merge_generation_deltas_weighted_average_and_union_keys():
    d1 = {"a": torch.tensor([2.0, 4.0]), "b": torch.tensor([1.0])}
    d2 = {"a": torch.tensor([6.0, 8.0]), "c": torch.tensor([3.0])}
    merged = merge_generation_deltas([d1, d2], weights=[1.0, 3.0])
    assert {key: tensor.tolist() for key, tensor in merged.items()} == {
        "a": [5.0, 7.0], "b": [0.25], "c": [2.25],
    }

    with pytest.raises(ValueError):
        merge_generation_deltas([])
    with pytest.raises(ValueError):
        merge_generation_deltas([d1, d2], weights=[1.0])


def test_console_dry_run_reports_preflight_and_returns_success(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rse-looper", "--stage", "both", "--gpus", "0,1", "--dry-run"])
    assert cli() is None
    output = capsys.readouterr()
    plan = json.loads(output.out)
    assert output.err == ""
    assert plan["dry_run"] is True
    assert plan["stage"] == "both"
    assert plan["gpus"] == [0, 1]
    assert "causal_conv1d_installed" in plan["preflight"]


def test_stage_modules_expose_runnable_cli_parsers():
    from rse_looper.fpsolve import build_parser as fp_parser
    from rse_looper.gspo import main as gspo_main

    fp_args = fp_parser().parse_args(["--lam-keep", "4.0", "--max-rel", "0.25"])
    assert fp_args.lam_keep == 4.0 and fp_args.max_rel == 0.25

    gspo_res = gspo_main(["--gpus", "0,1", "--dry-run"])
    assert gspo_res["gpus"] == [0, 1]
