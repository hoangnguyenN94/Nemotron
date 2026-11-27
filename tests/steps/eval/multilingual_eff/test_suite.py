#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# name = "steps/data_prep/self_harvest"
# image = "nvcr.io/nvidia/nemo-rl:v0.6.0"
#
# [tool.runspec.run]
# launch = "python"
#
# [tool.runspec.config]
# dir = "./config"
# default = "default"

"""Suite definition, committed task files, config and summary table of ``eval/multilingual_eff``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from nemotron.steps.eval.multilingual_eff import agentic, arena_judge, runner, scoring
from nemotron.steps.eval.multilingual_eff.generate_tasks import TASK_DIR, all_yamls
from nemotron.steps.eval.multilingual_eff.step import DEFAULT_CONFIG, load_config
from nemotron.steps.eval.multilingual_eff.suite import BY_NAME, FAMILIES, task_names


def test_committed_task_files_match_the_suite() -> None:
    expected = all_yamls()
    on_disk = {p.stem: p.read_text(encoding="utf-8") for p in TASK_DIR.glob("mleff_*.yaml")}
    assert on_disk == expected, "run python -m nemotron.steps.eval.multilingual_eff.generate_tasks"


def test_every_task_file_names_existing_hooks() -> None:
    from nemotron.steps.eval.multilingual_eff.tasks import utils

    for text in all_yamls().values():
        for line in text.splitlines():
            if "!function utils." in line:
                assert hasattr(utils, line.split("utils.")[1].strip()), line


def test_suite_covers_six_capabilities_per_language() -> None:
    langs = {lang for f in FAMILIES for lang in f.langs}
    assert langs == {"en", "vi", "hi"}
    assert task_names(BY_NAME["polymath"], "en", "think") == [
        f"mleff_polymath_en_{lv}_think" for lv in ("low", "medium", "high", "top")
    ]


def _cfg(tmp_path: Path, *extra: str) -> dict:
    return load_config(
        DEFAULT_CONFIG,
        ["target.url=http://ep", "target.model_id=m", "target.tokenizer=org/m", f"output_dir={tmp_path}", *extra],
    )


def test_config_requires_the_target(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="target.url"):
        load_config(DEFAULT_CONFIG, [f"output_dir={tmp_path}"])
    assert _cfg(tmp_path)["agentic"]["agent"]["model_id"] == "m"


def test_lm_eval_command(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "languages=[vi]", "limit=5")
    cmd = runner.lm_eval_command(cfg, "mmluprox", tmp_path)
    assert cmd[:3] == [sys.executable, "-m", "lm_eval"]
    assert cmd[cmd.index("--tasks") + 1] == "mleff_mmluprox_vi_think,mleff_mmluprox_vi_nothink"
    assert "base_url=http://ep/v1/completions" in cmd[cmd.index("--model_args") + 1]
    gen = cmd[cmd.index("--gen_kwargs") + 1]
    assert "skip_special_tokens=False" in gen and "temperature=1.0" in gen
    assert cmd[-2:] == ["--limit", "5"]


def test_dry_run_runs_nothing(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("ran a command in a dry run"))
    cfg = _cfg(
        tmp_path,
        "dry_run=true",
        "families=[gsm8k,agentic]",
        "agentic.agent.url=http://a/v1",
        "agentic.user_llm.url=http://u/v1",
    )
    assert runner.run(cfg) == {}
    out = capsys.readouterr().out
    assert "mleff_gsm8k_en_think" in out and out.count("DRY-RUN tau-en") == 6 and out.count("DRY-RUN seatau-vi") == 12


def test_unknown_family_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown families"):
        runner.run(_cfg(tmp_path, "dry_run=true", "families=[mgsm,bogus]"))


def test_scoring_counts_tokens_and_thinking(tmp_path: Path) -> None:
    d = tmp_path / "gsm8k" / "m"
    d.mkdir(parents=True)
    rows = [
        {"doc_id": 0, "doc": {"lang": "hi"}, "resps": [["a b c</think>उत्तर: 1"]], "acc": 1.0, "parsed": 1.0},
        {"doc_id": 1, "doc": {"lang": "hi"}, "resps": [["a b c d e"]], "acc": 0.0, "parsed": 0.0},
    ]
    (d / "samples_mleff_gsm8k_hi_think_2026-11-20T10-00-00.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    words = lambda s: len(s.split())  # noqa: E731
    s = scoring.score_dir(tmp_path, words)["mleff_gsm8k_hi_think"]
    assert s["n"] == 2 and s["acc"] == 0.5 and s["think_closed"] == 0.5
    assert s["out_tok"] == (4 + 5) / 2 and s["think_tok"] == (3 + 5) / 2  # unclosed: the whole generation is thinking


def test_answer_language_share() -> None:
    predict = lambda s: "vi" if "Việt" in s else "en"  # noqa: E731
    assert scoring.lang_share(
        "Đây là tiếng Việt rất dài. This sentence is English text.", "vi", predict
    ) == pytest.approx(25 / 54)
    assert scoring.lang_share("12 + 3 = 15", "vi", predict) is None


def test_arena_win_rate_cancels_position() -> None:
    done = {
        ("q1", "cand_first"): "A>B",
        ("q1", "ref_first"): "A>B",  # one win, one loss -> 0.5
        ("q2", "cand_first"): "A=B",
        ("q2", "ref_first"): "B>>A",  # tie, win -> 0.75
        ("q3", "cand_first"): None,
        ("q3", "ref_first"): None,
    }
    rate, ci, n = arena_judge.win_rate(done)
    assert n == 2 and rate == pytest.approx(62.5) and ci[0] <= rate <= ci[1]
    assert arena_judge.verdict("... so [[A>B]] then final [[B>>A]]") == "B>>A"
    assert arena_judge.verdict("no verdict [[C]]") is None


def test_agentic_summary(tmp_path: Path) -> None:
    sims = [
        {
            "reward_info": {"reward": 1.0},
            "termination_reason": "AGENT_STOP",
            "agent_usage": {"completion_tokens": 100},
        },
        {
            "reward_info": {"reward": 0.0},
            "termination_reason": "TerminationReason.INFRASTRUCTURE_ERROR",
            "messages": [{"role": "assistant", "usage": {"completion_tokens": 30}}, {"role": "user"}],
        },
    ]
    p = tmp_path / "tau-en" / "think" / "airline" / "results.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"simulations": sims}))
    s = agentic.summarize(tmp_path)["tau-en"]["think"]
    assert s["acc"] == 50.0 and s["acc_clean"] == 100.0 and s["n_errored"] == 1 and s["out_tok"] == 65.0
    assert s["per_part"] == {"airline": 50.0}


def test_table_and_markdown() -> None:
    scores = {
        f"mleff_polymath_vi_{lv}_think": {"acc": a, "out_tok": 100.0, "n": 125}
        for lv, a in zip(("low", "medium", "high", "top"), (1.0, 0.5, 0.0, 0.0))
    }
    scores |= {
        "mleff_arenahard_en_think": {"acc": None, "out_tok": 400.0, "n": 500},
        "mleff_arenahard_en_nothink": {"acc": None, "out_tok": 90.0, "n": 500},
    }
    tau = {"seatau-vi": {"think": {"acc": 40.0, "out_tok": 900.0, "n": 10, "n_errored": 1}}}
    tab = runner.table(scores, {"en": {"win_rate": 41.25}}, tau)
    assert tab["vi"]["PolyMath"]["think"]["acc"] == pytest.approx(100 * (1 + 1) / 15)  # 1/2/4/8 weights
    md = runner.markdown(tab, "M")
    assert "| en | m-ArenaHard (win % vs ON) | 41.2 (90) | ref (400) |" in md
    assert "| vi | SEATau | – | 40.0† (900) |" in md
