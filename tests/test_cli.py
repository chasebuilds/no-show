import csv
import io
import json
from pathlib import Path

import pytest

from no_show import __version__
from no_show.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]
DEMO = str(ROOT / "examples" / "demo")


def run_cli(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_command_is_required():
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


@pytest.mark.parametrize("fmt,needle", [
    ("text", "no-show report:"), ("json", '"synthetic": true'), ("html", "<!doctype html>"),
    ("csv", "dimension,key,appointments")])
def test_report_formats(capsys, fmt, needle):
    code, out, _ = run_cli(capsys, "report", DEMO, "--format", fmt)
    assert code == 0 and needle in out


def test_report_to_file(tmp_path, capsys):
    p = tmp_path / "r.json"
    code, out, _ = run_cli(capsys, "report", DEMO, "--format", "json", "-o", str(p))
    assert code == 0 and out == ""
    assert json.loads(p.read_text(encoding="utf-8"))["totals"]["flags"] == 62


def test_report_limit_option(capsys):
    _, short, _ = run_cli(capsys, "report", DEMO, "--limit", "2")
    _, full, _ = run_cli(capsys, "report", DEMO, "--limit", "0")
    assert len(short) < len(full)


def test_flags_text_csv_json_and_rule_filter(capsys):
    _, text, _ = run_cli(capsys, "flags", DEMO)
    assert text.count("NS0") >= 62
    _, js, _ = run_cli(capsys, "flags", DEMO, "--format", "json", "--rule", "ns006")
    data = json.loads(js)
    assert len(data) == 6 and {d["rule"] for d in data} == {"NS006"}
    _, cs, _ = run_cli(capsys, "flags", DEMO, "--format", "csv", "--rule", "NS011")
    assert len(list(csv.reader(io.StringIO(cs)))) == 3


@pytest.mark.parametrize("by", ["clinic", "weekday", "hour", "lead", "visit-type", "payer",
                                "prior", "provider", "age-band", "language", "month"])
def test_rates_by_every_dimension(capsys, by):
    code, out, _ = run_cli(capsys, "rates", DEMO, "--by", by)
    rows = list(csv.reader(io.StringIO(out)))
    assert code == 0 and len(rows) > 2 and {r[0] for r in rows[1:]} == {by}


def test_rates_all(capsys):
    _, out, _ = run_cli(capsys, "rates", DEMO)
    assert {r[0] for r in list(csv.reader(io.StringIO(out)))[1:]} >= {"clinic", "payer"}


@pytest.mark.parametrize("show,head", [("calibration", "bin,appointments"),
                                       ("coefficients", "feature,coefficient")])
def test_model_outputs(capsys, show, head):
    code, out, _ = run_cli(capsys, "model", DEMO, "--show", show)
    assert code == 0 and out.startswith(head)


@pytest.mark.parametrize("by,rows", [("clinic", 8), ("session", 469)])
def test_overbook_outputs(capsys, by, rows):
    code, out, _ = run_cli(capsys, "overbook", DEMO, "--by", by)
    assert code == 0 and len(list(csv.reader(io.StringIO(out)))) == rows


def test_overbook_threshold_and_max_extra_options_change_the_plan(capsys):
    _, tight, _ = run_cli(capsys, "overbook", DEMO, "--threshold", "0.01", "--max-extra", "1")
    _, loose, _ = run_cli(capsys, "overbook", DEMO, "--threshold", "1", "--max-extra", "6")
    extra = lambda t: int(list(csv.reader(io.StringIO(t)))[-1][4])  # noqa: E731
    assert extra(tight) < extra(loose)


def test_overbook_zero_max_extra_recommends_nothing(capsys):
    _, out, _ = run_cli(capsys, "overbook", DEMO, "--max-extra", "0")
    assert list(csv.reader(io.StringIO(out)))[-1][4] == "0"


def test_fairness_outputs(capsys):
    _, out, _ = run_cli(capsys, "fairness", DEMO)
    assert out.startswith("group,key,appointments")
    _, out, _ = run_cli(capsys, "fairness", DEMO, "--exposure")
    assert out.startswith("group,key,appointments,in_overbooked_sessions")


def test_outreach_threshold_option_moves_flagged_share(capsys):
    def flagged(t):
        _, out, _ = run_cli(capsys, "fairness", DEMO, "--outreach-threshold", t)
        r = next(r for r in csv.DictReader(io.StringIO(out)) if r["key"] == "English")
        return float(r["flagged_share"])

    assert flagged("0.1") > flagged("0.4")


def test_scores_output(capsys):
    _, out, _ = run_cli(capsys, "scores", DEMO)
    rows = list(csv.reader(io.StringIO(out)))
    assert rows[0][-1] == "predicted_no_show" and len(rows) > 3000


def test_test_start_option_changes_the_split(capsys):
    _, out, _ = run_cli(capsys, "model", DEMO, "--test-start", "2026-06")
    _, base, _ = run_cli(capsys, "model", DEMO)
    assert out != base


def test_as_of_option_flags_more_future_dates(capsys):
    _, out, _ = run_cli(capsys, "flags", DEMO, "--rule", "NS007", "--as-of", "2026-06-01",
                        "--format", "json")
    assert len(json.loads(out)) > 4


@pytest.mark.parametrize("argv,msg", [
    (["report", "no-such-folder"], "not a folder"),
    (["report", DEMO, "--as-of", "soon"], "--as-of"),
    (["report", DEMO, "--test-start", "soon"], "--test-start"),
    (["report", DEMO, "--threshold", "99"], "--threshold must be between"),
    (["report", DEMO, "--max-extra", "50"], "--max-extra must be between"),
    (["report", DEMO, "--outreach-threshold", "2"], "--outreach-threshold must be between"),
    (["report", DEMO, "--policy", "nope.toml"], "file not found"),
])
def test_bad_input_exits_2_with_a_message(capsys, argv, msg):
    code, _, err = run_cli(capsys, *argv)
    assert code == 2 and err.startswith("error:") and msg in err


def test_demo_command_writes_inputs_and_reports(tmp_path, capsys):
    out = tmp_path / "d"
    code, text, _ = run_cli(capsys, "demo", str(out))
    assert code == 0 and "3 input files and 12 reports" in text and "no real patients" in text
    assert (out / "appointments.csv").is_file() and (out / "out" / "report.html").is_file()


def test_demo_refuses_a_non_empty_folder_without_force(tmp_path, capsys):
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    code, _, err = run_cli(capsys, "demo", str(tmp_path))
    assert code == 2 and "not empty" in err
    code, _, _ = run_cli(capsys, "demo", str(tmp_path), "--force")
    assert code == 0


def test_demo_seed_option(tmp_path, capsys):
    run_cli(capsys, "demo", str(tmp_path / "a"), "--seed", "5")
    run_cli(capsys, "demo", str(tmp_path / "b"), "--seed", "6")
    assert (tmp_path / "a" / "appointments.csv").read_bytes() != \
        (tmp_path / "b" / "appointments.csv").read_bytes()


def test_every_subcommand_has_data_dir_and_out():
    p = build_parser()
    for cmd in ("report", "flags", "rates", "model", "overbook", "fairness", "scores"):
        ns = p.parse_args([cmd, "x", "-o", "y"])
        assert ns.data_dir == "x" and ns.out == "y"


def test_python_dash_m_entry_point():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "no_show", "--version"], capture_output=True,
                       text=True, cwd=ROOT, check=True)
    assert r.stdout.strip() == f"no-show {__version__}"
