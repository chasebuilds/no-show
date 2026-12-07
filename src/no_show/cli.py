"""Command line: no-show report, flags, rates, model, overbook, fairness, scores, demo."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

from no_show import __version__
from no_show.analysis import Analysis, analyze
from no_show.demo import SEED, write_demo
from no_show.html_report import to_html
from no_show.loader import (
    InputError,
    load_dataset,
    parse_date_strict,
    parse_test_start,
)
from no_show.quality import RULES
from no_show.rates import DIMENSIONS
from no_show.reports import (
    calibration_csv,
    coefficients_csv,
    exposure_csv,
    fairness_csv,
    flag_dict,
    flags_csv,
    flags_text,
    overbook_clinics_csv,
    overbook_sessions_csv,
    rates_csv,
    scores_csv,
    to_json,
    to_text,
)


def _write(text: str, out: str | None) -> None:
    if out:
        Path(out).write_bytes(text.encode("utf-8"))
    else:
        sys.stdout.write(text)


def _check_range(name: str, val: float, lo: float, hi: float) -> None:
    if not lo <= val <= hi:
        raise InputError(f"{name} must be between {lo:g} and {hi:g}")


def _analysis(args: argparse.Namespace) -> Analysis:
    ds = load_dataset(args.data_dir, args.policy)
    kw: dict[str, object] = {}
    if args.test_start:
        kw["test_start"] = parse_test_start(args.test_start, "--test-start")
    if args.threshold is not None:
        _check_range("--threshold", args.threshold, 0.0, 10.0)
        kw["overbook_threshold"] = args.threshold
    if args.max_extra is not None:
        _check_range("--max-extra", args.max_extra, 0, 20)
        kw["max_extra"] = args.max_extra
    if args.outreach_threshold is not None:
        _check_range("--outreach-threshold", args.outreach_threshold, 0.01, 0.99)
        kw["outreach_threshold"] = args.outreach_threshold
    pol = replace(ds.policy, **kw)  # type: ignore[arg-type]
    as_of = parse_date_strict(args.as_of, "--as-of") if args.as_of else None
    return analyze(replace(ds, policy=pol), as_of or pol.as_of or date.today())


def cmd_report(args: argparse.Namespace) -> int:
    an = _analysis(args)
    text = {
        "json": lambda: to_json(an),
        "csv": lambda: rates_csv(an, ["clinic"]),
        "html": lambda: to_html(an),
        "text": lambda: to_text(an, args.limit or None),
    }[args.format]()
    _write(text, args.out)
    return 0


def cmd_flags(args: argparse.Namespace) -> int:
    an = _analysis(args)
    flags = [f for f in an.flags if not args.rule or f.rule == args.rule.upper()]
    if args.format == "csv":
        text = flags_csv(flags)
    elif args.format == "json":
        text = json.dumps([flag_dict(f) for f in flags], indent=2) + "\n"
    else:
        text = flags_text(flags)
    _write(text, args.out)
    return 0


def cmd_rates(args: argparse.Namespace) -> int:
    an = _analysis(args)
    _write(rates_csv(an, None if args.by == "all" else [args.by]), args.out)
    return 0


def cmd_model(args: argparse.Namespace) -> int:
    an = _analysis(args)
    text = coefficients_csv(an.model) if args.show == "coefficients" else \
        calibration_csv(an.model)
    _write(text, args.out)
    return 0


def cmd_overbook(args: argparse.Namespace) -> int:
    an = _analysis(args)
    _write(overbook_sessions_csv(an.plans) if args.by == "session" else overbook_clinics_csv(an),
           args.out)
    return 0


def cmd_fairness(args: argparse.Namespace) -> int:
    an = _analysis(args)
    _write(exposure_csv(an) if args.exposure else fairness_csv(an), args.out)
    return 0


def cmd_scores(args: argparse.Namespace) -> int:
    _write(scores_csv(_analysis(args).model), args.out)
    return 0


def write_outputs(data_dir: Path, out_dir: Path) -> list[Path]:
    """Analyze data_dir and write every report format into out_dir."""
    ds = load_dataset(data_dir)
    an = analyze(ds, ds.policy.as_of or date.today())
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "report.txt": to_text(an),
        "report.json": to_json(an),
        "report.html": to_html(an),
        "rates.csv": rates_csv(an),
        "calibration.csv": calibration_csv(an.model),
        "coefficients.csv": coefficients_csv(an.model),
        "overbooking_clinics.csv": overbook_clinics_csv(an),
        "overbooking_sessions.csv": overbook_sessions_csv(an.plans),
        "fairness.csv": fairness_csv(an),
        "overbooking_exposure.csv": exposure_csv(an),
        "scores.csv": scores_csv(an.model),
        "flags.csv": flags_csv(an.flags),
    }
    paths = []
    for name, text in files.items():
        p = out_dir / name
        p.write_bytes(text.encode("utf-8"))
        paths.append(p)
    return paths


def cmd_demo(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"error: {out.name} is not empty (use --force to overwrite)", file=sys.stderr)
        return 2
    inputs = write_demo(out, args.seed)
    outputs = write_outputs(out, out / "out")
    print(f"Wrote {len(inputs)} input files and {len(outputs)} reports of synthetic data "
          f"(no real patients). Try: no-show report {args.out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="no-show",
        description="Outpatient appointment no-show analytics: rates by clinic, provider, "
                    "weekday, hour, lead time, visit type, payer and history; a logistic "
                    "regression with AUC, Brier and calibration; an exact overbooking "
                    "simulator; fairness checks; and data-quality flags. Synthetic data only. "
                    "For outreach, never for denying care.",
    )
    p.add_argument("--version", action="version", version=f"no-show {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def data_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("data_dir", help="folder with clinics.csv and appointments.csv "
                        "(policy.toml optional)")
        sp.add_argument("--policy", help="policy TOML (default: DATA_DIR/policy.toml)")
        sp.add_argument("--as-of", help="as-of date YYYY-MM-DD; outcomes after it are flagged "
                        "(default: policy as_of, else today)")
        sp.add_argument("--test-start", help="first day of the test period, YYYY-MM-DD or "
                        "YYYY-MM (default: policy, else the last 3 months)")
        sp.add_argument("--threshold", type=float,
                        help="most expected overflow patients per session")
        sp.add_argument("--max-extra", type=int, help="most extra bookings per session")
        sp.add_argument("--outreach-threshold", type=float,
                        help="predicted risk at or above this is flagged for outreach")
        sp.add_argument("-o", "--out", help="write to this file instead of stdout")

    r = sub.add_parser("report", help="the full report")
    data_args(r)
    r.add_argument("--format", choices=("text", "json", "csv", "html"), default="text")
    r.add_argument("--limit", type=int, default=12,
                   help="text format: list at most N rows per section (default 12, 0 = all)")
    r.set_defaults(func=cmd_report)

    f = sub.add_parser("flags", help="data-quality flags only")
    data_args(f)
    f.add_argument("--format", choices=("text", "csv", "json"), default="text")
    f.add_argument("--rule", help=f"only this rule ({', '.join(RULES)})")
    f.set_defaults(func=cmd_flags)

    y = sub.add_parser("rates", help="no-show rates with 95%% intervals, as CSV")
    data_args(y)
    y.add_argument("--by", choices=("all", *DIMENSIONS), default="all")
    y.set_defaults(func=cmd_rates)

    m = sub.add_parser("model", help="logistic regression calibration or coefficients, as CSV")
    data_args(m)
    m.add_argument("--show", choices=("calibration", "coefficients"), default="calibration")
    m.set_defaults(func=cmd_model)

    o = sub.add_parser("overbook", help="overbooking plan per clinic or per session, as CSV")
    data_args(o)
    o.add_argument("--by", choices=("clinic", "session"), default="clinic")
    o.set_defaults(func=cmd_overbook)

    g = sub.add_parser("fairness", help="calibration and error rates by group, as CSV")
    data_args(g)
    g.add_argument("--exposure", action="store_true",
                   help="who sits in sessions booked past capacity instead")
    g.set_defaults(func=cmd_fairness)

    s = sub.add_parser("scores", help="predicted no-show risk for every test appointment")
    data_args(s)
    s.set_defaults(func=cmd_scores)

    d = sub.add_parser("demo", help="write the synthetic dataset and every report")
    d.add_argument("out_dir")
    d.add_argument("--seed", type=int, default=SEED)
    d.add_argument("--force", action="store_true", help="write into a non-empty folder")
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
