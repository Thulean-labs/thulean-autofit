"""CLI entrypoint for `thulean-autofit`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from thulean import ThuleanClient
from thulean import __version__ as sdk_version

from . import __version__
from .report import build_report
from .session import build_session_ensemble, init_session, predict_with_session, run_experiment


def _print(data: object, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2))
    else:
        print(json.dumps(data, indent=2))


def cmd_doctor(args: argparse.Namespace) -> int:
    key = os.environ.get("THULEAN_API_KEY", "").strip()
    base_url = os.environ.get("THULEAN_API_URL", "https://api.thulean.ai").strip()
    report: dict[str, object] = {
        "thulean_autofit_version": __version__,
        "thulean_sdk_version": sdk_version,
        "api_base_url": base_url,
        "api_key_set": bool(key),
    }
    if not key:
        report["ok"] = False
        report["fix"] = "Export THULEAN_API_KEY='thu_live_...' (get one at https://app.thulean.ai/keys)"
        _print(report, args.json)
        return 1
    try:
        with ThuleanClient(api_key=key, base_url=base_url, timeout=20.0) as client:
            usage = client.usage()
        report["ok"] = True
        report["usage"] = usage
        _print(report, args.json)
        return 0
    except Exception as exc:
        report["ok"] = False
        report["error"] = str(exc)
        _print(report, args.json)
        return 1


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="Emit JSON output")

    parser = argparse.ArgumentParser(
        prog="thulean-autofit",
        description="Autonomous tabular ML experiment loop & OOF ensembling powered by Thulean",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", parents=[common], help="Check THULEAN_API_KEY and remaining daily quotas (free)")

    p_init = sub.add_parser("init", parents=[common], help="Audit dataset, lock CV folds, and run Thulean baseline")
    p_init.add_argument("dataset", help="Path to CSV/TSV/Parquet training file")
    p_init.add_argument("--target", required=True, help="Target column name")
    p_init.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    p_init.add_argument("--metric", default="auto", help="Metric name or 'auto'")
    p_init.add_argument("--cv", default="auto", choices=["auto", "stratified", "kfold", "group", "time"])
    p_init.add_argument("--folds", type=int, default=5)
    p_init.add_argument("--group-col", default=None)
    p_init.add_argument("--time-col", default=None)
    p_init.add_argument("--drop", action="append", default=[], help="Column to exclude (repeatable)")
    p_init.add_argument("--preset", default="balanced", choices=["fast", "balanced", "best"])
    p_init.add_argument("--seed", type=int, default=42)
    p_init.add_argument("--name", default=None, help="Optional session name prefix")
    p_init.add_argument("--sessions-root", default="autofit_runs")
    p_init.add_argument("--skip-baseline", action="store_true")

    p_run = sub.add_parser("run", parents=[common], help="Run one leak-free CV experiment on locked folds")
    p_run.add_argument("--session", required=True, help="Session directory path")
    p_run.add_argument("--name", required=True, help="Unique experiment ID (e.g. exp_001_cast_cats)")
    p_run.add_argument("--script", default=None, help="Path to pipeline.py defining transform_fold or build_pipeline")
    p_run.add_argument("--hypothesis", default="", help="One-sentence hypothesis tested by this experiment")
    p_run.add_argument("--preset", default="balanced", choices=["fast", "balanced", "best"])
    p_run.add_argument("--members", type=int, default=None, help="Optional explicit member count (1-32)")

    p_lb = sub.add_parser("leaderboard", parents=[common], help="Show ranked session leaderboard")
    p_lb.add_argument("--session", required=True)

    p_ens = sub.add_parser("ensemble", parents=[common], help="Fit OOF Caruana ensemble + post-processing")
    p_ens.add_argument("--session", required=True)
    p_ens.add_argument("--postprocess", default="auto", choices=["auto", "none", "temperature", "threshold"])
    p_ens.add_argument("--max-models", type=int, default=8)
    p_ens.add_argument("--include", action="append", default=None)
    p_ens.add_argument("--exclude", action="append", default=None)

    p_pred = sub.add_parser("predict", parents=[common], help="Refit winning ensemble on 100% train and predict new rows")
    p_pred.add_argument("--session", required=True)
    p_pred.add_argument("--data", required=True, help="Path to new CSV/Parquet file")
    p_pred.add_argument("--output", default=None, help="Output CSV/Parquet file path")
    p_pred.add_argument("--preset", default=None, choices=["fast", "balanced", "best"])

    p_rep = sub.add_parser("report", parents=[common], help="Regenerate autofit-report.html and report_facts.json")
    p_rep.add_argument("--session", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "doctor":
        sys.exit(cmd_doctor(args))
    if args.cmd == "init":
        res = init_session(
            args.dataset,
            target=args.target,
            sessions_root=args.sessions_root,
            task=args.task,
            metric=args.metric,
            cv_strategy=args.cv,
            n_folds=args.folds,
            group_col=args.group_col,
            time_col=args.time_col,
            drop_columns=args.drop,
            seed=args.seed,
            session_name=args.name,
            run_baseline=not args.skip_baseline,
            baseline_preset=args.preset,
        )
        _print(res, args.json)
        return
    if args.cmd == "run":
        res = run_experiment(
            args.session,
            name=args.name,
            script_path=args.script,
            hypothesis=args.hypothesis,
            preset=args.preset,
            members=args.members,
        )
        _print(res, args.json)
        return
    if args.cmd == "leaderboard":
        sdir = Path(args.session).expanduser().resolve()
        manifest = json.loads((sdir / "manifest.json").read_text())
        lb = json.loads((sdir / "leaderboard.json").read_text())
        lb_sorted = sorted(lb, key=lambda e: float(e["cv_score"]), reverse=bool(manifest["higher_is_better"]))
        _print({"metric": manifest["metric"], "experiments": lb_sorted}, args.json)
        return
    if args.cmd == "ensemble":
        res = build_session_ensemble(
            args.session,
            postprocess=args.postprocess,
            max_models=args.max_models,
            include_ids=args.include,
            exclude_ids=args.exclude,
        )
        _print(res, args.json)
        return
    if args.cmd == "predict":
        res = predict_with_session(
            args.session,
            args.data,
            output_path=args.output,
            preset_override=args.preset,
        )
        _print(res, args.json)
        return
    if args.cmd == "report":
        r_html, r_facts = build_report(Path(args.session).expanduser().resolve())
        _print({"report_html": str(r_html), "report_facts": str(r_facts)}, args.json)
        return


if __name__ == "__main__":
    main()
