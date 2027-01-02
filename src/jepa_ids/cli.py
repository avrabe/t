import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .audit import audit_reference_file
from .config import config_digest, load_config, validate_config
from .errors import GateError
from .evidence import compare_runs, verify_run
from .hardware import hardware_report
from .pattern_check import run_pattern_check
from .reference import download_reference, prepare_reference
from .representation import check_representation_audit, write_representation_audit
from .runner import run_training


def _print_json(value):
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def _parser():
    parser = argparse.ArgumentParser(prog="jepa-ids", description="Local JEPA-IDS software smoke prototype")
    parser.add_argument("--version", action="version", version=f"jepa-ids {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    hardware = subparsers.add_parser("hardware", help="Report local compute devices")
    hardware.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])

    check = subparsers.add_parser("check", help="Validate config, hardware, and data without training")
    check.add_argument("--config", required=True)
    check.add_argument("--data")
    check.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    check.add_argument("--approve-real-data", action="store_true")
    check.add_argument("--approval-note", default="")

    audit = subparsers.add_parser("audit-reference", help="Audit reference vectors, labels, priors, and split overlap without training")
    audit.add_argument("--manifest", required=True)
    audit.add_argument("--data", required=True)
    audit.add_argument("--output")
    audit.add_argument("--approve-real-data", action="store_true")
    audit.add_argument("--approval-note", default="")

    download = subparsers.add_parser("download-reference", help="Download and verify the pinned full reference CSV")
    download.add_argument("--manifest", required=True)
    download.add_argument("--output", required=True)

    prepare = subparsers.add_parser("prepare-reference", help="Create and verify the deterministic reference subset")
    prepare.add_argument("--manifest", required=True)
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True)

    train = subparsers.add_parser("train", help="Run the local training and comparison smoke batch")
    train.add_argument("--config", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--data")
    train.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    train.add_argument("--approve-real-data", action="store_true")
    train.add_argument("--approval-note", default="")

    pattern = subparsers.add_parser("pattern-check", help="Train on the link-break fixture, one run per data seed, and apply the rules of issue #33")
    pattern.add_argument("--config", required=True)
    pattern.add_argument("--output", required=True)
    pattern.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    pattern.add_argument("--seeds", type=int, nargs="+", help="Data seeds to use instead of the config's")

    evaluate = subparsers.add_parser("evaluate", help="Verify run hashes and recompute saved-prediction metrics")
    evaluate.add_argument("--run-dir", required=True)

    representation = subparsers.add_parser("representation-audit", help="Recompute synthetic shift, robustness, and embedding evidence on CPU")
    representation.add_argument("--run-dir", required=True)
    representation.add_argument("--repo-root")
    representation.add_argument("--check", action="store_true")

    compare = subparsers.add_parser("compare", help="Create a descriptive comparison of existing runs")
    compare.add_argument("--runs", nargs="+", required=True)
    compare.add_argument("--output", required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command == "hardware":
            _print_json(hardware_report(args.device))
            return 0
        if args.command == "audit-reference":
            result = audit_reference_file(args.manifest, args.data, args.approve_real_data, args.approval_note)
            if args.output:
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
            _print_json(result)
            return 0
        if args.command == "download-reference":
            _print_json(download_reference(args.manifest, args.output))
            return 0
        if args.command == "prepare-reference":
            _print_json(prepare_reference(args.manifest, args.input, args.output))
            return 0
        if args.command == "representation-audit":
            repo_root = Path(args.repo_root).resolve() if args.repo_root else Path.cwd().resolve()
            result = check_representation_audit(args.run_dir, repo_root) if args.check else write_representation_audit(args.run_dir, repo_root)
            _print_json(result)
            return 0
        if args.command == "evaluate":
            _print_json(verify_run(args.run_dir))
            return 0
        if args.command == "compare":
            result = compare_runs(args.runs)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(result["markdown"])
            _print_json({"output": str(output), "runs": result["runs"], "partly_checked": result["partly_checked"]})
            return 0
        root = Path.cwd().resolve()
        config = load_config(args.config)
        if args.device is not None:
            config = dict(config)
            config["device"] = args.device
            validate_config(config)
        if args.command == "check":
            from .data import load_dataset, split_manifest
            from .hardware import resolve_device

            _, hardware = resolve_device(config["device"])
            dataset = load_dataset(config, root, args.data, args.approve_real_data, args.approval_note)
            _print_json({
                "result": "PASS",
                "config_sha256": config_digest(config),
                "hardware": hardware,
                "data": dataset.audit,
                "splits": split_manifest(dataset),
                "training_executed": False,
            })
            return 0
        if args.command == "pattern-check":
            return run_pattern_check(config, root, args.output, args.seeds)
        if args.command == "train":
            manifest = run_training(
                config,
                root,
                args.output,
                data_path=args.data,
                approve_real_data=args.approve_real_data,
                approval_note=args.approval_note,
                device_override=args.device,
            )
            _print_json({
                "result": "PASS",
                "run_id": manifest["run_id"],
                "output": str(Path(args.output).resolve()),
                "claim_level": manifest["claim_level"],
                "experiment_status": manifest["experiment_status"],
            })
            return 0
        raise GateError(f"Unsupported command: {args.command}")
    except GateError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
