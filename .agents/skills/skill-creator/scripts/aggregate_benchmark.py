#!/usr/bin/env python3
"""
Aggregate individual run results into benchmark summary statistics.

Reads grading.yaml files from run directories and produces:
- run_summary with mean, stddev, min, max for each metric
- delta between with_skill and without_skill configurations

Usage:
    python aggregate_benchmark.py <benchmark_dir>

Example:
    python aggregate_benchmark.py benchmarks/2026-01-15T10-30-00/

The script supports two directory layouts:

    Workspace layout (from skill-creator iterations):
    <benchmark_dir>/
    └── eval-N/
        ├── with_skill/
        │   ├── run-1/grading.yaml
        │   └── run-2/grading.yaml
        └── without_skill/
            ├── run-1/grading.yaml
            └── run-2/grading.yaml

    Legacy layout (with runs/ subdirectory):
    <benchmark_dir>/
    └── runs/
        └── eval-N/
            ├── with_skill/
            │   └── run-1/grading.yaml
            └── without_skill/
                └── run-1/grading.yaml
"""

import argparse
import yaml
try:
    from .yaml_only import load_yaml_document
except ImportError:  # direct script execution
    from yaml_only import load_yaml_document
import math
import sys
from datetime import datetime, timezone
from pathlib import Path


def _number(value):
    """Return a finite numeric measurement, or None when it was not reported."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def calculate_stats(values: list[float | int | None]) -> dict:
    """Calculate statistics from measurements that were actually reported."""
    measured = [number for value in values if (number := _number(value)) is not None]
    if not measured:
        return {"mean": None, "stddev": None, "min": None, "max": None, "count": 0}

    n = len(measured)
    mean = sum(measured) / n
    variance = sum((x - mean) ** 2 for x in measured) / (n - 1) if n > 1 else 0.0
    return {
        "mean": round(mean, 4),
        "stddev": round(math.sqrt(variance), 4),
        "min": round(min(measured), 4),
        "max": round(max(measured), 4),
        "count": n,
    }


def load_run_results(benchmark_dir: Path) -> dict:
    """
    Load all run results from a benchmark directory.

    Returns dict keyed by config name (e.g. "with_skill"/"without_skill",
    or "new_skill"/"old_skill"), each containing a list of run results.
    """
    # Support both layouts: eval dirs directly under benchmark_dir, or under runs/
    runs_dir = benchmark_dir / "runs"
    if runs_dir.exists():
        search_dir = runs_dir
    elif list(benchmark_dir.glob("eval-*")):
        search_dir = benchmark_dir
    else:
        print(f"No eval directories found in {benchmark_dir} or {benchmark_dir / 'runs'}")
        return {}

    results: dict[str, list] = {}

    for eval_idx, eval_dir in enumerate(sorted(search_dir.glob("eval-*"))):
        metadata_path = eval_dir / "eval_metadata.yaml"
        if metadata_path.exists():
            try:
                with open(metadata_path, encoding="utf-8") as mf:
                    metadata = load_yaml_document(mf) or {}
                    eval_id = metadata.get("eval_id", eval_idx) if isinstance(metadata, dict) else eval_idx
            except (yaml.YAMLError, UnicodeError, OSError, AttributeError):
                eval_id = eval_idx
        else:
            try:
                eval_id = int(eval_dir.name.split("-")[1])
            except ValueError:
                eval_id = eval_idx

        # Discover config directories dynamically rather than hardcoding names
        for config_dir in sorted(eval_dir.iterdir()):
            if not config_dir.is_dir():
                continue
            # Skip non-config directories (inputs, outputs, etc.)
            if not list(config_dir.glob("run-*")):
                continue
            config = config_dir.name
            if config not in results:
                results[config] = []

            for run_dir in sorted(config_dir.glob("run-*")):
                try:
                    run_number = int(run_dir.name.split("-")[1])
                except (IndexError, ValueError):
                    print(f"Warning: invalid run directory name: {run_dir.name}")
                    continue
                grading_file = run_dir / "grading.yaml"

                if not grading_file.exists():
                    print(f"Warning: grading.yaml not found in {run_dir}")
                    continue

                try:
                    with open(grading_file, encoding="utf-8") as f:
                        grading = load_yaml_document(f)
                    if not isinstance(grading, dict):
                        raise yaml.YAMLError("grading document must be a YAML mapping")
                except (yaml.YAMLError, UnicodeError, OSError) as e:
                    print(f"Warning: Invalid YAML in {grading_file}: {e}")
                    continue

                summary_data = grading.get("summary") if isinstance(grading.get("summary"), dict) else {}
                timing = grading.get("timing") if isinstance(grading.get("timing"), dict) else {}
                metrics = grading.get("execution_metrics") if isinstance(grading.get("execution_metrics"), dict) else {}

                # Extract counts and pass rate. Derive a rate from measured counts only when
                # the artifact did not record one explicitly.
                passed = _number(summary_data.get("passed"))
                failed = _number(summary_data.get("failed"))
                total = _number(summary_data.get("total"))
                pass_rate = _number(summary_data.get("pass_rate"))
                if pass_rate is None and passed is not None and total is not None and total > 0:
                    pass_rate = passed / total
                result = {
                    "eval_id": eval_id,
                    "run_number": run_number,
                    "pass_rate": pass_rate,
                    "passed": passed,
                    "failed": failed,
                    "total": total,
                }

                # Read measurements from grading first, then fill missing values from timing.yaml.
                result["time_seconds"] = _number(timing.get("total_duration_seconds"))
                result["tokens"] = _number(timing.get("total_tokens"))
                timing_file = run_dir / "timing.yaml"
                if timing_file.exists() and (result["time_seconds"] is None or result["tokens"] is None):
                    try:
                        with open(timing_file, encoding="utf-8") as tf:
                            timing_data = load_yaml_document(tf) or {}
                        if not isinstance(timing_data, dict):
                            raise yaml.YAMLError("timing document must be a YAML mapping")
                        if result["time_seconds"] is None:
                            result["time_seconds"] = _number(timing_data.get("total_duration_seconds"))
                            if result["time_seconds"] is None:
                                duration_ms = _number(timing_data.get("duration_ms"))
                                result["time_seconds"] = duration_ms / 1000.0 if duration_ms is not None else None
                        if result["tokens"] is None:
                            result["tokens"] = _number(timing_data.get("total_tokens"))
                    except (yaml.YAMLError, UnicodeError, OSError, AttributeError):
                        pass

                # Output characters are not token counts; never substitute one for the other.
                result["tool_calls"] = _number(metrics.get("total_tool_calls"))
                result["errors"] = _number(metrics.get("errors_encountered"))

                # Extract expectations — each grade records text, passed, and evidence
                raw_expectations = grading.get("expectations", [])
                for exp in raw_expectations if isinstance(raw_expectations, list) else []:
                    if not isinstance(exp, dict) or "text" not in exp or "passed" not in exp:
                        print(f"Warning: expectation in {grading_file} missing required fields (text, passed, evidence): {exp}")
                result["expectations"] = raw_expectations if isinstance(raw_expectations, list) else []

                # Extract notes from user_notes_summary
                notes_summary = grading.get("user_notes_summary", {})
                if not isinstance(notes_summary, dict):
                    notes_summary = {}
                notes = []
                notes.extend(notes_summary.get("uncertainties", []))
                notes.extend(notes_summary.get("needs_review", []))
                notes.extend(notes_summary.get("workarounds", []))
                result["notes"] = notes

                results[config].append(result)

    return results


def aggregate_results(results: dict) -> dict:
    """
    Aggregate run results into summary statistics.

    Returns run_summary with stats for each configuration and delta.
    """
    run_summary = {}
    available = set(results)
    preferred_pairs = (
        ("with_skill", "baseline"),
        ("with_skill", "without_skill"),
        ("new_skill", "old_skill"),
    )
    pair = next((candidate for candidate in preferred_pairs if set(candidate).issubset(available)), None)
    if pair:
        configs = [*pair, *sorted(available.difference(pair))]
    else:
        configs = sorted(available)

    for config in configs:
        runs = results.get(config, [])

        pass_rates = [r.get("pass_rate") for r in runs]
        times = [r.get("time_seconds") for r in runs]
        tokens = [r.get("tokens") for r in runs]

        run_summary[config] = {
            "pass_rate": calculate_stats(pass_rates),
            "time_seconds": calculate_stats(times),
            "tokens": calculate_stats(tokens)
        }

    # Calculate delta between the first two configs (if two exist)
    if len(configs) >= 2:
        primary = run_summary.get(configs[0], {})
        baseline = run_summary.get(configs[1], {})
    else:
        primary = run_summary.get(configs[0], {}) if configs else {}
        baseline = {}

    def delta_for(metric: str):
        left = _number(primary.get(metric, {}).get("mean"))
        right = _number(baseline.get(metric, {}).get("mean"))
        return round(left - right, 4) if left is not None and right is not None else None

    run_summary["delta"] = {
        "pass_rate": delta_for("pass_rate"),
        "time_seconds": delta_for("time_seconds"),
        "tokens": delta_for("tokens"),
    }

    return run_summary


def generate_benchmark(benchmark_dir: Path, skill_name: str = "", skill_path: str = "") -> dict:
    """
    Generate complete benchmark.yaml from run results.
    """
    results = load_run_results(benchmark_dir)
    run_summary = aggregate_results(results)

    # Build runs array for benchmark.yaml
    runs = []
    for config in results:
        for result in results[config]:
            runs.append({
                "eval_id": result["eval_id"],
                "configuration": config,
                "run_number": result["run_number"],
                "result": {
                    "pass_rate": result["pass_rate"],
                    "passed": result["passed"],
                    "failed": result["failed"],
                    "total": result["total"],
                    "time_seconds": result["time_seconds"],
                    "tokens": result.get("tokens", 0),
                    "tool_calls": result.get("tool_calls", 0),
                    "errors": result.get("errors", 0)
                },
                "expectations": result["expectations"],
                "notes": result["notes"]
            })

    # Determine eval IDs from results
    eval_ids = sorted(set(
        r["eval_id"]
        for config in results.values()
        for r in config
    ))

    run_counts = {}
    for config, items in results.items():
        by_eval = {}
        for item in items:
            eval_key = str(item.get("eval_id"))
            by_eval[eval_key] = by_eval.get(eval_key, 0) + 1
        run_counts[config] = dict(sorted(by_eval.items(), key=lambda pair: pair[0]))

    benchmark = {
        "metadata": {
            "skill_name": skill_name or "<skill-name>",
            "skill_path": skill_path or "<path/to/skill>",
            "executor_model": "<model-name>",
            "analyzer_model": "<model-name>",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evals_run": eval_ids,
            # Exact counts per evaluation/configuration: repeated runs need not be balanced.
            "runs_per_configuration": run_counts,
        },
        "runs": runs,
        "run_summary": run_summary,
        "notes": []  # To be filled by analyzer
    }

    return benchmark


def generate_markdown(benchmark: dict) -> str:
    """Generate human-readable benchmark.md from benchmark data."""
    metadata = benchmark["metadata"]
    run_summary = benchmark["run_summary"]

    # Determine config names (excluding "delta")
    configs = [k for k in run_summary if k != "delta"]
    config_a = configs[0] if len(configs) >= 1 else "config_a"
    config_b = configs[1] if len(configs) >= 2 else "config_b"
    label_a = config_a.replace("_", " ").title()
    label_b = config_b.replace("_", " ").title()

    run_counts = metadata.get("runs_per_configuration", {})
    if isinstance(run_counts, dict):
        count_parts = []
        for config, eval_counts in sorted(run_counts.items()):
            if isinstance(eval_counts, dict):
                rendered = ", ".join(f"eval {eval_id}: {count}" for eval_id, count in sorted(eval_counts.items()))
                count_parts.append(f"{config}: {rendered or '0 runs'}")
        runs_description = "; ".join(count_parts) or "no completed runs"
    else:
        # Old benchmark files stored only one aggregate count; do not imply it is
        # the count for every evaluation.
        runs_description = f"{run_counts} total runs per configuration (legacy aggregate)"

    lines = [
        f"# Skill Benchmark: {metadata['skill_name']}",
        "",
        f"**Model**: {metadata['executor_model']}",
        f"**Date**: {metadata['timestamp']}",
        f"**Evals**: {', '.join(map(str, metadata['evals_run'])) or 'none'}",
        f"**Runs by evaluation/configuration**: {runs_description}",
        "",
        "## Summary",
        "",
        f"| Metric | {label_a} | {label_b} | Delta |",
        "|--------|------------|---------------|-------|",
    ]

    a_summary = run_summary.get(config_a, {})
    b_summary = run_summary.get(config_b, {})
    delta = run_summary.get("delta", {})

    def metric_cell(stats: dict, key: str, scale: float = 1.0, precision: int = 1, suffix: str = "") -> str:
        mean = _number(stats.get("mean"))
        if mean is None:
            return "n/a"
        spread = _number(stats.get("stddev"))
        spread_text = f"{spread * scale:.{precision}f}" if spread is not None else "n/a"
        return f"{mean * scale:.{precision}f}{suffix} ± {spread_text}{suffix}"

    def delta_cell(key: str, precision: int, suffix: str = "") -> str:
        value = _number(delta.get(key))
        return f"{value:+.{precision}f}{suffix}" if value is not None else "—"

    a_pr = a_summary.get("pass_rate", {})
    b_pr = b_summary.get("pass_rate", {})
    lines.append(f"| Pass Rate | {metric_cell(a_pr, 'pass_rate', 100, 0, '%')} | {metric_cell(b_pr, 'pass_rate', 100, 0, '%')} | {delta_cell('pass_rate', 2)} |")

    a_time = a_summary.get("time_seconds", {})
    b_time = b_summary.get("time_seconds", {})
    lines.append(f"| Time | {metric_cell(a_time, 'time_seconds', 1, 1, 's')} | {metric_cell(b_time, 'time_seconds', 1, 1, 's')} | {delta_cell('time_seconds', 1, 's')} |")

    a_tokens = a_summary.get("tokens", {})
    b_tokens = b_summary.get("tokens", {})
    lines.append(f"| Tokens | {metric_cell(a_tokens, 'tokens', 1, 0)} | {metric_cell(b_tokens, 'tokens', 1, 0)} | {delta_cell('tokens', 0)} |")

    # Notes section
    if benchmark.get("notes"):
        lines.extend([
            "",
            "## Notes",
            ""
        ])
        for note in benchmark["notes"]:
            lines.append(f"- {note}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark run results into summary statistics"
    )
    parser.add_argument(
        "benchmark_dir",
        type=Path,
        help="Path to the benchmark directory"
    )
    parser.add_argument(
        "--skill-name",
        default="",
        help="Name of the skill being benchmarked"
    )
    parser.add_argument(
        "--skill-path",
        default="",
        help="Path to the skill being benchmarked"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        help="Output path for benchmark.yaml (default: <benchmark_dir>/benchmark.yaml)"
    )

    args = parser.parse_args()

    if not args.benchmark_dir.exists():
        print(f"Directory not found: {args.benchmark_dir}")
        sys.exit(1)

    # Generate benchmark
    benchmark = generate_benchmark(args.benchmark_dir, args.skill_name, args.skill_path)

    # Determine output paths
    output_yaml = args.output or (args.benchmark_dir / "benchmark.yaml")
    output_md = output_yaml.with_suffix(".md")

    # Write benchmark.yaml
    with open(output_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(benchmark, f, allow_unicode=True, sort_keys=False, default_flow_style=False, indent=2)
    print(f"Generated: {output_yaml}")

    # Write benchmark.md
    markdown = generate_markdown(benchmark)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(markdown)
    print(f"Generated: {output_md}")

    # Print summary
    run_summary = benchmark["run_summary"]
    configs = [k for k in run_summary if k != "delta"]
    delta = run_summary.get("delta", {})

    print(f"\nSummary:")
    for config in configs:
        pr = run_summary[config]["pass_rate"]["mean"]
        label = config.replace("_", " ").title()
        rendered_rate = f"{pr * 100:.1f}%" if pr is not None else "n/a"
        print(f"  {label}: {rendered_rate} pass rate")
    print(f"  Delta:         {delta.get('pass_rate', '—')}")


if __name__ == "__main__":
    main()
