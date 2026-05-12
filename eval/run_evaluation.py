"""
eval/run_evaluation.py
======================
Automated evaluation harness for the Truth Finder fact-checking system.

Usage
-----
  # 1. Start the backend in another terminal:
  #       cd backend && uvicorn main:app --reload
  #
  # 2. Run this script (from the project root):
  #       python eval/run_evaluation.py
  #
  # Optional flags:
  #   --host   http://localhost:8000   API base URL
  #   --input  eval/test_claims.json  path to labeled claims
  #   --out    eval/results            output directory
  #   --timeout 90                    seconds per claim (NLI is slow on CPU)
  #   --verbose                       print each prediction as it runs

Outputs
-------
  eval/results/results.csv    — one row per claim (predicted vs. gold)
  eval/results/metrics.json   — accuracy, per-class F1, confusion matrix
  eval/results/errors.csv     — only the wrong predictions, for error analysis
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime

import requests
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

CANONICAL_LABELS = {"TRUE", "FALSE", "NOT ENOUGH INFO", "UNCERTAIN"}

# Map API response variants to canonical labels
LABEL_ALIASES = {
    "true": "TRUE",
    "false": "FALSE",
    "not enough info": "NOT ENOUGH INFO",
    "not_enough_info": "NOT ENOUGH INFO",
    "nei": "NOT ENOUGH INFO",
    "uncertain": "UNCERTAIN",
    "unverified": "UNCERTAIN",
}

# Ordered list for confusion matrix axes
LABEL_ORDER = ["TRUE", "FALSE", "NOT ENOUGH INFO", "UNCERTAIN"]

# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────


def normalise_label(raw: str) -> str:
    """Normalise a raw verdict string to a canonical label."""
    if raw is None:
        return "NOT ENOUGH INFO"
    cleaned = raw.strip().lower()
    if cleaned in LABEL_ALIASES:
        return LABEL_ALIASES[cleaned]
    # Try upper-case direct match
    upper = raw.strip().upper()
    if upper in CANONICAL_LABELS:
        return upper
    # Partial match fallback
    for alias, canonical in LABEL_ALIASES.items():
        if alias in cleaned:
            return canonical
    return "UNCERTAIN"  # default when verdict is unrecognisable


def verify_claim(base_url: str, claim: str, timeout: int) -> dict:
    """POST /verify and return the parsed JSON response."""
    url = f"{base_url.rstrip('/')}/verify"
    payload = {"claim": claim, "trust_overrides": None}
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


# ──────────────────────────────────────────────────────────────
# Core evaluation loop
# ──────────────────────────────────────────────────────────────


def run_evaluation(base_url: str, claims: list, timeout: int, verbose: bool) -> list:
    """
    Run /verify for every claim and return a list of result dicts.
    Each dict contains the original claim fields plus prediction fields.
    """
    results = []
    total = len(claims)

    print(f"\n{'='*60}")
    print(f"  Truth Finder — Evaluation Run")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Backend : {base_url}")
    print(f"  Claims  : {total}")
    print(f"{'='*60}\n")

    for i, item in enumerate(claims, 1):
        claim_id = item["id"]
        claim_text = item["claim"]
        gold = item["gold_label"]
        domain = item["domain"]
        difficulty = item["difficulty"]

        print(f"[{i:02d}/{total}] {claim_text[:70]}{'...' if len(claim_text) > 70 else ''}")

        start_ts = time.time()
        error_msg = None
        predicted = "UNCERTAIN"
        confidence = 0
        consistency = 0.0
        num_evidence = 0
        evaluation_methods = ""
        top_source = ""

        try:
            resp = verify_claim(base_url, claim_text, timeout)
            latency = round(time.time() - start_ts, 2)

            predicted = normalise_label(resp.get("verdict", ""))
            confidence = resp.get("confidence", 0)
            consistency = resp.get("consistency", 0.0)

            evidence_nodes = resp.get("evidence_nodes", [])
            num_evidence = len(evidence_nodes)
            evaluation_methods = "|".join(
                sorted({n.get("evaluation_method", "") for n in evidence_nodes if n.get("evaluation_method")})
            )
            if evidence_nodes:
                top_source = evidence_nodes[0].get("source", "")

        except requests.exceptions.Timeout:
            latency = timeout
            error_msg = "TIMEOUT"
            print(f"         !! TIMEOUT after {timeout}s")
        except requests.exceptions.ConnectionError:
            latency = 0.0
            error_msg = "CONNECTION_ERROR"
            print("         !! CONNECTION ERROR — is the backend running?")
        except Exception as exc:
            latency = round(time.time() - start_ts, 2)
            error_msg = f"ERROR: {exc}"
            print(f"         !! ERROR: {exc}")

        correct = predicted == gold

        status_icon = "✓" if correct else "✗"
        print(
            f"         {status_icon}  gold={gold:<16} pred={predicted:<16} "
            f"conf={confidence:3d}%  latency={latency:.1f}s"
        )
        if verbose and not correct:
            print(f"            top_source: {top_source}")

        results.append(
            {
                "id": claim_id,
                "claim": claim_text,
                "domain": domain,
                "difficulty": difficulty,
                "gold_label": gold,
                "predicted_label": predicted,
                "correct": correct,
                "confidence": confidence,
                "consistency": consistency,
                "num_evidence_nodes": num_evidence,
                "evaluation_methods": evaluation_methods,
                "top_source": top_source,
                "latency_s": latency,
                "error": error_msg or "",
            }
        )

    return results


# ──────────────────────────────────────────────────────────────
# Metric computation
# ──────────────────────────────────────────────────────────────


def compute_metrics(results: list) -> dict:
    """Compute accuracy, per-class F1, confusion matrix, domain breakdown."""
    # Filter out errored rows for metric computation
    valid = [r for r in results if r["error"] == ""]
    errored = len(results) - len(valid)

    y_true = [r["gold_label"] for r in valid]
    y_pred = [r["predicted_label"] for r in valid]

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0)

    report = classification_report(
        y_true, y_pred, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER).tolist()

    # Per-domain accuracy
    domain_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in valid:
        domain_stats[r["domain"]]["total"] += 1
        if r["correct"]:
            domain_stats[r["domain"]]["correct"] += 1
    domain_accuracy = {
        d: round(v["correct"] / v["total"], 4) if v["total"] > 0 else 0.0
        for d, v in domain_stats.items()
    }

    # Per-difficulty accuracy
    diff_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in valid:
        diff_stats[r["difficulty"]]["total"] += 1
        if r["correct"]:
            diff_stats[r["difficulty"]]["correct"] += 1
    difficulty_accuracy = {
        d: round(v["correct"] / v["total"], 4) if v["total"] > 0 else 0.0
        for d, v in diff_stats.items()
    }

    # Confidence calibration — 10% buckets
    calibration = {}
    bucket_map = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in valid:
        bucket = (r["confidence"] // 10) * 10
        bucket_key = f"{bucket}-{bucket+9}"
        bucket_map[bucket_key]["total"] += 1
        if r["correct"]:
            bucket_map[bucket_key]["correct"] += 1
    for bucket_key, vals in bucket_map.items():
        calibration[bucket_key] = round(vals["correct"] / vals["total"], 4) if vals["total"] > 0 else 0.0

    # Average latency
    latencies = [r["latency_s"] for r in valid]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    max_latency = round(max(latencies), 2) if latencies else 0.0

    return {
        "timestamp": datetime.now().isoformat(),
        "total_claims": len(results),
        "valid_claims": len(valid),
        "errored_claims": errored,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "support": int(report[label]["support"]),
            }
            for label in LABEL_ORDER
            if label in report
        },
        "confusion_matrix": {
            "labels": LABEL_ORDER,
            "matrix": cm,
        },
        "domain_accuracy": domain_accuracy,
        "difficulty_accuracy": difficulty_accuracy,
        "confidence_calibration": dict(sorted(calibration.items())),
        "avg_latency_s": avg_latency,
        "max_latency_s": max_latency,
    }


# ──────────────────────────────────────────────────────────────
# Pretty-print summary
# ──────────────────────────────────────────────────────────────


def print_summary(metrics: dict) -> None:
    print(f"\n{'='*60}")
    print("  EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"  Claims evaluated : {metrics['valid_claims']} / {metrics['total_claims']}")
    if metrics["errored_claims"]:
        print(f"  Errors / timeouts: {metrics['errored_claims']}")
    print(f"\n  Overall Accuracy : {metrics['accuracy']*100:.1f}%")
    print(f"  Macro F1         : {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1      : {metrics['weighted_f1']:.4f}")
    print(f"  Avg. Latency     : {metrics['avg_latency_s']}s  (max {metrics['max_latency_s']}s)")

    print(f"\n  Per-Class Metrics:")
    print(f"  {'Label':<20} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print(f"  {'-'*56}")
    for label, vals in metrics["per_class"].items():
        print(
            f"  {label:<20} {vals['precision']:>10.4f} {vals['recall']:>8.4f} "
            f"{vals['f1']:>8.4f} {vals['support']:>8}"
        )

    print(f"\n  Confusion Matrix (rows=gold, cols=predicted):")
    labels = metrics["confusion_matrix"]["labels"]
    matrix = metrics["confusion_matrix"]["matrix"]
    header = f"  {'':>22}" + "".join(f"{l[:5]:>8}" for l in labels)
    print(header)
    for row_label, row in zip(labels, matrix):
        row_str = f"  {row_label:<22}" + "".join(f"{v:>8}" for v in row)
        print(row_str)

    print(f"\n  Per-Domain Accuracy:")
    for domain, acc in sorted(metrics["domain_accuracy"].items()):
        bar_len = int(acc * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  {domain:<12} [{bar}] {acc*100:.1f}%")

    print(f"\n  Per-Difficulty Accuracy:")
    for diff in ["easy", "medium", "hard"]:
        acc = metrics["difficulty_accuracy"].get(diff, 0.0)
        bar_len = int(acc * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  {diff:<12} [{bar}] {acc*100:.1f}%")

    print(f"\n  Confidence Calibration (bucket → accuracy):")
    for bucket, acc in sorted(metrics["confidence_calibration"].items()):
        print(f"  {bucket:>8}% : {acc*100:.1f}%")

    print(f"\n{'='*60}\n")


# ──────────────────────────────────────────────────────────────
# File I/O
# ──────────────────────────────────────────────────────────────


def save_results_csv(results: list, path: str) -> None:
    if not results:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(results[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"  Results saved  → {path}")


def save_errors_csv(results: list, path: str) -> None:
    errors = [r for r in results if not r["correct"] and r["error"] == ""]
    if not errors:
        print("  No incorrect predictions — no errors file written.")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(errors[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(errors)
    print(f"  Errors saved   → {path}  ({len(errors)} wrong predictions)")


def save_metrics_json(metrics: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved  → {path}")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Evaluate Truth Finder /verify endpoint.")
    parser.add_argument("--host", default="http://localhost:8000", help="Backend base URL")
    parser.add_argument(
        "--input",
        default=os.path.join(os.path.dirname(__file__), "test_claims.json"),
        help="Path to labeled claims JSON file",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(__file__), "results"),
        help="Output directory for results CSV and metrics JSON",
    )
    parser.add_argument(
        "--timeout", type=int, default=120, help="Timeout in seconds per claim (default: 120)"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print top source for wrong predictions"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only run the first N claims (for quick smoke tests)"
    )
    args = parser.parse_args()

    # Load claims
    with open(args.input, "r", encoding="utf-8") as f:
        claims = json.load(f)

    if args.limit:
        claims = claims[: args.limit]

    # Check connectivity
    try:
        health = requests.get(f"{args.host.rstrip('/')}/", timeout=5)
        health.raise_for_status()
    except Exception:
        print(
            f"\n[ERROR] Cannot reach backend at {args.host}\n"
            "  Start it with:  cd backend && uvicorn main:app --reload\n"
        )
        sys.exit(1)

    # Run evaluation
    results = run_evaluation(args.host, claims, args.timeout, args.verbose)

    # Compute metrics
    metrics = compute_metrics(results)

    # Print summary
    print_summary(metrics)

    # Save outputs
    print("  Saving outputs:")
    save_results_csv(results, os.path.join(args.out, "results.csv"))
    save_errors_csv(results, os.path.join(args.out, "errors.csv"))
    save_metrics_json(metrics, os.path.join(args.out, "metrics.json"))
    print()


if __name__ == "__main__":
    main()
