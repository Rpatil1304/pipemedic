"""CLI entry point to trigger SchemaPilot diagnosis on a broken table or SQL query."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_graph import run_diagnosis


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for SchemaPilot diagnosis."""
    parser = argparse.ArgumentParser(
        description="Run SchemaPilot generalized anomaly & SQL error diagnosis."
    )
    parser.add_argument(
        "--alert",
        required=True,
        help="Alert symptom or problem description.",
    )
    parser.add_argument(
        "--table",
        default=None,
        help="Optional target PostgreSQL table name (e.g. orders, stg_payments).",
    )
    parser.add_argument(
        "--column",
        default=None,
        help="Optional target column name to prioritize.",
    )
    parser.add_argument(
        "--sql",
        default=None,
        dest="failing_sql",
        help="Optional broken SQL query to diagnose and repair.",
    )
    parser.add_argument(
        "--error",
        default=None,
        dest="sql_error",
        help="Optional observed PostgreSQL error message / traceback.",
    )
    parser.add_argument(
        "--policy",
        default=None,
        dest="business_rule",
        help="Optional business remediation policy (e.g. 'Quarantine NULL rows instead of deleting').",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Maximum self-correction retries (default from settings: 3).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_only",
        help="Print only the structured PatchReport JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute diagnosis and print the structured PatchReport."""
    args = parse_args(argv)
    report = run_diagnosis(
        alert_message=args.alert,
        target_table=args.table,
        target_column=args.column,
        failing_sql=args.failing_sql,
        sql_error=args.sql_error,
        business_rule=args.business_rule,
        max_retries=args.max_retries,
    )

    if args.json_only:
        print(report.model_dump_json(indent=2))
    else:
        print("=" * 72)
        print(f"SchemaPilot Diagnosis Report [{report.status.upper()}]")
        print("=" * 72)
        print(f"Table:        {report.target_table} (snapshot: {report.snapshot_table})")
        print(f"Error Type:   {report.error_type}")
        print(f"Tools Called: {', '.join(report.tool_calls_made)}")
        print(f"Attempts:     {report.attempts_used}")
        print(f"Dry-Run Pass: {report.dry_run_passed} (affected_rows={report.dry_run_affected_rows})")
        print(f"Human Gate:   requires_human_approval={report.requires_human_approval}")
        print("\nFull PatchReport JSON:")
        print(report.model_dump_json(indent=2))

    return 0 if report.dry_run_passed else 1


if __name__ == "__main__":
    sys.exit(main())
