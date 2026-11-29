"""Print decision-log rows for one ticket from storage/decisions.db.

Usage:  python scripts/inspect_decisions.py VAL-0006
"""
import sqlite3
import sys
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "storage" / "decisions.db"


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python scripts/inspect_decisions.py <TICKET_ID>")
        return 2
    ticket_id = sys.argv[1]
    if not DB.exists():
        print(f"database not found: {DB}")
        return 1
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    sql = (
        "select run_id, timestamp, stage, action_taken, rule, reason "
        "from decisions where ticket_id = ? order by timestamp"
    )
    rows = list(con.execute(sql, (ticket_id,)))
    if not rows:
        print(f"no decisions found for ticket_id={ticket_id!r}")
        return 0
    for r in rows:
        print(dict(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
