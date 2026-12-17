"""Database seeding utility for PostgreSQL and optional local SQLite fallback."""

from __future__ import annotations

import logging
import sqlite3
import sys
from pathlib import Path

import psycopg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings

logger = logging.getLogger(__name__)

SQLITE_SCHEMA_AND_SEED = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT UNIQUE NOT NULL,
    phone TEXT NOT NULL,
    department TEXT NOT NULL,
    role_title TEXT NOT NULL,
    manager_name TEXT NOT NULL,
    work_location TEXT NOT NULL,
    employment_type TEXT NOT NULL,
    annual_leave_total INTEGER NOT NULL,
    annual_leave_used INTEGER NOT NULL,
    annual_leave_remaining INTEGER NOT NULL,
    sick_leave_remaining INTEGER NOT NULL,
    wfh_days_used_this_week INTEGER NOT NULL DEFAULT 0,
    hire_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS it_assets (
    asset_id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL REFERENCES employees(employee_id),
    device_type TEXT NOT NULL,
    model_name TEXT NOT NULL,
    serial_number TEXT NOT NULL,
    assigned_date TEXT NOT NULL,
    warranty_expiry TEXT NOT NULL,
    vpn_status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS helpdesk_tickets (
    ticket_id TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL REFERENCES employees(employee_id),
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO employees (
    employee_id, full_name, email, phone, department, role_title,
    manager_name, work_location, employment_type,
    annual_leave_total, annual_leave_used, annual_leave_remaining,
    sick_leave_remaining, wfh_days_used_this_week, hire_date
) VALUES
    ('E101', 'Aarav Sharma', 'aarav.sharma@acmetech.example', '+1-415-555-0101', 'Engineering', 'Senior Backend Engineer', 'Priya Nair', 'San Francisco - Hybrid', 'Full-Time', 20, 6, 14, 8, 1, '2023-03-15'),
    ('E102', 'Maya Lin', 'maya.lin@acmetech.example', '+1-415-555-0102', 'Product Design', 'Staff Product Designer', 'David Chen', 'New York - Hybrid', 'Full-Time', 25, 13, 12, 9, 2, '2020-07-01'),
    ('E103', 'Liam OConnor', 'liam.oconnor@acmetech.example', '+1-415-555-0103', 'IT Operations', 'Systems Administrator', 'Elena Vance', 'Austin - On-Site', 'Full-Time', 20, 2, 18, 10, 0, '2024-01-10'),
    ('E104', 'Sofia Martinez', 'sofia.martinez@acmetech.example', '+1-415-555-0104', 'People & Culture', 'HR Business Partner', 'Rachel Kim', 'Remote - US', 'Full-Time', 20, 5, 15, 7, 5, '2022-09-12'),
    ('E105', 'Noah Patel', 'noah.patel@acmetech.example', '+1-415-555-0105', 'Finance', 'Financial Analyst', 'Marcus Wright', 'Chicago - Hybrid', 'Full-Time', 20, 11, 9, 6, 1, '2023-11-06');

INSERT OR IGNORE INTO it_assets (
    asset_id, employee_id, device_type, model_name, serial_number,
    assigned_date, warranty_expiry, vpn_status
) VALUES
    ('AST-9001', 'E101', 'Laptop', 'MacBook Pro 16 M3 Pro', 'C02X91A1MD6R', '2023-03-15', '2026-03-15', 'Active'),
    ('AST-9002', 'E102', 'Laptop', 'MacBook Pro 14 M3', 'C02Y82B2MD6T', '2024-02-01', '2027-02-01', 'Active'),
    ('AST-9003', 'E103', 'Laptop', 'Lenovo ThinkPad X1 Carbon Gen 12', 'PF4R77Q1', '2024-01-10', '2027-01-10', 'Active'),
    ('AST-9004', 'E104', 'Laptop', 'MacBook Air 15 M3', 'C02Z11C3MD6U', '2024-06-15', '2027-06-15', 'Active'),
    ('AST-9005', 'E105', 'Laptop', 'Lenovo ThinkPad T14s Gen 5', 'PF5T88W2', '2023-11-06', '2026-11-06', 'Expiring Soon');

INSERT OR IGNORE INTO helpdesk_tickets (
    ticket_id, employee_id, category, priority, subject, description, status
) VALUES
    ('TKT-2026-0001', 'E101', 'IT', 'P2', 'WireGuard VPN intermittent disconnect', 'VPN drops every 45 minutes on macOS Sequoia.', 'IN_PROGRESS'),
    ('TKT-2026-0002', 'E102', 'HR', 'P3', 'Ergonomic stipend reimbursement question', 'Submitted receipt for ergonomic chair; awaiting payroll confirmation.', 'RESOLVED'),
    ('TKT-2026-0003', 'E105', 'IT', 'P2', 'Laptop warranty renewal inquiry', 'Checking refresh eligibility for ThinkPad T14s.', 'OPEN');
"""


def seed_postgres(database_url: str, sql_path: Path) -> None:
    """Initialize and seed PostgreSQL from db/init.sql."""
    sql_script = sql_path.read_text(encoding="utf-8")
    with psycopg.connect(database_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_script)
    logger.info("Seeded PostgreSQL database using %s", sql_path)


def seed_sqlite_fallback(sqlite_path: Path) -> None:
    """Initialize and seed the local SQLite mirror used only when Postgres is unavailable."""
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(sqlite_path) as conn:
        conn.executescript(SQLITE_SCHEMA_AND_SEED)
        conn.commit()
    logger.info("Seeded SQLite fallback database at %s", sqlite_path)


def main() -> None:
    settings = get_settings()
    init_sql = Path(__file__).resolve().parent / "init.sql"
    try:
        seed_postgres(settings.database_url, init_sql)
        print("PostgreSQL seeded successfully.")
    except Exception as exc:
        print(f"PostgreSQL unavailable ({exc}).")
        if settings.allow_sqlite_fallback:
            seed_sqlite_fallback(Path(settings.sqlite_fallback_path))
            print(f"Seeded SQLite fallback at {settings.sqlite_fallback_path}.")
        else:
            raise


if __name__ == "__main__":
    main()
