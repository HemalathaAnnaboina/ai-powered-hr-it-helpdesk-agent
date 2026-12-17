-- =============================================================================
-- AI-Powered HR & IT Helpdesk Agent - PostgreSQL Schema & Seed Data
-- =============================================================================

CREATE TABLE IF NOT EXISTS employees (
    employee_id VARCHAR(16) PRIMARY KEY,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(160) UNIQUE NOT NULL,
    phone VARCHAR(32) NOT NULL,
    department VARCHAR(80) NOT NULL,
    role_title VARCHAR(100) NOT NULL,
    manager_name VARCHAR(120) NOT NULL,
    work_location VARCHAR(80) NOT NULL,
    employment_type VARCHAR(40) NOT NULL,
    annual_leave_total INT NOT NULL,
    annual_leave_used INT NOT NULL,
    annual_leave_remaining INT NOT NULL,
    sick_leave_remaining INT NOT NULL,
    wfh_days_used_this_week INT NOT NULL DEFAULT 0,
    hire_date DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS it_assets (
    asset_id VARCHAR(20) PRIMARY KEY,
    employee_id VARCHAR(16) NOT NULL REFERENCES employees(employee_id),
    device_type VARCHAR(50) NOT NULL,
    model_name VARCHAR(100) NOT NULL,
    serial_number VARCHAR(64) NOT NULL,
    assigned_date DATE NOT NULL,
    warranty_expiry DATE NOT NULL,
    vpn_status VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS helpdesk_tickets (
    ticket_id VARCHAR(24) PRIMARY KEY,
    employee_id VARCHAR(16) NOT NULL REFERENCES employees(employee_id),
    category VARCHAR(32) NOT NULL,
    priority VARCHAR(16) NOT NULL,
    subject VARCHAR(200) NOT NULL,
    description TEXT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'OPEN',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Seed sample employees (idempotent upsert)
INSERT INTO employees (
    employee_id, full_name, email, phone, department, role_title,
    manager_name, work_location, employment_type,
    annual_leave_total, annual_leave_used, annual_leave_remaining,
    sick_leave_remaining, wfh_days_used_this_week, hire_date
) VALUES
    ('E101', 'Aarav Sharma', 'aarav.sharma@acmetech.example', '+1-415-555-0101', 'Engineering', 'Senior Backend Engineer', 'Priya Nair', 'San Francisco - Hybrid', 'Full-Time', 20, 6, 14, 8, 1, '2023-03-15'),
    ('E102', 'Maya Lin', 'maya.lin@acmetech.example', '+1-415-555-0102', 'Product Design', 'Staff Product Designer', 'David Chen', 'New York - Hybrid', 'Full-Time', 25, 13, 12, 9, 2, '2020-07-01'),
    ('E103', 'Liam OConnor', 'liam.oconnor@acmetech.example', '+1-415-555-0103', 'IT Operations', 'Systems Administrator', 'Elena Vance', 'Austin - On-Site', 'Full-Time', 20, 2, 18, 10, 0, '2024-01-10'),
    ('E104', 'Sofia Martinez', 'sofia.martinez@acmetech.example', '+1-415-555-0104', 'People & Culture', 'HR Business Partner', 'Rachel Kim', 'Remote - US', 'Full-Time', 20, 5, 15, 7, 5, '2022-09-12'),
    ('E105', 'Noah Patel', 'noah.patel@acmetech.example', '+1-415-555-0105', 'Finance', 'Financial Analyst', 'Marcus Wright', 'Chicago - Hybrid', 'Full-Time', 20, 11, 9, 6, 1, '2023-11-06')
ON CONFLICT (employee_id) DO NOTHING;

INSERT INTO it_assets (
    asset_id, employee_id, device_type, model_name, serial_number,
    assigned_date, warranty_expiry, vpn_status
) VALUES
    ('AST-9001', 'E101', 'Laptop', 'MacBook Pro 16 M3 Pro', 'C02X91A1MD6R', '2023-03-15', '2026-03-15', 'Active'),
    ('AST-9002', 'E102', 'Laptop', 'MacBook Pro 14 M3', 'C02Y82B2MD6T', '2024-02-01', '2027-02-01', 'Active'),
    ('AST-9003', 'E103', 'Laptop', 'Lenovo ThinkPad X1 Carbon Gen 12', 'PF4R77Q1', '2024-01-10', '2027-01-10', 'Active'),
    ('AST-9004', 'E104', 'Laptop', 'MacBook Air 15 M3', 'C02Z11C3MD6U', '2024-06-15', '2027-06-15', 'Active'),
    ('AST-9005', 'E105', 'Laptop', 'Lenovo ThinkPad T14s Gen 5', 'PF5T88W2', '2023-11-06', '2026-11-06', 'Expiring Soon')
ON CONFLICT (asset_id) DO NOTHING;

INSERT INTO helpdesk_tickets (
    ticket_id, employee_id, category, priority, subject, description, status
) VALUES
    ('TKT-2026-0001', 'E101', 'IT', 'P2', 'WireGuard VPN intermittent disconnect', 'VPN drops every 45 minutes on macOS Sequoia.', 'IN_PROGRESS'),
    ('TKT-2026-0002', 'E102', 'HR', 'P3', 'Ergonomic stipend reimbursement question', 'Submitted receipt for ergonomic chair; awaiting payroll confirmation.', 'RESOLVED'),
    ('TKT-2026-0003', 'E105', 'IT', 'P2', 'Laptop warranty renewal inquiry', 'Checking refresh eligibility for ThinkPad T14s.', 'OPEN')
ON CONFLICT (ticket_id) DO NOTHING;
