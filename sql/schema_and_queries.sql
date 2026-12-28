-- PostgreSQL Schema & Demo Queries for Appliance Repair Voice AI Agent
-- Tables are also auto-created via SQLAlchemy: `python -m backend.cli init-db`

CREATE TABLE IF NOT EXISTS customers (
    id SERIAL PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    phone VARCHAR(32) NOT NULL UNIQUE,
    address TEXT NOT NULL DEFAULT '',
    landmark VARCHAR(256) NOT NULL DEFAULT '',
    do_not_call BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS technicians (
    id SERIAL PRIMARY KEY,
    name VARCHAR(128) NOT NULL UNIQUE,
    specialty VARCHAR(128) NOT NULL DEFAULT '',
    phone VARCHAR(32) NOT NULL DEFAULT '',
    active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS visits (
    id SERIAL PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    visit_date DATE NOT NULL,
    time_slot VARCHAR(32) NOT NULL,
    appliance_type VARCHAR(128) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'scheduled',
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS waiting_list (
    id SERIAL PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    requested_date DATE NOT NULL,
    preferred_slot VARCHAR(32) NOT NULL,
    appliance_type VARCHAR(128) NOT NULL,
    problem_summary TEXT NOT NULL DEFAULT '',
    priority INTEGER NOT NULL DEFAULT 10,
    status VARCHAR(32) NOT NULL DEFAULT 'waiting',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS call_responses (
    id SERIAL PRIMARY KEY,
    visit_id INTEGER REFERENCES visits(id) ON DELETE SET NULL,
    customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    keypad_input VARCHAR(32) NOT NULL DEFAULT '',
    call_outcome VARCHAR(32) NOT NULL,
    reply_message TEXT NOT NULL DEFAULT '',
    attempt_number INTEGER NOT NULL DEFAULT 1,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS final_schedule (
    id SERIAL PRIMARY KEY,
    technician_id INTEGER NOT NULL REFERENCES technicians(id) ON DELETE RESTRICT,
    visit_id INTEGER REFERENCES visits(id) ON DELETE SET NULL,
    customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    visit_date DATE NOT NULL,
    time_slot VARCHAR(32) NOT NULL,
    appliance_type VARCHAR(128) NOT NULL DEFAULT '',
    source VARCHAR(32) NOT NULL DEFAULT 'confirmed',
    status VARCHAR(32) NOT NULL DEFAULT 'assigned',
    decision_reason TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- Database-level guarantee: same technician cannot be booked twice in the same slot.
    CONSTRAINT uq_tech_date_slot UNIQUE (technician_id, visit_date, time_slot)
);

-- ============================================================
-- DEMO QUERY: Tomorrow's schedule grouped/ordered by technician
-- ============================================================
SELECT
    t.name AS technician_name,
    t.specialty,
    fs.visit_date,
    fs.time_slot,
    c.name AS customer_name,
    c.landmark,
    fs.appliance_type,
    fs.source,
    fs.status,
    fs.decision_reason
FROM final_schedule fs
JOIN technicians t ON t.id = fs.technician_id
JOIN customers c ON c.id = fs.customer_id
WHERE fs.visit_date = CURRENT_DATE + INTERVAL '1 day'
  AND fs.status = 'assigned'
ORDER BY t.name, fs.time_slot;
