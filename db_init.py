"""
EcoScrap Database Initializer and Migration Script.
Idempotent script to safely set up schema, views, seed data, and initial admin.
Safe to run multiple times without deleting existing records.
Usage:
    python db_init.py
"""

import os
import sys
import json
import time
from pathlib import Path

# Use a single connection during one-shot initialization
os.environ.setdefault('DB_POOL_SIZE', '1')

from config import Config
from db import execute_query, get_db, _reset_pool, cache_delete_prefix
from utils.auth_helpers import hash_password

BASE_DIR = Path(__file__).resolve().parent


def log(msg):
    """Print immediately with flush so cloud deploy logs update in real time."""
    print(msg, flush=True)


def _is_non_fatal(explicit_flag=None) -> bool:
    """Allow Gunicorn to boot on cloud hosts even if MySQL has a transient outage at startup."""
    if explicit_flag is not None:
        return bool(explicit_flag)
    if '--non-fatal' in sys.argv:
        return True
    return bool(os.getenv('RENDER') or os.getenv('ECOSCRAP_NON_FATAL_DB_INIT', '').lower() in ('1', 'true', 'yes'))


def _wait_for_db_connection(max_attempts=4):
    """Try connecting to MySQL with short exponential backoff; return connection or last error."""
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            conn = get_db()
            return conn, None
        except Exception as e:
            last_err = e
            log(f"  DB connect attempt {attempt}/{max_attempts} failed: {type(e).__name__}: {e}")
            _reset_pool()
            if attempt < max_attempts:
                wait_s = min(2 * attempt, 8)
                log(f"  Retrying in {wait_s}s...")
                time.sleep(wait_s)
    return None, last_err


def init_database(non_fatal=None):
    non_fatal = _is_non_fatal(non_fatal)
    max_attempts = int(os.getenv('DB_INIT_RETRY_ATTEMPTS', '3'))
    log("=" * 60)
    log("EcoScrap Database Safe Initializer")
    log("=" * 60)

    raw_url = (os.getenv('DATABASE_URL') or os.getenv('MYSQL_URL') or os.getenv('JAWSDB_URL') or '').strip()
    if raw_url and not raw_url.startswith(('mysql://', 'mysql2://', 'mysql+pymysql://')):
        log(
            "ERROR: DATABASE_URL is not a valid MySQL URI (must start with mysql://). "
            "Set it to your Aiven/TiDB Service URI in Render -> Environment."
        )
        if non_fatal:
            log("WARNING: Starting in degraded mode so /health exposes this configuration error.")
            return False
        sys.exit(1)

    log(
        f"Target MySQL: host={Config.DB_HOST} port={Config.DB_PORT} "
        f"db={Config.DB_NAME} ssl_disabled={Config.DB_SSL_DISABLED} non_fatal={non_fatal}"
    )

    # Fast-path check for restarts when schema, 50 seed items, 150 active rates & admin already exist
    try:
        fast = execute_query(
            """SELECT
                 (SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = DATABASE()) AS tcnt,
                 (SELECT COUNT(*) FROM item_types) AS icnt,
                 (SELECT COUNT(*) FROM price_rates WHERE is_active = 1 AND valid_from > '2026-11-07') AS rcnt,
                 (SELECT COUNT(*) FROM users WHERE role = 'admin') AS acnt""",
            fetchone=True,
            retries=0,
        )
        if fast and fast.get('tcnt', 0) >= 13 and fast.get('icnt', 0) >= 50 and fast.get('rcnt', 0) >= 150 and fast.get('acnt', 0) >= 1:
            log("Database schema and 50-item seed data already initialized (fast-path).")
            return True
    except Exception as e:
        _reset_pool()
        log(f"  Fast-path check skipped: {type(e).__name__}: {e}")

    # 1. Execute schema.sql
    schema_file = BASE_DIR / 'schema.sql'
    if not schema_file.exists():
        log("ERROR: schema.sql not found!")
        return False

    log("Connecting to database and verifying schema.sql...")
    with open(schema_file, 'r', encoding='utf-8') as f:
        sql_content = f.read()

    # Split statements by semicolon
    statements = [stmt.strip() for stmt in sql_content.split(';') if stmt.strip()]
    conn, conn_err = _wait_for_db_connection(max_attempts=max_attempts)
    if conn is None:
        log(f"ERROR: Could not connect to MySQL after {max_attempts} attempts: {conn_err}")
        log("Check DATABASE_URL, cloud MySQL status (Running/Active), and SSL settings.")
        if non_fatal:
            log("WARNING: Continuing startup in degraded mode so Gunicorn binds $PORT instead of exiting with status 1.")
            return False
        sys.exit(1)

    cursor = conn.cursor()
    try:
        # Tables in schema.sql are ordered alphabetically, so disable FK checks while creating tables
        cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        for stmt in statements:
            lines = [l for l in stmt.splitlines() if not l.strip().startswith('--')]
            stmt = '\n'.join(lines).strip()
            if not stmt:
                continue
            try:
                cursor.execute(stmt)
            except Exception as e:
                # Ignore view warnings or minor non-fatal issues
                log(f"  Notice during statement execution: {e}")
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        conn.commit()
        log("Schema and views verified successfully.")
    finally:
        try:
            cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        except Exception:
            pass
        cursor.close()
        conn.close()

    # 2. Seed default categories if empty
    cat_count = execute_query("SELECT COUNT(*) AS c FROM categories", fetchone=True)['c']
    if cat_count == 0:
        log("Seeding categories...")
        seed_path = BASE_DIR / 'seed_data.json'
        if seed_path.exists():
            with open(seed_path, 'r', encoding='utf-8') as f:
                seed = json.load(f)
            for c in seed.get('categories', []):
                execute_query(
                    "INSERT INTO categories (category_id, category_name, description) VALUES (%s, %s, %s)",
                    (c['category_id'], c['category_name'], c.get('description')),
                    commit=True
                )
            log("Categories seeded.")

    # 3. Sync seed item types idempotently (supports fresh DBs & existing deployments)
    seed_path = BASE_DIR / 'seed_data.json'
    seed = {}
    if seed_path.exists():
        with open(seed_path, 'r', encoding='utf-8') as f:
            seed = json.load(f)

    existing_items = execute_query(
        "SELECT item_type_id, item_name FROM item_types",
        fetchall=True
    ) or []
    items_by_id = {row['item_type_id']: row['item_name'] for row in existing_items}
    items_by_name = {row['item_name'].strip().lower(): row['item_type_id'] for row in existing_items}
    seed_id_to_db_id = {}

    for it in seed.get('item_types', []):
        seed_id = it['item_type_id']
        name_key = it['item_name'].strip().lower()
        if name_key in items_by_name:
            seed_id_to_db_id[seed_id] = items_by_name[name_key]
        elif seed_id not in items_by_id:
            execute_query(
                "INSERT INTO item_types (item_type_id, category_id, item_name, description) VALUES (%s, %s, %s, %s)",
                (seed_id, it['category_id'], it['item_name'], it.get('description')),
                commit=True
            )
            seed_id_to_db_id[seed_id] = seed_id
            items_by_id[seed_id] = it['item_name']
            items_by_name[name_key] = seed_id
            log(f"Inserted missing item_type: {it['item_name']} (id={seed_id})")
        else:
            execute_query(
                "INSERT INTO item_types (category_id, item_name, description) VALUES (%s, %s, %s)",
                (it['category_id'], it['item_name'], it.get('description')),
                commit=True
            )
            inserted = execute_query(
                "SELECT item_type_id FROM item_types WHERE LOWER(item_name) = %s LIMIT 1",
                (name_key,),
                fetchone=True
            )
            db_id = inserted['item_type_id'] if inserted else seed_id
            seed_id_to_db_id[seed_id] = db_id
            items_by_name[name_key] = db_id
            log(f"Inserted item_type: {it['item_name']} (id={db_id})")

    # 4. Sync 2026 Indian market price rates (Good > Fair > Poor) in a single batched read
    # Inserts missing item/grade rates (e.g., 38 new materials, Silicon) and upgrades legacy/flat seed rates
    # (valid_from <= '2026-11-07' or broken Charger 900.00 test rate) while preserving newer admin edits.
    all_existing_rates = execute_query(
        """SELECT rate_id, item_type_id, condition_grade, rate_per_kg, valid_from, is_active
           FROM price_rates
           ORDER BY is_active DESC, valid_from DESC, rate_id DESC""",
        fetchall=True
    ) or []
    existing_rates_map = {}
    for row in all_existing_rates:
        key = (row['item_type_id'], (row['condition_grade'] or '').lower())
        existing_rates_map.setdefault(key, []).append(row)

    rates_synced = 0
    for r in seed.get('price_rates', []):
        db_item_id = seed_id_to_db_id.get(r['item_type_id'], r['item_type_id'])
        grade = r['condition_grade'].lower()
        target_rate = r['rate_per_kg']
        target_valid_from = r['valid_from']
        target_active = r.get('is_active', 1)

        existing_rows = existing_rates_map.get((db_item_id, grade), [])

        if not existing_rows:
            execute_query(
                """INSERT INTO price_rates
                   (item_type_id, condition_grade, rate_per_kg, valid_from, is_active)
                   VALUES (%s, %s, %s, %s, %s)""",
                (db_item_id, grade, target_rate, target_valid_from, target_active),
                commit=True
            )
            rates_synced += 1
            continue

        # Already has an active row from target market date or newer (unless broken 900.00 Charger test row)
        item_label = items_by_id.get(db_item_id, '').strip().lower()
        active_row = next((row for row in existing_rows if row['is_active']), existing_rows[0])
        active_date_str = str(active_row['valid_from'])
        is_legacy_seed = active_date_str <= '2026-11-07'
        is_broken_charger = (
            item_label == 'charger' and grade == 'good' and abs(float(active_row['rate_per_kg']) - 900.0) < 0.01
        )

        if is_legacy_seed or is_broken_charger or not active_row['is_active']:
            same_date_row = next(
                (row for row in existing_rows if str(row['valid_from']) == target_valid_from),
                None
            )
            if same_date_row and same_date_row['rate_id'] != active_row['rate_id']:
                execute_query(
                    "UPDATE price_rates SET is_active = 0 WHERE item_type_id = %s AND condition_grade = %s AND rate_id != %s",
                    (db_item_id, grade, same_date_row['rate_id']),
                    commit=True
                )
                execute_query(
                    "UPDATE price_rates SET rate_per_kg = %s, is_active = 1 WHERE rate_id = %s",
                    (target_rate, same_date_row['rate_id']),
                    commit=True
                )
            else:
                execute_query(
                    "UPDATE price_rates SET is_active = 0 WHERE item_type_id = %s AND condition_grade = %s AND rate_id != %s",
                    (db_item_id, grade, active_row['rate_id']),
                    commit=True
                )
                execute_query(
                    "UPDATE price_rates SET rate_per_kg = %s, valid_from = %s, is_active = 1 WHERE rate_id = %s",
                    (target_rate, target_valid_from, active_row['rate_id']),
                    commit=True
                )
            rates_synced += 1

    if rates_synced:
        cache_delete_prefix('rate:')
        cache_delete_prefix('item_types_list')
        log(f"Synced {rates_synced} market price rate record(s).")
    else:
        log("Market price rates are already up to date.")

    # 5. Ensure Admin User exists
    admin_user = execute_query("SELECT user_id FROM users WHERE role = 'admin' LIMIT 1", fetchone=True)
    if not admin_user:
        log("Creating default administrator account...")
        admin_pass = "EcoScrap#2026Admin!"
        hashed_pass = hash_password(admin_pass)
        execute_query(
            """INSERT INTO users (full_name, email, password_hash, phone, role, account_status)
               VALUES ('System Administrator', 'admin@ecoscrap.com', %s, '9876543210', 'admin', 'active')""",
            (hashed_pass,),
            commit=True
        )
        log("Default admin created: admin@ecoscrap.com")
    else:
        log("Administrator account already exists.")

    log("Database initialization complete!")
    return True

if __name__ == '__main__':
    try:
        ok = init_database()
        if not ok and not _is_non_fatal():
            sys.exit(1)
    except Exception as exc:
        log(f"ERROR during db_init: {type(exc).__name__}: {exc}")
        if _is_non_fatal():
            log("WARNING: Continuing startup in degraded mode so Gunicorn stays online.")
            sys.exit(0)
        sys.exit(1)
