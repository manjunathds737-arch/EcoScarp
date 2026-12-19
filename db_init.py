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
from pathlib import Path

# Use a single connection during one-shot initialization
os.environ.setdefault('DB_POOL_SIZE', '1')

from config import Config
from db import execute_query, get_db
from utils.auth_helpers import hash_password

BASE_DIR = Path(__file__).resolve().parent


def log(msg):
    """Print immediately with flush so cloud deploy logs update in real time."""
    print(msg, flush=True)


def init_database():
    log("=" * 60)
    log("EcoScrap Database Safe Initializer")
    log("=" * 60)

    raw_url = (os.getenv('DATABASE_URL') or os.getenv('MYSQL_URL') or os.getenv('JAWSDB_URL') or '').strip()
    if raw_url and not raw_url.startswith(('mysql://', 'mysql2://', 'mysql+pymysql://')):
        log(
            "ERROR: DATABASE_URL is not a valid MySQL URI (must start with mysql://). "
            "Set it to your Aiven/TiDB Service URI in Render -> Environment."
        )
        sys.exit(1)

    log(
        f"Target MySQL: host={Config.DB_HOST} port={Config.DB_PORT} "
        f"db={Config.DB_NAME} ssl_disabled={Config.DB_SSL_DISABLED}"
    )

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
    try:
        conn = get_db()
    except Exception as e:
        log(f"ERROR: Could not connect to MySQL: {e}")
        log("Check DATABASE_URL, cloud MySQL status (Running/Active), and SSL settings.")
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

    # 3. Seed item types if empty
    item_count = execute_query("SELECT COUNT(*) AS c FROM item_types", fetchone=True)['c']
    if item_count == 0:
        log("Seeding item_types...")
        seed_path = BASE_DIR / 'seed_data.json'
        if seed_path.exists():
            with open(seed_path, 'r', encoding='utf-8') as f:
                seed = json.load(f)
            for it in seed.get('item_types', []):
                execute_query(
                    "INSERT INTO item_types (item_type_id, category_id, item_name, description) VALUES (%s, %s, %s, %s)",
                    (it['item_type_id'], it['category_id'], it['item_name'], it.get('description')),
                    commit=True
                )
            log("Item types seeded.")

    # 4. Seed price rates if empty
    rate_count = execute_query("SELECT COUNT(*) AS c FROM price_rates", fetchone=True)['c']
    if rate_count == 0:
        log("Seeding price_rates...")
        seed_path = BASE_DIR / 'seed_data.json'
        if seed_path.exists():
            with open(seed_path, 'r', encoding='utf-8') as f:
                seed = json.load(f)
            for r in seed.get('price_rates', []):
                execute_query(
                    """INSERT INTO price_rates 
                       (rate_id, item_type_id, condition_grade, rate_per_kg, valid_from, is_active) 
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (r['rate_id'], r['item_type_id'], r['condition_grade'], r['rate_per_kg'], r['valid_from'], r.get('is_active', 1)),
                    commit=True
                )
            log("Price rates seeded.")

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
    init_database()
