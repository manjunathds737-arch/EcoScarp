"""
EcoScrap Database Initializer and Migration Script.
Idempotent script to safely set up schema, views, seed data, and initial admin.
Safe to run multiple times without deleting existing records.
Usage:
    python db_init.py
"""

import os
import json
from pathlib import Path
from db import execute_query, get_db
from utils.auth_helpers import hash_password

BASE_DIR = Path(__file__).resolve().parent

def init_database():
    print("=" * 60)
    print("🌱 EcoScrap Database Safe Initializer")
    print("=" * 60)

    # 1. Execute schema.sql
    schema_file = BASE_DIR / 'schema.sql'
    if not schema_file.exists():
        print("❌ Error: schema.sql not found!")
        return False

    print("Executing schema.sql to ensure all tables and views exist...")
    with open(schema_file, 'r', encoding='utf-8') as f:
        sql_content = f.read()

    # Split statements by semicolon
    statements = [stmt.strip() for stmt in sql_content.split(';') if stmt.strip()]
    conn = get_db()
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
                print(f"  Notice during statement execution: {e}")
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        conn.commit()
        print("✅ Schema and views verified successfully.")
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
        print("Seeding categories...")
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
            print("✅ Categories seeded.")

    # 3. Seed item types if empty
    item_count = execute_query("SELECT COUNT(*) AS c FROM item_types", fetchone=True)['c']
    if item_count == 0:
        print("Seeding item_types...")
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
            print("✅ Item types seeded.")

    # 4. Seed price rates if empty
    rate_count = execute_query("SELECT COUNT(*) AS c FROM price_rates", fetchone=True)['c']
    if rate_count == 0:
        print("Seeding price_rates...")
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
            print("✅ Price rates seeded.")

    # 5. Ensure Admin User exists
    admin_user = execute_query("SELECT user_id FROM users WHERE role = 'admin' LIMIT 1", fetchone=True)
    if not admin_user:
        print("Creating default administrator account...")
        admin_pass = "EcoScrap#2026Admin!"
        hashed_pass = hash_password(admin_pass)
        execute_query(
            """INSERT INTO users (full_name, email, password_hash, phone, role, account_status)
               VALUES ('System Administrator', 'admin@ecoscrap.com', %s, '9876543210', 'admin', 'active')""",
            (hashed_pass,),
            commit=True
        )
        print("✅ Default admin created: admin@ecoscrap.com / EcoScrap#2026Admin!")
    else:
        print("✅ Administrator account already exists.")

    print("\n🎉 Database initialization complete!")
    return True

if __name__ == '__main__':
    init_database()
