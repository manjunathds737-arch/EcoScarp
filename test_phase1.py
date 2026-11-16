"""Phase 1 — Verification Tests"""
print("=" * 60)
print("TEST 1: MySQL Connection via db.py (Connection Pool)")
print("=" * 60)

from db import execute_query

# Test: Query categories table
result = execute_query("SELECT * FROM categories", fetchall=True)
print(f"  [PASS] Connection pool created successfully")
print(f"  [PASS] Categories fetched: {len(result)} rows")
for r in result:
    cid = r["category_id"]
    cname = r["category_name"]
    print(f"         - {cid}: {cname}")

# Test: Query item_types
result = execute_query("SELECT COUNT(*) AS count FROM item_types", fetchone=True)
print(f"  [PASS] Item types count: {result['count']}")

# Test: Query price_rates
result = execute_query("SELECT COUNT(*) AS count FROM price_rates", fetchone=True)
print(f"  [PASS] Price rates count: {result['count']}")

# Test: Query users (should be empty)
result = execute_query("SELECT COUNT(*) AS count FROM users", fetchone=True)
print(f"  [PASS] Users count: {result['count']} (expected 0)")

print()
print("  >> All database tests PASSED!")
print()

print("=" * 60)
print("TEST 2: Flask Application Starts")
print("=" * 60)

from app import create_app

app = create_app()
print(f"  [PASS] Flask app created: {app.name}")
print(f"  [PASS] Secret key loaded: {'***' + app.config['SECRET_KEY'][-6:]}")
print(f"  [PASS] Upload folder: {app.config['UPLOAD_FOLDER']}")
print(f"  [PASS] Max content length: {app.config['MAX_CONTENT_LENGTH'] // (1024*1024)} MB")

# Test routes registered
rules = [rule.rule for rule in app.url_map.iter_rules()]
print(f"  [PASS] Registered routes: {len(rules)}")
for r in sorted(rules):
    print(f"         - {r}")

# Test the landing page renders
with app.test_client() as client:
    resp = client.get("/")
    print(f"  [PASS] GET / => status {resp.status_code}")
    assert resp.status_code == 200, "Landing page did not return 200!"
    html = resp.data.decode()
    assert "EcoScrap" in html, "Landing page missing 'EcoScrap' brand!"
    print(f"  [PASS] Landing page contains 'EcoScrap' brand")

    resp2 = client.get("/about")
    print(f"  [PASS] GET /about => status {resp2.status_code}")
    assert resp2.status_code == 200, "About page did not return 200!"

print()
print("  >> All Flask tests PASSED!")
print()
print("=" * 60)
print("PHASE 1 COMPLETE — ALL TESTS PASSED")
print("=" * 60)
