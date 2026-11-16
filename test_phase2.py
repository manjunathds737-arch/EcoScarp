"""
Phase 2 — Authentication Tests
Tests registration, login, logout, and role-based access.
Run with: python test_phase2.py
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from app import create_app
from db import execute_query
from utils.auth_helpers import hash_password, verify_password

PASS = "  [PASS]"
FAIL = "  [FAIL]"
errors = []

def check(condition, msg):
    if condition:
        print(f"{PASS} {msg}")
    else:
        print(f"{FAIL} {msg}")
        errors.append(msg)


# ── Cleanup: remove test users if they exist from previous runs ─
print("=" * 60)
print("SETUP: Cleaning test data")
print("=" * 60)
for email in ['testseller@ecoscrap.com', 'testbuyer@ecoscrap.com', 'testadmin@ecoscrap.com']:
    execute_query(
        "DELETE FROM users WHERE email = %s",
        (email,), commit=True
    )
print(f"{PASS} Cleaned up any previous test users")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 1: Password Hashing")
print("=" * 60)

hashed = hash_password("MySecurePass123")
check(hashed is not None, "hash_password() returns a hash")
check(hashed != "MySecurePass123", "Hash is different from plain text")
check(verify_password("MySecurePass123", hashed), "verify_password() returns True for correct password")
check(not verify_password("WrongPassword", hashed), "verify_password() returns False for wrong password")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 2: Input Validation")
print("=" * 60)

from utils.auth_helpers import validate_registration, validate_login

# Valid input
errs = validate_registration("John Doe", "john@test.com", "9876543210", "pass123", "pass123", "seller")
check(len(errs) == 0, "Valid registration input passes validation")

# Short name
errs = validate_registration("J", "john@test.com", "", "pass123", "pass123", "seller")
check(len(errs) > 0, "Short name rejected")

# Invalid email
errs = validate_registration("John", "not-an-email", "", "pass123", "pass123", "seller")
check(len(errs) > 0, "Invalid email rejected")

# Password mismatch
errs = validate_registration("John", "john@test.com", "", "pass123", "pass456", "seller")
check(len(errs) > 0, "Password mismatch rejected")

# Short password
errs = validate_registration("John", "john@test.com", "", "12", "12", "seller")
check(len(errs) > 0, "Short password rejected")

# Invalid role
errs = validate_registration("John", "john@test.com", "", "pass123", "pass123", "admin")
check(len(errs) > 0, "Admin role rejected in registration (admins created manually)")

# Login validation
errs = validate_login("", "")
check(len(errs) > 0, "Empty login inputs rejected")

errs = validate_login("test@test.com", "pass123")
check(len(errs) == 0, "Valid login inputs pass validation")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 3: Registration (via Flask test client)")
print("=" * 60)

app = create_app()
app.config['TESTING'] = True

with app.test_client() as client:
    # GET /auth/register should return 200
    resp = client.get('/auth/register')
    check(resp.status_code == 200, "GET /auth/register => 200")
    check(b'Create Account' in resp.data, "Register page renders correctly")

    # POST /auth/register — create a seller
    resp = client.post('/auth/register', data={
        'full_name': 'Test Seller',
        'email': 'testseller@ecoscrap.com',
        'phone': '9999900001',
        'password': 'seller123',
        'confirm_password': 'seller123',
        'role': 'seller'
    }, follow_redirects=True)
    check(resp.status_code == 200, "Seller registration => 200")
    check(b'Registration successful' in resp.data, "Seller registration success message shown")

    # Verify seller exists in DB
    user = execute_query("SELECT * FROM users WHERE email = %s", ('testseller@ecoscrap.com',), fetchone=True)
    check(user is not None, "Seller exists in database")
    check(user['full_name'] == 'Test Seller', f"Seller name correct: {user['full_name']}")
    check(user['role'] == 'seller', f"Seller role correct: {user['role']}")
    check(user['account_status'] == 'active', f"Account status is active")
    check(user['password_hash'] != 'seller123', "Password is stored as hash, not plain text")

    # POST /auth/register — create a buyer
    resp = client.post('/auth/register', data={
        'full_name': 'Test Buyer',
        'email': 'testbuyer@ecoscrap.com',
        'phone': '9999900002',
        'password': 'buyer123',
        'confirm_password': 'buyer123',
        'role': 'buyer'
    }, follow_redirects=True)
    check(resp.status_code == 200, "Buyer registration => 200")
    check(b'Registration successful' in resp.data, "Buyer registration success message shown")

    # Duplicate email registration
    resp = client.post('/auth/register', data={
        'full_name': 'Duplicate User',
        'email': 'testseller@ecoscrap.com',
        'phone': '',
        'password': 'pass123',
        'confirm_password': 'pass123',
        'role': 'seller'
    }, follow_redirects=True)
    check(b'already exists' in resp.data, "Duplicate email rejected")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 4: Login & Session")
print("=" * 60)

with app.test_client() as client:
    # GET /auth/login
    resp = client.get('/auth/login')
    check(resp.status_code == 200, "GET /auth/login => 200")
    check(b'Welcome Back' in resp.data, "Login page renders correctly")

    # Login with wrong password
    resp = client.post('/auth/login', data={
        'email': 'testseller@ecoscrap.com',
        'password': 'wrongpass'
    }, follow_redirects=True)
    check(b'Invalid email or password' in resp.data, "Wrong password rejected")

    # Login with non-existent email
    resp = client.post('/auth/login', data={
        'email': 'nobody@ecoscrap.com',
        'password': 'pass123'
    }, follow_redirects=True)
    check(b'Invalid email or password' in resp.data, "Non-existent email rejected")

    # Successful seller login
    resp = client.post('/auth/login', data={
        'email': 'testseller@ecoscrap.com',
        'password': 'seller123'
    }, follow_redirects=True)
    check(resp.status_code == 200, "Seller login => 200")
    check(b'Welcome back' in resp.data, "Seller welcome message shown")

    # Verify session by checking navbar shows user name
    resp = client.get('/')
    check(b'Test Seller' in resp.data, "Logged-in user name appears in navbar")
    check(b'Dashboard' in resp.data, "Dashboard link appears for logged-in seller")
    check(b'Logout' in resp.data, "Logout link appears")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 5: Logout")
print("=" * 60)

with app.test_client() as client:
    # Login first
    client.post('/auth/login', data={
        'email': 'testseller@ecoscrap.com',
        'password': 'seller123'
    })

    # Verify logged in
    resp = client.get('/')
    check(b'Test Seller' in resp.data, "User is logged in before logout")

    # Logout
    resp = client.get('/auth/logout', follow_redirects=True)
    check(resp.status_code == 200, "Logout => 200")
    check(b'logged out' in resp.data, "Logout message shown")

    # Verify logged out — navbar should show Login/Register
    resp = client.get('/')
    check(b'Login' in resp.data, "Login link reappears after logout")
    check(b'Register' in resp.data, "Register link reappears after logout")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 6: Role-Based Access (decorators)")
print("=" * 60)

from utils.auth_helpers import login_required, role_required
check(callable(login_required), "login_required is a callable decorator")
check(callable(role_required), "role_required is a callable decorator factory")

# Verify buyer login works
with app.test_client() as client:
    resp = client.post('/auth/login', data={
        'email': 'testbuyer@ecoscrap.com',
        'password': 'buyer123'
    }, follow_redirects=True)
    check(b'Welcome back' in resp.data, "Buyer login works correctly")
    check(b'Test Buyer' in resp.data, "Buyer name appears in navbar")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 7: Admin User (manual creation)")
print("=" * 60)

# Create admin user directly in DB (admins are not self-registered)
admin_hash = hash_password("admin123")
try:
    execute_query(
        """INSERT INTO users (full_name, email, password_hash, phone, role)
           VALUES (%s, %s, %s, %s, %s)""",
        ('Admin User', 'testadmin@ecoscrap.com', admin_hash, '9999900003', 'admin'),
        commit=True
    )
    check(True, "Admin user created in database")
except Exception as e:
    check(False, f"Admin user creation failed: {e}")

with app.test_client() as client:
    resp = client.post('/auth/login', data={
        'email': 'testadmin@ecoscrap.com',
        'password': 'admin123'
    }, follow_redirects=True)
    check(b'Welcome back' in resp.data, "Admin login works correctly")
    check(b'Admin User' in resp.data, "Admin name appears in navbar")

    resp = client.get('/')
    check(b'Admin' in resp.data, "Admin link appears for admin user")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("TEST 8: Route Registration Summary")
print("=" * 60)

rules = sorted([rule.rule for rule in app.url_map.iter_rules()])
print(f"  Total routes: {len(rules)}")
for r in rules:
    print(f"    {r}")
check('/auth/register' in rules, "/auth/register route exists")
check('/auth/login' in rules, "/auth/login route exists")
check('/auth/logout' in rules, "/auth/logout route exists")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("CLEANUP: Removing test users")
print("=" * 60)
for email in ['testseller@ecoscrap.com', 'testbuyer@ecoscrap.com', 'testadmin@ecoscrap.com']:
    execute_query("DELETE FROM users WHERE email = %s", (email,), commit=True)
print(f"{PASS} Test users cleaned up")

# Verify clean
count = execute_query("SELECT COUNT(*) AS count FROM users", fetchone=True)
print(f"{PASS} Users table row count after cleanup: {count['count']}")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 60)
if errors:
    print(f"PHASE 2 INCOMPLETE — {len(errors)} TEST(S) FAILED:")
    for e in errors:
        print(f"  ✗ {e}")
else:
    print("PHASE 2 COMPLETE -- ALL TESTS PASSED")
print("=" * 60)

sys.exit(1 if errors else 0)
