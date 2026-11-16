"""
Phase 3 to 9 End-to-End Test Suite.
Tests Dashboards, Scrap Listings, Price Estimation, Bidding,
Pickup Management, Notifications, and Admin Management.
Run with: python test_phase3_full.py
"""

import sys
import os
import io
from PIL import Image

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from app import create_app
from db import execute_query
from utils.auth_helpers import hash_password

PASS = "  [PASS]"
FAIL = "  [FAIL]"
errors = []

def check(condition, msg):
    if condition:
        print(f"{PASS} {msg}")
    else:
        print(f"{FAIL} {msg}")
        errors.append(msg)


# ── Cleanup helper ─────────────────────────────────────────────
def cleanup():
    test_emails = ['test_seller@ecoscrap.com', 'test_buyer@ecoscrap.com', 'test_admin@ecoscrap.com']
    for email in test_emails:
        user = execute_query("SELECT user_id FROM users WHERE email = %s", (email,), fetchone=True)
        if user:
            uid = user['user_id']
            # Delete notifications
            execute_query("DELETE FROM notifications WHERE user_id = %s", (uid,), commit=True)
            # Delete pickups & transactions associated with seller/buyer
            execute_query("""DELETE p FROM pickup_details p 
                             INNER JOIN transactions t ON p.transaction_id = t.transaction_id 
                             WHERE t.seller_id = %s OR t.buyer_id = %s""", (uid, uid), commit=True)
            execute_query("DELETE FROM transactions WHERE seller_id = %s OR buyer_id = %s", (uid, uid), commit=True)
            # Delete all bids on seller's listings as well as placed by buyer
            execute_query("""DELETE b FROM bids b 
                             INNER JOIN listings l ON b.listing_id = l.listing_id 
                             WHERE l.seller_id = %s""", (uid,), commit=True)
            execute_query("DELETE FROM bids WHERE buyer_id = %s", (uid,), commit=True)
            # Delete listings
            execute_query("DELETE FROM listings WHERE seller_id = %s", (uid,), commit=True)
            # Delete user
            execute_query("DELETE FROM users WHERE user_id = %s", (uid,), commit=True)

print("=" * 65)
print("SETUP: Cleaning up any old test data")
print("=" * 65)
cleanup()
print(f"{PASS} Database environment cleaned for tests.\n")

app = create_app()
app.config['TESTING'] = True
app.config['WTF_CSRF_ENABLED'] = False


# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("TEST 1: Seed Users Creation & Role Authentication")
print("=" * 65)

seller_pass = hash_password("seller123")
buyer_pass = hash_password("buyer123")
admin_pass = hash_password("admin123")

seller_id = execute_query(
    "INSERT INTO users (full_name, email, password_hash, phone, role) VALUES (%s, %s, %s, %s, %s)",
    ('Demo Seller', 'test_seller@ecoscrap.com', seller_pass, '9111111111', 'seller'),
    commit=True
)

buyer_id = execute_query(
    "INSERT INTO users (full_name, email, password_hash, phone, role) VALUES (%s, %s, %s, %s, %s)",
    ('Demo Buyer', 'test_buyer@ecoscrap.com', buyer_pass, '9222222222', 'buyer'),
    commit=True
)

admin_id = execute_query(
    "INSERT INTO users (full_name, email, password_hash, phone, role) VALUES (%s, %s, %s, %s, %s)",
    ('System Admin', 'test_admin@ecoscrap.com', admin_pass, '9333333333', 'admin'),
    commit=True
)

check(seller_id > 0, f"Seller user created (ID: {seller_id})")
check(buyer_id > 0, f"Buyer user created (ID: {buyer_id})")
check(admin_id > 0, f"Admin user created (ID: {admin_id})")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("TEST 2: Price Estimation API & Logic")
print("=" * 65)

with app.test_client() as client:
    # Login seller to access API
    client.post('/auth/login', data={'email': 'test_seller@ecoscrap.com', 'password': 'seller123'})

    # Test Laptop (item_type_id=1), Good condition, 2.5 kg
    # Good Laptop rate is 100/kg -> expected 250.00
    res = client.get('/api/estimate-price?item_type_id=1&condition=good&weight=2.5')
    check(res.status_code == 200, "GET /api/estimate-price returns 200")
    data = res.get_json()
    check(data.get('rate_per_kg') == 100.0, f"Laptop rate per kg correct (100.0): {data.get('rate_per_kg')}")
    check(data.get('estimated_price') == 250.0, f"Laptop total estimated price correct (250.0): {data.get('estimated_price')}")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("TEST 3: Seller Listing Creation & Image Handling")
print("=" * 65)

# Generate a small in-memory test image
img_byte_arr = io.BytesIO()
test_img = Image.new('RGB', (100, 100), color='green')
test_img.save(img_byte_arr, format='JPEG')
img_byte_arr.seek(0)

created_listing_id = None

with app.test_client() as client:
    client.post('/auth/login', data={'email': 'test_seller@ecoscrap.com', 'password': 'seller123'})

    # Access seller dashboard
    resp = client.get('/seller/dashboard')
    check(resp.status_code == 200, "GET /seller/dashboard returns 200")
    check(b"Seller Dashboard" in resp.data, "Seller Dashboard renders correctly")

    # Post new listing
    resp = client.post('/seller/listings/new', data={
        'item_type_id': '1', # Laptop
        'weight_kg': '2.5',
        'condition_grade': 'good',
        'description': 'Working condition laptop with minor scratches',
        'pickup_address': '123 MG Road',
        'city': 'Bangalore',
        'state': 'Karnataka',
        'pincode': '560001',
        'image': (img_byte_arr, 'test_laptop.jpg')
    }, content_type='multipart/form-data', follow_redirects=True)

    check(resp.status_code == 200, "POST /seller/listings/new successful")
    check(b"Listing published successfully" in resp.data, "Success message displayed on listings page")

    # Verify listing in MySQL
    listing = execute_query(
        "SELECT * FROM listings WHERE seller_id = %s ORDER BY listing_id DESC LIMIT 1",
        (seller_id,), fetchone=True
    )
    check(listing is not None, "Listing persisted in MySQL")
    if listing:
        created_listing_id = listing['listing_id']
        check(listing['listing_status'] == 'available', f"Listing status is 'available': {listing['listing_status']}")
        check(float(listing['estimated_price']) == 250.0, f"Persisted price matches calculation: {listing['estimated_price']}")
        actual_disk_path = os.path.join(app.root_path, 'static', listing['image_path'])
        check(os.path.exists(actual_disk_path), f"Uploaded image exists on disk: {actual_disk_path}")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("TEST 4: Buyer Marketplace, Self-Bid Prevention & Bidding")
print("=" * 65)

created_bid_id = None

with app.test_client() as client:
    # 1. Login as Seller and try to bid on own item (should be blocked)
    client.post('/auth/login', data={'email': 'test_seller@ecoscrap.com', 'password': 'seller123'})
    resp_own = client.post('/buyer/bids', data={
        'listing_id': str(created_listing_id),
        'bid_amount': '300.00'
    }, follow_redirects=False)
    check(resp_own.status_code in (302, 403), "Seller blocked by role from /buyer/bids")

    # 2. Login as Buyer
    client.get('/auth/logout')
    client.post('/auth/login', data={'email': 'test_buyer@ecoscrap.com', 'password': 'buyer123'})

    # Browse marketplace
    resp = client.get('/buyer/marketplace')
    check(resp.status_code == 200, "GET /buyer/marketplace returns 200")
    check(b"Laptop" in resp.data, "Created listing visible in marketplace")

    # View listing detail
    resp = client.get(f'/buyer/listings/{created_listing_id}')
    check(resp.status_code == 200, f"GET /buyer/listings/{created_listing_id} returns 200")
    check(b"Place Your Bid" in resp.data, "Bid placement form rendered")

    # Place bid (Rs 280)
    resp = client.post('/buyer/bids', data={
        'listing_id': str(created_listing_id),
        'bid_amount': '280.00',
        'message': 'Can pick up tomorrow afternoon!'
    }, follow_redirects=True)
    check(resp.status_code == 200, "POST /buyer/bids returns 200")
    check(b"placed successfully" in resp.data, "Bid success message displayed")

    # Verify duplicate bid rejected
    resp_dup = client.post('/buyer/bids', data={
        'listing_id': str(created_listing_id),
        'bid_amount': '290.00'
    }, follow_redirects=True)
    check(b"already placed" in resp_dup.data or b"duplicate" in resp_dup.data.lower(), "Duplicate bid rejected")

    # Verify bid in MySQL
    bid = execute_query(
        "SELECT * FROM bids WHERE buyer_id = %s AND listing_id = %s",
        (buyer_id, created_listing_id), fetchone=True
    )
    check(bid is not None, "Bid persisted in MySQL")
    if bid:
        created_bid_id = bid['bid_id']
        check(bid['bid_status'] == 'pending', f"Bid status is 'pending': {bid['bid_status']}")
        check(float(bid['bid_amount']) == 280.0, f"Bid amount matches: {bid['bid_amount']}")

    # Verify notification sent to seller
    notif = execute_query(
        "SELECT * FROM notifications WHERE user_id = %s AND notification_type = 'new_bid'",
        (seller_id,), fetchone=True
    )
    check(notif is not None, "Seller received 'new_bid' notification")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("TEST 5: Bid Acceptance & Transaction Generation")
print("=" * 65)

transaction_id = None

with app.test_client() as client:
    # Login as Seller
    client.post('/auth/login', data={'email': 'test_seller@ecoscrap.com', 'password': 'seller123'})

    # View incoming bids
    resp = client.get('/seller/bids')
    check(resp.status_code == 200, "GET /seller/bids returns 200")
    check(b"280" in resp.data, "Buyer bid visible to seller")

    # Accept the bid
    resp = client.post(f'/seller/bids/{created_bid_id}/accept', follow_redirects=True)
    check(resp.status_code == 200, "POST /seller/bids/<id>/accept returns 200")
    check(b"accepted successfully" in resp.data, "Bid accepted confirmation message")

    # Verify bid status updated to accepted
    bid = execute_query("SELECT bid_status FROM bids WHERE bid_id = %s", (created_bid_id,), fetchone=True)
    check(bid['bid_status'] == 'accepted', f"Bid status updated to 'accepted': {bid['bid_status']}")

    # Verify listing status updated to bid_selected
    listing = execute_query("SELECT listing_status FROM listings WHERE listing_id = %s", (created_listing_id,), fetchone=True)
    check(listing['listing_status'] == 'bid_selected', f"Listing status updated to 'bid_selected': {listing['listing_status']}")

    # Verify transaction record generated
    tx = execute_query("SELECT * FROM transactions WHERE listing_id = %s", (created_listing_id,), fetchone=True)
    check(tx is not None, "Transaction record automatically created")
    if tx:
        transaction_id = tx['transaction_id']
        check(float(tx['final_amount']) == 280.0, f"Transaction amount matches bid: {tx['final_amount']}")

    # Verify pickup_details created
    pickup = execute_query("SELECT * FROM pickup_details WHERE transaction_id = %s", (transaction_id,), fetchone=True)
    check(pickup is not None, "Pickup record initialized for logistics")

    # Verify buyer received acceptance notification
    buyer_notif = execute_query(
        "SELECT * FROM notifications WHERE user_id = %s AND notification_type = 'bid_accepted'",
        (buyer_id,), fetchone=True
    )
    check(buyer_notif is not None, "Buyer received 'bid_accepted' notification")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("TEST 6: Admin Dashboard & Logistics Pickup Status Flow")
print("=" * 65)

with app.test_client() as client:
    # Login as Admin
    client.post('/auth/login', data={'email': 'test_admin@ecoscrap.com', 'password': 'admin123'})

    # Dashboard
    resp = client.get('/admin/dashboard')
    check(resp.status_code == 200, "GET /admin/dashboard returns 200")
    check(b"Admin Dashboard" in resp.data, "Admin dashboard rendered")

    # Users management
    resp = client.get('/admin/users')
    check(resp.status_code == 200, "GET /admin/users returns 200")
    check(b"Demo Seller" in resp.data and b"Demo Buyer" in resp.data, "Registered users listed in admin")

    # Pickups management
    resp = client.get('/admin/pickups')
    check(resp.status_code == 200, "GET /admin/pickups returns 200")

    pickup = execute_query("SELECT pickup_id FROM pickup_details WHERE transaction_id = %s", (transaction_id,), fetchone=True)
    if pickup:
        pid = pickup['pickup_id']
        # Admin schedules pickup
        resp = client.post(f'/admin/pickups/{pid}/update-status', data={
            'pickup_status': 'scheduled',
            'scheduled_date': '2026-11-10T14:30'
        }, follow_redirects=True)
        check(resp.status_code == 200, "Admin successfully scheduled pickup")

        # Admin completes delivery
        resp = client.post(f'/admin/pickups/{pid}/update-status', data={
            'pickup_status': 'delivered'
        }, follow_redirects=True)
        check(resp.status_code == 200, "Admin marked pickup as 'delivered'")

        # Verify transaction status marked completed
        tx_after = execute_query("SELECT transaction_status FROM transactions WHERE transaction_id = %s", (transaction_id,), fetchone=True)
        check(tx_after['transaction_status'] == 'completed', f"Transaction marked completed on delivery: {tx_after['transaction_status']}")
print()


# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("CLEANUP: Removing test artifacts & rows")
print("=" * 65)
cleanup()
print(f"{PASS} All test rows safely cleaned up.\n")

print("=" * 65)
if errors:
    print(f"FAILED -- {len(errors)} TEST(S) FAILED:")
    for err in errors:
        print(f"  X {err}")
    sys.exit(1)
else:
    print("SUCCESS -- ALL PHASE 3-9 INTEGRATION TESTS PASSED!")
print("=" * 65)
