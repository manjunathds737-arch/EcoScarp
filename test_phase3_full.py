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
    # Good Laptop market rate is 250.00/kg -> expected 625.00
    res = client.get('/api/estimate-price?item_type_id=1&condition=good&weight=2.5')
    check(res.status_code == 200, "GET /api/estimate-price returns 200")
    data = res.get_json()
    check(data.get('rate_per_kg') == 250.0, f"Laptop rate per kg correct (250.0): {data.get('rate_per_kg')}")
    check(data.get('estimated_price') == 625.0, f"Laptop total estimated price correct (625.0): {data.get('estimated_price')}")

    # Verify Bug 3: All 50 item types have distinct Good > Fair > Poor current market prices (150 active rows)
    active_items = execute_query("SELECT item_type_id, item_name FROM item_types ORDER BY item_type_id", fetchall=True) or []
    check(len(active_items) >= 50, f"At least 50 item types exist ({len(active_items)})")
    for it in active_items:
        grades_res = {}
        for gr in ('good', 'fair', 'poor'):
            r_est = client.get(f"/api/estimate-price?item_type_id={it['item_type_id']}&condition={gr}&weight=1.0")
            if r_est.status_code == 200:
                grades_res[gr] = r_est.get_json().get('rate_per_kg', 0)
            else:
                grades_res[gr] = 0
        check(
            grades_res['good'] > grades_res['fair'] > grades_res['poor'] > 0,
            f"Market tier Good > Fair > Poor holds for {it['item_name']}: {grades_res}"
        )

    # Verify all AI taxonomy db_item_name entries exist in DB item_types
    import utils.ai_engine as _ae_chk
    db_item_names = {it['item_name'] for it in active_items}
    missing_tax = set()
    for _ck, _cat in _ae_chk.TAXONOMY.items():
        for _sk, _sub in _cat.get('subcategories', {}).items():
            for _ik, _it in _sub.get('items', {}).items():
                dn = _it.get('db_item_name')
                if dn and dn not in db_item_names:
                    missing_tax.add((_ik, dn))
    check(not missing_tax, f"All AI taxonomy db_item_name mappings exist in DB: {missing_tax}")

    # Verify Bug 1: Exactly one Install App button on Home Page only
    import re
    install_btn_re = re.compile(r'class=["\'][^"\']*\bapp-install-trigger\b')
    with app.test_client() as anon_client:
        home_res = anon_client.get('/')
        home_html = home_res.get_data(as_text=True)
        check(home_res.status_code == 200, "GET / returns 200")
        check(len(install_btn_re.findall(home_html)) == 1,
              f"Home page renders exactly 1 Install App button ({len(install_btn_re.findall(home_html))})")
        for pub_path in ('/about', '/auth/login', '/auth/register'):
            pub_res = anon_client.get(pub_path)
            pub_html = pub_res.get_data(as_text=True)
            check(pub_res.status_code == 200 and not install_btn_re.search(pub_html),
                  f"{pub_path} (200) does not render Install App button")
            check('pwaInstallBanner' not in pub_html, f"{pub_path} does not render bottom Install banner")

    # Verify Bug 2: Seller Dashboard centered camera button triggers AI scan & prefills New Listing
    seller_dash_res = client.get('/seller/dashboard')
    seller_dash_html = seller_dash_res.get_data(as_text=True)
    check(seller_dash_res.status_code == 200 and not install_btn_re.search(seller_dash_html),
          "/seller/dashboard (200) does not render Install App button")
    check('pwaInstallBanner' not in seller_dash_html, "/seller/dashboard does not render bottom Install banner")
    check('seller-center-camera-btn' in seller_dash_html, "Seller Dashboard has centered camera button")
    check('id="globalSellerCameraInput"' in seller_dash_html, "Seller Dashboard renders global camera capture input")
    check('id="sellerCameraScanOverlay"' in seller_dash_html, "Seller Dashboard renders AI scan overlay")
    new_listing_res = client.get('/seller/listings/new?from_camera=1')
    new_listing_html = new_listing_res.get_data(as_text=True)
    check(new_listing_res.status_code == 200 and not install_btn_re.search(new_listing_html),
          "/seller/listings/new (200) does not render Install App button")
    check('hydrateFromCameraScan' in new_listing_html and 'ecoscrap_camera_scan' in new_listing_html,
          "New Listing supports camera scan prefill hydration")
    idx_cat = new_listing_html.find('1. Item Category &amp; Type')
    idx_photo = new_listing_html.find('2. Item Photograph')
    idx_details = new_listing_html.find('3. Item Details')
    idx_addr = new_listing_html.find('4. Pickup Address')
    check(0 < idx_cat < idx_photo < idx_details < idx_addr,
          f"New Listing order is Category -> Photograph -> Details -> Address ({idx_cat}, {idx_photo}, {idx_details}, {idx_addr})")

    # Verify unwanted purple AI header / Deep Vision Engine / verbose blocks removed cleanly
    for banned in ('aiPanelHeader', 'Deep Vision Engine', 'AI Item Detection', 'Model Confidence Score', 'propertyPills', 'recyclingBlock', 'updatePropertyPill'):
        check(banned not in new_listing_html, f"New Listing removed unwanted element/reference: {banned}")
    check('id="detectionStatusBadges"' in new_listing_html and 'id="statusEwaste"' in new_listing_html and 'id="statusRecyclable"' in new_listing_html,
          "New Listing renders E-Waste / Non-E-Waste and Recyclable / Non-Recyclable status badges below detection")
    check(new_listing_html.find('id="primaryMaterialText"') < new_listing_html.find('id="detectionStatusBadges"'),
          "E-Waste & Recyclable badges sit directly below detected item summary")
    check('id="itemSearchInput"' in new_listing_html and 'id="liveCameraModal"' in new_listing_html,
          "New Listing includes top item search bar and live camera modal")
    check('id="aiAnalyzingBox"' not in new_listing_html and 'id="uploadScanOverlay"' in new_listing_html and 'id="uploadScanCanvas"' in new_listing_html and 'id="uploadScanPct"' in new_listing_html,
          "AI dot-matrix scanning animation renders INSIDE uploadArea window")
    check(new_listing_html.find('id="uploadArea"') < new_listing_html.find('id="uploadScanOverlay"') < new_listing_html.find('id="aiResultPanel"'),
          "uploadScanOverlay sits inside uploadArea above result panel")
    check('.ai-analyse-btn {' in new_listing_html,
          "New Listing extra_css block renders page styles into <head> properly")
    check("imageInput.addEventListener('click', e => e.stopPropagation())" in new_listing_html and "e.target === imageInput || e.target === cameraInput" in new_listing_html,
          "New Listing stops file input click bubbling to prevent browser freeze")
    check('<label for="imageInput"' in new_listing_html and "document.addEventListener('paste'" in new_listing_html and "assignImageFile(" in new_listing_html,
          "New Listing uses native label upload, safe drag-drop, and Ctrl+V image paste")
    check('class="btn btn-sm btn-outline-danger rounded-pill item-cat-filter' in new_listing_html,
          "New Listing includes E-Waste / General Scrap quick filter pills")

    # Verify fast keep-warm /health?ping=1 and clean inbox-friendly email template
    ping_res = client.get('/health?ping=1')
    check(ping_res.status_code == 200 and ping_res.get_json().get('status') == 'ok',
          "/health?ping=1 fast keep-warm endpoint returns 200 ok")
    import utils.notifier as _notif_tpl
    _subj, _html = _notif_tpl.build_otp_email_html("User", "123456", "u***@gmail.com", 5, 'en')
    check('<style>' not in _html and 'linear-gradient' not in _html and '&#127793;' not in _html,
          "OTP email template uses clean inline HTML without spam-triggering styles or emoji")

    # Verify Seller & Buyer spaced Mobile Number fields and Registration role/phone labels
    check('sellerPhoneInput' in seller_dash_html and '/seller/update-phone' in seller_dash_html,
          "Seller Dashboard renders spaced Mobile Number update form")
    with app.test_client() as reg_client:
        reg_html = reg_client.get('/auth/register').get_data(as_text=True)
        check('Mobile Number (10-digit Indian)' in reg_html and '+91' in reg_html and 'Seller' in reg_html and 'Buyer' in reg_html,
              "Register page labels Seller/Buyer roles and +91 Mobile Number with spacing")
        nf_res = reg_client.get('/nonexistent-route-check')
        check(nf_res.status_code == 404 and 'Page Not Found' in nf_res.get_data(as_text=True),
              "Friendly 404 error page renders cleanly for missing routes")
        api_nf = reg_client.get('/api/nonexistent-check')
        check(api_nf.status_code == 404 and api_nf.is_json,
              "Missing /api/* route returns clean JSON 404")

    # Verify Home Page mobile Install App button layout has no negative-margin overlap
    with app.test_client() as anon_check:
        idx_html = anon_check.get('/').get_data(as_text=True)
        css_txt = anon_check.get('/static/css/style.css').get_data(as_text=True)
        check('hero-cta-group' in idx_html and 'stats-overlap-section' in idx_html and 'margin-top: -3rem' not in idx_html,
              "Home page uses responsive stats-overlap-section without mobile negative-margin overlap")
        check('pwaModalNativeInstallBtn' in idx_html,
              "Install guide modal includes native Install Now fallback button")
        check('pointer-events: none;' in css_txt and 'z-index: 1040;' in css_txt,
              "Hero decorative overlays ignore pointer events and bottom nav sits below Bootstrap modals")

    # Verify Forgot Password webhook normalizes arbitrary recipient email addresses
    import json as _json
    from unittest.mock import patch as _patch, MagicMock as _MM
    import utils.notifier as _notifier
    from config import Config as _Cfg
    captured_payloads = []
    class _FakeResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b'{"ok": true}'
    def _fake_urlopen(req, timeout=15):
        captured_payloads.append(_json.loads(req.data.decode('utf-8')))
        return _FakeResp()
    with _patch.object(_Cfg, 'EMAIL_PROVIDER', 'webhook'), \
         _patch.object(_Cfg, 'EMAIL_WEBHOOK_URL', 'https://script.google.com/macros/s/test/exec'), \
         _patch.object(_Cfg, 'EMAIL_WEBHOOK_SECRET', 'sec'), \
         _patch('urllib.request.urlopen', side_effect=_fake_urlopen):
        ok_other, err_other = _notifier.send_otp_email('  Other.User@Example.COM  ', '123456', 'Other User')
    check(ok_other and not err_other and len(captured_payloads) == 1 and captured_payloads[0]['to'] == 'other.user@example.com',
          f"Webhook OTP email normalizes & dispatches to arbitrary recipient emails: {captured_payloads}")

    # Verify Admin Price Rates page renders 1. Good, 2. Fair, 3. Poor sections + Silicon
    admin_row = execute_query("SELECT user_id, full_name FROM users WHERE role = 'admin' LIMIT 1", fetchone=True)
    if admin_row:
        with app.test_client() as admin_client:
            with admin_client.session_transaction() as sess:
                sess['user_id'] = admin_row['user_id']
                sess['role'] = 'admin'
                sess['full_name'] = admin_row['full_name']
            rates_page_html = admin_client.get('/admin/price-rates').get_data(as_text=True)
            check(
                all(tok in rates_page_html for tok in ('1. Good', '2. Fair', '3. Poor', 'Current Market Price (India 2026)', 'Silicon')),
                "Admin Price Rates renders 1. Good / 2. Fair / 3. Poor sections and Silicon market rates"
            )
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
        check(float(listing['estimated_price']) == 625.0, f"Persisted price matches calculation: {listing['estimated_price']}")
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
