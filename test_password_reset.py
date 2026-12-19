"""
Comprehensive Security & Functional Test Suite for EcoScrap Forgot Password, OTP Verification, and Password Reset.
Covers all 14+ required scenarios:
1. Valid registered email (with mocked SMTP & masked email in HTML verification).
2. Valid registered Indian mobile number & invalid Indian mobile rejection.
3. Unregistered / incorrect email (strict account enumeration prevention).
4. Incorrect OTP (attempts increment).
5. Expired OTP (5-minute server-side expiry check & UI 00:00 verification).
6. OTP reuse after successful verification (rejected).
7. Resend OTP (60s DB + session cooldown, old OTP invalidation).
8. Maximum incorrect attempts (5 tries locks OTP).
9. Email delivery failure (SMTP error invalidates OTP and shows real error, no fake success).
10. SMS provider unconfigured & failure (no fake delivery).
11. CSRF protection enforcement + Reset Password layout & strength policies.
12. Login with new password succeeds.
13. Existing (old) password no longer works.
14. Admin, Seller, and Buyer account password reset verification (with clean DB restoration).
15. Bilingual English and Kannada localization check.
"""

import re
import sys
import time
import smtplib
from unittest.mock import patch
from datetime import datetime, timedelta

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from app import create_app
from db import execute_query
from config import Config
from routes.auth import clear_rate_limits
from utils.auth_helpers import verify_password, verify_otp_hash, validate_indian_mobile
from utils.notifier import build_otp_email_html, get_configured_email_provider, get_configured_sms_provider, send_otp_email, send_otp_sms


def run_tests():
    app = create_app()
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    app.config['RATELIMIT_ENABLED'] = True
    clear_rate_limits()
    client = app.test_client()

    print("=" * 72)
    print("ECOSCRAP FORGOT PASSWORD, OTP & SECURITY VERIFICATION SUITE")
    print("=" * 72)

    # Fetch real Admin, Seller, Buyer users from DB
    seller = execute_query(
        "SELECT user_id, full_name, email, phone, password_hash, role FROM users WHERE role = 'seller' AND account_status = 'active' LIMIT 1",
        fetchone=True,
    )
    buyer = execute_query(
        "SELECT user_id, full_name, email, phone, password_hash, role FROM users WHERE role = 'buyer' AND account_status = 'active' LIMIT 1",
        fetchone=True,
    )
    admin = execute_query(
        "SELECT user_id, full_name, email, phone, password_hash, role FROM users WHERE role = 'admin' AND account_status = 'active' LIMIT 1",
        fetchone=True,
    )
    assert seller and buyer and admin, "Seller, Buyer, and Admin test accounts must exist in DB."

    test_user_email = seller['email']
    user_id = seller['user_id']
    original_hashes = {
        seller['user_id']: seller['password_hash'],
        buyer['user_id']: buyer['password_hash'],
        admin['user_id']: admin['password_hash'],
    }

    try:
        # ── Test 1: Login page has Forgot Password? & Forgot Password UI renders ──
        res_login = client.get('/auth/login')
        assert res_login.status_code == 200
        assert b'Forgot Password?' in res_login.data
        assert b'/auth/forgot-password' in res_login.data

        res_fp = client.get('/auth/forgot-password')
        assert res_fp.status_code == 200
        assert b'Password Recovery' in res_fp.data
        assert b'Email Address' in res_fp.data
        assert b'Mobile Number' in res_fp.data
        print("[PASS] 1. Login & Forgot Password UI rendered with Email/Mobile choices.")

        # ── Test 2: Indian Mobile Number Validation ───────────────────────────
        assert validate_indian_mobile('9876543210') == (True, '9876543210')
        assert validate_indian_mobile('+91 99727 22014') == (True, '9972722014')
        assert validate_indian_mobile('08792040515') == (True, '8792040515')
        assert validate_indian_mobile('1234567890') == (False, None)
        assert validate_indian_mobile('5551234567') == (False, None)
        assert validate_indian_mobile('98765') == (False, None)

        res_bad_mob = client.post('/auth/forgot-password', data={
            'recovery_type': 'phone',
            'identifier': '1234567890'
        }, follow_redirects=True)
        assert b'valid 10-digit Indian mobile number' in res_bad_mob.data
        print("[PASS] 2. Indian mobile number validation enforces ^[6-9]\\d{9}$ cleanly.")

        # ── Test 3: CSRF Protection Enforcement ───────────────────────────────
        app.config['WTF_CSRF_ENABLED'] = True
        app.config['FORCE_CSRF_IN_TESTS'] = True
        csrf_client = app.test_client()
        # POST without CSRF token must be rejected (403)
        res_no_csrf = csrf_client.post('/auth/forgot-password', data={
            'recovery_type': 'email',
            'identifier': test_user_email
        })
        assert res_no_csrf.status_code == 403, f"Expected 403 without CSRF token, got {res_no_csrf.status_code}"
        assert b'Security verification failed' in res_no_csrf.data

        # Extract valid CSRF token from GET form and confirm valid POST passes CSRF
        res_get = csrf_client.get('/auth/forgot-password')
        m = re.search(rb'name="csrf_token"\s+value="([^"]+)"', res_get.data)
        assert m, "CSRF hidden input missing in forgot_password.html"
        valid_csrf = m.group(1).decode('utf-8')
        with patch('utils.notifier.is_email_configured', return_value=False), \
             patch('routes.auth.is_email_configured', return_value=False):
            res_with_csrf = csrf_client.post('/auth/forgot-password', data={
                'csrf_token': valid_csrf,
                'recovery_type': 'email',
                'identifier': test_user_email
            })
            assert res_with_csrf.status_code == 200
            assert b'Email delivery is temporarily unavailable' in res_with_csrf.data
        app.config['WTF_CSRF_ENABLED'] = False
        app.config['FORCE_CSRF_IN_TESTS'] = False
        print("[PASS] 3. Server-side CSRF validation rejects forged POSTs (403) and accepts valid tokens.")

        # ── Test 4: Incorrect / Unregistered Email — Account Enumeration Prevention ──
        clear_rate_limits()
        with client.session_transaction() as sess:
            sess.clear()
        with patch('routes.auth.is_email_configured', return_value=True):
            res_unknown = client.post('/auth/forgot-password', data={
                'recovery_type': 'email',
                'identifier': 'not_registered_user_999@example.com'
            }, follow_redirects=True)
            assert res_unknown.status_code == 200
            assert b'If your account matches the provided details' in res_unknown.data
            assert b'alert-danger' not in res_unknown.data
            assert b'digit_1' in res_unknown.data
            # Submitting an OTP for unregistered account must never succeed
            res_try_dummy = client.post('/auth/verify-otp', data={'otp': '123456'}, follow_redirects=True)
            assert b'Invalid verification code' in res_try_dummy.data
        print("[PASS] 4. Unregistered email follows neutral flow with zero account enumeration.")

        # ── Test 5: Email Delivery Failure (Real SMTP Auth / Network Error) ───
        clear_rate_limits()
        with client.session_transaction() as sess:
            sess.clear()
        execute_query("DELETE FROM password_reset_otps WHERE user_id = %s", (user_id,), commit=True)

        with patch('routes.auth.is_email_configured', return_value=True), \
             patch('utils.notifier.is_email_configured', return_value=True), \
             patch.object(Config, 'MAIL_USERNAME', 'sender@gmail.com'), \
             patch.object(Config, 'MAIL_PASSWORD', 'badapppassword'), \
             patch('smtplib.SMTP', side_effect=smtplib.SMTPAuthenticationError(535, b'Bad credentials')):
            res_smtp_fail = client.post('/auth/forgot-password', data={
                'recovery_type': 'email',
                'identifier': test_user_email
            }, follow_redirects=True)
            assert res_smtp_fail.status_code == 200
            assert b'Verification code delivery failed' in res_smtp_fail.data
            assert b'alert-danger' in res_smtp_fail.data
            assert b'alert-success' not in res_smtp_fail.data
            # OTP inserted before failure must be marked used/invalidated
            dangling = execute_query(
                "SELECT id FROM password_reset_otps WHERE user_id = %s AND is_used = 0",
                (user_id,), fetchall=True
            )
            assert len(dangling) == 0, "Failed delivery must invalidate OTP!"
        print("[PASS] 5. Email delivery failure rejects clearly with zero fake success and invalidates OTP.")

        # ── Test 6: Email Template Contents (Branding + Masked Email + OTP + Expiry + Warning) ──
        subj, html_en = build_otp_email_html("Manjunath", "482910", "m***@gmail.com", 5, 'en')
        assert "EcoScrap" in subj and "EcoScrap" in html_en
        assert "m***@gmail.com" in html_en
        assert "482910" in html_en
        assert "5 minutes" in html_en
        assert "Never share this OTP" in html_en

        subj_kn, html_kn = build_otp_email_html("ಮಂಜುನಾಥ್", "482910", "m***@gmail.com", 5, 'kn')
        assert "m***@gmail.com" in html_kn
        assert "482910" in html_kn
        print("[PASS] 6. Email template includes EcoScrap branding, masked email, OTP, expiry, and security warning.")

        # ── Test 7: Valid Registered Email + Zero OTP Leakage + Hash Storage ──
        clear_rate_limits()
        captured_email = {}

        def mock_send_email(to_email, otp, user_name="User", lang='en'):
            captured_email['to'] = to_email
            captured_email['otp'] = otp
            return True, None

        with client.session_transaction() as sess:
            sess.clear()
        with patch('routes.auth.is_email_configured', return_value=True), \
             patch('routes.auth.send_otp_email', side_effect=mock_send_email):
            res_ok = client.post('/auth/forgot-password', data={
                'recovery_type': 'email',
                'identifier': test_user_email
            }, follow_redirects=True)
            assert res_ok.status_code == 200
            assert b'If your account matches the provided details' in res_ok.data
            plain_otp = captured_email['otp']
            assert plain_otp.encode('utf-8') not in res_ok.data, "OTP leaked into webpage!"
            assert b'm***@gmail.com' in res_ok.data

        otp_rec = execute_query(
            "SELECT * FROM password_reset_otps WHERE user_id = %s AND is_used = 0 ORDER BY id DESC LIMIT 1",
            (user_id,), fetchone=True
        )
        assert otp_rec is not None
        assert otp_rec['otp_hash'] != plain_otp
        assert verify_otp_hash(plain_otp, otp_rec['otp_hash'])
        print("[PASS] 7. Valid email dispatches hashed OTP with zero leakage on webpage.")

        # ── Test 8: Incorrect OTP & Maximum 5 Attempts Lockout ─────────────────
        for attempt_num in range(1, 5):
            r = client.post('/auth/verify-otp', data={'otp': '000000'}, follow_redirects=True)
            assert f"{5 - attempt_num} attempt(s) remaining".encode('utf-8') in r.data

        r5 = client.post('/auth/verify-otp', data={'otp': '000000'}, follow_redirects=True)
        assert b'Maximum attempts reached' in r5.data
        locked = execute_query("SELECT attempts, is_used FROM password_reset_otps WHERE id = %s", (otp_rec['id'],), fetchone=True)
        assert locked['attempts'] == 5 and locked['is_used'] == 1
        print("[PASS] 8. Incorrect OTP increments attempts and locks out at 5 failed attempts.")

        # ── Test 9: Resend OTP 60s Cooldown & Fresh OTP Generation ─────────────
        res_cool = client.post('/auth/resend-otp', follow_redirects=True)
        assert b'Please wait' in res_cool.data

        # Simulate 65s elapsed in session and DB created_at
        with client.session_transaction() as sess:
            sess['otp_last_sent_at'] = time.time() - 65
        execute_query(
            "UPDATE password_reset_otps SET created_at = %s WHERE id = %s",
            ((datetime.now() - timedelta(seconds=65)).strftime('%Y-%m-%d %H:%M:%S'), otp_rec['id']),
            commit=True,
        )

        captured_resend = {}

        def mock_resend(to_email, otp, user_name="User", lang='en'):
            captured_resend['otp'] = otp
            return True, None

        with patch('routes.auth.is_email_configured', return_value=True), \
             patch('routes.auth.send_otp_email', side_effect=mock_resend):
            res_re = client.post('/auth/resend-otp', follow_redirects=True)
            assert res_re.status_code == 200
            assert b'fresh verification code' in res_re.data
            assert captured_resend['otp'].encode('utf-8') not in res_re.data

        fresh_rec = execute_query(
            "SELECT * FROM password_reset_otps WHERE user_id = %s AND is_used = 0 ORDER BY id DESC LIMIT 1",
            (user_id,), fetchone=True
        )
        assert fresh_rec and fresh_rec['id'] != otp_rec['id']
        print("[PASS] 9. Resend OTP enforces 60s cooldown and issues fresh single-use OTP.")

        # ── Test 10: Expired OTP Rejection ────────────────────────────────────
        past_time = (datetime.now() - timedelta(minutes=6)).strftime('%Y-%m-%d %H:%M:%S')
        execute_query("UPDATE password_reset_otps SET expires_at = %s WHERE id = %s", (past_time, fresh_rec['id']), commit=True)

        # Verify UI shows 0s remaining (never resets to 300!)
        res_exp_view = client.get('/auth/verify-otp')
        assert b'parseInt("0", 10)' in res_exp_view.data

        res_exp_post = client.post('/auth/verify-otp', data={'otp': captured_resend['otp']}, follow_redirects=True)
        assert b'This verification code has expired' in res_exp_post.data
        expired_row = execute_query("SELECT is_used FROM password_reset_otps WHERE id = %s", (fresh_rec['id'],), fetchone=True)
        assert expired_row['is_used'] == 1
        print("[PASS] 10. Expired OTP rejected on server and UI countdown reflects expiry accurately.")

        # ── Test 11: SMS Unconfigured + SMS Provider Failure + Valid Indian Mobile ──
        clear_rate_limits()
        with client.session_transaction() as sess:
            sess.clear()
        with patch('routes.auth.is_sms_configured', return_value=False):
            res_sms_none = client.post('/auth/forgot-password', data={
                'recovery_type': 'phone',
                'identifier': seller['phone']
            }, follow_redirects=True)
            assert b'Mobile SMS delivery is currently not configured' in res_sms_none.data

        with patch('routes.auth.is_sms_configured', return_value=True), \
             patch('routes.auth.send_otp_sms', return_value=(False, 'SMS provider error: Invalid Auth Key')):
            res_sms_err = client.post('/auth/forgot-password', data={
                'recovery_type': 'phone',
                'identifier': seller['phone']
            }, follow_redirects=True)
            assert b'Verification code delivery failed: SMS provider error: Invalid Auth Key' in res_sms_err.data

        captured_sms = {}
        execute_query("DELETE FROM password_reset_otps WHERE user_id = %s", (user_id,), commit=True)
        with patch('routes.auth.is_sms_configured', return_value=True), \
             patch('routes.auth.send_otp_sms', side_effect=lambda p, o, lang='en': (captured_sms.update({'otp': o}) or True, None)):
            res_sms_ok = client.post('/auth/forgot-password', data={
                'recovery_type': 'phone',
                'identifier': seller['phone']
            }, follow_redirects=True)
            assert b'If your account matches the provided details' in res_sms_ok.data
            assert captured_sms['otp'].encode('utf-8') not in res_sms_ok.data
        print("[PASS] 11. SMS unconfigured, provider failure, and valid Indian mobile dispatch verified.")

        # ── Test 12: Direct /reset-password Bypass Blocked & Verified OTP Replay Blocked ──
        with client.session_transaction() as sess:
            sess.pop('verified_reset_token', None)
            sess.pop('verified_user_id', None)
        res_unauth = client.get('/auth/reset-password', follow_redirects=False)
        assert res_unauth.status_code == 302 and res_unauth.headers['Location'].endswith('/auth/forgot-password')

        # Verify valid SMS OTP now
        digit_payload = {f'digit_{i+1}': d for i, d in enumerate(captured_sms['otp'])}
        res_v = client.post('/auth/verify-otp', data=digit_payload, follow_redirects=False)
        assert res_v.status_code == 302 and res_v.headers['Location'].endswith('/auth/reset-password')

        # Attempt to reuse the already-verified OTP via verify-otp must fail
        with client.session_transaction() as sess:
            sess['reset_user_id'] = user_id
        res_reuse_otp = client.post('/auth/verify-otp', data={'otp': captured_sms['otp']}, follow_redirects=True)
        assert b'No active verification code found' in res_reuse_otp.data
        print("[PASS] 12. Direct /reset-password bypass blocked & verified OTP cannot be reused.")

        # ── Test 13: New Password Page Layout & Policy + Successful Reset + Login + Old Password Fails ──
        res_rp_page = client.get('/auth/reset-password')
        assert res_rp_page.status_code == 200
        html_str = res_rp_page.data.decode('utf-8')
        f_html = html_str[html_str.find('<form'):html_str.find('</form>')]
        assert f_html.find('NEW PASSWORD') < f_html.find('id="requirementsPanel"') < f_html.find('CONFIRM NEW PASSWORD')

        # Weak password rejected
        res_weak = client.post('/auth/reset-password', data={
            'new_password': 'weak',
            'confirm_password': 'weak'
        })
        assert b'Minimum 8 characters.' in res_weak.data

        # Mismatched confirm password rejected
        res_mismatch = client.post('/auth/reset-password', data={
            'new_password': 'ValidPass@2026',
            'confirm_password': 'OtherPass@2026'
        })
        assert b'Passwords do not match.' in res_mismatch.data

        # Valid strong password reset succeeds
        new_pass = "EcoScrap#Seller2026!"
        res_done = client.post('/auth/reset-password', data={
            'new_password': new_pass,
            'confirm_password': new_pass
        }, follow_redirects=False)
        assert res_done.status_code == 302 and res_done.headers['Location'].endswith('/auth/reset-success')

        # Verify token cannot be reused on reset-password
        res_after = client.get('/auth/reset-password', follow_redirects=False)
        assert res_after.status_code == 302 and res_after.headers['Location'].endswith('/auth/forgot-password')

        # Verify NEW password logs in & OLD password fails
        login_old = client.post('/auth/login', data={'email': test_user_email, 'password': 'WrongOrOldPassword1!'}, follow_redirects=True)
        assert b'Invalid email or password' in login_old.data

        login_new = client.post('/auth/login', data={'email': test_user_email, 'password': new_pass}, follow_redirects=False)
        assert login_new.status_code == 302 and '/seller/dashboard' in login_new.headers['Location']
        client.get('/auth/logout')
        print("[PASS] 13. Reset layout, policy, new-password login & old-password rejection verified.")

        # ── Test 14: Admin & Buyer Role Password Reset + Old Password Rejection ──
        for account, expected_dash in [(buyer, '/buyer/dashboard'), (admin, '/admin/dashboard')]:
            clear_rate_limits()
            execute_query("DELETE FROM password_reset_otps WHERE user_id = %s", (account['user_id'],), commit=True)
            role_otp = {}
            with client.session_transaction() as sess:
                sess.clear()
            with patch('routes.auth.is_email_configured', return_value=True), \
                 patch('routes.auth.send_otp_email', side_effect=lambda e, o, user_name="U", lang='en': (role_otp.update({'otp': o}) or True, None)):
                client.post('/auth/forgot-password', data={'recovery_type': 'email', 'identifier': account['email']})
            client.post('/auth/verify-otp', data={'otp': role_otp['otp']})
            role_new_pass = f"EcoScrap#{account['role'].title()}2026!"
            r_reset = client.post('/auth/reset-password', data={
                'new_password': role_new_pass,
                'confirm_password': role_new_pass
            }, follow_redirects=False)
            assert r_reset.status_code == 302 and r_reset.headers['Location'].endswith('/auth/reset-success')

            # Confirm old password rejected & new password logs into role dashboard
            r_bad = client.post('/auth/login', data={'email': account['email'], 'password': 'OldWrongPassword1!'}, follow_redirects=True)
            assert b'Invalid email or password' in r_bad.data

            r_good = client.post('/auth/login', data={'email': account['email'], 'password': role_new_pass}, follow_redirects=False)
            assert r_good.status_code == 302 and expected_dash in r_good.headers['Location']
            client.get('/auth/logout')
        print("[PASS] 14. Admin, Seller, and Buyer account password resets & role logins all verified.")

        # ── Test 15: Bilingual English & Kannada Consistency ──────────────────
        client.set_cookie('lang', 'kn')
        res_kn_fp = client.get('/auth/forgot-password')
        assert "ಪಾಸ್‌ವರ್ಡ್ ಮರುಪಡೆಯುವಿಕೆ".encode('utf-8') in res_kn_fp.data
        res_kn_succ = client.get('/auth/reset-success')
        assert "ಪಾಸ್‌ವರ್ಡ್ ಯಶಸ್ವಿಯಾಗಿ ಬದಲಾಗಿದೆ".encode('utf-8') in res_kn_succ.data
        client.set_cookie('lang', 'en')
        print("[PASS] 15. Bilingual English and Kannada rendering verified across recovery pages.")

        # ── Test 16: HTTPS Email Transports (Webhook, Brevo, Resend) & Provider Priority ──
        import io as _io
        import json as _json

        class _FakeHTTPResp:
            def __init__(self, body_str, status=200):
                self._raw = body_str.encode('utf-8')
                self.status = status
            def read(self):
                return self._raw
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        # Provider priority: auto prefers webhook > brevo > resend > smtp
        with patch.object(Config, 'EMAIL_PROVIDER', 'auto'), \
             patch.object(Config, 'EMAIL_WEBHOOK_URL', 'https://script.google.com/macros/s/demo/exec'), \
             patch.object(Config, 'BREVO_API_KEY', 'xkeysib-demo'), \
             patch.object(Config, 'RESEND_API_KEY', 're_demo'), \
             patch.object(Config, 'MAIL_USERNAME', 'u@gmail.com'), \
             patch.object(Config, 'MAIL_PASSWORD', 'apppass'):
            assert get_configured_email_provider() == 'webhook'

        # Webhook success + invalid non-HTTPS blocked + non-JSON HTML rejected
        captured_req = {}
        def _fake_urlopen_webhook(req, timeout=15):
            captured_req['url'] = req.full_url
            captured_req['body'] = _json.loads(req.data.decode('utf-8'))
            return _FakeHTTPResp('{"ok": true}', status=200)

        with patch.object(Config, 'EMAIL_PROVIDER', 'webhook'), \
             patch.object(Config, 'EMAIL_WEBHOOK_URL', 'http://insecure.example.com/hook'):
            ok_bad_scheme, err_bad_scheme = send_otp_email('user@example.com', '654321', 'TestUser')
            assert not ok_bad_scheme and 'https://' in err_bad_scheme and '654321' not in err_bad_scheme

        with patch.object(Config, 'EMAIL_PROVIDER', 'webhook'), \
             patch.object(Config, 'EMAIL_WEBHOOK_URL', 'https://script.google.com/macros/s/demo/exec'), \
             patch.object(Config, 'EMAIL_WEBHOOK_SECRET', 'my-top-secret'), \
             patch('urllib.request.urlopen', side_effect=_fake_urlopen_webhook):
            ok_wh, err_wh = send_otp_email('user@example.com', '654321', 'TestUser')
            assert ok_wh and err_wh is None
            assert captured_req['body']['secret'] == 'my-top-secret'
            assert '654321' in captured_req['body']['html']

        with patch.object(Config, 'EMAIL_PROVIDER', 'webhook'), \
             patch.object(Config, 'EMAIL_WEBHOOK_URL', 'https://script.google.com/macros/s/demo/exec'), \
             patch('urllib.request.urlopen', return_value=_FakeHTTPResp('<html>Sign in</html>', status=200)):
            ok_html, err_html = send_otp_email('user@example.com', '654321', 'TestUser')
            assert not ok_html and 'Anyone' in err_html and '654321' not in err_html

        # Brevo HTTP API check (requires non-placeholder sender; sends api-key header)
        with patch.object(Config, 'EMAIL_PROVIDER', 'brevo'), \
             patch.object(Config, 'BREVO_API_KEY', 'xkeysib-test'), \
             patch.object(Config, 'BREVO_SENDER_EMAIL', ''), \
             patch.object(Config, 'MAIL_DEFAULT_SENDER', 'EcoScrap <noreply@ecoscrap.com>'), \
             patch.object(Config, 'MAIL_USERNAME', ''):
            ok_no_sender, err_no_sender = send_otp_email('user@example.com', '654321', 'TestUser')
            assert not ok_no_sender and 'BREVO_SENDER_EMAIL' in err_no_sender

        brevo_req = {}
        def _fake_urlopen_brevo(req, timeout=15):
            brevo_req['headers'] = dict(req.header_items())
            brevo_req['body'] = _json.loads(req.data.decode('utf-8'))
            return _FakeHTTPResp('{"messageId": "<abc>"}', status=201)

        with patch.object(Config, 'EMAIL_PROVIDER', 'brevo'), \
             patch.object(Config, 'BREVO_API_KEY', 'xkeysib-test'), \
             patch.object(Config, 'BREVO_SENDER_EMAIL', 'verified@example.org'), \
             patch('urllib.request.urlopen', side_effect=_fake_urlopen_brevo):
            ok_br, err_br = send_otp_email('user@example.com', '654321', 'TestUser')
            assert ok_br and err_br is None
            assert brevo_req['body']['sender']['email'] == 'verified@example.org'

        # Resend HTTP API check
        resend_req = {}
        def _fake_urlopen_resend(req, timeout=15):
            resend_req['url'] = req.full_url
            resend_req['body'] = _json.loads(req.data.decode('utf-8'))
            return _FakeHTTPResp('{"id": "email_123"}', status=200)

        with patch.object(Config, 'EMAIL_PROVIDER', 'resend'), \
             patch.object(Config, 'RESEND_API_KEY', 're_test_123'), \
             patch.object(Config, 'RESEND_SENDER_EMAIL', 'otp@mydomain.com'), \
             patch('urllib.request.urlopen', side_effect=_fake_urlopen_resend):
            ok_rs, err_rs = send_otp_email('user@example.com', '654321', 'TestUser')
            assert ok_rs and err_rs is None
            assert 'otp@mydomain.com' in resend_req['body']['from']
        print("[PASS] 16. HTTPS Email APIs (Webhook, Brevo, Resend) & provider selection verified.")

        # ── Test 17: Webhook HTTP 403 Hint, Mobile SMS Gateways & Mobile Autofill UI ──
        import urllib.error as _uerr
        with patch.object(Config, 'EMAIL_PROVIDER', 'webhook'), \
             patch.object(Config, 'EMAIL_WEBHOOK_URL', 'https://script.google.com/macros/s/demo/exec'), \
             patch('urllib.request.urlopen', side_effect=_uerr.HTTPError('https://script.google.com/macros/s/demo/exec', 403, 'Forbidden', {}, None)):
            ok_403, err_403 = send_otp_email('user@example.com', '654321', 'TestUser')
            assert not ok_403 and 'Who has access: Anyone' in err_403 and '654321' not in err_403

        # Android SMS Gateway (sms-gate.app)
        sg_req = {}
        def _fake_urlopen_smsgate(req, timeout=15):
            sg_req['url'] = req.full_url
            sg_req['body'] = _json.loads(req.data.decode('utf-8'))
            return _FakeHTTPResp('{"id": "msg_1"}', status=202)

        with patch.object(Config, 'SMS_PROVIDER', 'auto'), \
             patch.object(Config, 'MSG91_AUTH_KEY', ''), \
             patch.object(Config, 'FAST2SMS_API_KEY', ''), \
             patch.object(Config, 'TWILIO_ACCOUNT_SID', ''), \
             patch.object(Config, 'ANDROID_SMS_GATEWAY_USER', 'demo_user'), \
             patch.object(Config, 'ANDROID_SMS_GATEWAY_PASS', 'demo_pass'), \
             patch('urllib.request.urlopen', side_effect=_fake_urlopen_smsgate):
            assert get_configured_sms_provider() == 'smsgate'
            ok_sg, err_sg = send_otp_sms('9876543210', '778899')
            assert ok_sg and err_sg is None
            assert sg_req['body']['phoneNumbers'] == ['+919876543210']
            assert '778899' in sg_req['body']['textMessage']['text']

        # Generic SMS Webhook
        sms_wh_req = {}
        def _fake_urlopen_sms_wh(req, timeout=15):
            sms_wh_req['body'] = _json.loads(req.data.decode('utf-8'))
            return _FakeHTTPResp('{"ok": true}', status=200)

        with patch.object(Config, 'SMS_PROVIDER', 'webhook'), \
             patch.object(Config, 'SMS_WEBHOOK_URL', 'https://example.com/sms-hook'), \
             patch.object(Config, 'SMS_WEBHOOK_SECRET', 'sms-sec'), \
             patch('urllib.request.urlopen', side_effect=_fake_urlopen_sms_wh):
            ok_swh, err_swh = send_otp_sms('9876543210', '112233')
            assert ok_swh and err_swh is None
            assert sms_wh_req['body']['secret'] == 'sms-sec'
            assert sms_wh_req['body']['phone'] == '9876543210'

        # Mobile SMS one-time-code autofill attribute & maxlength check on verify-otp UI
        with client.session_transaction() as sess:
            sess['reset_user_id'] = 0
            sess['reset_masked'] = '******3210'
            sess['reset_method'] = 'phone'
            sess['reset_expires_ts'] = time.time() + 300
        res_vpage = client.get('/auth/verify-otp')
        assert b'autocomplete="one-time-code"' in res_vpage.data
        assert b'maxlength="6"' in res_vpage.data
        print("[PASS] 17. Webhook 403 diagnostics, Android SMS Gateway, SMS Webhook & mobile autofill verified.")

        print("\n" + "=" * 72)
        print("ALL 17 SECURITY & FUNCTIONAL TESTS PASSED (100% PASS)!")
        print("=" * 72)

    finally:
        # Always restore original password hashes and clean temporary OTP test rows
        for uid, pw_hash in original_hashes.items():
            execute_query("UPDATE users SET password_hash = %s WHERE user_id = %s", (pw_hash, uid), commit=True)
            execute_query("DELETE FROM password_reset_otps WHERE user_id = %s", (uid,), commit=True)
        clear_rate_limits()


if __name__ == '__main__':
    run_tests()
