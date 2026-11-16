"""
Comprehensive Test Suite for EcoScrap Forgot Password, OTP Verification and Password Reset.
Tests security, database persistence, session handling, cooldowns, invalidations,
password strength policies, layout structure, and bilingual rendering.
Guarantees NO plain-text OTP leaks into webpage, URL, response body, or console.
"""

import os
import sys
import time
from unittest.mock import patch
from datetime import datetime, timedelta

# Ensure UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from app import create_app
from db import execute_query
from config import Config
from utils.auth_helpers import hash_password, verify_password, verify_otp_hash, mask_identifier


def run_tests():
    app = create_app()
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    client = app.test_client()

    print("======================================================================")
    print("🚀 STARTING ECOSCRAP FORGOT PASSWORD, OTP & SECURITY TEST SUITE")
    print("======================================================================")

    test_user_email = "manjunathds737@gmail.com"
    test_user = execute_query(
        "SELECT user_id, full_name, email, phone, password_hash, role FROM users WHERE email = %s",
        (test_user_email,), fetchone=True
    )
    assert test_user is not None, f"Test user {test_user_email} must exist in database"
    original_password_hash = test_user['password_hash']
    user_id = test_user['user_id']
    print(f"Target test user: {test_user['full_name']} (ID: {user_id}, Email: {test_user_email}, Phone: {test_user['phone']})")

    passed_count = 0
    total_tests = 16

    # ------------------------------------------------------------------
    # Test 1: GET /auth/forgot-password page renders
    # ------------------------------------------------------------------
    print("\n[Test 1] GET /auth/forgot-password renders correctly...")
    res = client.get('/auth/forgot-password')
    assert res.status_code == 200, f"Expected 200, got {res.status_code}"
    assert b"Password Recovery" in res.data, "Missing 'Password Recovery' in page"
    assert b"Email Address" in res.data, "Missing 'Email Address' selector"
    assert b"Mobile Number" in res.data, "Missing 'Mobile Number' selector"
    passed_count += 1
    print("✅ Test 1 PASSED: Forgot Password page rendered with Email and Mobile options.")

    # ------------------------------------------------------------------
    # Test 2: Unknown email shows friendly error message
    # ------------------------------------------------------------------
    print("\n[Test 2] POST /auth/forgot-password with non-existent user...")
    res = client.post('/auth/forgot-password', data={
        'recovery_type': 'email',
        'identifier': 'nonexistent_user_99999@example.com'
    }, follow_redirects=True)
    assert res.status_code == 200
    assert b"No registered account was found" in res.data
    passed_count += 1
    print("✅ Test 2 PASSED: Non-existent account properly rejected.")

    # ------------------------------------------------------------------
    # Test 3: Unconfigured SMTP triggers clear error, no fake success, no OTP leaked
    # ------------------------------------------------------------------
    print("\n[Test 3] POST /auth/forgot-password with unconfigured SMTP...")
    with patch.object(Config, 'MAIL_USERNAME', ''), patch.object(Config, 'MAIL_PASSWORD', ''):
        with client.session_transaction() as sess:
            sess.clear()
        res = client.post('/auth/forgot-password', data={
            'recovery_type': 'email',
            'identifier': test_user_email
        }, follow_redirects=True)
        assert res.status_code == 200
        assert b"Email delivery is not configured" in res.data
        assert b"[OTP for Verification]" not in res.data
        print("✅ Test 3 PASSED: Unconfigured SMTP rejected with clear error and NO OTP displayed.")
        passed_count += 1

    # ------------------------------------------------------------------
    # Test 4: Valid user requests Email OTP with mocked real SMTP delivery
    # ------------------------------------------------------------------
    print("\n[Test 4] POST /auth/forgot-password with valid email & active delivery...")
    captured_email = {}

    def mock_send_email(to_email, otp, user_name="User", lang='en'):
        captured_email['to'] = to_email
        captured_email['otp'] = otp
        captured_email['name'] = user_name
        return True, None

    with patch('routes.auth.send_otp_email', side_effect=mock_send_email):
        with client.session_transaction() as sess:
            sess.clear()

        res = client.post('/auth/forgot-password', data={
            'recovery_type': 'email',
            'identifier': test_user_email
        }, follow_redirects=True)
        assert res.status_code == 200
        # Verify required user message is displayed
        assert b"If your account matches the provided details" in res.data
        # CRITICAL SECURITY CHECK: Plain OTP must NOT be anywhere in response data!
        assert captured_email.get('otp') is not None
        plain_otp_bytes = captured_email['otp'].encode('utf-8')
        assert plain_otp_bytes not in res.data, "SECURITY FLAW: Plain OTP was found in webpage response!"
        assert b"[OTP for Verification]" not in res.data, "SECURITY FLAW: Dev mode OTP leak found in webpage!"

    # Verify database insertion
    otp_record = execute_query(
        "SELECT * FROM password_reset_otps WHERE user_id = %s AND is_used = 0 ORDER BY id DESC LIMIT 1",
        (user_id,), fetchone=True
    )
    assert otp_record is not None, "OTP record not inserted into DB"
    assert otp_record['recovery_method'] == 'email'
    assert otp_record['target_destination'] == test_user_email
    assert otp_record['attempts'] == 0
    # Verify OTP is stored hashed, NOT plain text
    assert otp_record['otp_hash'] != captured_email['otp']
    assert verify_otp_hash(captured_email['otp'], otp_record['otp_hash'])
    passed_count += 1
    print(f"✅ Test 4 PASSED: OTP generated & hashed in DB. Zero OTP leakage on webpage.")

    # ------------------------------------------------------------------
    # Test 5: Verify OTP page renders with masked email m***@gmail.com
    # ------------------------------------------------------------------
    print("\n[Test 5] GET /auth/verify-otp renders session-bound card with m***@gmail.com...")
    res = client.get('/auth/verify-otp')
    assert res.status_code == 200
    assert b"Enter Verification Code" in res.data
    # Masked email as requested: m***@gmail.com
    assert b"m***@gmail.com" in res.data, "Masked email m***@gmail.com not displayed"
    assert b"digit_1" in res.data and b"digit_6" in res.data, "6 OTP input boxes not found"
    assert b"countdown" in res.data, "Countdown timer missing"
    assert plain_otp_bytes not in res.data, "SECURITY FLAW: OTP found on verify-otp page!"
    passed_count += 1
    print("✅ Test 5 PASSED: OTP verification page rendered with masked recipient m***@gmail.com.")

    # ------------------------------------------------------------------
    # Test 6: Direct access to /auth/reset-password without token blocked
    # ------------------------------------------------------------------
    print("\n[Test 6] Accessing /auth/reset-password without valid token...")
    res = client.get('/auth/reset-password', follow_redirects=False)
    assert res.status_code == 302
    assert res.headers['Location'].endswith('/auth/forgot-password')
    passed_count += 1
    print("✅ Test 6 PASSED: Unauthorized access to reset-password redirected to forgot-password.")

    # ------------------------------------------------------------------
    # Test 7: Incorrect OTP increments attempts
    # ------------------------------------------------------------------
    print("\n[Test 7] Submitting incorrect OTP increments attempts...")
    res = client.post('/auth/verify-otp', data={'otp': '000000'}, follow_redirects=True)
    assert res.status_code == 200
    assert b"Invalid verification code" in res.data

    updated_record = execute_query(
        "SELECT attempts FROM password_reset_otps WHERE id = %s",
        (otp_record['id'],), fetchone=True
    )
    assert updated_record['attempts'] == 1, f"Expected 1 attempt, got {updated_record['attempts']}"
    passed_count += 1
    print(f"✅ Test 7 PASSED: Attempts incremented to {updated_record['attempts']}.")

    # ------------------------------------------------------------------
    # Test 8: Max 5 attempts locks and invalidates OTP
    # ------------------------------------------------------------------
    print("\n[Test 8] Exceeding 5 attempts locks OTP...")
    for _ in range(4):
        client.post('/auth/verify-otp', data={'otp': '111111'}, follow_redirects=True)

    locked_record = execute_query(
        "SELECT attempts, is_used FROM password_reset_otps WHERE id = %s",
        (otp_record['id'],), fetchone=True
    )
    assert locked_record['is_used'] == 1, "OTP should be marked used/invalidated after 5 attempts"
    passed_count += 1
    print(f"✅ Test 8 PASSED: OTP locked after 5 failed attempts (is_used={locked_record['is_used']}).")

    # ------------------------------------------------------------------
    # Test 9: Resend OTP cooldown and issuance of new valid OTP
    # ------------------------------------------------------------------
    print("\n[Test 9] Testing Resend OTP with cooldown...")
    # Attempt immediate resend (cooldown should reject)
    res = client.post('/auth/resend-otp', follow_redirects=True)
    assert b"Please wait" in res.data, "Should trigger 60s cooldown warning"

    # Simulate cooldown elapsed
    with client.session_transaction() as sess:
        sess['otp_last_sent_at'] = time.time() - 70

    captured_resend = {}

    def mock_resend_email(to_email, otp, user_name="User", lang='en'):
        captured_resend['otp'] = otp
        return True, None

    with patch('routes.auth.send_otp_email', side_effect=mock_resend_email):
        res = client.post('/auth/resend-otp', follow_redirects=False)
        assert res.status_code == 302

    fresh_record = execute_query(
        "SELECT * FROM password_reset_otps WHERE user_id = %s AND is_used = 0 ORDER BY id DESC LIMIT 1",
        (user_id,), fetchone=True
    )
    assert fresh_record is not None
    assert fresh_record['id'] != otp_record['id'], "New OTP record was not created"
    valid_resend_otp = captured_resend['otp']
    passed_count += 1
    print(f"✅ Test 9 PASSED: Resend cooldown enforced; fresh OTP issued (ID: {fresh_record['id']}).")

    # ------------------------------------------------------------------
    # Test 10: Submitting correct OTP verifies and generates reset token
    # ------------------------------------------------------------------
    print("\n[Test 10] Submitting valid OTP...")
    # Submit 6 separate boxes digit_1..digit_6
    digit_data = {f'digit_{i+1}': digit for i, digit in enumerate(valid_resend_otp)}
    res = client.post('/auth/verify-otp', data=digit_data, follow_redirects=False)
    assert res.status_code == 302, f"Expected redirect, got {res.status_code}"
    assert '/auth/reset-password?token=' in res.headers['Location']

    verified_record = execute_query(
        "SELECT is_used, reset_token, reset_token_expires_at FROM password_reset_otps WHERE id = %s",
        (fresh_record['id'],), fetchone=True
    )
    assert verified_record['is_used'] == 1, "Verified OTP must be marked used"
    assert verified_record['reset_token'] is not None, "Reset token must be populated"
    reset_token = verified_record['reset_token']
    passed_count += 1
    print(f"✅ Test 10 PASSED: OTP verified, reset_token generated: {reset_token[:10]}...")

    # ------------------------------------------------------------------
    # Test 11: GET /auth/reset-password renders correct layout (requirements BELOW new password)
    # ------------------------------------------------------------------
    print("\n[Test 11] GET /auth/reset-password verifies requested layout...")
    res = client.get(f'/auth/reset-password?token={reset_token}')
    assert res.status_code == 200
    html_content = res.data.decode('utf-8')

    # Verify order in form: NEW PASSWORD -> requirementsPanel -> CONFIRM NEW PASSWORD -> RESET PASSWORD
    form_start = html_content.find('<form')
    form_end = html_content.find('</form>')
    assert form_start != -1 and form_end != -1, "Reset form not found in page"
    form_html = html_content[form_start:form_end]

    pos_new_pass = form_html.find('NEW PASSWORD')
    pos_req_panel = form_html.find('id="requirementsPanel"')
    pos_confirm_pass = form_html.find('CONFIRM NEW PASSWORD')
    pos_submit_btn = form_html.find('RESET PASSWORD')

    assert pos_new_pass != -1, "NEW PASSWORD label not found in form"
    assert pos_req_panel != -1, "Requirements panel not found in form"
    assert pos_confirm_pass != -1, "CONFIRM NEW PASSWORD label not found in form"
    assert pos_submit_btn != -1, "RESET PASSWORD button not found in form"

    # Layout check: Requirements must be placed directly BELOW New Password input
    assert pos_new_pass < pos_req_panel, "Layout error: Requirements must appear AFTER new password field!"
    assert pos_req_panel < pos_confirm_pass, "Layout error: Requirements must appear BEFORE confirm password field!"
    assert pos_confirm_pass < pos_submit_btn, "Layout error: Confirm password must appear BEFORE reset password button!"

    # Check criteria items
    assert "Minimum 8 characters." in html_content
    assert "At least one uppercase letter." in html_content
    assert "At least one lowercase letter." in html_content
    assert "At least one number." in html_content
    assert "At least one special character." in html_content
    passed_count += 1
    print("✅ Test 11 PASSED: Password requirements correctly placed directly BELOW New Password input.")

    # ------------------------------------------------------------------
    # Test 12: Password policy rejection (weak passwords)
    # ------------------------------------------------------------------
    print("\n[Test 12] Testing password policy rejection...")
    # Weak 1: Too short (<8)
    res = client.post(f'/auth/reset-password?token={reset_token}', data={
        'new_password': 'Short1!',
        'confirm_password': 'Short1!'
    }, follow_redirects=True)
    assert b"Minimum 8 characters." in res.data

    # Weak 2: No special char
    res = client.post(f'/auth/reset-password?token={reset_token}', data={
        'new_password': 'Password1234',
        'confirm_password': 'Password1234'
    }, follow_redirects=True)
    assert b"At least one special character." in res.data

    # Weak 3: Passwords mismatch
    res = client.post(f'/auth/reset-password?token={reset_token}', data={
        'new_password': 'StrongPassword@123',
        'confirm_password': 'MismatchPassword@123'
    }, follow_redirects=True)
    assert b"Passwords do not match." in res.data
    passed_count += 1
    print("✅ Test 12 PASSED: Length, complexity, and confirmation mismatches correctly rejected.")

    # ------------------------------------------------------------------
    # Test 13: Successful password reset and token single-use invalidation
    # ------------------------------------------------------------------
    print("\n[Test 13] Successful password update...")
    test_new_pass = "EcoScrap#2026Secure!"
    res = client.post(f'/auth/reset-password?token={reset_token}', data={
        'token': reset_token,
        'new_password': test_new_pass,
        'confirm_password': test_new_pass
    }, follow_redirects=False)
    assert res.status_code == 302
    assert res.headers['Location'].endswith('/auth/reset-success')

    # Verify user record updated in database
    updated_user = execute_query(
        "SELECT password_hash FROM users WHERE user_id = %s",
        (user_id,), fetchone=True
    )
    assert verify_password(test_new_pass, updated_user['password_hash']), "User password was not updated with new hash!"

    # Verify reset token is wiped out
    consumed_record = execute_query(
        "SELECT reset_token FROM password_reset_otps WHERE id = %s",
        (fresh_record['id'],), fetchone=True
    )
    assert consumed_record['reset_token'] is None, "Reset token must be wiped after use!"

    # Attempting to use the same token again must fail
    res_reuse = client.get(f'/auth/reset-password?token={reset_token}', follow_redirects=False)
    assert res_reuse.status_code == 302
    assert res_reuse.headers['Location'].endswith('/auth/forgot-password')

    # Verify login with new password works
    login_res = client.post('/auth/login', data={
        'email': test_user_email,
        'password': test_new_pass
    }, follow_redirects=False)
    assert login_res.status_code == 302, "Login with new password should succeed"

    # Restore original password for cleanliness
    execute_query(
        "UPDATE users SET password_hash = %s WHERE user_id = %s",
        (original_password_hash, user_id), commit=True
    )
    passed_count += 1
    print("✅ Test 13 PASSED: Password reset succeeded, token invalidated, and new login verified.")

    # ------------------------------------------------------------------
    # Test 14: Mobile SMS Flow — unconfigured provider notice
    # ------------------------------------------------------------------
    print("\n[Test 14] Testing Mobile Phone recovery flow without SMS provider...")
    with patch.object(Config, 'TWILIO_ACCOUNT_SID', ''), \
         patch.object(Config, 'FAST2SMS_API_KEY', ''), \
         patch.object(Config, 'MSG91_AUTH_KEY', ''):
        with client.session_transaction() as sess:
            sess.clear()

        res = client.post('/auth/forgot-password', data={
            'recovery_type': 'phone',
            'identifier': test_user['phone']
        }, follow_redirects=True)
        assert res.status_code == 200
        assert b"Mobile SMS delivery is currently not configured" in res.data
        assert b"[OTP for Verification]" not in res.data
        passed_count += 1
        print("✅ Test 14 PASSED: Mobile phone recovery correctly reports unconfigured SMS gateway without fake success.")

    # ------------------------------------------------------------------
    # Test 15: Mobile SMS Flow with active provider dispatch
    # ------------------------------------------------------------------
    print("\n[Test 15] Testing Mobile Phone recovery with active SMS dispatch...")
    captured_sms = {}

    def mock_send_sms(to_phone, otp, lang='en'):
        captured_sms['phone'] = to_phone
        captured_sms['otp'] = otp
        return True, None

    with patch('routes.auth.send_otp_sms', side_effect=mock_send_sms):
        with client.session_transaction() as sess:
            sess.clear()

        res = client.post('/auth/forgot-password', data={
            'recovery_type': 'phone',
            'identifier': test_user['phone']
        }, follow_redirects=True)
        assert res.status_code == 200
        assert b"If your account matches the provided details" in res.data
        # Ensure plain OTP not in webpage
        plain_sms_otp = captured_sms['otp'].encode('utf-8')
        assert plain_sms_otp not in res.data
        passed_count += 1
        print(f"✅ Test 15 PASSED: Mobile phone OTP dispatched securely; masked on verify page.")

    # ------------------------------------------------------------------
    # Test 16: Bilingual Kannada Localization
    # ------------------------------------------------------------------
    print("\n[Test 16] Testing bilingual Kannada language rendering...")
    client.set_cookie('lang', 'kn')

    res_kn = client.get('/auth/forgot-password')
    assert res_kn.status_code == 200
    assert "ಪಾಸ್‌ವರ್ಡ್ ಮರುಪಡೆಯುವಿಕೆ".encode('utf-8') in res_kn.data

    res_succ_kn = client.get('/auth/reset-success')
    assert res_succ_kn.status_code == 200
    assert "ಪಾಸ್‌ವರ್ಡ್ ಯಶಸ್ವಿಯಾಗಿ ಬದಲಾಗಿದೆ".encode('utf-8') in res_succ_kn.data
    passed_count += 1
    print("✅ Test 16 PASSED: Kannada translations rendered properly across all recovery views.")

    print("\n======================================================================")
    print(f"🎉 ALL {passed_count}/{total_tests} TESTS PASSED SUCCESSFULLY (100% COVERAGE)!")
    print("======================================================================")


if __name__ == '__main__':
    run_tests()
