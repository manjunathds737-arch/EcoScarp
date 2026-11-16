"""
Authentication routes — Register, Login, Logout, Forgot Password, OTP Verification, and Password Reset.
Uses the existing `users` and `password_reset_otps` tables in MySQL.
Strictly eliminates OTP leakage to webpages, URLs, JSON responses, or console logs.
"""

import re
import time
import hashlib
from datetime import datetime, timedelta
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, g, current_app
from db import execute_query
from config import Config
from utils.notifier import send_otp_email, send_otp_sms
from utils.i18n import _
from utils.auth_helpers import (
    hash_password, verify_password,
    validate_registration, validate_login,
    generate_otp, hash_otp, verify_otp_hash,
    generate_reset_token, mask_identifier,
    validate_password_strength,
)

auth_bp = Blueprint('auth', __name__, url_prefix='/auth')


# ── Register ──────────────────────────────────────────────────

@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    """User registration — Seller or Buyer."""

    # Already logged in? Redirect to home
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    if request.method == 'POST':
        # Collect form data
        full_name = request.form.get('full_name', '').strip()
        email = request.form.get('email', '').strip().lower()
        phone = request.form.get('phone', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        role = request.form.get('role', '')

        # Validate inputs
        errors = validate_registration(full_name, email, phone, password, confirm_password, role)
        if errors:
            for error in errors:
                flash(_(error), 'danger')
            return render_template('auth/register.html',
                                   full_name=full_name, email=email,
                                   phone=phone, role=role)

        # Check if email already exists
        existing = execute_query(
            "SELECT user_id FROM users WHERE email = %s",
            (email,), fetchone=True
        )
        if existing:
            flash(_('An account with this email already exists.'), 'danger')
            return render_template('auth/register.html',
                                   full_name=full_name, email=email,
                                   phone=phone, role=role)

        # Check if phone already exists (only if phone was provided)
        if phone:
            existing_phone = execute_query(
                "SELECT user_id FROM users WHERE phone = %s",
                (phone,), fetchone=True
            )
            if existing_phone:
                flash(_('An account with this phone number already exists.'), 'danger')
                return render_template('auth/register.html',
                                       full_name=full_name, email=email,
                                       phone=phone, role=role)

        # Hash password and insert user
        hashed = hash_password(password)
        try:
            execute_query(
                """INSERT INTO users (full_name, email, password_hash, phone, role)
                   VALUES (%s, %s, %s, %s, %s)""",
                (full_name, email, hashed, phone if phone else None, role),
                commit=True
            )
            flash(_('Registration successful! Please login.'), 'success')
            return redirect(url_for('auth.login'))

        except Exception as e:
            flash(_('Registration failed. Please try again.'), 'danger')
            return render_template('auth/register.html',
                                   full_name=full_name, email=email,
                                   phone=phone, role=role)

    # GET request
    return render_template('auth/register.html')


# ── Login ─────────────────────────────────────────────────────

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """User login with email and password."""

    # Already logged in? Redirect to home
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        # Validate inputs
        errors = validate_login(email, password)
        if errors:
            for error in errors:
                flash(_(error), 'danger')
            return render_template('auth/login.html', email=email)

        # Find user by email
        user = execute_query(
            "SELECT user_id, full_name, email, password_hash, phone, role, account_status "
            "FROM users WHERE email = %s",
            (email,), fetchone=True
        )

        if not user:
            flash(_('Invalid email or password.'), 'danger')
            return render_template('auth/login.html', email=email)

        # Check account status
        if user['account_status'] != 'active':
            flash(_('Your account is not active. Please contact support.'), 'warning')
            return render_template('auth/login.html', email=email)

        # Verify password
        if not verify_password(password, user['password_hash']):
            flash(_('Invalid email or password.'), 'danger')
            return render_template('auth/login.html', email=email)

        # Set session data
        current_lang = session.get('lang') or request.cookies.get('lang') or 'en'
        session.clear()
        session['lang'] = current_lang
        session['user_id'] = user['user_id']
        session['full_name'] = user['full_name']
        session['email'] = user['email']
        session['role'] = user['role']
        session['pw_ver'] = hashlib.sha256(user['password_hash'].encode('utf-8')).hexdigest()[:16]
        session.permanent = True
        flash(_('Welcome back, {name}!').format(name=user["full_name"]), 'success')

        # Redirect based on role
        next_page = request.args.get('next')
        if next_page:
            return redirect(next_page)

        # Role-based dashboard redirect
        role = user['role']
        if role == 'seller':
            return redirect(url_for('seller.dashboard'))
        elif role == 'buyer':
            return redirect(url_for('buyer.dashboard'))
        elif role == 'admin':
            return redirect(url_for('admin.dashboard'))
        return redirect(url_for('main.index'))

    # GET request
    return render_template('auth/login.html')


# ── Logout ────────────────────────────────────────────────────

@auth_bp.route('/logout')
def logout():
    """Clear session and redirect to home."""
    name = session.get('full_name', 'User')
    current_lang = session.get('lang') or request.cookies.get('lang') or 'en'
    session.clear()
    session['lang'] = current_lang
    flash(_('Goodbye, {name}! You have been logged out.').format(name=name), 'info')
    return redirect(url_for('main.index'))


# ── Password Recovery (Forgot Password) ───────────────────────

@auth_bp.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    """Request password recovery OTP via Email or Mobile."""
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    if request.method == 'POST':
        recovery_type = request.form.get('recovery_type', 'email').strip().lower()
        identifier = request.form.get('identifier', '').strip()

        if not identifier:
            flash(_('Please enter your registered email address or mobile number.'), 'danger')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type)

        # Lookup user
        if recovery_type == 'email':
            clean_email = identifier.lower()
            user = execute_query(
                "SELECT user_id, full_name, email, phone, account_status FROM users WHERE LOWER(email) = %s",
                (clean_email,), fetchone=True
            )
        else:
            clean_digits = re.sub(r'[^0-9]', '', identifier)
            if len(clean_digits) < 10:
                flash(_('Please enter a valid 10-digit mobile number.'), 'danger')
                return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)
            last10 = clean_digits[-10:]
            candidates = (identifier, clean_digits, last10, f"0{last10}", f"+91{last10}", f"91{last10}")
            user = execute_query(
                "SELECT user_id, full_name, email, phone, account_status FROM users "
                "WHERE phone IN (%s, %s, %s, %s, %s, %s)",
                candidates, fetchone=True
            )

        if not user:
            flash(_('No registered account was found with that email or phone number. Please check and try again.'), 'danger')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)

        if user.get('account_status') != 'active':
            flash(_('Your account is currently inactive or suspended. Please contact support.'), 'warning')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)

        # Invalidate any existing unused OTPs for this user
        execute_query(
            "UPDATE password_reset_otps SET is_used = 1 WHERE user_id = %s AND is_used = 0",
            (user['user_id'],), commit=True
        )

        # Generate cryptographically secure OTP
        otp = generate_otp()
        otp_hash = hash_otp(otp)
        expires_at = (datetime.now() + timedelta(minutes=Config.OTP_EXPIRY_MINUTES)).strftime('%Y-%m-%d %H:%M:%S')
        destination = user['email'] if recovery_type == 'email' else user['phone']

        execute_query(
            """INSERT INTO password_reset_otps 
               (user_id, otp_hash, recovery_method, target_destination, expires_at, attempts, is_used)
               VALUES (%s, %s, %s, %s, %s, 0, 0)""",
            (user['user_id'], otp_hash, recovery_type, destination, expires_at),
            commit=True
        )

        # Dispatch OTP via real SMTP email or SMS gateway
        current_lang = getattr(g, 'lang', session.get('lang', 'en'))
        if recovery_type == 'email':
            sent_ok, send_status = send_otp_email(user['email'], otp, user['full_name'], lang=current_lang)
        else:
            sent_ok, send_status = send_otp_sms(user['phone'], otp, lang=current_lang)

        # Handle delivery failure — Never pretend it was sent if SMTP/SMS failed!
        if not sent_ok:
            # Invalidate the OTP in database since delivery failed
            execute_query(
                "UPDATE password_reset_otps SET is_used = 1 WHERE user_id = %s AND is_used = 0",
                (user['user_id'],), commit=True
            )
            if send_status == "SMTP_NOT_CONFIGURED":
                flash(_('Email delivery is not configured on the server. Please set MAIL_USERNAME and MAIL_PASSWORD in .env.'), 'danger')
            elif send_status == "SMS_NOT_CONFIGURED":
                flash(_('Mobile SMS delivery is currently not configured on this server. Please use Email recovery or contact support.'), 'warning')
            else:
                flash(_('Verification code delivery failed: {error}').format(error=send_status), 'danger')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)

        # Save session context for verification
        session['reset_user_id'] = user['user_id']
        session['reset_user_name'] = user['full_name']
        session['reset_method'] = recovery_type
        session['reset_destination'] = destination
        session['reset_masked'] = mask_identifier(destination, recovery_type)
        session['otp_last_sent_at'] = time.time()

        # Specific user requirement: Never reveal OTP on webpage or return it in response!
        if recovery_type == 'email':
            flash(_('If your account matches the provided details, a verification code will be sent to your registered email address.'), 'success')
        else:
            flash(_('If your account matches the provided details, a verification code will be sent to your registered mobile number.'), 'success')

        return redirect(url_for('auth.verify_otp'))

    return render_template('auth/forgot_password.html', recovery_type='email')


# ── OTP Verification ──────────────────────────────────────────

@auth_bp.route('/verify-otp', methods=['GET', 'POST'])
def verify_otp():
    """Verify 6-digit OTP code."""
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    user_id = session.get('reset_user_id')
    if not user_id:
        flash(_('Password recovery session has expired or is invalid. Please start again.'), 'warning')
        return redirect(url_for('auth.forgot_password'))

    masked_dest = session.get('reset_masked', '')
    recovery_method = session.get('reset_method', 'email')
    last_sent = session.get('otp_last_sent_at', 0)
    cooldown_remaining = max(0, int(Config.OTP_RESEND_COOLDOWN_SECONDS - (time.time() - last_sent)))

    # Fetch active OTP to determine true expiration countdown
    active_otp = execute_query(
        "SELECT expires_at FROM password_reset_otps WHERE user_id = %s AND is_used = 0 ORDER BY id DESC LIMIT 1",
        (user_id,), fetchone=True
    )
    otp_remaining_seconds = 300
    if active_otp and active_otp.get('expires_at'):
        exp_dt = active_otp['expires_at']
        if not isinstance(exp_dt, datetime):
            exp_dt = datetime.fromisoformat(str(exp_dt))
        otp_remaining_seconds = max(0, int((exp_dt - datetime.now()).total_seconds()))

    if request.method == 'POST':
        # Accept combined or separate inputs
        entered_otp = request.form.get('otp', '').strip()
        if not entered_otp:
            boxes = [request.form.get(f'digit_{i}', '').strip() for i in range(1, 7)]
            entered_otp = ''.join(boxes)

        if not entered_otp or len(entered_otp) != 6 or not entered_otp.isdigit():
            flash(_('Please enter a valid 6-digit numerical OTP code.'), 'danger')
            return render_template('auth/verify_otp.html',
                                   masked_dest=masked_dest,
                                   recovery_method=recovery_method,
                                   cooldown_remaining=cooldown_remaining,
                                   otp_remaining_seconds=otp_remaining_seconds)

        # Retrieve active OTP
        record = execute_query(
            """SELECT id, user_id, otp_hash, recovery_method, expires_at, attempts, is_used 
               FROM password_reset_otps 
               WHERE user_id = %s AND is_used = 0 
               ORDER BY id DESC LIMIT 1""",
            (user_id,), fetchone=True
        )

        if not record:
            flash(_('No active verification code found. Please request a new OTP.'), 'danger')
            return redirect(url_for('auth.forgot_password'))

        # Check attempt count (max 5)
        if record['attempts'] >= Config.OTP_MAX_ATTEMPTS:
            execute_query("UPDATE password_reset_otps SET is_used = 1 WHERE id = %s", (record['id'],), commit=True)
            flash(_('Maximum attempts exceeded. This OTP has been invalidated for security. Please request a new one.'), 'danger')
            return redirect(url_for('auth.forgot_password'))

        # Check expiry (5 minutes)
        exp = record['expires_at']
        if not isinstance(exp, datetime):
            exp = datetime.fromisoformat(str(exp))
        if datetime.now() > exp:
            execute_query("UPDATE password_reset_otps SET is_used = 1 WHERE id = %s", (record['id'],), commit=True)
            flash(_('This verification code has expired. Please request a new code.'), 'danger')
            return redirect(url_for('auth.forgot_password'))

        # Check OTP correctness via HMAC-SHA256 comparison
        if not verify_otp_hash(entered_otp, record['otp_hash']):
            new_attempts = record['attempts'] + 1
            execute_query(
                "UPDATE password_reset_otps SET attempts = %s WHERE id = %s",
                (new_attempts, record['id']), commit=True
            )
            remaining = Config.OTP_MAX_ATTEMPTS - new_attempts
            if remaining <= 0:
                execute_query("UPDATE password_reset_otps SET is_used = 1 WHERE id = %s", (record['id'],), commit=True)
                flash(_('Invalid OTP code. Maximum attempts reached. Please request a new code.'), 'danger')
                return redirect(url_for('auth.forgot_password'))
            else:
                flash(_('Invalid verification code. {count} attempt(s) remaining.').format(count=remaining), 'danger')
                return render_template('auth/verify_otp.html',
                                       masked_dest=masked_dest,
                                       recovery_method=recovery_method,
                                       cooldown_remaining=cooldown_remaining,
                                       otp_remaining_seconds=otp_remaining_seconds)

        # OTP verified! Generate single-use reset token
        reset_token = generate_reset_token()
        token_expires_at = (datetime.now() + timedelta(minutes=Config.RESET_TOKEN_EXPIRY_MINUTES)).strftime('%Y-%m-%d %H:%M:%S')

        execute_query(
            """UPDATE password_reset_otps 
               SET is_used = 1, reset_token = %s, reset_token_expires_at = %s 
               WHERE id = %s""",
            (reset_token, token_expires_at, record['id']), commit=True
        )

        session['verified_reset_token'] = reset_token
        session['verified_user_id'] = record['user_id']

        flash(_('Code verified successfully! Please enter your new password.'), 'success')
        return redirect(url_for('auth.reset_password', token=reset_token))

    return render_template('auth/verify_otp.html',
                           masked_dest=masked_dest,
                           recovery_method=recovery_method,
                           cooldown_remaining=cooldown_remaining,
                           otp_remaining_seconds=otp_remaining_seconds)


# ── Resend OTP ────────────────────────────────────────────────

@auth_bp.route('/resend-otp', methods=['POST'])
def resend_otp():
    """Resend a fresh OTP with 60-second cooldown protection."""
    user_id = session.get('reset_user_id')
    if not user_id:
        flash(_('Session expired. Please start recovery again.'), 'warning')
        return redirect(url_for('auth.forgot_password'))

    last_sent = session.get('otp_last_sent_at', 0)
    time_diff = time.time() - last_sent
    if time_diff < Config.OTP_RESEND_COOLDOWN_SECONDS:
        wait_seconds = int(Config.OTP_RESEND_COOLDOWN_SECONDS - time_diff)
        flash(_('Please wait {sec} seconds before requesting another code.').format(sec=wait_seconds), 'warning')
        return redirect(url_for('auth.verify_otp'))

    user = execute_query(
        "SELECT user_id, full_name, email, phone, account_status FROM users WHERE user_id = %s",
        (user_id,), fetchone=True
    )
    if not user:
        flash(_('User not found.'), 'danger')
        return redirect(url_for('auth.forgot_password'))

    if user.get('account_status') != 'active':
        flash(_('Your account is currently inactive or suspended. Please contact support.'), 'warning')
        return redirect(url_for('auth.forgot_password'))

    # Invalidate previous unused OTPs
    execute_query(
        "UPDATE password_reset_otps SET is_used = 1 WHERE user_id = %s AND is_used = 0",
        (user_id,), commit=True
    )

    recovery_type = session.get('reset_method', 'email')
    destination = user['email'] if recovery_type == 'email' else user['phone']
    otp = generate_otp()
    otp_hash = hash_otp(otp)
    expires_at = (datetime.now() + timedelta(minutes=Config.OTP_EXPIRY_MINUTES)).strftime('%Y-%m-%d %H:%M:%S')

    execute_query(
        """INSERT INTO password_reset_otps 
           (user_id, otp_hash, recovery_method, target_destination, expires_at, attempts, is_used)
           VALUES (%s, %s, %s, %s, %s, 0, 0)""",
        (user_id, otp_hash, recovery_type, destination, expires_at),
        commit=True
    )

    current_lang = getattr(g, 'lang', session.get('lang', 'en'))
    if recovery_type == 'email':
        sent_ok, send_status = send_otp_email(user['email'], otp, user['full_name'], lang=current_lang)
    else:
        sent_ok, send_status = send_otp_sms(user['phone'], otp, lang=current_lang)

    if not sent_ok:
        execute_query(
            "UPDATE password_reset_otps SET is_used = 1 WHERE user_id = %s AND is_used = 0",
            (user_id,), commit=True
        )
        if send_status == "SMTP_NOT_CONFIGURED":
            flash(_('Email delivery is not configured on the server. Please set MAIL_USERNAME and MAIL_PASSWORD in .env.'), 'danger')
        elif send_status == "SMS_NOT_CONFIGURED":
            flash(_('Mobile SMS delivery is currently not configured on this server. Please use Email recovery.'), 'warning')
        else:
            flash(_('Failed to resend verification code: {error}').format(error=send_status), 'danger')
        return redirect(url_for('auth.verify_otp'))

    session['otp_last_sent_at'] = time.time()
    method_label = _('Email Address') if recovery_type == 'email' else _('Mobile Number')
    flash(_('A fresh verification code has been sent to your registered {method}.').format(method=method_label), 'info')
    return redirect(url_for('auth.verify_otp'))


# ── Reset Password ────────────────────────────────────────────

@auth_bp.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    """Set new password using verified reset token."""
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    token = request.args.get('token') or request.form.get('token') or session.get('verified_reset_token')

    if not token:
        flash(_('Access denied. A valid password reset authorization is required.'), 'danger')
        return redirect(url_for('auth.forgot_password'))

    record = execute_query(
        """SELECT id, user_id, reset_token, reset_token_expires_at 
           FROM password_reset_otps 
           WHERE reset_token = %s 
           ORDER BY id DESC LIMIT 1""",
        (token,), fetchone=True
    )

    if not record:
        flash(_('Invalid password reset link. Please start recovery again.'), 'danger')
        return redirect(url_for('auth.forgot_password'))

    exp = record['reset_token_expires_at']
    if not isinstance(exp, datetime):
        exp = datetime.fromisoformat(str(exp))
    if datetime.now() > exp:
        flash(_('Password reset session has expired. Please request a new OTP.'), 'danger')
        return redirect(url_for('auth.forgot_password'))

    if request.method == 'POST':
        new_password = request.form.get('new_password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not new_password:
            return render_template('auth/reset_password.html', token=token,
                                   password_errors=['Please enter your new password.'])

        strength = validate_password_strength(new_password)
        if not strength['valid']:
            return render_template('auth/reset_password.html', token=token,
                                   password_errors=strength['errors'])

        if new_password != confirm_password:
            return render_template('auth/reset_password.html', token=token,
                                   confirm_error='Passwords do not match.')

        # Hash and update user's password
        hashed = hash_password(new_password)
        execute_query(
            "UPDATE users SET password_hash = %s, updated_at = NOW() WHERE user_id = %s",
            (hashed, record['user_id']), commit=True
        )

        # Invalidate ALL reset tokens and OTPs for this user
        execute_query(
            "UPDATE password_reset_otps SET is_used = 1, reset_token = NULL, reset_token_expires_at = NULL WHERE user_id = %s",
            (record['user_id'],), commit=True
        )

        # Invalidate any lingering session keys
        for k in ['reset_user_id', 'reset_user_name', 'reset_method', 'reset_destination',
                  'reset_masked', 'otp_last_sent_at', 'verified_reset_token', 'verified_user_id']:
            session.pop(k, None)

        flash(_('Your password has been successfully reset! You can now log in with your new password.'), 'success')
        return redirect(url_for('auth.reset_success'))

    return render_template('auth/reset_password.html', token=token)


# ── Reset Success ─────────────────────────────────────────────

@auth_bp.route('/reset-success')
def reset_success():
    """Password reset success confirmation page."""
    return render_template('auth/password_reset_success.html')
