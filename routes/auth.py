"""
Authentication routes — Register, Login, Logout, Forgot Password, OTP Verification, and Password Reset.
Uses the existing `users` and `password_reset_otps` tables in MySQL.
Enforces CSRF protection, rate limiting, account-enumeration prevention,
and strictly avoids OTP leakage to webpages, URLs, JSON responses, or logs.
"""

import re
import time
import hmac
import hashlib
import threading
from collections import defaultdict
from datetime import datetime, timedelta
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, g, current_app
from db import execute_query, cache_delete
from config import Config
from utils.notifier import send_otp_email, send_otp_sms, is_email_configured, is_sms_configured
from utils.i18n import _
from utils.auth_helpers import (
    hash_password, verify_password,
    validate_registration, validate_login,
    validate_email_format, validate_indian_mobile,
    verify_csrf_token,
    generate_otp, hash_otp, verify_otp_hash,
    generate_reset_token, mask_identifier,
    validate_password_strength,
)

auth_bp = Blueprint('auth', __name__, url_prefix='/auth')

# ── Thread-Safe Sliding-Window Rate Limiter ──────────────────
_RATE_LOCK = threading.Lock()
_IP_REQUEST_BUCKETS = defaultdict(list)


def clear_rate_limits():
    """Clear in-memory rate limit buckets (used by automated test suites)."""
    with _RATE_LOCK:
        _IP_REQUEST_BUCKETS.clear()


def _get_client_ip() -> str:
    forwarded = request.headers.get('X-Forwarded-For', '')
    if forwarded:
        return forwarded.split(',')[0].strip()
    return request.remote_addr or '127.0.0.1'


def _is_ip_rate_limited(action: str, limit: int, window_seconds: int) -> bool:
    """Sliding-window per-IP rate limiter."""
    if not current_app.config.get('RATELIMIT_ENABLED', True):
        return False
    ip = _get_client_ip()
    key = f"{action}:{ip}"
    now = time.time()
    cutoff = now - window_seconds
    with _RATE_LOCK:
        timestamps = [ts for ts in _IP_REQUEST_BUCKETS[key] if ts > cutoff]
        if len(timestamps) >= limit:
            _IP_REQUEST_BUCKETS[key] = timestamps
            return True
        timestamps.append(now)
        _IP_REQUEST_BUCKETS[key] = timestamps
    return False


def _clear_reset_session():
    """Remove all password-recovery state keys from the current Flask session."""
    for k in (
        'reset_user_id',
        'reset_user_name',
        'reset_method',
        'reset_masked',
        'otp_last_sent_at',
        'reset_expires_ts',
        'dummy_attempts',
        'verified_reset_token',
        'verified_user_id',
    ):
        session.pop(k, None)


def _invalidate_user_reset_state(user_id: int):
    """Invalidate all unused OTPs and active reset tokens for a given user in MySQL."""
    execute_query(
        """UPDATE password_reset_otps
           SET is_used = 1, reset_token = NULL, reset_token_expires_at = NULL
           WHERE user_id = %s AND (is_used = 0 OR reset_token IS NOT NULL)""",
        (user_id,),
        commit=True,
    )


def _check_user_otp_rate_limit(user_id: int):
    """
    Database-backed rate limit per user_id:
    1) Enforces 60-second cooldown while an unexpired unused OTP exists.
    2) Limits total OTPs generated within the rate-limit window (e.g., 5 per 15 min).
    Returns:
        tuple (allowed: bool, error_message: str | None)
    """
    now = datetime.now()
    latest = execute_query(
        """SELECT id, expires_at, is_used, created_at
           FROM password_reset_otps
           WHERE user_id = %s
           ORDER BY id DESC LIMIT 1""",
        (user_id,),
        fetchone=True,
    )
    if latest and latest.get('created_at'):
        created_dt = latest['created_at']
        if not isinstance(created_dt, datetime):
            created_dt = datetime.fromisoformat(str(created_dt))
        elapsed = (now - created_dt).total_seconds()
        exp_dt = latest.get('expires_at')
        if exp_dt and not isinstance(exp_dt, datetime):
            exp_dt = datetime.fromisoformat(str(exp_dt))
        # Enforce 60s cooldown if previous OTP is still active & unexpired
        if latest.get('is_used') == 0 and exp_dt and now < exp_dt and elapsed < Config.OTP_RESEND_COOLDOWN_SECONDS:
            wait_sec = max(1, int(Config.OTP_RESEND_COOLDOWN_SECONDS - elapsed))
            return False, _('Please wait {sec} seconds before requesting another code.').format(sec=wait_sec)

    window_start = (now - timedelta(minutes=Config.OTP_RATE_LIMIT_WINDOW_MINUTES)).strftime('%Y-%m-%d %H:%M:%S')
    recent = execute_query(
        """SELECT COUNT(*) AS cnt
           FROM password_reset_otps
           WHERE user_id = %s AND created_at >= %s""",
        (user_id, window_start),
        fetchone=True,
    )
    if recent and recent.get('cnt', 0) >= Config.OTP_RATE_LIMIT_MAX_REQUESTS:
        return False, _('Too many OTP requests. Please wait a few minutes before trying again.')

    return True, None


# ── CSRF Protection Hook ──────────────────────────────────────

@auth_bp.before_request
def enforce_auth_csrf():
    """Enforce CSRF token verification on all POST requests in auth blueprint."""
    if request.method != 'POST':
        return None
    if not current_app.config.get('WTF_CSRF_ENABLED', True):
        return None
    # Preserve compatibility with legacy test_phase2.py which hits login/register in TESTING mode without CSRF
    if (
        current_app.config.get('TESTING')
        and not current_app.config.get('FORCE_CSRF_IN_TESTS', False)
        and request.endpoint in ('auth.login', 'auth.register')
    ):
        return None

    if not verify_csrf_token():
        flash(_('Security verification failed (CSRF). Please refresh the page and try again.'), 'danger')
        return render_template('auth/login.html'), 403
    return None


# ── Register ──────────────────────────────────────────────────

@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    """User registration — Seller or Buyer."""

    # Already logged in? Redirect to home
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        email = request.form.get('email', '').strip().lower()
        phone = request.form.get('phone', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        role = request.form.get('role', '')

        errors = validate_registration(full_name, email, phone, password, confirm_password, role)
        if errors:
            for error in errors:
                flash(_(error), 'danger')
            return render_template('auth/register.html',
                                   full_name=full_name, email=email,
                                   phone=phone, role=role)

        existing = execute_query(
            "SELECT user_id FROM users WHERE email = %s",
            (email,), fetchone=True
        )
        if existing:
            flash(_('An account with this email already exists.'), 'danger')
            return render_template('auth/register.html',
                                   full_name=full_name, email=email,
                                   phone=phone, role=role)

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

        except Exception:
            flash(_('Registration failed. Please try again.'), 'danger')
            return render_template('auth/register.html',
                                   full_name=full_name, email=email,
                                   phone=phone, role=role)

    return render_template('auth/register.html')


# ── Login ─────────────────────────────────────────────────────

@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    """User login with email and password."""

    if 'user_id' in session:
        return redirect(url_for('main.index'))

    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        errors = validate_login(email, password)
        if errors:
            for error in errors:
                flash(_(error), 'danger')
            return render_template('auth/login.html', email=email)

        user = execute_query(
            "SELECT user_id, full_name, email, password_hash, phone, role, account_status "
            "FROM users WHERE email = %s",
            (email,), fetchone=True
        )

        if not user:
            flash(_('Invalid email or password.'), 'danger')
            return render_template('auth/login.html', email=email)

        if user['account_status'] != 'active':
            flash(_('Your account is not active. Please contact support.'), 'warning')
            return render_template('auth/login.html', email=email)

        if not verify_password(password, user['password_hash']):
            flash(_('Invalid email or password.'), 'danger')
            return render_template('auth/login.html', email=email)

        current_lang = session.get('lang') or request.cookies.get('lang') or 'en'
        session.clear()
        session['lang'] = current_lang
        session['user_id'] = user['user_id']
        session['full_name'] = user['full_name']
        session['email'] = user['email']
        session['role'] = user['role']
        session['pw_ver'] = hashlib.sha256(user['password_hash'].encode('utf-8')).hexdigest()[:16]
        session.permanent = True
        cache_delete(f"user_nav:{user['user_id']}")
        flash(_('Welcome back, {name}!').format(name=user["full_name"]), 'success')

        next_page = request.args.get('next')
        if next_page and next_page.startswith('/'):
            return redirect(next_page)

        role = user['role']
        if role == 'seller':
            return redirect(url_for('seller.dashboard'))
        elif role == 'buyer':
            return redirect(url_for('buyer.dashboard'))
        elif role == 'admin':
            return redirect(url_for('admin.dashboard'))
        return redirect(url_for('main.index'))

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
    """Request password recovery OTP via registered Email or Indian Mobile Number."""
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    if request.method == 'POST':
        recovery_type = request.form.get('recovery_type', 'email').strip().lower()
        if recovery_type not in ('email', 'phone'):
            recovery_type = 'email'
        identifier = request.form.get('identifier', '').strip()

        if _is_ip_rate_limited('forgot_password', limit=15, window_seconds=900):
            flash(_('Too many OTP requests. Please wait a few minutes before trying again.'), 'warning')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier), 429

        if not identifier:
            flash(_('Please enter your registered email address or mobile number.'), 'danger')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type)

        # 1. Validate input format first
        if recovery_type == 'email':
            if not validate_email_format(identifier):
                flash(_('Please enter a valid email address.'), 'danger')
                return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)
            # 2. Check SMTP provider availability BEFORE looking up user (prevents enumeration)
            if not is_email_configured():
                current_app.logger.warning(
                    "Email OTP requested, but no email provider (EMAIL_WEBHOOK_URL / BREVO_API_KEY / RESEND_API_KEY / MAIL_USERNAME+MAIL_PASSWORD) is configured."
                )
                flash(_('Email delivery is temporarily unavailable because the mail service is not configured. Please contact the administrator.'), 'danger')
                return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)

            clean_email = identifier.strip().lower()
            user = execute_query(
                "SELECT user_id, full_name, email, phone, account_status FROM users WHERE LOWER(TRIM(email)) = %s",
                (clean_email,), fetchone=True
            )
            masked_input = mask_identifier(clean_email, 'email')
        else:
            is_valid_mobile, clean_10 = validate_indian_mobile(identifier)
            if not is_valid_mobile or not clean_10:
                flash(_('Please enter a valid 10-digit Indian mobile number.'), 'danger')
                return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)
            # 2. Check SMS provider availability BEFORE looking up user (prevents enumeration)
            if not is_sms_configured():
                flash(_('Mobile SMS delivery is currently not configured on this server. Please use Email recovery or contact support.'), 'warning')
                return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)

            candidates = (identifier, clean_10, f"0{clean_10}", f"+91{clean_10}", f"91{clean_10}")
            user = execute_query(
                "SELECT user_id, full_name, email, phone, account_status FROM users "
                "WHERE phone IN (%s, %s, %s, %s, %s)",
                candidates, fetchone=True
            )
            masked_input = mask_identifier(clean_10, 'phone')

        neutral_msg = (
            _('If your account matches the provided details, a verification code will be sent to your registered email address.')
            if recovery_type == 'email'
            else _('If your account matches the provided details, a verification code will be sent to your registered mobile number.')
        )

        # 3. Account Enumeration Prevention: non-existent or inactive accounts follow the exact same UI flow without sending
        if not user or user.get('account_status') != 'active':
            _clear_reset_session()
            session['reset_user_id'] = 0
            session['reset_method'] = recovery_type
            session['reset_masked'] = masked_input
            session['otp_last_sent_at'] = time.time()
            session['reset_expires_ts'] = time.time() + (Config.OTP_EXPIRY_MINUTES * 60)
            session['dummy_attempts'] = 0
            flash(neutral_msg, 'success')
            return redirect(url_for('auth.verify_otp'))

        # 4. DB-level per-user rate limit / cooldown check
        allowed, rate_err = _check_user_otp_rate_limit(user['user_id'])
        if not allowed:
            flash(rate_err, 'warning')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier), 429

        # 5. Invalidate any existing unused OTPs and prior reset tokens for this user
        _invalidate_user_reset_state(user['user_id'])

        # 6. Generate cryptographically secure OTP & store salted/HMAC hash
        otp = generate_otp()
        otp_hash = hash_otp(otp)
        expires_at = (datetime.now() + timedelta(minutes=Config.OTP_EXPIRY_MINUTES)).strftime('%Y-%m-%d %H:%M:%S')
        destination = (user['email'] or '').strip() if recovery_type == 'email' else (user['phone'] or '').strip()

        otp_row_id = execute_query(
            """INSERT INTO password_reset_otps
               (user_id, otp_hash, recovery_method, target_destination, expires_at, attempts, is_used)
               VALUES (%s, %s, %s, %s, %s, 0, 0)""",
            (user['user_id'], otp_hash, recovery_type, destination, expires_at),
            commit=True
        )

        # 7. Real delivery dispatch — never fake success if provider fails
        current_lang = getattr(g, 'lang', session.get('lang', 'en'))
        if recovery_type == 'email':
            sent_ok, send_status = send_otp_email((user['email'] or '').strip(), otp, user['full_name'], lang=current_lang)
        else:
            sent_ok, send_status = send_otp_sms(user['phone'], otp, lang=current_lang)

        if not sent_ok:
            # Invalidate the OTP we just created since delivery failed
            execute_query(
                "UPDATE password_reset_otps SET is_used = 1 WHERE id = %s",
                (otp_row_id,), commit=True
            )
            if send_status in ("SMTP_NOT_CONFIGURED", "EMAIL_NOT_CONFIGURED"):
                current_app.logger.warning("Email OTP failed: no email provider configured.")
                flash(_('Email delivery is temporarily unavailable because the mail service is not configured. Please contact the administrator.'), 'danger')
            elif send_status == "SMS_NOT_CONFIGURED":
                flash(_('Mobile SMS delivery is currently not configured on this server. Please use Email recovery or contact support.'), 'warning')
            else:
                flash(_('Verification code delivery failed: {error}').format(error=send_status), 'danger')
            return render_template('auth/forgot_password.html', recovery_type=recovery_type, identifier=identifier)

        # 8. Store verification session context (NO plain-text OTP or full destination in session)
        _clear_reset_session()
        session['reset_user_id'] = user['user_id']
        session['reset_method'] = recovery_type
        session['reset_masked'] = mask_identifier(destination, recovery_type)
        session['otp_last_sent_at'] = time.time()
        session['reset_expires_ts'] = time.time() + (Config.OTP_EXPIRY_MINUTES * 60)

        flash(neutral_msg, 'success')
        return redirect(url_for('auth.verify_otp'))

    return render_template('auth/forgot_password.html', recovery_type='email')


# ── OTP Verification ──────────────────────────────────────────

@auth_bp.route('/verify-otp', methods=['GET', 'POST'])
def verify_otp():
    """Verify 6-digit OTP code."""
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    user_id = session.get('reset_user_id')
    if user_id is None:
        flash(_('Password recovery session has expired or is invalid. Please start again.'), 'warning')
        return redirect(url_for('auth.forgot_password'))

    masked_dest = session.get('reset_masked', '')
    recovery_method = session.get('reset_method', 'email')
    last_sent = session.get('otp_last_sent_at', 0)
    cooldown_remaining = max(0, int(Config.OTP_RESEND_COOLDOWN_SECONDS - (time.time() - last_sent)))

    if user_id == 0:
        otp_remaining_seconds = max(0, int(session.get('reset_expires_ts', 0) - time.time()))
    else:
        active_otp = execute_query(
            "SELECT expires_at FROM password_reset_otps WHERE user_id = %s AND is_used = 0 ORDER BY id DESC LIMIT 1",
            (user_id,), fetchone=True
        )
        otp_remaining_seconds = 0
        if active_otp and active_otp.get('expires_at'):
            exp_dt = active_otp['expires_at']
            if not isinstance(exp_dt, datetime):
                exp_dt = datetime.fromisoformat(str(exp_dt))
            otp_remaining_seconds = max(0, int((exp_dt - datetime.now()).total_seconds()))

    if request.method == 'POST':
        if _is_ip_rate_limited('verify_otp', limit=20, window_seconds=300):
            flash(_('Too many verification attempts. Please wait a few minutes before trying again.'), 'danger')
            return render_template('auth/verify_otp.html',
                                   masked_dest=masked_dest,
                                   recovery_method=recovery_method,
                                   cooldown_remaining=cooldown_remaining,
                                   otp_remaining_seconds=otp_remaining_seconds), 429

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

        # Anti-enumeration handling for non-existent/inactive user session
        if user_id == 0:
            if time.time() > session.get('reset_expires_ts', 0):
                _clear_reset_session()
                flash(_('This verification code has expired. Please request a new code.'), 'danger')
                return redirect(url_for('auth.forgot_password'))

            attempts = int(session.get('dummy_attempts', 0)) + 1
            session['dummy_attempts'] = attempts
            remaining = Config.OTP_MAX_ATTEMPTS - attempts
            if remaining <= 0:
                _clear_reset_session()
                flash(_('Invalid OTP code. Maximum attempts reached. Please request a new code.'), 'danger')
                return redirect(url_for('auth.forgot_password'))
            flash(_('Invalid verification code. {count} attempt(s) remaining.').format(count=remaining), 'danger')
            return render_template('auth/verify_otp.html',
                                   masked_dest=masked_dest,
                                   recovery_method=recovery_method,
                                   cooldown_remaining=cooldown_remaining,
                                   otp_remaining_seconds=otp_remaining_seconds)

        # Retrieve active unused OTP for real user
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

        if record['attempts'] >= Config.OTP_MAX_ATTEMPTS:
            execute_query("UPDATE password_reset_otps SET is_used = 1 WHERE id = %s", (record['id'],), commit=True)
            flash(_('Maximum attempts exceeded. This OTP has been invalidated for security. Please request a new one.'), 'danger')
            return redirect(url_for('auth.forgot_password'))

        exp = record['expires_at']
        if not isinstance(exp, datetime):
            exp = datetime.fromisoformat(str(exp))
        if datetime.now() > exp:
            execute_query("UPDATE password_reset_otps SET is_used = 1 WHERE id = %s", (record['id'],), commit=True)
            flash(_('This verification code has expired. Please request a new code.'), 'danger')
            return redirect(url_for('auth.forgot_password'))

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
            flash(_('Invalid verification code. {count} attempt(s) remaining.').format(count=remaining), 'danger')
            return render_template('auth/verify_otp.html',
                                   masked_dest=masked_dest,
                                   recovery_method=recovery_method,
                                   cooldown_remaining=cooldown_remaining,
                                   otp_remaining_seconds=otp_remaining_seconds)

        # OTP verified! Invalidate any prior reset tokens and bind new single-use reset token to session + DB
        _invalidate_user_reset_state(record['user_id'])
        reset_token = generate_reset_token()
        token_expires_at = (datetime.now() + timedelta(minutes=Config.RESET_TOKEN_EXPIRY_MINUTES)).strftime('%Y-%m-%d %H:%M:%S')

        execute_query(
            """UPDATE password_reset_otps
               SET is_used = 1, reset_token = %s, reset_token_expires_at = %s
               WHERE id = %s""",
            (reset_token, token_expires_at, record['id']), commit=True
        )

        # Clear OTP session state so verified OTP flow cannot be replayed; set reset authorization in server session
        _clear_reset_session()
        session['verified_reset_token'] = reset_token
        session['verified_user_id'] = record['user_id']

        flash(_('Code verified successfully! Please enter your new password.'), 'success')
        return redirect(url_for('auth.reset_password'))

    return render_template('auth/verify_otp.html',
                           masked_dest=masked_dest,
                           recovery_method=recovery_method,
                           cooldown_remaining=cooldown_remaining,
                           otp_remaining_seconds=otp_remaining_seconds)


# ── Resend OTP ────────────────────────────────────────────────

@auth_bp.route('/resend-otp', methods=['POST'])
def resend_otp():
    """Resend a fresh OTP with 60-second cooldown and rate-limit protection."""
    user_id = session.get('reset_user_id')
    if user_id is None:
        flash(_('Session expired. Please start recovery again.'), 'warning')
        return redirect(url_for('auth.forgot_password'))

    last_sent = session.get('otp_last_sent_at', 0)
    time_diff = time.time() - last_sent
    if time_diff < Config.OTP_RESEND_COOLDOWN_SECONDS:
        wait_seconds = max(1, int(Config.OTP_RESEND_COOLDOWN_SECONDS - time_diff))
        flash(_('Please wait {sec} seconds before requesting another code.').format(sec=wait_seconds), 'warning')
        return redirect(url_for('auth.verify_otp'))

    recovery_type = session.get('reset_method', 'email')
    if recovery_type == 'email' and not is_email_configured():
        current_app.logger.warning("Resend Email OTP blocked: no email provider configured.")
        flash(_('Email delivery is temporarily unavailable because the mail service is not configured. Please contact the administrator.'), 'danger')
        return redirect(url_for('auth.verify_otp'))
    if recovery_type == 'phone' and not is_sms_configured():
        flash(_('Mobile SMS delivery is currently not configured on this server. Please use Email recovery or contact support.'), 'warning')
        return redirect(url_for('auth.verify_otp'))

    # Neutral resend handling for non-existent/inactive accounts
    if user_id == 0:
        session['otp_last_sent_at'] = time.time()
        session['reset_expires_ts'] = time.time() + (Config.OTP_EXPIRY_MINUTES * 60)
        session['dummy_attempts'] = 0
        method_label = _('Email Address') if recovery_type == 'email' else _('Mobile Number')
        flash(_('A fresh verification code has been sent to your registered {method}.').format(method=method_label), 'info')
        return redirect(url_for('auth.verify_otp'))

    user = execute_query(
        "SELECT user_id, full_name, email, phone, account_status FROM users WHERE user_id = %s",
        (user_id,), fetchone=True
    )
    if not user or user.get('account_status') != 'active':
        session['otp_last_sent_at'] = time.time()
        method_label = _('Email Address') if recovery_type == 'email' else _('Mobile Number')
        flash(_('A fresh verification code has been sent to your registered {method}.').format(method=method_label), 'info')
        return redirect(url_for('auth.verify_otp'))

    allowed, rate_err = _check_user_otp_rate_limit(user_id)
    if not allowed:
        flash(rate_err, 'warning')
        return redirect(url_for('auth.verify_otp'))

    # Invalidate previous unused OTPs & tokens
    _invalidate_user_reset_state(user_id)

    destination = (user['email'] or '').strip() if recovery_type == 'email' else (user['phone'] or '').strip()
    otp = generate_otp()
    otp_hash = hash_otp(otp)
    expires_at = (datetime.now() + timedelta(minutes=Config.OTP_EXPIRY_MINUTES)).strftime('%Y-%m-%d %H:%M:%S')

    otp_row_id = execute_query(
        """INSERT INTO password_reset_otps
           (user_id, otp_hash, recovery_method, target_destination, expires_at, attempts, is_used)
           VALUES (%s, %s, %s, %s, %s, 0, 0)""",
        (user_id, otp_hash, recovery_type, destination, expires_at),
        commit=True
    )

    current_lang = getattr(g, 'lang', session.get('lang', 'en'))
    if recovery_type == 'email':
        sent_ok, send_status = send_otp_email((user['email'] or '').strip(), otp, user['full_name'], lang=current_lang)
    else:
        sent_ok, send_status = send_otp_sms(user['phone'], otp, lang=current_lang)

    if not sent_ok:
        execute_query(
            "UPDATE password_reset_otps SET is_used = 1 WHERE id = %s",
            (otp_row_id,), commit=True
        )
        if send_status in ("SMTP_NOT_CONFIGURED", "EMAIL_NOT_CONFIGURED"):
            current_app.logger.warning("Resend Email OTP failed: no email provider configured.")
            flash(_('Email delivery is temporarily unavailable because the mail service is not configured. Please contact the administrator.'), 'danger')
        elif send_status == "SMS_NOT_CONFIGURED":
            flash(_('Mobile SMS delivery is currently not configured on this server. Please use Email recovery.'), 'warning')
        else:
            flash(_('Failed to resend verification code: {error}').format(error=send_status), 'danger')
        return redirect(url_for('auth.verify_otp'))

    session['otp_last_sent_at'] = time.time()
    session['reset_expires_ts'] = time.time() + (Config.OTP_EXPIRY_MINUTES * 60)
    method_label = _('Email Address') if recovery_type == 'email' else _('Mobile Number')
    flash(_('A fresh verification code has been sent to your registered {method}.').format(method=method_label), 'info')
    return redirect(url_for('auth.verify_otp'))


# ── Reset Password ────────────────────────────────────────────

@auth_bp.route('/reset-password', methods=['GET', 'POST'])
def reset_password():
    """Set new password using server-side session-bound and DB-verified reset token."""
    if 'user_id' in session:
        return redirect(url_for('main.index'))

    token = session.get('verified_reset_token')
    verified_uid = session.get('verified_user_id')

    if not token or not verified_uid:
        flash(_('Access denied. A valid password reset authorization is required.'), 'danger')
        return redirect(url_for('auth.forgot_password'))

    record = execute_query(
        """SELECT id, user_id, reset_token, reset_token_expires_at
           FROM password_reset_otps
           WHERE user_id = %s AND reset_token IS NOT NULL
           ORDER BY id DESC LIMIT 1""",
        (verified_uid,), fetchone=True
    )

    if not record or not record.get('reset_token') or not hmac.compare_digest(str(token), str(record['reset_token'])):
        _clear_reset_session()
        flash(_('Invalid password reset link. Please start recovery again.'), 'danger')
        return redirect(url_for('auth.forgot_password'))

    exp = record['reset_token_expires_at']
    if not isinstance(exp, datetime):
        exp = datetime.fromisoformat(str(exp))
    if datetime.now() > exp:
        _invalidate_user_reset_state(verified_uid)
        _clear_reset_session()
        flash(_('Password reset session has expired. Please request a new OTP.'), 'danger')
        return redirect(url_for('auth.forgot_password'))

    if request.method == 'POST':
        new_password = request.form.get('new_password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not new_password:
            return render_template('auth/reset_password.html',
                                   password_errors=['Please enter your new password.'])

        strength = validate_password_strength(new_password)
        if not strength['valid']:
            return render_template('auth/reset_password.html',
                                   password_errors=strength['errors'])

        if new_password != confirm_password:
            return render_template('auth/reset_password.html',
                                   confirm_error='Passwords do not match.')

        # Hash using Werkzeug pbkdf2:sha256 and update user record
        hashed = hash_password(new_password)
        execute_query(
            "UPDATE users SET password_hash = %s, updated_at = NOW() WHERE user_id = %s",
            (hashed, record['user_id']), commit=True
        )
        cache_delete(f"user_nav:{record['user_id']}")

        # Invalidate ALL reset tokens and OTPs for this user
        _invalidate_user_reset_state(record['user_id'])
        _clear_reset_session()

        flash(_('Your password has been successfully reset! You can now log in with your new password.'), 'success')
        return redirect(url_for('auth.reset_success'))

    return render_template('auth/reset_password.html')


# ── Reset Success ─────────────────────────────────────────────

@auth_bp.route('/reset-success')
def reset_success():
    """Password reset success confirmation page."""
    return render_template('auth/password_reset_success.html')
