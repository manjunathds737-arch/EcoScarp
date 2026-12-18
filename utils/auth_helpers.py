"""
Authentication helper utilities.
- Password hashing (Werkzeug pbkdf2:sha256)
- Input validations
- Route protection decorators
- Cryptographic OTP generation, hashing and verification
- Identifier masking (e.g. m***@gmail.com)
- Password strength policies
"""

import re
import secrets
import hashlib
import hmac
from functools import wraps
from flask import session, redirect, url_for, flash, request, current_app
from werkzeug.security import generate_password_hash, check_password_hash
from config import Config


# ── Password Hashing ──────────────────────────────────────────

def hash_password(password: str) -> str:
    """Hash a plain-text password using pbkdf2:sha256."""
    return generate_password_hash(password, method='pbkdf2:sha256')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain-text password against its hash."""
    if not plain_password or not hashed_password:
        return False
    return check_password_hash(hashed_password, plain_password)


# ── Input Validation ──────────────────────────────────────────

def validate_registration(full_name, email, phone, password, confirm_password, role):
    """
    Validate registration form inputs.
    Returns a list of error messages (empty list = valid).
    """
    errors = []

    # Full name
    if not full_name or len(full_name.strip()) < 2:
        errors.append('Full name must be at least 2 characters.')
    if full_name and len(full_name.strip()) > 100:
        errors.append('Full name must not exceed 100 characters.')

    # Email
    if not email or not re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email.strip()):
        errors.append('Please enter a valid email address.')

    # Phone (optional but if provided must be valid)
    if phone and phone.strip():
        phone_clean = phone.strip()
        if not re.match(r'^\+?[0-9]{10,15}$', phone_clean):
            errors.append('Phone number must be 10-15 digits (optional + prefix).')

    # Password (preserve existing 6+ char registration policy)
    if not password or len(password) < 6:
        errors.append('Password must be at least 6 characters.')
    if password and len(password) > 128:
        errors.append('Password must not exceed 128 characters.')

    # Confirm password
    if password != confirm_password:
        errors.append('Passwords do not match.')

    # Role
    if role not in ('seller', 'buyer'):
        errors.append('Please select a valid role (Seller or Buyer).')

    return errors


def validate_login(email, password):
    """
    Validate login form inputs.
    Returns a list of error messages (empty list = valid).
    """
    errors = []
    if not email or not email.strip():
        errors.append('Email is required.')
    if not password:
        errors.append('Password is required.')
    return errors


# ── Route Protection Decorators ───────────────────────────────

def login_required(f):
    """Decorator: redirect to login if user is not authenticated."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('auth.login', next=request.path))
        return f(*args, **kwargs)
    return decorated_function


def role_required(*allowed_roles):
    """
    Decorator: restrict access to specific roles.
    Usage: @role_required('admin', 'seller')
    """
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session:
                flash('Please login to access this page.', 'warning')
                return redirect(url_for('auth.login', next=request.path))
            if session.get('role') not in allowed_roles:
                flash('You do not have permission to access this page.', 'danger')
                return redirect(url_for('main.index'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# ── OTP & Password Reset Security ───────────────────────────

def generate_otp(length=6) -> str:
    """Generate cryptographically secure 6-digit numeric OTP (100000 - 999999)."""
    return str(secrets.randbelow(900000) + 100000)


def hash_otp(otp: str) -> str:
    """Hash OTP using SHA-256 HMAC with application SECRET_KEY."""
    key = Config.SECRET_KEY.encode('utf-8')
    return hmac.new(key, str(otp).strip().encode('utf-8'), hashlib.sha256).hexdigest()


def verify_otp_hash(entered_otp: str, stored_hash: str) -> bool:
    """Verify entered OTP against stored hash using constant-time comparison."""
    if not entered_otp or not stored_hash:
        return False
    computed = hash_otp(str(entered_otp).strip())
    return hmac.compare_digest(computed, stored_hash)


def generate_reset_token() -> str:
    """Generate cryptographically secure URL-safe reset token."""
    return secrets.token_urlsafe(32)


def mask_identifier(identifier: str, method: str = 'email') -> str:
    """
    Mask email or phone number for user privacy on verification screen and emails.
    Example: 'manjunathds737@gmail.com' -> 'm***7@gmail.com' (or 'm***@gmail.com' if <=2 chars)
    Example: '09972722014' -> '******2014'
    """
    if not identifier:
        return ""
    identifier = identifier.strip()
    if method == 'email' or '@' in identifier:
        parts = identifier.split('@', 1)
        user = parts[0]
        domain = parts[1] if len(parts) > 1 else ''
        first_char = user[0] if user else 'u'
        return f"{first_char}***@{domain}"
    else:
        clean = re.sub(r'[^0-9]', '', identifier)
        if len(clean) >= 4:
            return '*' * max(len(clean) - 4, 6) + clean[-4:]
        return '******' + clean


def validate_email_format(email: str) -> bool:
    """Validate email syntax."""
    if not email or len(email.strip()) > 150:
        return False
    return bool(re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email.strip()))


def validate_indian_mobile(phone: str):
    """
    Validate and normalize an Indian mobile number.
    Accepts 10-digit numbers starting with 6-9, optionally prefixed with 0, 91, or +91.
    Returns:
        tuple (is_valid: bool, normalized_10_digit: str | None)
    """
    if not phone:
        return False, None
    cleaned = re.sub(r'[\s\-().]+', '', str(phone).strip())
    match = re.match(r'^(?:\+91|91|0)?([6-9]\d{9})$', cleaned)
    if not match:
        return False, None
    return True, match.group(1)


def verify_csrf_token() -> bool:
    """
    Verify CSRF token submitted in form or header against session token.
    Respects app.config['WTF_CSRF_ENABLED'] when explicitly disabled in unit tests.
    """
    if not current_app.config.get('WTF_CSRF_ENABLED', True):
        return True
    session_token = session.get('_csrf_token')
    submitted_token = request.form.get('csrf_token') or request.headers.get('X-CSRFToken')
    if not session_token or not submitted_token:
        return False
    return hmac.compare_digest(str(session_token), str(submitted_token))


def validate_password_strength(password: str) -> dict:
    """
    Validate password against security policy:
    - Minimum 8 characters.
    - At least one uppercase letter.
    - At least one lowercase letter.
    - At least one number.
    - At least one special character.
    Returns dict: {'valid': bool, 'errors': list[str], 'score': int (0-5)}
    """
    errors = []
    score = 0

    if not password:
        return {'valid': False, 'errors': ['Password is required.'], 'score': 0}

    if len(password) < 8:
        errors.append('Minimum 8 characters.')
    else:
        score += 1

    if not re.search(r'[A-Z]', password):
        errors.append('At least one uppercase letter.')
    else:
        score += 1

    if not re.search(r'[a-z]', password):
        errors.append('At least one lowercase letter.')
    else:
        score += 1

    if not re.search(r'[0-9]', password):
        errors.append('At least one number.')
    else:
        score += 1

    if not re.search(r'[!@#$%^&*(),.?":{}|<>_\-+=~/\\\[\]]', password):
        errors.append('At least one special character.')
    else:
        score += 1

    is_valid = (len(errors) == 0)
    return {
        'valid': is_valid,
        'errors': errors,
        'score': score
    }
