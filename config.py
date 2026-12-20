import os
from urllib.parse import urlparse, parse_qs, unquote
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""

    # Flask
    SECRET_KEY = os.getenv('FLASK_SECRET_KEY', 'fallback-secret-key-change-me')
    DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() in ('true', '1', 'yes')
    ENV = os.getenv('FLASK_ENV', 'production' if not DEBUG else 'development')

    # Security Cookies
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    SESSION_COOKIE_SECURE = os.getenv('SESSION_COOKIE_SECURE', 'False').lower() in ('true', '1', 'yes')

    # MySQL Database Configuration
    # Supports unified DATABASE_URL / MYSQL_URL (e.g. on Render/Railway/Aiven/TiDB) or discrete variables
    _db_url = os.getenv('DATABASE_URL') or os.getenv('MYSQL_URL') or os.getenv('JAWSDB_URL')
    _ssl_mode_env = os.getenv('DB_SSL_MODE', '').strip().upper()
    _ssl_ca_env = os.getenv('DB_SSL_CA', '').strip()
    DB_SSL_DISABLED = None
    DB_SSL_CA = _ssl_ca_env or None
    DB_SSL_VERIFY_CERT = None
    DB_SSL_VERIFY_IDENTITY = None

    if _db_url:
        _parsed = urlparse(_db_url)
        _qs = parse_qs(_parsed.query)
        DB_HOST = _parsed.hostname or 'localhost'
        DB_PORT = _parsed.port or 3306
        DB_USER = unquote(_parsed.username) if _parsed.username else 'root'
        DB_PASSWORD = unquote(_parsed.password) if _parsed.password else ''
        DB_NAME = _parsed.path.lstrip('/') if _parsed.path else 'e_waste_management'

        _url_ssl_mode = (_qs.get('ssl-mode') or _qs.get('ssl_mode') or [''])[0].strip().upper()
        _ssl_mode = _ssl_mode_env or _url_ssl_mode
        if not DB_SSL_CA:
            _url_ca = (_qs.get('ssl_ca') or _qs.get('ssl-ca') or [''])[0].strip()
            if _url_ca:
                DB_SSL_CA = _url_ca

        if _ssl_mode == 'DISABLED':
            DB_SSL_DISABLED = True
        elif _ssl_mode in ('REQUIRED', 'VERIFY_CA', 'VERIFY_IDENTITY'):
            DB_SSL_DISABLED = False
            if _ssl_mode in ('VERIFY_CA', 'VERIFY_IDENTITY') and DB_SSL_CA:
                DB_SSL_VERIFY_CERT = True
                if _ssl_mode == 'VERIFY_IDENTITY':
                    DB_SSL_VERIFY_IDENTITY = True
    else:
        DB_HOST = os.getenv('DB_HOST', 'localhost').strip()
        DB_PORT = int(os.getenv('DB_PORT', 3306))
        DB_USER = os.getenv('DB_USER', 'root').strip()
        DB_PASSWORD = os.getenv('DB_PASSWORD', '')
        DB_NAME = os.getenv('DB_NAME', 'e_waste_management').strip()
        if _ssl_mode_env == 'DISABLED':
            DB_SSL_DISABLED = True
        elif _ssl_mode_env in ('REQUIRED', 'VERIFY_CA', 'VERIFY_IDENTITY'):
            DB_SSL_DISABLED = False
            if _ssl_mode_env in ('VERIFY_CA', 'VERIFY_IDENTITY') and DB_SSL_CA:
                DB_SSL_VERIFY_CERT = True
                if _ssl_mode_env == 'VERIFY_IDENTITY':
                    DB_SSL_VERIFY_IDENTITY = True

    if not DB_SSL_CA and (DB_SSL_VERIFY_CERT or DB_SSL_VERIFY_IDENTITY):
        for _ca_candidate in ('/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt'):
            if os.path.exists(_ca_candidate):
                DB_SSL_CA = _ca_candidate
                break

    DB_POOL_SIZE = int(os.getenv('DB_POOL_SIZE', 8))

    # File Uploads
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'static/uploads')
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16)) * 1024 * 1024  # MB
    ALLOWED_EXTENSIONS = set(
        os.getenv('ALLOWED_EXTENSIONS', 'png,jpg,jpeg,gif,webp').split(',')
    )

    # Email Delivery Configuration
    # Provider selection: 'auto', 'webhook', 'brevo', 'resend', or 'smtp'
    # Free cloud tiers (like Render Free) block outbound SMTP ports 25/465/587,
    # so HTTPS email options ('webhook' / 'brevo' / 'resend') work reliably over port 443.
    EMAIL_PROVIDER = os.getenv('EMAIL_PROVIDER', 'auto').strip().lower()

    # Option A: HTTPS Email Webhook / Google Apps Script Relay (Free Gmail sending over port 443)
    EMAIL_WEBHOOK_URL = os.getenv('EMAIL_WEBHOOK_URL', '').strip()
    EMAIL_WEBHOOK_SECRET = os.getenv('EMAIL_WEBHOOK_SECRET', '').strip()

    # Option B: Brevo Transactional Email API (HTTPS port 443)
    BREVO_API_KEY = os.getenv('BREVO_API_KEY', '').strip()
    BREVO_SENDER_EMAIL = os.getenv('BREVO_SENDER_EMAIL', '').strip()
    BREVO_SENDER_NAME = os.getenv('BREVO_SENDER_NAME', 'EcoScrap').strip()

    # Option C: Resend Transactional Email API (HTTPS port 443)
    RESEND_API_KEY = os.getenv('RESEND_API_KEY', '').strip()
    RESEND_SENDER_EMAIL = os.getenv('RESEND_SENDER_EMAIL', '').strip()

    # Option D: Mail / SMTP Configuration (Gmail SMTP / Paid hosts / Local development)
    MAIL_SERVER = os.getenv('MAIL_SERVER', 'smtp.gmail.com').strip()
    MAIL_PORT = int(os.getenv('MAIL_PORT', 587))
    MAIL_USE_TLS = os.getenv('MAIL_USE_TLS', 'True').lower() in ('true', '1', 'yes')
    MAIL_USE_SSL = os.getenv('MAIL_USE_SSL', 'False').lower() in ('true', '1', 'yes')
    # If port 465 is specified without explicit SSL setting, auto-enable SSL
    if MAIL_PORT == 465 and 'MAIL_USE_SSL' not in os.environ:
        MAIL_USE_SSL = True
        MAIL_USE_TLS = False
    elif MAIL_PORT == 587 and 'MAIL_USE_TLS' not in os.environ:
        MAIL_USE_TLS = True
        MAIL_USE_SSL = False

    MAIL_USERNAME = os.getenv('MAIL_USERNAME', '').strip()
    # Google App Passwords often contain spaces (e.g. 'abcd efgh ijkl mnop')
    MAIL_PASSWORD = os.getenv('MAIL_PASSWORD', '').strip()
    MAIL_DEFAULT_SENDER = os.getenv('MAIL_DEFAULT_SENDER', '').strip()
    if not MAIL_DEFAULT_SENDER and BREVO_SENDER_EMAIL:
        MAIL_DEFAULT_SENDER = f"{BREVO_SENDER_NAME or 'EcoScrap'} <{BREVO_SENDER_EMAIL}>"
    elif not MAIL_DEFAULT_SENDER and RESEND_SENDER_EMAIL:
        MAIL_DEFAULT_SENDER = f"EcoScrap <{RESEND_SENDER_EMAIL}>"
    elif not MAIL_DEFAULT_SENDER and MAIL_USERNAME:
        MAIL_DEFAULT_SENDER = f"EcoScrap <{MAIL_USERNAME}>"
    elif not MAIL_DEFAULT_SENDER:
        MAIL_DEFAULT_SENDER = 'EcoScrap <noreply@ecoscrap.com>'

    MAIL_TIMEOUT = int(os.getenv('MAIL_TIMEOUT', 15))

    # Mobile SMS Gateways
    # Provider selection: 'auto', 'webhook', 'smsgate', 'msg91', 'fast2sms', or 'twilio'
    SMS_PROVIDER = os.getenv('SMS_PROVIDER', 'auto').strip().lower()

    # Option 1: Generic HTTPS SMS Webhook Relay
    SMS_WEBHOOK_URL = os.getenv('SMS_WEBHOOK_URL', '').strip()
    SMS_WEBHOOK_SECRET = os.getenv('SMS_WEBHOOK_SECRET', '').strip()

    # Option 2: Android SMS Gateway (sms-gate.app - sends real SMS using your Android SIM)
    ANDROID_SMS_GATEWAY_URL = os.getenv(
        'ANDROID_SMS_GATEWAY_URL',
        'https://api.sms-gate.app/3rdparty/v1/messages'
    ).strip()
    ANDROID_SMS_GATEWAY_USER = os.getenv('ANDROID_SMS_GATEWAY_USER', '').strip()
    ANDROID_SMS_GATEWAY_PASS = os.getenv('ANDROID_SMS_GATEWAY_PASS', '').strip()

    # Option 3: Twilio
    TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID', '').strip()
    TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN', '').strip()
    TWILIO_PHONE_NUMBER = os.getenv('TWILIO_PHONE_NUMBER', '').strip()

    # Option 4: Fast2SMS (Indian SMS Gateway: 'otp', 'dlt', or 'q' Quick SMS)
    FAST2SMS_API_KEY = os.getenv('FAST2SMS_API_KEY', '').strip()
    FAST2SMS_ROUTE = os.getenv('FAST2SMS_ROUTE', 'otp').strip().lower()
    FAST2SMS_SENDER_ID = os.getenv('FAST2SMS_SENDER_ID', '').strip()
    FAST2SMS_MESSAGE_ID = os.getenv('FAST2SMS_MESSAGE_ID', '').strip()

    # Option 5: MSG91 (Indian SMS Gateway + DLT support)
    MSG91_AUTH_KEY = os.getenv('MSG91_AUTH_KEY', '').strip()
    MSG91_TEMPLATE_ID = os.getenv('MSG91_TEMPLATE_ID', '').strip()
    MSG91_SENDER_ID = os.getenv('MSG91_SENDER_ID', 'ECOSRP').strip()

    # Indian DLT Compliance (Optional common vars)
    DLT_ENTITY_ID = os.getenv('DLT_ENTITY_ID', '').strip()
    DLT_TEMPLATE_ID = os.getenv('DLT_TEMPLATE_ID', '').strip()

    # Optional Multimodal Vision AI (Google Gemini free tier — recognizes all 50+ scrap/e-waste items accurately)
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '').strip()
    GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-2.0-flash').strip()

    # OTP Security & Rate-Limiting Parameters
    OTP_EXPIRY_MINUTES = int(os.getenv('OTP_EXPIRY_MINUTES', 5))
    OTP_MAX_ATTEMPTS = int(os.getenv('OTP_MAX_ATTEMPTS', 5))
    OTP_RESEND_COOLDOWN_SECONDS = int(os.getenv('OTP_RESEND_COOLDOWN_SECONDS', 60))
    OTP_RATE_LIMIT_WINDOW_MINUTES = int(os.getenv('OTP_RATE_LIMIT_WINDOW_MINUTES', 15))
    OTP_RATE_LIMIT_MAX_REQUESTS = int(os.getenv('OTP_RATE_LIMIT_MAX_REQUESTS', 5))
    RESET_TOKEN_EXPIRY_MINUTES = int(os.getenv('RESET_TOKEN_EXPIRY_MINUTES', 15))
