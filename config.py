import os
from urllib.parse import urlparse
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
    # Supports unified DATABASE_URL / MYSQL_URL (e.g. on Render/Railway/Aiven) or discrete variables
    _db_url = os.getenv('DATABASE_URL') or os.getenv('MYSQL_URL') or os.getenv('JAWSDB_URL')
    if _db_url:
        _parsed = urlparse(_db_url)
        DB_HOST = _parsed.hostname or 'localhost'
        DB_PORT = _parsed.port or 3306
        DB_USER = _parsed.username or 'root'
        DB_PASSWORD = _parsed.password or ''
        DB_NAME = _parsed.path.lstrip('/') if _parsed.path else 'e_waste_management'
    else:
        DB_HOST = os.getenv('DB_HOST', 'localhost').strip()
        DB_PORT = int(os.getenv('DB_PORT', 3306))
        DB_USER = os.getenv('DB_USER', 'root').strip()
        DB_PASSWORD = os.getenv('DB_PASSWORD', '')
        DB_NAME = os.getenv('DB_NAME', 'e_waste_management').strip()

    DB_POOL_SIZE = int(os.getenv('DB_POOL_SIZE', 5))

    # File Uploads
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'static/uploads')
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16)) * 1024 * 1024  # MB
    ALLOWED_EXTENSIONS = set(
        os.getenv('ALLOWED_EXTENSIONS', 'png,jpg,jpeg,gif,webp').split(',')
    )

    # Mail / SMTP Configuration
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
    if not MAIL_DEFAULT_SENDER and MAIL_USERNAME:
        MAIL_DEFAULT_SENDER = f"EcoScrap <{MAIL_USERNAME}>"
    elif not MAIL_DEFAULT_SENDER:
        MAIL_DEFAULT_SENDER = 'EcoScrap <noreply@ecoscrap.com>'

    MAIL_TIMEOUT = int(os.getenv('MAIL_TIMEOUT', 15))

    # Mobile SMS Gateways
    # 1. Twilio
    TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID', '').strip()
    TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN', '').strip()
    TWILIO_PHONE_NUMBER = os.getenv('TWILIO_PHONE_NUMBER', '').strip()

    # 2. Fast2SMS (Indian SMS Gateway)
    FAST2SMS_API_KEY = os.getenv('FAST2SMS_API_KEY', '').strip()

    # 3. MSG91 (Indian SMS Gateway)
    MSG91_AUTH_KEY = os.getenv('MSG91_AUTH_KEY', '').strip()
    MSG91_TEMPLATE_ID = os.getenv('MSG91_TEMPLATE_ID', '').strip()
    MSG91_SENDER_ID = os.getenv('MSG91_SENDER_ID', 'ECORAP').strip()

    # OTP Security Parameters
    OTP_EXPIRY_MINUTES = int(os.getenv('OTP_EXPIRY_MINUTES', 5))
    OTP_MAX_ATTEMPTS = int(os.getenv('OTP_MAX_ATTEMPTS', 5))
    OTP_RESEND_COOLDOWN_SECONDS = int(os.getenv('OTP_RESEND_COOLDOWN_SECONDS', 60))
    RESET_TOKEN_EXPIRY_MINUTES = int(os.getenv('RESET_TOKEN_EXPIRY_MINUTES', 15))
