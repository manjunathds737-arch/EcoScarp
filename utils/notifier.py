"""
EcoScrap Notification Service.
Handles delivery of OTP verification codes via real Email (HTTPS Webhook / Brevo / Resend / SMTP)
and SMS (MSG91 / Fast2SMS / Twilio).
Includes branded responsive HTML email templates with English and Kannada localization,
user masked email display, Indian mobile validation, and DLT template compliance.
Never leaks OTP in logs, responses, or error messages.
"""

import html as html_lib
import smtplib
import ssl
import logging
import base64
import json
import socket
import urllib.request
import urllib.parse
import urllib.error
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formatdate, make_msgid, parseaddr
from config import Config
from utils.auth_helpers import mask_identifier, validate_indian_mobile

logger = logging.getLogger(__name__)


def get_configured_email_provider() -> str | None:
    """
    Determine which Email provider is configured based on EMAIL_PROVIDER setting and available credentials.
    Returns: 'webhook' | 'brevo' | 'resend' | 'smtp' | None
    """
    preferred = (getattr(Config, 'EMAIL_PROVIDER', 'auto') or 'auto').strip().lower()

    has_webhook = bool((getattr(Config, 'EMAIL_WEBHOOK_URL', '') or '').strip())
    has_brevo = bool((getattr(Config, 'BREVO_API_KEY', '') or '').strip())
    has_resend = bool((getattr(Config, 'RESEND_API_KEY', '') or '').strip())
    smtp_user = (getattr(Config, 'MAIL_USERNAME', '') or '').strip()
    smtp_pass = (getattr(Config, 'MAIL_PASSWORD', '') or '').replace(' ', '').strip()
    has_smtp = bool(smtp_user and smtp_pass)

    if preferred == 'webhook':
        return 'webhook' if has_webhook else None
    if preferred == 'brevo':
        return 'brevo' if has_brevo else None
    if preferred == 'resend':
        return 'resend' if has_resend else None
    if preferred == 'smtp':
        return 'smtp' if has_smtp else None

    # 'auto' priority: HTTPS APIs/relays first (never blocked on Render Free tier), then SMTP
    if has_webhook:
        return 'webhook'
    if has_brevo:
        return 'brevo'
    if has_resend:
        return 'resend'
    if has_smtp:
        return 'smtp'
    return None


def is_email_configured() -> bool:
    """Return True when at least one email provider (HTTPS webhook/API or SMTP) is configured."""
    return get_configured_email_provider() is not None


def get_configured_sms_provider() -> str | None:
    """
    Determine which SMS provider is configured based on SMS_PROVIDER setting and available credentials.
    Returns: 'webhook' | 'smsgate' | 'msg91' | 'fast2sms' | 'twilio' | None
    """
    preferred = (getattr(Config, 'SMS_PROVIDER', 'auto') or 'auto').strip().lower()

    has_webhook = bool((getattr(Config, 'SMS_WEBHOOK_URL', '') or '').strip())
    has_smsgate = bool(
        (getattr(Config, 'ANDROID_SMS_GATEWAY_USER', '') or '').strip()
        and (getattr(Config, 'ANDROID_SMS_GATEWAY_PASS', '') or '').strip()
    )
    has_msg91 = bool(Config.MSG91_AUTH_KEY and (Config.MSG91_TEMPLATE_ID or Config.DLT_TEMPLATE_ID))
    has_fast2sms = bool(Config.FAST2SMS_API_KEY)
    has_twilio = bool(Config.TWILIO_ACCOUNT_SID and Config.TWILIO_AUTH_TOKEN and Config.TWILIO_PHONE_NUMBER)

    if preferred == 'webhook':
        return 'webhook' if has_webhook else None
    if preferred == 'smsgate':
        return 'smsgate' if has_smsgate else None
    if preferred == 'msg91':
        return 'msg91' if has_msg91 else None
    if preferred == 'fast2sms':
        return 'fast2sms' if has_fast2sms else None
    if preferred == 'twilio':
        return 'twilio' if has_twilio else None

    # 'auto' priority: Indian gateways first (MSG91, Fast2SMS), then Twilio, then Android SMS Gateway & SMS Webhook
    if has_msg91:
        return 'msg91'
    if has_fast2sms:
        return 'fast2sms'
    if has_twilio:
        return 'twilio'
    if has_smsgate:
        return 'smsgate'
    if has_webhook:
        return 'webhook'
    return None


def is_sms_configured() -> bool:
    """Return True when at least one SMS provider has valid credentials configured."""
    return get_configured_sms_provider() is not None


def build_otp_email_html(user_name, otp, masked_email="", expiry_minutes=5, lang='en'):
    """
    Generate responsive branded HTML email template for EcoScrap OTP.
    Includes EcoScrap branding, masked email address, 6-digit OTP, expiry info, and security warning.
    Supports English ('en') and Kannada ('kn').
    """
    safe_name = html_lib.escape(str(user_name or 'User'))
    safe_masked = html_lib.escape(str(masked_email or ''))
    safe_otp = html_lib.escape(str(otp))

    if lang == 'kn':
        subject_line = "ಇಕೋಸ್ಕ್ರಾಪ್ – ಪಾಸ್‌ವರ್ಡ್ ಮರುಹೊಂದಿಸುವ OTP ಪರಿಶೀಲನಾ ಕೋಡ್"
        greeting = f"ನಮಸ್ಕಾರ {safe_name},"
        account_line = f"ಖಾತೆ: <strong>{safe_masked}</strong>" if safe_masked else ""
        intro_text = "ನಿಮ್ಮ ಇಕೋಸ್ಕ್ರಾಪ್ ಖಾತೆಯ ಪಾಸ್‌ವರ್ಡ್ ಮರುಹೊಂದಿಸಲು ವಿನಂತಿ ಸ್ವೀಕರಿಸಲಾಗಿದೆ. ಪರಿಶೀಲನೆಯನ್ನು ಪೂರ್ಣಗೊಳಿಸಲು ಕೆಳಗಿನ 6-ಅಂಕಿಯ ಪರಿಶೀಲನಾ ಕೋಡ್ (OTP) ಅನ್ನು ಬಳಸಿ:"
        otp_label = "ನಿಮ್ಮ 6-ಅಂಕಿಯ ಪರಿಶೀಲನಾ ಕೋಡ್ (OTP)"
        validity_text = f"ಈ OTPಯು <strong>{expiry_minutes} ನಿಮಿಷಗಳ ಕಾಲ</strong> ಮಾತ್ರ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ."
        warning_text = "ಭದ್ರತಾ ಸೂಚನೆ: ಈ ಕೋಡ್ ಅನ್ನು ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ. ನೀವು ಈ ವಿನಂತಿಯನ್ನು ಮಾಡದಿದ್ದರೆ, ದಯವಿಟ್ಟು ನಿಮ್ಮ ಪಾಸ್‌ವರ್ಡ್ ಬದಲಾಯಿಸಿ ಅಥವಾ ಈ ಇಮೇಲ್ ನಿರ್ಲಕ್ಷಿಸಿ."
        footer_text = "ಇಕೋಸ್ಕ್ರಾಪ್ – ಎಐ ಆಧಾರಿತ ಇ-ತ್ಯಾಜ್ಯ ಮತ್ತು ಸ್ಕ್ರ್ಯಾಪ್ ನಿರ್ವಹಣಾ ವ್ಯವಸ್ಥೆ"
    else:
        subject_line = "EcoScrap – Password Reset Verification Code"
        greeting = f"Hello {safe_name},"
        account_line = f"Account: <strong>{safe_masked}</strong>" if safe_masked else ""
        intro_text = "We received a request to reset the password for your EcoScrap account. Use the 6-digit verification code below to complete your password reset:"
        otp_label = "YOUR ONE-TIME PASSWORD"
        validity_text = f"This OTP is valid for <strong>{expiry_minutes} minutes</strong> only."
        warning_text = "Security Notice: Never share this OTP with anyone, including EcoScrap staff. If you did not make this request, please ignore this email and secure your account."
        footer_text = "EcoScrap – AI-Based E-Waste and Scrap Management System"

    account_badge = (
        f'<div style="font-size: 13px; color: #047857; background: #ecfdf5; '
        f'display: inline-block; padding: 4px 12px; border-radius: 999px; '
        f'margin-bottom: 14px; border: 1px solid #a7f3d0;">{account_line}</div>'
        if account_line else ''
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{subject_line}</title>
  <style>
    body {{
      margin: 0;
      padding: 0;
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background-color: #f1f5f9;
      color: #1e293b;
    }}
    .email-container {{
      max-width: 580px;
      margin: 30px auto;
      background: #ffffff;
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 10px 25px rgba(0,0,0,0.06);
      border: 1px solid #e2e8f0;
    }}
    .header {{
      background: linear-gradient(135deg, #059669 0%, #10b981 100%);
      padding: 32px 24px;
      text-align: center;
      color: #ffffff;
    }}
    .brand-title {{
      font-size: 26px;
      font-weight: 800;
      letter-spacing: -0.5px;
      margin: 0;
      text-transform: uppercase;
    }}
    .brand-subtitle {{
      font-size: 13px;
      opacity: 0.9;
      margin-top: 4px;
      font-weight: 500;
    }}
    .content {{
      padding: 36px 32px;
    }}
    .greeting {{
      font-size: 18px;
      font-weight: 700;
      color: #0f172a;
      margin-bottom: 10px;
    }}
    .intro {{
      font-size: 15px;
      line-height: 1.6;
      color: #475569;
      margin-bottom: 24px;
    }}
    .otp-card {{
      background: #f0fdf4;
      border: 2px dashed #10b981;
      border-radius: 12px;
      padding: 24px;
      text-align: center;
      margin: 24px 0;
    }}
    .otp-label {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 1.5px;
      color: #047857;
      font-weight: 700;
      margin-bottom: 8px;
    }}
    .otp-digits {{
      font-family: 'Consolas', 'Courier New', monospace;
      font-size: 38px;
      font-weight: 800;
      letter-spacing: 12px;
      color: #065f46;
      display: inline-block;
      padding: 6px 0 6px 12px;
    }}
    .validity {{
      font-size: 14px;
      color: #047857;
      margin-top: 8px;
    }}
    .warning-box {{
      background: #fffbeb;
      border-left: 4px solid #f59e0b;
      padding: 12px 16px;
      border-radius: 6px;
      font-size: 13px;
      color: #b45309;
      line-height: 1.5;
      margin-bottom: 24px;
    }}
    .footer {{
      background-color: #f8fafc;
      padding: 24px;
      text-align: center;
      font-size: 12px;
      color: #94a3b8;
      border-top: 1px solid #e2e8f0;
    }}
  </style>
</head>
<body>
  <div class="email-container">
    <div class="header">
      <div class="brand-title">&#127793; EcoScrap</div>
      <div class="brand-subtitle">AI E-Waste &amp; Scrap Management System</div>
    </div>
    <div class="content">
      <div class="greeting">{greeting}</div>
      {account_badge}
      <div class="intro">{intro_text}</div>
      <div class="otp-card">
        <div class="otp-label">{otp_label}</div>
        <div class="otp-digits">{safe_otp}</div>
        <div class="validity">{validity_text}</div>
      </div>
      <div class="warning-box">
        {warning_text}
      </div>
    </div>
    <div class="footer">
      <div>{footer_text}</div>
      <div style="margin-top: 6px;">&copy; 2026 EcoScrap. All rights reserved.</div>
    </div>
  </div>
</body>
</html>
"""
    return subject_line, html


def _resolve_api_sender(specific_sender_attr: str = '') -> tuple[str, str]:
    """Resolve (sender_name, sender_email) for HTTP email APIs, skipping placeholder addresses."""
    default_name = (getattr(Config, 'BREVO_SENDER_NAME', '') or 'EcoScrap').strip()
    candidates = []
    if specific_sender_attr:
        candidates.append((getattr(Config, specific_sender_attr, '') or '').strip())
    candidates.append((getattr(Config, 'MAIL_DEFAULT_SENDER', '') or '').strip())
    candidates.append((getattr(Config, 'MAIL_USERNAME', '') or '').strip())

    for raw in candidates:
        if not raw:
            continue
        parsed_name, parsed_addr = parseaddr(raw)
        if parsed_addr and '@' in parsed_addr and '@ecoscrap.com' not in parsed_addr.lower():
            return (parsed_name.strip() or default_name), parsed_addr.strip()
    return default_name, ''


def _send_email_via_webhook(to_email, user_name, subject, plain_text, html_content):
    """Send OTP email over HTTPS to a webhook relay (e.g. Google Apps Script Web App)."""
    webhook_url = (getattr(Config, 'EMAIL_WEBHOOK_URL', '') or '').strip()
    parsed = urllib.parse.urlparse(webhook_url)
    is_local_http = parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1')
    if parsed.scheme != 'https' and not is_local_http:
        logger.error("Email webhook aborted: URL must use HTTPS.")
        return False, "Invalid EMAIL_WEBHOOK_URL configuration. Must start with https://."

    to_email = str(to_email or '').strip().lower()
    masked_target = mask_identifier(to_email, 'email')
    sender_name, _ = _resolve_api_sender()
    payload = {
        "to": to_email,
        "to_name": str(user_name or 'User'),
        "subject": subject,
        "text": plain_text,
        "html": html_content,
        "sender_name": sender_name or "EcoScrap",
    }
    secret = (getattr(Config, 'EMAIL_WEBHOOK_SECRET', '') or '').strip()
    if secret:
        payload["secret"] = secret

    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode('utf-8'),
        method='POST',
    )
    req.add_header('Content-Type', 'application/json')
    req.add_header('Accept', 'application/json')
    req.add_header('User-Agent', 'Mozilla/5.0')

    try:
        with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
            raw_body = resp.read().decode('utf-8', errors='ignore').strip()
            try:
                resp_data = json.loads(raw_body) if raw_body else {}
            except json.JSONDecodeError:
                logger.error("Email webhook returned non-JSON response (HTTP %s).", resp.status)
                return False, (
                    "Email webhook returned an invalid response. If using Google Apps Script, "
                    "ensure the /exec deployment URL is set and 'Who has access' is set to 'Anyone'."
                )

            status_val = str(resp_data.get('status', '')).lower()
            if resp_data.get('ok') is True or resp_data.get('success') is True or status_val in ('ok', 'success', 'sent'):
                logger.info("Webhook OTP email dispatched successfully to %s.", masked_target)
                return True, None

            err_msg = str(resp_data.get('error') or resp_data.get('message') or 'Email webhook rejected delivery.')
            logger.error("Email webhook rejection for %s: %s", masked_target, err_msg)
            return False, f"Email webhook error: {err_msg}"
    except urllib.error.HTTPError as e:
        detail = _parse_http_error(e)
        logger.error("Email webhook HTTP error: %s", detail)
        if e.code == 403:
            return False, (
                "Email webhook denied access (HTTP 403). If using Google Apps Script, open "
                "Deploy -> Manage deployments -> Edit -> set 'Execute as: Me', "
                "'Who has access: Anyone', select 'New version', and click Deploy."
            )
        return False, f"Email webhook error: {detail}"
    except Exception as e:
        logger.error("Email webhook dispatch failure: %s", type(e).__name__)
        return False, f"Email delivery failed ({type(e).__name__})."


def _send_email_via_brevo(to_email, user_name, subject, html_content):
    """Send OTP email over HTTPS via Brevo Transactional Email API v3."""
    api_key = (getattr(Config, 'BREVO_API_KEY', '') or '').strip()
    sender_name, sender_email = _resolve_api_sender('BREVO_SENDER_EMAIL')
    if not sender_email:
        logger.error("Brevo email aborted: verified sender email is missing.")
        return False, "Brevo sender email is not configured. Set BREVO_SENDER_EMAIL or MAIL_DEFAULT_SENDER."

    payload = {
        "sender": {"name": sender_name or "EcoScrap", "email": sender_email},
        "to": [{"email": to_email, "name": str(user_name or 'User')}],
        "subject": subject,
        "htmlContent": html_content,
    }
    req = urllib.request.Request(
        "https://api.brevo.com/v3/smtp/email",
        data=json.dumps(payload).encode('utf-8'),
        method='POST',
    )
    req.add_header('Content-Type', 'application/json')
    req.add_header('Accept', 'application/json')
    req.add_header('api-key', api_key)
    req.add_header('User-Agent', 'EcoScrap/1.0')

    try:
        with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
            if resp.status in (200, 201, 202):
                logger.info("Brevo OTP email dispatched successfully.")
                return True, None
            logger.error("Brevo returned HTTP %s", resp.status)
            return False, f"Brevo returned status {resp.status}"
    except urllib.error.HTTPError as e:
        detail = _parse_http_error(e)
        logger.error("Brevo HTTP error: %s", detail)
        return False, f"Email provider error: {detail}"
    except Exception as e:
        logger.error("Brevo dispatch failure: %s", type(e).__name__)
        return False, f"Email delivery failed ({type(e).__name__})."


def _send_email_via_resend(to_email, subject, plain_text, html_content):
    """Send OTP email over HTTPS via Resend Email API."""
    api_key = (getattr(Config, 'RESEND_API_KEY', '') or '').strip()
    sender_name, sender_email = _resolve_api_sender('RESEND_SENDER_EMAIL')
    if not sender_email:
        sender_email = 'onboarding@resend.dev'

    payload = {
        "from": f"{sender_name or 'EcoScrap'} <{sender_email}>",
        "to": [to_email],
        "subject": subject,
        "html": html_content,
        "text": plain_text,
    }
    req = urllib.request.Request(
        "https://api.resend.com/emails",
        data=json.dumps(payload).encode('utf-8'),
        method='POST',
    )
    req.add_header('Content-Type', 'application/json')
    req.add_header('Accept', 'application/json')
    req.add_header('Authorization', f"Bearer {api_key}")
    req.add_header('User-Agent', 'EcoScrap/1.0')

    try:
        with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
            if resp.status in (200, 201, 202):
                logger.info("Resend OTP email dispatched successfully.")
                return True, None
            logger.error("Resend returned HTTP %s", resp.status)
            return False, f"Resend returned status {resp.status}"
    except urllib.error.HTTPError as e:
        detail = _parse_http_error(e)
        logger.error("Resend HTTP error: %s", detail)
        if e.code == 403 and sender_email.lower() == 'onboarding@resend.dev':
            return False, (
                "Resend test sender (onboarding@resend.dev) only delivers to your own Resend account email. "
                "To send OTPs to any user email, use a Google Apps Script webhook with GmailApp.sendEmail or verify a domain."
            )
        return False, f"Email provider error: {detail}"
    except Exception as e:
        logger.error("Resend dispatch failure: %s", type(e).__name__)
        return False, f"Email delivery failed ({type(e).__name__})."


def send_otp_email(to_email, otp, user_name="User", lang='en'):
    """
    Send OTP code via configured Email transport (HTTPS Webhook, Brevo, Resend, or SMTP).
    Never logs OTPs and never returns success unless the provider accepts the message.

    Returns:
        tuple (success: bool, error_message: str | None)
    """
    if not is_email_configured():
        logger.warning("Email delivery aborted: no email provider credentials are configured.")
        return False, "SMTP_NOT_CONFIGURED"

    provider = get_configured_email_provider()
    if not provider:
        smtp_user_check = (getattr(Config, 'MAIL_USERNAME', '') or '').strip()
        smtp_pass_check = (getattr(Config, 'MAIL_PASSWORD', '') or '').replace(' ', '').strip()
        if smtp_user_check and smtp_pass_check:
            provider = 'smtp'
        else:
            logger.warning("Email delivery aborted: no valid email provider credentials configured.")
            return False, "SMTP_NOT_CONFIGURED"

    to_email = str(to_email or '').strip().lower()
    if not to_email or '@' not in to_email:
        logger.error("Email delivery aborted: invalid recipient email format.")
        return False, "Invalid recipient email address."

    masked_email = mask_identifier(to_email, 'email')

    subject, html_content = build_otp_email_html(
        user_name=user_name,
        otp=otp,
        masked_email=masked_email,
        expiry_minutes=Config.OTP_EXPIRY_MINUTES,
        lang=lang
    )
    plain_text = (
        f"EcoScrap - Password Reset Verification Code\n"
        f"Account: {masked_email}\n"
        f"Verification Code (OTP): {otp}\n"
        f"This code expires in {Config.OTP_EXPIRY_MINUTES} minutes.\n"
        f"Security Warning: Never share this code with anyone.\n"
    )

    if provider == 'webhook':
        return _send_email_via_webhook(to_email, user_name, subject, plain_text, html_content)

    if provider == 'brevo':
        return _send_email_via_brevo(to_email, user_name, subject, html_content)

    if provider == 'resend':
        return _send_email_via_resend(to_email, subject, plain_text, html_content)

    smtp_user = (Config.MAIL_USERNAME or '').strip()
    # Google App Passwords often contain spaces (e.g. 'abcd efgh ijkl mnop')
    smtp_pass = (Config.MAIL_PASSWORD or '').replace(' ', '').strip()
    if not (smtp_user and smtp_pass):
        logger.warning("SMTP email delivery aborted: MAIL_USERNAME or MAIL_PASSWORD is not configured.")
        return False, "SMTP_NOT_CONFIGURED"

    # Determine sender — for Gmail SMTP, ensure envelope/header uses authenticated sender
    sender = (Config.MAIL_DEFAULT_SENDER or '').strip()
    if not sender or '@ecoscrap.com' in sender.lower():
        sender = f"EcoScrap <{smtp_user}>"
    elif '<' not in sender and '@' in smtp_user:
        sender = f"{sender} <{smtp_user}>"

    msg = MIMEMultipart('alternative')
    msg['Subject'] = subject
    msg['From'] = sender
    msg['To'] = to_email
    msg['Date'] = formatdate(localtime=True)
    msg['Message-ID'] = make_msgid(domain='ecoscrap.com')

    msg.attach(MIMEText(plain_text, 'plain', 'utf-8'))
    msg.attach(MIMEText(html_content, 'html', 'utf-8'))

    smtp_server = Config.MAIL_SERVER.strip()
    smtp_port = int(Config.MAIL_PORT)
    timeout = Config.MAIL_TIMEOUT

    try:
        if Config.MAIL_USE_SSL or smtp_port == 465:
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(smtp_server, smtp_port, context=context, timeout=timeout) as server:
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, [to_email], msg.as_string())
        else:
            with smtplib.SMTP(smtp_server, smtp_port, timeout=timeout) as server:
                server.ehlo()
                if Config.MAIL_USE_TLS or smtp_port == 587:
                    context = ssl.create_default_context()
                    server.starttls(context=context)
                    server.ehlo()
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, [to_email], msg.as_string())

        logger.info("Real SMTP OTP email dispatched successfully.")
        return True, None

    except smtplib.SMTPAuthenticationError:
        logger.error("SMTP authentication failed on %s:%s", smtp_server, smtp_port)
        return False, "SMTP authentication failed. Please check your sender email and 16-character Google App Password."

    except smtplib.SMTPServerDisconnected:
        logger.error("SMTP server disconnected during authentication/send on %s:%s", smtp_server, smtp_port)
        return False, "Mail server disconnected during login. Make sure you are using a valid 16-character Google App Password (not your regular Gmail password)."

    except (smtplib.SMTPConnectError, socket.timeout, TimeoutError, ConnectionRefusedError, OSError):
        logger.error("SMTP connection failed on %s:%s", smtp_server, smtp_port)
        return False, (
            f"Could not connect to mail server ({smtp_server}:{smtp_port}). "
            f"Free cloud hosts often block SMTP ports 465/587 — configure EMAIL_WEBHOOK_URL (Google Apps Script) or an HTTPS email API."
        )

    except smtplib.SMTPRecipientsRefused:
        logger.error("SMTP recipient refused.")
        return False, "Recipient email address was rejected by the mail server."

    except Exception as e:
        logger.error("SMTP dispatch failure: %s", type(e).__name__)
        return False, f"Email delivery failed ({type(e).__name__})."


def _parse_http_error(err: urllib.error.HTTPError) -> str:
    """Safely extract provider error detail without exposing secrets or OTPs."""
    try:
        raw = err.read().decode('utf-8', errors='ignore')
        data = json.loads(raw)
        return str(data.get('message') or data.get('error') or f"HTTP {err.code}")
    except Exception:
        return f"HTTP {err.code}"


def send_otp_sms(to_phone, otp, lang='en'):
    """
    Send OTP code via SMS to a validated registered Indian mobile number.
    Supports MSG91, Fast2SMS, Twilio, Android SMS Gateway (sms-gate.app), and HTTPS SMS Webhook.
    Never logs OTPs and never pretends delivery succeeded when provider is absent or fails.

    Returns:
        tuple (success: bool, error_message: str | None)
    """
    is_valid, clean_10_digit = validate_indian_mobile(to_phone)
    if not is_valid or not clean_10_digit:
        return False, "Invalid Indian mobile number. Must be a valid 10-digit number starting with 6-9."

    provider = get_configured_sms_provider()
    if not provider:
        logger.warning("SMS delivery aborted: no SMS provider credentials configured.")
        return False, "SMS_NOT_CONFIGURED"

    e164_phone = f"+91{clean_10_digit}"
    if lang == 'kn':
        sms_body = (
            f"EcoScrap OTP: {otp}. {Config.OTP_EXPIRY_MINUTES} ನಿಮಿಷಗಳಲ್ಲಿ ಮಾನ್ಯ. "
            f"ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ."
        )
    else:
        sms_body = (
            f"EcoScrap: Your password reset OTP is {otp}. "
            f"Valid for {Config.OTP_EXPIRY_MINUTES} minutes. Do not share with anyone."
        )

    # 1. MSG91 (Indian SMS Gateway with DLT template compliance)
    if provider == 'msg91':
        try:
            template_id = Config.MSG91_TEMPLATE_ID or Config.DLT_TEMPLATE_ID
            payload = {
                "template_id": template_id,
                "mobile": f"91{clean_10_digit}",
                "otp": str(otp),
                "otp_expiry": int(Config.OTP_EXPIRY_MINUTES),
            }
            if Config.MSG91_SENDER_ID:
                payload["sender"] = Config.MSG91_SENDER_ID

            req = urllib.request.Request(
                "https://control.msg91.com/api/v5/otp",
                data=json.dumps(payload).encode('utf-8'),
                method='POST',
            )
            req.add_header('Content-Type', 'application/json')
            req.add_header('authkey', Config.MSG91_AUTH_KEY)

            with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
                resp_json = json.loads(resp.read().decode('utf-8'))
                if resp_json.get('type') == 'success':
                    logger.info("MSG91 OTP SMS dispatched successfully.")
                    return True, None
                msg = resp_json.get('message', 'MSG91 delivery rejected.')
                logger.error("MSG91 rejection: %s", msg)
                return False, f"SMS provider error: {msg}"
        except urllib.error.HTTPError as e:
            detail = _parse_http_error(e)
            logger.error("MSG91 HTTP error: %s", detail)
            return False, f"SMS provider error: {detail}"
        except Exception as e:
            logger.error("MSG91 error: %s", type(e).__name__)
            return False, f"SMS delivery failed ({type(e).__name__})."

    # 2. Fast2SMS (Indian SMS Gateway with OTP or DLT route)
    if provider == 'fast2sms':
        try:
            url = "https://www.fast2sms.com/dev/bulkV2"
            dlt_template = Config.FAST2SMS_MESSAGE_ID or Config.DLT_TEMPLATE_ID
            fast2sms_route = (getattr(Config, 'FAST2SMS_ROUTE', 'otp') or 'otp').strip().lower()
            if Config.FAST2SMS_SENDER_ID and dlt_template:
                # DLT-compliant route
                form_payload = {
                    'route': 'dlt',
                    'sender_id': Config.FAST2SMS_SENDER_ID,
                    'message': dlt_template,
                    'variables_values': f"{otp}|{Config.OTP_EXPIRY_MINUTES}",
                    'numbers': clean_10_digit,
                }
            elif fast2sms_route == 'q':
                # Fast2SMS Quick SMS route (no DLT template required)
                form_payload = {
                    'route': 'q',
                    'message': sms_body,
                    'numbers': clean_10_digit,
                }
            else:
                # Fast2SMS dedicated OTP route
                form_payload = {
                    'route': 'otp',
                    'variables_values': str(otp),
                    'numbers': clean_10_digit,
                }

            req = urllib.request.Request(
                url,
                data=urllib.parse.urlencode(form_payload).encode('utf-8'),
                method='POST',
            )
            req.add_header('authorization', Config.FAST2SMS_API_KEY)
            req.add_header('Content-Type', 'application/x-www-form-urlencoded')

            with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
                resp_data = json.loads(resp.read().decode('utf-8'))
                if resp_data.get('return') is True:
                    logger.info("Fast2SMS OTP dispatched successfully.")
                    return True, None
                msg = resp_data.get('message', ['Fast2SMS error'])
                msg_str = msg[0] if isinstance(msg, list) and msg else str(msg)
                logger.error("Fast2SMS rejection: %s", msg_str)
                return False, f"SMS provider error: {msg_str}"
        except urllib.error.HTTPError as e:
            detail = _parse_http_error(e)
            logger.error("Fast2SMS HTTP error: %s", detail)
            return False, f"SMS provider error: {detail}"
        except Exception as e:
            logger.error("Fast2SMS error: %s", type(e).__name__)
            return False, f"SMS delivery failed ({type(e).__name__})."

    # 3. Twilio
    if provider == 'twilio':
        try:
            account_sid = Config.TWILIO_ACCOUNT_SID
            auth_token = Config.TWILIO_AUTH_TOKEN
            from_phone = Config.TWILIO_PHONE_NUMBER

            url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json"
            data = urllib.parse.urlencode({
                'To': e164_phone,
                'From': from_phone,
                'Body': sms_body
            }).encode('utf-8')

            auth_str = f"{account_sid}:{auth_token}"
            auth_header = "Basic " + base64.b64encode(auth_str.encode('ascii')).decode('ascii')

            req = urllib.request.Request(url, data=data, method='POST')
            req.add_header('Authorization', auth_header)

            with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as response:
                if response.status in (200, 201):
                    logger.info("Twilio OTP SMS dispatched successfully.")
                    return True, None
                logger.error("Twilio returned HTTP %s", response.status)
                return False, f"Twilio returned status {response.status}"
        except urllib.error.HTTPError as e:
            detail = _parse_http_error(e)
            logger.error("Twilio HTTP error: %s", detail)
            return False, f"SMS provider error: {detail}"
        except Exception as e:
            logger.error("Twilio SMS error: %s", type(e).__name__)
            return False, f"SMS delivery failed ({type(e).__name__})."

    # 4. Android SMS Gateway (sms-gate.app - sends real SMS from your Android phone SIM)
    if provider == 'smsgate':
        gateway_url = (getattr(Config, 'ANDROID_SMS_GATEWAY_URL', '') or '').strip()
        parsed = urllib.parse.urlparse(gateway_url)
        is_local_http = parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1')
        if parsed.scheme != 'https' and not is_local_http:
            return False, "Invalid ANDROID_SMS_GATEWAY_URL configuration. Must start with https://."

        try:
            payload = {
                "textMessage": {"text": sms_body},
                "phoneNumbers": [e164_phone],
            }
            auth_str = f"{Config.ANDROID_SMS_GATEWAY_USER}:{Config.ANDROID_SMS_GATEWAY_PASS}"
            auth_header = "Basic " + base64.b64encode(auth_str.encode('utf-8')).decode('ascii')

            req = urllib.request.Request(
                gateway_url,
                data=json.dumps(payload).encode('utf-8'),
                method='POST',
            )
            req.add_header('Content-Type', 'application/json')
            req.add_header('Accept', 'application/json')
            req.add_header('Authorization', auth_header)
            req.add_header('User-Agent', 'Mozilla/5.0')

            with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as response:
                if response.status in (200, 201, 202):
                    logger.info("Android SMS Gateway OTP dispatched successfully.")
                    return True, None
                logger.error("Android SMS Gateway returned HTTP %s", response.status)
                return False, f"SMS gateway returned status {response.status}"
        except urllib.error.HTTPError as e:
            detail = _parse_http_error(e)
            logger.error("Android SMS Gateway HTTP error: %s", detail)
            return False, f"SMS provider error: {detail}"
        except Exception as e:
            logger.error("Android SMS Gateway error: %s", type(e).__name__)
            return False, f"SMS delivery failed ({type(e).__name__})."

    # 5. Generic HTTPS SMS Webhook Relay
    if provider == 'webhook':
        webhook_url = (getattr(Config, 'SMS_WEBHOOK_URL', '') or '').strip()
        parsed = urllib.parse.urlparse(webhook_url)
        is_local_http = parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1')
        if parsed.scheme != 'https' and not is_local_http:
            return False, "Invalid SMS_WEBHOOK_URL configuration. Must start with https://."

        try:
            payload = {
                "to": e164_phone,
                "phone": clean_10_digit,
                "message": sms_body,
            }
            secret = (getattr(Config, 'SMS_WEBHOOK_SECRET', '') or '').strip()
            if secret:
                payload["secret"] = secret

            req = urllib.request.Request(
                webhook_url,
                data=json.dumps(payload).encode('utf-8'),
                method='POST',
            )
            req.add_header('Content-Type', 'application/json')
            req.add_header('Accept', 'application/json')
            req.add_header('User-Agent', 'Mozilla/5.0')

            with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
                raw_body = resp.read().decode('utf-8', errors='ignore').strip()
                resp_data = json.loads(raw_body) if raw_body else {"ok": True}
                status_val = str(resp_data.get('status', '')).lower()
                if resp_data.get('ok') is True or resp_data.get('success') is True or status_val in ('ok', 'success', 'sent'):
                    logger.info("Webhook OTP SMS dispatched successfully.")
                    return True, None
                err_msg = str(resp_data.get('error') or resp_data.get('message') or 'SMS webhook rejected delivery.')
                logger.error("SMS webhook rejection: %s", err_msg)
                return False, f"SMS webhook error: {err_msg}"
        except urllib.error.HTTPError as e:
            detail = _parse_http_error(e)
            logger.error("SMS webhook HTTP error: %s", detail)
            return False, f"SMS provider error: {detail}"
        except Exception as e:
            logger.error("SMS webhook error: %s", type(e).__name__)
            return False, f"SMS delivery failed ({type(e).__name__})."

    return False, "SMS_NOT_CONFIGURED"
