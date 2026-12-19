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
        subject_line = "ನಿಮ್ಮ ಇಕೋಸ್ಕ್ರಾಪ್ ಪರಿಶೀಲನಾ ಕೋಡ್"
        greeting = f"ನಮಸ್ಕಾರ {safe_name},"
        account_line = f"ಖಾತೆ: {safe_masked}" if safe_masked else ""
        intro_text = "ನಿಮ್ಮ EcoScrap ಖಾತೆಯ ಪಾಸ್‌ವರ್ಡ್ ಮರುಹೊಂದಿಸಲು ಈ 6-ಅಂಕಿಯ ಪರಿಶೀಲನಾ ಕೋಡ್ ಅನ್ನು ಬಳಸಿ:"
        otp_label = "ಪರಿಶೀಲನಾ ಕೋಡ್"
        validity_text = f"ಈ ಕೋಡ್ {expiry_minutes} ನಿಮಿಷಗಳವರೆಗೆ ಮಾತ್ರ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ."
        warning_text = "ಭದ್ರತಾ ಸೂಚನೆ: Never share this OTP with anyone. ಈ ಕೋಡ್ ಅನ್ನು ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ. ನೀವು ವಿನಂತಿಸದಿದ್ದರೆ ಈ ಇಮೇಲ್ ನಿರ್ಲಕ್ಷಿಸಿ."
        footer_text = "EcoScrap ತಂಡ"
    else:
        subject_line = "Your EcoScrap verification code"
        greeting = f"Hello {safe_name},"
        account_line = f"Account: {safe_masked}" if safe_masked else ""
        intro_text = "Use the 6-digit verification code below to reset your EcoScrap account password:"
        otp_label = "Verification code"
        validity_text = f"This code expires in {expiry_minutes} minutes."
        warning_text = "Never share this OTP with anyone. If you did not request a password reset, you can safely ignore this email."
        footer_text = "EcoScrap Team"

    account_row = (
        f'<p style="margin:0 0 12px;font-size:13px;color:#475569;">{account_line}</p>'
        if account_line else ''
    )

    # Lightweight inline-styled HTML (no <style> block, emojis, gradients, or dashed boxes)
    # for cleaner transactional rendering and lower spam-filter scores.
    html = f"""<!DOCTYPE html>
<html lang="{html_lib.escape(str(lang or 'en'))}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1.0">
  <title>{subject_line}</title>
</head>
<body style="margin:0;padding:24px 12px;background-color:#f8fafc;font-family:Arial,Helvetica,sans-serif;color:#1e293b;line-height:1.5;">
  <table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="max-width:520px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;border-top:4px solid #0d9668;border-radius:8px;">
    <tr>
      <td style="padding:28px 28px 24px;">
        <p style="margin:0 0 18px;font-size:18px;font-weight:700;color:#0d9668;">EcoScrap</p>
        <p style="margin:0 0 8px;font-size:15px;color:#0f172a;">{greeting}</p>
        {account_row}
        <p style="margin:0 0 18px;font-size:14px;color:#334155;">{intro_text}</p>
        <div style="margin:0 0 18px;padding:16px;background-color:#f0fdf4;border:1px solid #bbf7d0;border-radius:6px;text-align:center;">
          <div style="font-size:12px;color:#047857;margin-bottom:6px;">{otp_label}</div>
          <div style="font-family:'Courier New',Courier,monospace;font-size:28px;font-weight:700;letter-spacing:6px;color:#065f46;">{safe_otp}</div>
        </div>
        <p style="margin:0 0 12px;font-size:13px;color:#334155;">{validity_text}</p>
        <p style="margin:0 0 20px;font-size:13px;color:#64748b;">{warning_text}</p>
        <hr style="border:none;border-top:1px solid #e2e8f0;margin:0 0 14px;">
        <p style="margin:0;font-size:12px;color:#94a3b8;">{footer_text}</p>
      </td>
    </tr>
  </table>
</body>
</html>"""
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
    sender_name, sender_email = _resolve_api_sender()
    payload = {
        "to": to_email,
        "to_name": str(user_name or 'User'),
        "subject": subject,
        "text": plain_text,
        "html": html_content,
        "sender_name": sender_name or "EcoScrap",
    }
    if sender_email:
        payload["replyTo"] = sender_email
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


def _send_email_via_brevo(to_email, user_name, subject, html_content, plain_text=""):
    """Send OTP email over HTTPS via Brevo Transactional Email API v3."""
    api_key = (getattr(Config, 'BREVO_API_KEY', '') or '').strip()
    sender_name, sender_email = _resolve_api_sender('BREVO_SENDER_EMAIL')
    if not sender_email:
        logger.error("Brevo email aborted: verified sender email is missing.")
        return False, "Brevo sender email is not configured. Set BREVO_SENDER_EMAIL or MAIL_DEFAULT_SENDER."

    payload = {
        "sender": {"name": sender_name or "EcoScrap", "email": sender_email},
        "replyTo": {"name": sender_name or "EcoScrap", "email": sender_email},
        "to": [{"email": to_email, "name": str(user_name or 'User')}],
        "subject": subject,
        "htmlContent": html_content,
    }
    if plain_text:
        payload["textContent"] = plain_text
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
        f"Hello {user_name or 'User'},\n\n"
        f"Account: {masked_email}\n"
        f"Your EcoScrap verification code is: {otp}\n\n"
        f"This code expires in {Config.OTP_EXPIRY_MINUTES} minutes.\n"
        f"Never share this OTP with anyone. If you did not request a password reset, you can ignore this email.\n\n"
        f"EcoScrap Team\n"
    )

    if provider == 'webhook':
        return _send_email_via_webhook(to_email, user_name, subject, plain_text, html_content)

    if provider == 'brevo':
        return _send_email_via_brevo(to_email, user_name, subject, html_content, plain_text)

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
    msg['Reply-To'] = smtp_user
    msg['To'] = to_email
    msg['Date'] = formatdate(localtime=True)
    # Match Message-ID domain to the authenticated sender domain to pass DMARC/spam alignment checks
    sender_domain = smtp_user.split('@', 1)[1].strip() if '@' in smtp_user else None
    msg['Message-ID'] = make_msgid(domain=sender_domain)
    msg['Auto-Submitted'] = 'auto-generated'
    msg['X-Auto-Response-Suppress'] = 'All'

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
