"""
EcoScrap Notification Service.
Handles delivery of OTP verification codes via real Email (SMTP) and SMS (Twilio / Fast2SMS / MSG91).
Includes branded responsive HTML email templates with English and Kannada localization.
Never leaks OTP in production logs or web responses.
"""

import os
import smtplib
import ssl
import logging
import base64
import json
import re
import socket
import urllib.request
import urllib.parse
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formatdate, make_msgid
from config import Config

logger = logging.getLogger(__name__)


def build_otp_email_html(user_name, otp, expiry_minutes=5, lang='en'):
    """
    Generate responsive branded HTML email template for EcoScrap OTP.
    Supports English ('en') and Kannada ('kn').
    """
    if lang == 'kn':
        subject_line = "ಇಕೋಸ್ಕ್ರಾಪ್ – ಪಾಸ್‌ವರ್ಡ್ ಮರುಹೊಂದಿಸುವ OTP ಪರಿಶೀಲನಾ ಕೋಡ್"
        greeting = f"ನಮಸ್ಕಾರ {user_name},"
        intro_text = "ನಿಮ್ಮ ಇಕೋಸ್ಕ್ರಾಪ್ ಖಾತೆಯ ಪಾಸ್‌ವರ್ಡ್ ಮರುಹೊಂದಿಸಲು ವಿನಂತಿ ಸ್ವೀಕರಿಸಲಾಗಿದೆ. ಪರಿಶೀಲನೆಯನ್ನು ಪೂರ್ಣಗೊಳಿಸಲು ಕೆಳಗಿನ 6-ಅಂಕಿಯ ಪರಿಶೀಲನಾ ಕೋಡ್ (OTP) ಅನ್ನು ಬಳಸಿ:"
        otp_label = "ನಿಮ್ಮ 6-ಅಂಕಿಯ ಪರಿಶೀಲನಾ ಕೋಡ್ (OTP)"
        validity_text = f"ಈ OTPಯು <strong>{expiry_minutes} ನಿಮಿಷಗಳ ಕಾಲ</strong> ಮಾತ್ರ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ."
        warning_text = "ಭದ್ರತಾ ಸೂಚನೆ: ಈ ಕೋಡ್ ಅನ್ನು ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ. ನೀವು ಈ ವಿನಂತಿಯನ್ನು ಮಾಡದಿದ್ದರೆ, ದಯವಿಟ್ಟು ನಿಮ್ಮ ಪಾಸ್‌ವರ್ಡ್ ಬದಲಾಯಿಸಿ ಅಥವಾ ಇಮೇಲ್ ನಿರ್ಲಕ್ಷಿಸಿ."
        footer_text = "ಇಕೋಸ್ಕ್ರಾಪ್ – ಎಐ ಆಧಾರಿತ ಇ-ತ್ಯಾಜ್ಯ ಮತ್ತು ಸ್ಕ್ರ್ಯಾಪ್ ನಿರ್ವಹಣಾ ವ್ಯವಸ್ಥೆ"
    else:
        subject_line = "EcoScrap – Password Reset Verification Code"
        greeting = f"Hello {user_name},"
        intro_text = "We received a request to reset the password for your EcoScrap account. Use the 6-digit verification code below to complete your password reset:"
        otp_label = "YOUR ONE-TIME PASSWORD"
        validity_text = f"This OTP is valid for <strong>{expiry_minutes} minutes</strong> only."
        warning_text = "Security Notice: Never share this OTP with anyone, including EcoScrap staff. If you did not make this request, please change your password immediately."
        footer_text = "EcoScrap – AI-Based E-Waste and Scrap Management System"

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
      margin-bottom: 12px;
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
      margin: 28px 0;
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
      <div class="brand-subtitle">AI E-Waste & Scrap Management System</div>
    </div>
    <div class="content">
      <div class="greeting">{greeting}</div>
      <div class="intro">{intro_text}</div>
      <div class="otp-card">
        <div class="otp-label">{otp_label}</div>
        <div class="otp-digits">{otp}</div>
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


def send_otp_email(to_email, otp, user_name="User", lang='en'):
    """
    Send OTP code via SMTP email to the registered address.
    
    Returns:
        tuple (success: bool, error_message: str | None)
    """
    # Check if SMTP credentials configured
    smtp_user = Config.MAIL_USERNAME.strip() if Config.MAIL_USERNAME else ''
    # Google App Passwords often contain spaces (e.g. 'abcd efgh ijkl mnop')
    smtp_pass = Config.MAIL_PASSWORD.replace(' ', '').strip() if Config.MAIL_PASSWORD else ''

    if not smtp_user or not smtp_pass:
        logger.warning("SMTP email delivery aborted: MAIL_USERNAME or MAIL_PASSWORD is not configured in .env.")
        return False, "SMTP_NOT_CONFIGURED"

    subject, html_content = build_otp_email_html(user_name, otp, Config.OTP_EXPIRY_MINUTES, lang)
    plain_text = (
        f"EcoScrap Verification Code: {otp}\n"
        f"This code expires in {Config.OTP_EXPIRY_MINUTES} minutes.\n"
        f"Do not share this code with anyone.\n"
    )

    # Determine sender — For Gmail SMTP, ensure sender matches the authenticated user
    sender = Config.MAIL_DEFAULT_SENDER.strip()
    if not sender or 'noreply@ecoscrap.com' in sender:
        sender = f"EcoScrap <{smtp_user}>"
    elif '<' not in sender and '@' in smtp_user:
        sender = f"{sender} <{smtp_user}>"

    # Assemble MIME message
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

        logger.info(f"[OK] Real SMTP OTP email successfully delivered to recipient domain.")
        return True, None

    except smtplib.SMTPAuthenticationError as e:
        logger.error(f"SMTP Authentication failure on {smtp_server}:{smtp_port}: {e.smtp_error}")
        return False, "Authentication failed. For Gmail SMTP, please provide a valid 16-character Google App Password (not your primary password)."

    except (smtplib.SMTPConnectError, socket.timeout, TimeoutError, ConnectionRefusedError) as e:
        logger.error(f"SMTP Connection failure on {smtp_server}:{smtp_port}: {e}")
        return False, f"Could not connect to SMTP server ({smtp_server}:{smtp_port}). Please verify network access and port settings."

    except smtplib.SMTPRecipientsRefused as e:
        logger.error(f"SMTP Recipient refused for {to_email}: {e}")
        return False, "Recipient email address was rejected by the mail server."

    except Exception as e:
        logger.error(f"SMTP dispatch failure: {type(e).__name__}: {e}")
        return False, f"Email delivery error: {str(e)}"


def send_otp_sms(to_phone, otp, lang='en'):
    """
    Send OTP code via SMS to a registered Indian mobile number.
    Supports Twilio, Fast2SMS (Indian SMS Gateway), and MSG91.
    
    Returns:
        tuple (success: bool, error_message: str | None)
    """
    if not to_phone:
        return False, "No registered phone number provided."

    # Format numbers
    raw_digits = re.sub(r'[^0-9]', '', str(to_phone))
    if len(raw_digits) < 10:
        return False, "Invalid mobile number format. Must be at least 10 digits."

    # Standardize 10-digit Indian number and E.164
    clean_10_digit = raw_digits[-10:]
    e164_phone = f"+91{clean_10_digit}"

    if lang == 'kn':
        sms_body = f"ನಿಮ್ಮ ಇಕೋಸ್ಕ್ರಾಪ್ OTP ಕೋಡ್ {otp}. ಇದು {Config.OTP_EXPIRY_MINUTES} ನಿಮಿಷಗಳ ಕಾಲ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ. ಯಾರೊಂದಿಗೂ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ."
    else:
        sms_body = f"EcoScrap: Your password reset verification code is {otp}. Valid for {Config.OTP_EXPIRY_MINUTES} minutes. Never share this code."

    # 1. Try Fast2SMS (Popular Indian OTP Gateway)
    if Config.FAST2SMS_API_KEY:
        try:
            url = "https://www.fast2sms.com/dev/bulkV2"
            data = urllib.parse.urlencode({
                'authorization': Config.FAST2SMS_API_KEY,
                'variables_values': otp,
                'route': 'otp',
                'numbers': clean_10_digit
            }).encode('utf-8')

            req = urllib.request.Request(url, data=data, method='POST')
            req.add_header('Content-Type', 'application/x-www-form-urlencoded')

            with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
                resp_data = json.loads(resp.read().decode('utf-8'))
                if resp_data.get('return') is True:
                    logger.info("[OK] SMS dispatched via Fast2SMS gateway.")
                    return True, None
                else:
                    msg = resp_data.get('message', ['Fast2SMS error'])[0] if isinstance(resp_data.get('message'), list) else str(resp_data.get('message'))
                    logger.error(f"Fast2SMS error: {msg}")
                    return False, f"SMS Gateway Error: {msg}"
        except Exception as e:
            logger.error(f"Fast2SMS error: {e}")
            return False, f"SMS Gateway Error: {str(e)}"

    # 2. Try Twilio
    if Config.TWILIO_ACCOUNT_SID and Config.TWILIO_AUTH_TOKEN and Config.TWILIO_PHONE_NUMBER:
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
                    logger.info(f"[OK] Twilio SMS dispatched successfully.")
                    return True, None
                else:
                    err = f"Twilio returned status {response.status}"
                    logger.error(err)
                    return False, err
        except Exception as e:
            logger.error(f"Twilio SMS send error: {e}")
            return False, f"Twilio SMS Error: {str(e)}"

    # 3. Try MSG91 (Indian Gateway)
    if Config.MSG91_AUTH_KEY and Config.MSG91_TEMPLATE_ID:
        try:
            params = urllib.parse.urlencode({
                'template_id': Config.MSG91_TEMPLATE_ID,
                'mobile': f"91{clean_10_digit}",
                'authkey': Config.MSG91_AUTH_KEY,
                'otp': otp
            })
            url = f"https://control.msg91.com/api/v5/otp?{params}"
            req = urllib.request.Request(url, method='POST')
            with urllib.request.urlopen(req, timeout=Config.MAIL_TIMEOUT) as resp:
                resp_json = json.loads(resp.read().decode('utf-8'))
                if resp_json.get('type') == 'success':
                    logger.info("[OK] MSG91 SMS dispatched successfully.")
                    return True, None
                else:
                    return False, f"MSG91: {resp_json.get('message', 'Failed')}"
        except Exception as e:
            logger.error(f"MSG91 error: {e}")
            return False, f"MSG91 SMS Error: {str(e)}"

    # No SMS provider configured
    logger.warning("SMS delivery requested, but no SMS provider credentials (Twilio / Fast2SMS / MSG91) are configured.")
    return False, "SMS_NOT_CONFIGURED"
