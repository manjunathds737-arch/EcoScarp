# 🌐 EcoScrap Production Deployment Guide: Obtaining Your Permanent Public URL

This guide provides clear, step-by-step instructions to deploy EcoScrap online and obtain your permanent public URL (such as `https://ecoscrap.onrender.com` or `https://ecoscrap.up.railway.app`).

---

## 🏗️ Deployment Architecture

EcoScrap is built on:
- **Flask (WSGI)** served via **Gunicorn** (`wsgi:app`)
- **MySQL Database** (cloud-compatible with discrete host/user/pass or single `DATABASE_URL` / `MYSQL_URL`)
- **Dual-Engine ONNX AI Image Recognition** (`onnxruntime` + `models/*.onnx`)
- **Bilingual Internationalization (EN / KN)**

---

## 🚀 Option 1: Recommended Free/Low-Cost Deployment via Render (Render.com)

Render provides automatic SSL (HTTPS), GitHub-based automated deploys, environment secret encryption, and free web hosting.

### Step 1: Push your code to GitHub
1. Open your terminal in `D:\Project\E_WASTE_MANAGMENT`.
2. Create a new repository on your GitHub account (named `ecoscrap`).
3. Link and push your local commits:
   ```bash
   git remote add origin https://github.com/<your-username>/ecoscrap.git
   git branch -M main
   git push -u origin main
   ```
*(Note: Your `.env` and secret credentials are automatically protected by `.gitignore` and will never be pushed to GitHub).*

---

### Step 2: Set Up a Cloud MySQL Database (Free Options)

Because Render's native PostgreSQL isn't MySQL, use one of these free managed cloud MySQL providers:

#### A. Aiven for MySQL (Recommended - Free Tier):
1. Sign up at [aiven.io](https://aiven.io).
2. Create a free MySQL service (e.g. in region `ap-south-1` Mumbai or nearest).
3. Copy the **Service URI** (e.g., `mysql://avnadmin:password@host:port/defaultdb?ssl-mode=REQUIRED`).

*OR*

#### B. TiDB Cloud Serverless (Free Forever MySQL-Compatible):
1. Sign up at [tidbcloud.com](https://tidbcloud.com).
2. Create a free Serverless Cluster.
3. Select "Connect with MySQL client" and copy the host, port (4000), user, password, and database.

---

### Step 3: Deploy on Render

1. Sign up/Log in at [render.com](https://render.com).
2. Click **New +** -> **Web Service**.
3. Select **Build and deploy from a Git repository** and connect your `ecoscrap` repository.
4. Configure the settings:
   - **Name**: `ecoscrap` *(or your preferred sub-domain)*
   - **Region**: Singapore or Frankfurt
   - **Branch**: `main`
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python db_init.py && gunicorn wsgi:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
   - **Plan**: `Free`
5. In **Environment Variables**, add:
   - `FLASK_DEBUG` = `False`
   - `FLASK_ENV` = `production`
   - `FLASK_SECRET_KEY` = *(Click Generate for a secure 32-byte secret)*
   - `SESSION_COOKIE_SECURE` = `True`
   - `DATABASE_URL` = *(Paste your cloud MySQL Service URI from Step 2)*
   - *(For Email OTP on Render Free Tier — Render blocks SMTP ports 465/587, so use HTTPS Webhook/API below):*
     - `EMAIL_WEBHOOK_URL` = *(Google Apps Script Web App `/exec` URL — see Free Email OTP Setup below)*
     - `EMAIL_WEBHOOK_SECRET` = *(Any secret passphrase matching your Apps Script)*
   - *(Or on paid Render instances using Gmail SMTP):* `MAIL_USERNAME`, `MAIL_PASSWORD`, `MAIL_DEFAULT_SENDER`
6. Click **Create Web Service**.
7. Render will install dependencies, run `db_init.py` to automatically create all 13 MySQL tables, views, and seed data, and launch Gunicorn.
8. Your permanent public URL will be ready at:
   **`https://ecoscrap.onrender.com`**

---

## ⚡ Option 2: Deployment via Railway (Railway.app)

Railway provides 1-click deployment with built-in MySQL support:

1. Sign up at [railway.app](https://railway.app).
2. Click **New Project** -> **Provision MySQL**.
3. In the same project, click **New** -> **GitHub Repo** -> select `ecoscrap`.
4. Railway will automatically detect `railway.json` and `Procfile`.
5. Under Variables in your web service, reference the MySQL service:
   - `DATABASE_URL` = `${{MySQL.MYSQL_URL}}`
   - `FLASK_DEBUG` = `False`
   - `FLASK_ENV` = `production`
   - `FLASK_SECRET_KEY` = `generate-random-secret`
   - `MAIL_USERNAME` & `MAIL_PASSWORD` = your Gmail and App Password.
6. Under Settings -> **Networking**, click **Generate Domain**.
7. Your permanent public URL will be:
   **`https://ecoscrap-production.up.railway.app`**

---

## 🔒 Setting Up Live Email OTP (HTTPS for Render Free Tier & SMTP for Local/Paid Hosts)

> **Important for Render Free Tier:** Render blocks outbound SMTP ports **25, 465, and 587** on Free web services. Traditional Gmail SMTP (`MAIL_USERNAME` / `MAIL_PASSWORD`) works locally and on paid plans, whereas **HTTPS port 443** relays work on Render Free Tier.

### Option A: 100% Free Gmail via Google Apps Script Webhook (Recommended for Render Free Tier)
Sends OTP emails directly from your own Gmail account over HTTPS with no custom domain required:
1. Open [script.google.com](https://script.google.com) signed into your Gmail account and click **New project**.
2. Replace the code with:
   ```javascript
   function doPost(e) {
     try {
       var payload = JSON.parse((e && e.postData && e.postData.contents) || '{}');
       var expectedSecret = 'CHANGE_THIS_TO_SAME_SECRET_AS_RENDER';
       if (expectedSecret && payload.secret !== expectedSecret) {
         return ContentService.createTextOutput(JSON.stringify({ ok: false, error: 'Unauthorized' }))
           .setMimeType(ContentService.MimeType.JSON);
       }
       MailApp.sendEmail({
         to: String(payload.to),
         subject: String(payload.subject),
         body: String(payload.text || ''),
         htmlBody: String(payload.html || ''),
         name: String(payload.sender_name || 'EcoScrap')
       });
       return ContentService.createTextOutput(JSON.stringify({ ok: true }))
         .setMimeType(ContentService.MimeType.JSON);
     } catch (err) {
       return ContentService.createTextOutput(JSON.stringify({ ok: false, error: String(err) }))
         .setMimeType(ContentService.MimeType.JSON);
     }
   }
   ```
3. Click **Deploy** -> **New deployment** -> gear icon **Select type** -> **Web app**.
4. Set **Execute as**: `Me`, **Who has access**: `Anyone` -> click **Deploy** -> authorize Gmail permission -> copy the Web app URL ending in `/exec`.
5. In Render **Environment Variables**, add:
   - `EMAIL_WEBHOOK_URL` = `https://script.google.com/macros/s/.../exec`
   - `EMAIL_WEBHOOK_SECRET` = *(exact same secret string you put in `expectedSecret`)*

### Option B: Transactional Email API (Brevo / Resend over HTTPS)
If you own a verified sender domain, you can set:
- **Brevo:** `BREVO_API_KEY` and `BREVO_SENDER_EMAIL` (or `MAIL_DEFAULT_SENDER`)
- **Resend:** `RESEND_API_KEY` and `RESEND_SENDER_EMAIL`

### Option C: Google Gmail SMTP App Password (Local PC / Paid Render / Railway / VPS)

To allow EcoScrap to send real 6-digit OTPs via your Gmail account where SMTP port 587 is allowed:

1. Go to your Google Account: [https://myaccount.google.com/security](https://myaccount.google.com/security)
2. Ensure **2-Step Verification** is turned **ON**.
3. Search for **App passwords** in the top search bar (or visit [https://myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords)).
4. Enter an app name: `EcoScrap`.
5. Click **Create**. Google will generate a **16-character password** (e.g., `abcd efgh ijkl mnop`).
6. Set in your `.env` (or cloud host environment variables):
   ```ini
   MAIL_SERVER=smtp.gmail.com
   MAIL_PORT=587
   MAIL_USE_TLS=True
   MAIL_USE_SSL=False
   MAIL_USERNAME=your_email@gmail.com
   MAIL_PASSWORD=abcdefghijklmnop
   MAIL_DEFAULT_SENDER=EcoScrap <your_email@gmail.com>
   ```

---

## 📱 Setting Up Mobile SMS OTP Gateways (Optional)

EcoScrap supports five SMS options out of the box (working in both web browser and the installed Phone App):

### 1. Free via Your Own Android Phone SIM (`sms-gate.app`):
1. Install the open-source **SMS Gateway for Android** app from [sms-gate.app](https://sms-gate.app).
2. Enable **Cloud Server** inside the app to get your username and password.
3. Add on Render / `.env`:
   - `ANDROID_SMS_GATEWAY_USER` = *(username from app)*
   - `ANDROID_SMS_GATEWAY_PASS` = *(password from app)*

### 2. Fast2SMS (Indian Gateway):
- Get API key at [fast2sms.com](https://www.fast2sms.com)
- Set `FAST2SMS_API_KEY=your_key` in `.env` (optional `FAST2SMS_ROUTE=q` for non-DLT Quick SMS)

### 3. Twilio:
- Set `TWILIO_ACCOUNT_SID=...`, `TWILIO_AUTH_TOKEN=...`, `TWILIO_PHONE_NUMBER=...`

### 4. MSG91:
- Set `MSG91_AUTH_KEY=...`, `MSG91_TEMPLATE_ID=...`, `MSG91_SENDER_ID=ECOSRP`

### 5. Custom HTTPS SMS Webhook:
- Set `SMS_WEBHOOK_URL=https://...` and optional `SMS_WEBHOOK_SECRET=...`

If no provider is configured, EcoScrap will clearly notify the user:
*"Mobile SMS delivery is currently not configured on this server. Please use Email recovery."*

---

## 🌐 Connecting a Custom Domain (e.g. `www.ecoscrap.in`)

If you purchase a custom domain from GoDaddy, Namecheap, or Cloudflare:
1. In Render or Railway, go to **Settings** -> **Custom Domains**.
2. Enter your domain: `www.ecoscrap.in` or `ecoscrap.in`.
3. In your domain registrar DNS settings:
   - For `www`: Add a **CNAME** record pointing to your host URL (e.g. `ecoscrap.onrender.com`).
   - For apex (`@`): Add an **A** or **ANAME/ALIAS** record pointing to the IP provided by your host.
4. Render and Railway automatically provision a free, auto-renewing **Let's Encrypt SSL certificate** for HTTPS.

---

## 📱 Using EcoScrap as a Phone App (PWA + Direct Camera AI Scan)

Once deployed over HTTPS (Render / Railway / custom domain):
1. **Android (Chrome):** Open your site URL -> tap the **"Install"** banner at the bottom (or Chrome menu `⋮` -> **Install app / Add to Home screen**). EcoScrap launches full-screen from your home screen with its app icon.
2. **iPhone / iPad (Safari):** Open your site URL -> tap **Share** -> **Add to Home Screen**.
3. **Direct Camera Scrap Scan:** Sellers on phones can tap **Take Photo** on the New Listing / Edit Listing page to open the rear camera directly and run AI recognition immediately.

> **Note on Render Free Tier Uploads:** Render's free ephemeral filesystem resets local files (`static/uploads/`) on redeploy or spin-down. For production image persistence across restarts, mount a Render Persistent Disk at `/opt/render/project/src/static/uploads` or connect object storage (S3 / Cloudinary).
