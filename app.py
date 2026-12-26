"""
E-Waste Management System — Main Application
Flask app factory with blueprint registration, CSRF protection, and production features.
"""

import os
import gzip
import secrets
import hashlib
from datetime import timedelta
from flask import Flask, jsonify, request, session, redirect, url_for, flash, render_template
from werkzeug.middleware.proxy_fix import ProxyFix
from config import Config

_COMPRESSIBLE_TYPES = frozenset({
    'text/html',
    'text/css',
    'text/plain',
    'text/javascript',
    'application/javascript',
    'application/json',
    'application/manifest+json',
    'image/svg+xml',
})
_SKIP_SESSION_ENDPOINTS = frozenset({
    'static',
    'auth.logout',
    'main.pwa_manifest',
    'main.pwa_service_worker',
    'language.js_translations',
    'health_check',
    'ping_check',
})


def create_app():
    """Application factory — creates and configures the Flask app."""

    app = Flask(__name__)

    # ── Configuration ──────────────────────────────────────────
    app.config['SECRET_KEY'] = Config.SECRET_KEY
    app.config['MAX_CONTENT_LENGTH'] = Config.MAX_CONTENT_LENGTH
    app.config['SESSION_COOKIE_HTTPONLY'] = Config.SESSION_COOKIE_HTTPONLY
    app.config['SESSION_COOKIE_SAMESITE'] = Config.SESSION_COOKIE_SAMESITE
    app.config['SESSION_COOKIE_SECURE'] = Config.SESSION_COOKIE_SECURE
    app.config['PREFERRED_URL_SCHEME'] = 'https' if not Config.DEBUG else 'http'
    app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 86400
    app.permanent_session_lifetime = timedelta(days=7)

    # Store custom config for easy access in routes
    app.config['DB_HOST'] = Config.DB_HOST
    app.config['DB_PORT'] = Config.DB_PORT
    app.config['DB_USER'] = Config.DB_USER
    app.config['DB_PASSWORD'] = Config.DB_PASSWORD
    app.config['DB_NAME'] = Config.DB_NAME
    app.config['UPLOAD_FOLDER'] = Config.UPLOAD_FOLDER
    app.config['ALLOWED_EXTENSIONS'] = Config.ALLOWED_EXTENSIONS

    # ── ProxyFix for Production HTTPS Reverse Proxies ──────────
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

    # ── Ensure upload directory exists ─────────────────────────
    upload_path = os.path.join(app.root_path, Config.UPLOAD_FOLDER)
    os.makedirs(upload_path, exist_ok=True)

    # ── CSRF Protection Helper ─────────────────────────────────
    def get_csrf_token():
        if '_csrf_token' not in session:
            session['_csrf_token'] = secrets.token_hex(32)
        return session['_csrf_token']

    app.jinja_env.globals['csrf_token'] = get_csrf_token

    @app.context_processor
    def inject_csrf():
        return {'csrf_token': get_csrf_token}

    # ── Register Blueprints ────────────────────────────────────
    from routes.main import main_bp
    app.register_blueprint(main_bp)

    from routes.auth import auth_bp
    app.register_blueprint(auth_bp)

    from routes.seller import seller_bp
    app.register_blueprint(seller_bp)

    from routes.buyer import buyer_bp
    app.register_blueprint(buyer_bp)

    from routes.admin import admin_bp
    app.register_blueprint(admin_bp)

    # ── Bilingual i18n System (EN | KN) ───────────────────────
    from utils.i18n import init_app as init_i18n
    init_i18n(app)

    # ── Session Validation & Unread Badge Hook ─────────────────
    @app.before_request
    def validate_session_state():
        # Consolidate session validation + unread count into 1 cached lookup (0 DB queries on fast taps)
        ep = request.endpoint or ''
        if 'user_id' in session and ep and ep not in _SKIP_SESSION_ENDPOINTS and not ep.startswith('static'):
            try:
                from db import execute_query, cache_get, cache_set
                uid = session['user_id']
                cache_key = f"user_nav:{uid}"
                use_cache = not app.config.get('TESTING', False)
                user_snap = cache_get(cache_key) if use_cache else None

                if user_snap is None:
                    row = execute_query(
                        """SELECT u.password_hash, u.account_status,
                                  (SELECT COUNT(*) FROM notifications n
                                   WHERE n.user_id = u.user_id AND n.is_read = 0) AS unread_count
                           FROM users u
                           WHERE u.user_id = %s""",
                        (uid,), fetchone=True
                    )
                    user_snap = {
                        'exists': bool(row),
                        'status': row.get('account_status') if row else None,
                        'pw_ver': hashlib.sha256(row['password_hash'].encode('utf-8')).hexdigest()[:16] if row and row.get('password_hash') else '',
                        'unread_count': int(row.get('unread_count') or 0) if row else 0,
                    }
                    if use_cache:
                        cache_set(cache_key, user_snap, ttl=60)

                if not user_snap.get('exists') or user_snap.get('status') != 'active':
                    session.clear()
                    flash('Your account is no longer active. Please contact support.', 'warning')
                    return redirect(url_for('auth.login'))

                # Invalidate if password was changed elsewhere
                if 'pw_ver' in session and session['pw_ver'] != user_snap.get('pw_ver'):
                    cur_lang = session.get('lang', 'en')
                    session.clear()
                    session['lang'] = cur_lang
                    flash('Your session has expired because your password was changed. Please login again.', 'info')
                    return redirect(url_for('auth.login'))

                unread = user_snap.get('unread_count', 0)
                from flask import g
                g.unread_count = unread
                session['unread_count'] = unread
            except Exception:
                pass

    # ── Security, Caching & Gzip Compression Headers ───────────
    @app.after_request
    def add_security_headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'SAMEORIGIN'
        response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'

        if request.endpoint == 'static' and 'Cache-Control' not in response.headers:
            response.headers['Cache-Control'] = 'public, max-age=86400'

        if (
            response.status_code == 200
            and not response.direct_passthrough
            and 'Content-Encoding' not in response.headers
            and response.mimetype in _COMPRESSIBLE_TYPES
            and 'gzip' in request.headers.get('Accept-Encoding', '').lower()
        ):
            raw = response.get_data()
            if len(raw) >= 1024:
                compressed = gzip.compress(raw, compresslevel=1)
                if len(compressed) < len(raw):
                    response.set_data(compressed)
                    response.headers['Content-Encoding'] = 'gzip'
                    response.headers['Content-Length'] = len(compressed)
                    response.vary.add('Accept-Encoding')

        return response

    # ── Zero-Dependency Liveness & Health Check Endpoints ─────
    @app.route('/ping')
    def ping_check():
        """Ultra-fast liveness endpoint for Render healthCheckPath & external 24/7 monitors (no DB/AI)."""
        resp = jsonify({'status': 'ok', 'service': 'EcoScrap'})
        resp.headers['Cache-Control'] = 'no-store'
        return resp, 200

    @app.route('/health')
    def health_check():
        """Health check endpoint for Render / Railway uptime monitoring (supports ?ping=1 and ?ai=1)."""
        if request.args.get('ping') == '1':
            return ping_check()
        if request.args.get('ai') == '1':
            from utils.ai_engine import get_model_status
            do_load = request.args.get('load') == '1'
            do_ocr = request.args.get('ocr') == '1'
            ai_status = get_model_status(load=do_load, test_ocr=do_ocr)
            resp = jsonify({'service': 'EcoScrap', **ai_status})
            resp.headers['Cache-Control'] = 'no-store'
            return resp, (200 if (ai_status['ai_ready'] or not do_load) else 503)
        db_status = "connected"
        try:
            from db import execute_query
            execute_query("SELECT 1", fetchone=True, retries=0)
        except Exception as e:
            db_status = f"error: {type(e).__name__}: {str(e)}"

        is_healthy = (db_status == "connected")
        resp = jsonify({
            'status': 'healthy' if is_healthy else 'degraded',
            'database': db_status,
            'service': 'EcoScrap',
            'environment': Config.ENV
        })
        resp.headers['Cache-Control'] = 'no-store'
        return resp, (200 if is_healthy else 503)

    # ── API: Price Estimation (used by listing forms) ─────────
    from utils.price_estimator import estimate_price

    @app.route('/api/estimate-price')
    def api_estimate_price():
        """Return estimated price for a given item_type, condition, weight."""
        if 'user_id' not in session:
            return jsonify({'error': 'Login required'}), 401
        try:
            item_type_id = int(request.args.get('item_type_id', 0))
            condition = request.args.get('condition', '')
            weight = float(request.args.get('weight', 0))
            if not item_type_id or not condition or weight <= 0:
                return jsonify({'error': 'Invalid parameters'}), 400
            result = estimate_price(item_type_id, condition, weight)
            if result is None:
                return jsonify({'error': 'No rate found'}), 404
            return jsonify(result)
        except (ValueError, TypeError):
            return jsonify({'error': 'Invalid parameters'}), 400

    # ── API: AI Image Analysis ──────────────────────────────────
    from werkzeug.utils import secure_filename as _secure_filename
    from uuid import uuid4 as _uuid4

    @app.route('/api/ai-analyse', methods=['POST'])
    def api_ai_analyse():
        """
        Accepts a multipart image upload and returns AI analysis JSON.
        Does NOT save to the database — only analyses and returns results.
        """
        if 'user_id' not in session:
            return jsonify({'error': 'Login required'}), 401

        try:
            from utils.ai_engine import classify_image, is_model_available, get_last_model_error

            if not is_model_available():
                detail = get_last_model_error()
                err_msg = 'AI engine not available. ONNX model missing.'
                if detail:
                    err_msg = f'{err_msg} ({detail})'
                return jsonify({
                    'success': False,
                    'model_available': False,
                    'error': err_msg,
                }), 503

            image_file = request.files.get('image')
            if not image_file or image_file.filename == '':
                return jsonify({'error': 'No image file provided'}), 400

            allowed = app.config.get('ALLOWED_EXTENSIONS', {'png', 'jpg', 'jpeg', 'webp'})
            ext = image_file.filename.rsplit('.', 1)[-1].lower() if '.' in image_file.filename else ''
            if ext not in allowed:
                return jsonify({'error': f'File format not supported: .{ext}'}), 400

            # Save to uploads directory
            orig_name = _secure_filename(image_file.filename)
            prefix = _uuid4().hex[:8]
            unique_filename = f"{prefix}_{orig_name}"
            upload_dir = os.path.join(app.root_path, app.config['UPLOAD_FOLDER'])
            os.makedirs(upload_dir, exist_ok=True)
            save_path = os.path.join(upload_dir, unique_filename)
            image_file.save(save_path)

            # Run AI classification (prefers zero-RAM browser OCR text when provided)
            client_ocr_text = (request.form.get('ocr_text') or '').strip()[:1000]
            result = classify_image(save_path, client_ocr_text=client_ocr_text)
            result['temp_image_path'] = f"uploads/{unique_filename}"
            result['temp_filename'] = unique_filename

            # Translate presentation labels for active language
            from utils.i18n import translate, get_current_language
            cur_lang = get_current_language()

            def _localize_obj(obj, _seen=None):
                if _seen is None:
                    _seen = set()
                if not isinstance(obj, dict) or id(obj) in _seen:
                    return
                _seen.add(id(obj))
                obj['item_label_en'] = obj.get('item_label')
                obj['category_label_en'] = obj.get('category_label')
                obj['handling_category_en'] = obj.get('handling_category')
                obj['material_en'] = obj.get('material')
                obj['recommended_action_en'] = obj.get('recommended_action')

                obj['item_label_kn'] = translate(obj.get('item_label'), 'kn')
                obj['category_label_kn'] = translate(obj.get('category_label'), 'kn')
                obj['handling_category_kn'] = translate(obj.get('handling_category'), 'kn')
                obj['material_kn'] = translate(obj.get('material'), 'kn')
                obj['recommended_action_kn'] = translate(obj.get('recommended_action'), 'kn')

                det_lbl = str(obj.get('detected_label') or '').strip()
                if det_lbl:
                    obj['material_en'] = f"{obj['material_en']} [Label Read: {det_lbl}]"
                    obj['material_kn'] = f"{obj['material_kn']} [{translate('Label Read', 'kn')}: {det_lbl}]"
                    obj['material'] = obj['material_kn'] if cur_lang == 'kn' else obj['material_en']

                if cur_lang == 'kn':
                    obj['item_label'] = obj['item_label_kn']
                    obj['category_label'] = obj['category_label_kn']
                    obj['handling_category'] = obj['handling_category_kn']
                    obj['material'] = obj['material_kn']
                    obj['recommended_action'] = obj['recommended_action_kn']
                    if 'level_1_category' in obj:
                        obj['level_1_category'] = translate(obj['level_1_category'], 'kn')
                    if 'level_3_item' in obj:
                        obj['level_3_item'] = translate(obj['level_3_item'], 'kn')
                    if 'level_4_material' in obj:
                        obj['level_4_material'] = translate(obj['level_4_material'], 'kn')
                    if 'level_5_recycling_class' in obj:
                        obj['level_5_recycling_class'] = translate(obj['level_5_recycling_class'], 'kn')
                    if 'level_6_recommended_action' in obj:
                        obj['level_6_recommended_action'] = translate(obj['level_6_recommended_action'], 'kn')

            seen_objs = set()
            if result.get('primary'):
                _localize_obj(result['primary'], seen_objs)
            for det in result.get('detections', []):
                _localize_obj(det, seen_objs)

            return jsonify(result)

        except Exception as e:
            import logging
            logging.getLogger(__name__).exception("AI analysis API error: %s", e)
            return jsonify({'success': False, 'error': str(e)}), 500

    # ── Friendly Global Error Handlers ─────────────────────────
    @app.errorhandler(403)
    def handle_403(e):
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Forbidden'}), 403
        return render_template(
            'error.html',
            icon='bi-shield-lock',
            title='Access Restricted',
            message='You do not have permission to view this page. Please login with the right account.'
        ), 403

    @app.errorhandler(404)
    def handle_404(e):
        if request.path.startswith('/api/'):
            return jsonify({'error': 'Not found'}), 404
        return render_template(
            'error.html',
            icon='bi-compass',
            title='Page Not Found',
            message='The page you opened does not exist or may have moved.'
        ), 404

    @app.errorhandler(500)
    def handle_500(e):
        import logging
        logging.getLogger(__name__).exception("Unhandled server error on %s", request.path)
        if request.path.startswith('/api/'):
            return jsonify({'success': False, 'error': 'Temporary server issue. Please try again.'}), 500
        return render_template(
            'error.html',
            icon='bi-arrow-repeat',
            title='Temporary Connection Issue',
            message='The server took a moment to respond. Please tap Retry to open the page properly.'
        ), 500

    return app


# ── Entry Point ────────────────────────────────────────────────
if __name__ == '__main__':
    app = create_app()
    app.run(
        host=os.getenv('FLASK_HOST', '0.0.0.0'),
        port=int(os.getenv('FLASK_PORT', 5000)),
        debug=Config.DEBUG,
    )
