import os
from flask import Blueprint, render_template, session, current_app, send_from_directory
from db import execute_query, cache_get, cache_set

main_bp = Blueprint('main', __name__)


@main_bp.route('/')
def index():
    """Landing page with platform statistics."""
    use_cache = not current_app.config.get('TESTING', False)
    cached_stats = cache_get('landing_stats') if use_cache else None
    if cached_stats is not None:
        return render_template('index.html', stats=cached_stats)

    stats = {'users': 0, 'listings': 0, 'transactions': 0, 'categories': 0}
    try:
        row = execute_query(
            """SELECT
                (SELECT COUNT(*) FROM users WHERE account_status = 'active') AS users_count,
                (SELECT COUNT(*) FROM listings) AS listings_count,
                (SELECT COUNT(*) FROM transactions WHERE transaction_status = 'completed') AS transactions_count,
                (SELECT COUNT(*) FROM categories) AS categories_count""",
            fetchone=True
        )
        if row:
            stats['users'] = int(row.get('users_count') or 0)
            stats['listings'] = int(row.get('listings_count') or 0)
            stats['transactions'] = int(row.get('transactions_count') or 0)
            stats['categories'] = int(row.get('categories_count') or 0)
        if use_cache:
            cache_set('landing_stats', stats, ttl=180)
    except Exception:
        pass

    return render_template('index.html', stats=stats)


@main_bp.route('/about')
def about():
    """About page."""
    return render_template('about.html')


@main_bp.route('/manifest.json')
def pwa_manifest():
    """Serve PWA Web App Manifest from root."""
    return send_from_directory(
        os.path.join(current_app.root_path, 'static'),
        'manifest.json',
        mimetype='application/manifest+json'
    )


@main_bp.route('/sw.js')
def pwa_service_worker():
    """Serve PWA Service Worker from root so its scope covers the entire app."""
    response = send_from_directory(
        os.path.join(current_app.root_path, 'static'),
        'sw.js',
        mimetype='application/javascript'
    )
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response
