from flask import Blueprint, render_template, session
from db import execute_query

main_bp = Blueprint('main', __name__)


@main_bp.route('/')
def index():
    """Landing page with platform statistics."""
    stats = {}
    try:
        result = execute_query(
            "SELECT COUNT(*) AS count FROM users WHERE account_status = 'active'",
            fetchone=True
        )
        stats['users'] = result['count'] if result else 0

        result = execute_query(
            "SELECT COUNT(*) AS count FROM listings",
            fetchone=True
        )
        stats['listings'] = result['count'] if result else 0

        result = execute_query(
            "SELECT COUNT(*) AS count FROM transactions WHERE transaction_status = 'completed'",
            fetchone=True
        )
        stats['transactions'] = result['count'] if result else 0

        result = execute_query(
            "SELECT COUNT(*) AS count FROM categories",
            fetchone=True
        )
        stats['categories'] = result['count'] if result else 0

    except Exception:
        stats = {'users': 0, 'listings': 0, 'transactions': 0, 'categories': 0}

    return render_template('index.html', stats=stats)


@main_bp.route('/about')
def about():
    """About page."""
    return render_template('about.html')
