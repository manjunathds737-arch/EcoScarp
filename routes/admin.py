"""
Admin routes — Dashboard, Users, Categories, Item Types, Price Rates, Listings, Bids, and Pickups.
"""

from decimal import Decimal
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, g
from db import execute_query, cache_delete, cache_delete_prefix, run_parallel
from utils.auth_helpers import login_required, role_required
from utils.notifications import create_notification, get_unread_count
from utils.price_estimator import get_all_rates

admin_bp = Blueprint('admin', __name__, url_prefix='/admin')


@admin_bp.before_request
def inject_unread():
    """Reuse consolidated unread notification count from session hook if already loaded."""
    if 'user_id' in session and getattr(g, 'unread_count', None) is None:
        g.unread_count = get_unread_count(session['user_id'])


@admin_bp.context_processor
def admin_context():
    """Context processor exposing unread_count to admin templates."""
    return {'unread_count': getattr(g, 'unread_count', 0)}


# ── 1. Admin Dashboard ─────────────────────────────────────────

@admin_bp.route('/dashboard', methods=['GET'])
@login_required
@role_required('admin')
def dashboard():
    """Admin dashboard with comprehensive system statistics and recent activity."""

    # Run 3 independent read queries concurrently (~3x faster over cross-region MySQL)
    agg, recent_users, recent_listings = run_parallel([
        lambda: execute_query(
            """SELECT
                (SELECT COUNT(*) FROM users) AS total_users,
                (SELECT SUM(CASE WHEN role = 'seller' THEN 1 ELSE 0 END) FROM users) AS sellers_count,
                (SELECT SUM(CASE WHEN role = 'buyer' THEN 1 ELSE 0 END) FROM users) AS buyers_count,
                (SELECT COUNT(*) FROM listings) AS total_listings,
                (SELECT SUM(CASE WHEN listing_status = 'available' THEN 1 ELSE 0 END) FROM listings) AS available_listings,
                (SELECT SUM(CASE WHEN listing_status = 'completed' THEN 1 ELSE 0 END) FROM listings) AS completed_listings,
                (SELECT COUNT(*) FROM bids) AS total_bids,
                (SELECT SUM(CASE WHEN bid_status = 'accepted' THEN 1 ELSE 0 END) FROM bids) AS accepted_bids,
                (SELECT COUNT(*) FROM transactions) AS total_transactions""",
            fetchone=True
        ) or {},
        lambda: execute_query(
            """SELECT user_id, full_name, email, phone, role, account_status, created_at
               FROM users
               ORDER BY created_at DESC
               LIMIT 5""",
            fetchall=True
        ) or [],
        lambda: execute_query(
            """SELECT l.listing_id, l.weight_kg, l.condition_grade, l.estimated_price,
                      l.listing_status, l.created_at,
                      it.item_name, c.category_name, u.full_name AS seller_name
               FROM listings l
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users u ON l.seller_id = u.user_id
               ORDER BY l.created_at DESC
               LIMIT 5""",
            fetchall=True
        ) or [],
    ])

    stats = {
        'total_users': int(agg.get('total_users') or 0),
        'sellers_count': int(agg.get('sellers_count') or 0),
        'buyers_count': int(agg.get('buyers_count') or 0),
        'total_listings': int(agg.get('total_listings') or 0),
        'available_listings': int(agg.get('available_listings') or 0),
        'completed_listings': int(agg.get('completed_listings') or 0),
        'total_bids': int(agg.get('total_bids') or 0),
        'accepted_bids': int(agg.get('accepted_bids') or 0),
        'total_transactions': int(agg.get('total_transactions') or 0),
    }

    return render_template(
        'admin/dashboard.html',
        stats=stats,
        recent_users=recent_users,
        recent_listings=recent_listings
    )


# ── 2. Users Management ────────────────────────────────────────

@admin_bp.route('/users', methods=['GET'])
@login_required
@role_required('admin')
def users():
    """Users management page with filtering by role and status."""
    role_filter = request.args.get('role', '').strip().lower()
    status_filter = request.args.get('status', '').strip().lower()

    query = """SELECT user_id, full_name, email, phone, role, account_status, created_at
               FROM users
               WHERE 1=1"""
    params = []

    valid_roles = ('seller', 'buyer', 'admin')
    valid_statuses = ('active', 'inactive', 'blocked')

    if role_filter in valid_roles:
        query += " AND role = %s"
        params.append(role_filter)
    else:
        role_filter = ''

    if status_filter in valid_statuses:
        query += " AND account_status = %s"
        params.append(status_filter)
    else:
        status_filter = ''

    query += " ORDER BY created_at DESC"

    user_list = execute_query(
        query,
        tuple(params) if params else None,
        fetchall=True
    ) or []

    return render_template(
        'admin/users.html',
        users=user_list,
        current_role=role_filter,
        current_status=status_filter
    )


# ── 3. Toggle User Status ──────────────────────────────────────

@admin_bp.route('/users/<int:user_id>/toggle-status', methods=['POST'])
@login_required
@role_required('admin')
def toggle_user_status(user_id):
    """Toggle a user's account status between active and blocked."""
    current_admin_id = session.get('user_id')

    # Prevent admin from blocking themselves
    if user_id == current_admin_id:
        flash('You cannot block your own admin account.', 'danger')
        return redirect(url_for('admin.users'))

    user = execute_query(
        "SELECT user_id, full_name, account_status FROM users WHERE user_id = %s",
        (user_id,),
        fetchone=True
    )

    if not user:
        flash('User not found.', 'danger')
        return redirect(url_for('admin.users'))

    # If active -> blocked; if blocked/inactive -> active
    new_status = 'blocked' if user['account_status'] == 'active' else 'active'

    execute_query(
        "UPDATE users SET account_status = %s, updated_at = NOW() WHERE user_id = %s",
        (new_status, user_id),
        commit=True
    )
    cache_delete(f"user_nav:{user_id}")
    cache_delete('landing_stats')

    action_text = 'blocked' if new_status == 'blocked' else 'activated'
    flash(f"User '{user['full_name']}' has been {action_text}.", 'success')
    return redirect(url_for('admin.users'))


# ── 4. Categories Management ───────────────────────────────────

@admin_bp.route('/categories', methods=['GET'])
@login_required
@role_required('admin')
def categories():
    """Categories management listing with item types count."""
    category_list = execute_query(
        """SELECT c.category_id, c.category_name, c.description, c.created_at,
                  COUNT(it.item_type_id) AS item_types_count
           FROM categories c
           LEFT JOIN item_types it ON c.category_id = it.category_id
           GROUP BY c.category_id, c.category_name, c.description, c.created_at
           ORDER BY c.category_name ASC""",
        fetchall=True
    ) or []

    return render_template('admin/categories.html', categories=category_list)


# ── 5. Add New Category ────────────────────────────────────────

@admin_bp.route('/categories', methods=['POST'])
@login_required
@role_required('admin')
def add_category():
    """Add a new category."""
    category_name = request.form.get('category_name', '').strip()
    description = request.form.get('description', '').strip()

    if not category_name:
        flash('Category name cannot be empty.', 'danger')
        return redirect(url_for('admin.categories'))

    if len(category_name) > 100:
        flash('Category name must not exceed 100 characters.', 'danger')
        return redirect(url_for('admin.categories'))

    # Check for duplicate category name
    existing = execute_query(
        "SELECT category_id FROM categories WHERE LOWER(category_name) = LOWER(%s)",
        (category_name,),
        fetchone=True
    )
    if existing:
        flash(f"A category named '{category_name}' already exists.", 'danger')
        return redirect(url_for('admin.categories'))

    try:
        execute_query(
            "INSERT INTO categories (category_name, description) VALUES (%s, %s)",
            (category_name, description if description else None),
            commit=True
        )
        cache_delete('categories_list')
        cache_delete('item_types_list')
        cache_delete('landing_stats')
        flash(f"Category '{category_name}' created successfully.", 'success')
    except Exception as e:
        flash(f'Failed to add category: {str(e)}', 'danger')

    return redirect(url_for('admin.categories'))


# ── 6. Delete Category ─────────────────────────────────────────

@admin_bp.route('/categories/<int:category_id>/delete', methods=['POST'])
@login_required
@role_required('admin')
def delete_category(category_id):
    """Delete a category only if no item types reference it."""
    category = execute_query(
        "SELECT category_id, category_name FROM categories WHERE category_id = %s",
        (category_id,),
        fetchone=True
    )

    if not category:
        flash('Category not found.', 'danger')
        return redirect(url_for('admin.categories'))

    # Check for referencing item types
    in_use = execute_query(
        "SELECT COUNT(*) AS cnt FROM item_types WHERE category_id = %s",
        (category_id,),
        fetchone=True
    )
    if in_use and in_use['cnt'] > 0:
        flash(f"Cannot delete '{category['category_name']}': it contains {in_use['cnt']} item type(s). Delete or reassign those item types first.", 'danger')
        return redirect(url_for('admin.categories'))

    try:
        execute_query(
            "DELETE FROM categories WHERE category_id = %s",
            (category_id,),
            commit=True
        )
        cache_delete('categories_list')
        cache_delete('item_types_list')
        cache_delete('landing_stats')
        flash(f"Category '{category['category_name']}' deleted successfully.", 'success')
    except Exception as e:
        flash(f'Failed to delete category: {str(e)}', 'danger')

    return redirect(url_for('admin.categories'))


# ── 7. Item Types Management ───────────────────────────────────

@admin_bp.route('/item-types', methods=['GET'])
@login_required
@role_required('admin')
def item_types():
    """Item types management page with category names and price rates count."""
    item_types_list = execute_query(
        """SELECT it.item_type_id, it.item_name, it.description, it.created_at,
                  c.category_id, c.category_name,
                  COUNT(pr.rate_id) AS rates_count
           FROM item_types it
           JOIN categories c ON it.category_id = c.category_id
           LEFT JOIN price_rates pr ON it.item_type_id = pr.item_type_id
           GROUP BY it.item_type_id, it.item_name, it.description, it.created_at,
                    c.category_id, c.category_name
           ORDER BY c.category_name ASC, it.item_name ASC""",
        fetchall=True
    ) or []

    categories_list = execute_query(
        "SELECT category_id, category_name FROM categories ORDER BY category_name ASC",
        fetchall=True
    ) or []

    return render_template(
        'admin/item_types.html',
        item_types=item_types_list,
        categories=categories_list
    )


# ── 8. Add New Item Type ───────────────────────────────────────

@admin_bp.route('/item-types', methods=['POST'])
@login_required
@role_required('admin')
def add_item_type():
    """Add a new item type under a category."""
    item_name = request.form.get('item_name', '').strip()
    category_id = request.form.get('category_id', '').strip()
    description = request.form.get('description', '').strip()

    if not item_name:
        flash('Item type name is required.', 'danger')
        return redirect(url_for('admin.item_types'))

    if not category_id or not category_id.isdigit():
        flash('Please select a valid category.', 'danger')
        return redirect(url_for('admin.item_types'))

    # Check category existence
    cat = execute_query(
        "SELECT category_id FROM categories WHERE category_id = %s",
        (int(category_id),),
        fetchone=True
    )
    if not cat:
        flash('Selected category does not exist.', 'danger')
        return redirect(url_for('admin.item_types'))

    # Check duplicate item name
    existing = execute_query(
        "SELECT item_type_id FROM item_types WHERE LOWER(item_name) = LOWER(%s)",
        (item_name,),
        fetchone=True
    )
    if existing:
        flash(f"An item type named '{item_name}' already exists.", 'danger')
        return redirect(url_for('admin.item_types'))

    try:
        execute_query(
            """INSERT INTO item_types (category_id, item_name, description)
               VALUES (%s, %s, %s)""",
            (int(category_id), item_name, description if description else None),
            commit=True
        )
        cache_delete('item_types_list')
        flash(f"Item type '{item_name}' added successfully.", 'success')
    except Exception as e:
        flash(f'Failed to add item type: {str(e)}', 'danger')

    return redirect(url_for('admin.item_types'))


# ── 9. Price Rates Management ──────────────────────────────────

@admin_bp.route('/price-rates', methods=['GET'])
@login_required
@role_required('admin')
def price_rates():
    """Price rates management page showing market-based Good/Fair/Poor rates with inline edit and add forms."""
    rates_list = get_all_rates()

    item_types_list = execute_query(
        """SELECT it.item_type_id, it.item_name, c.category_name
           FROM item_types it
           JOIN categories c ON it.category_id = c.category_id
           ORDER BY c.category_name ASC, it.item_name ASC""",
        fetchall=True
    ) or []

    # Build item -> {good, fair, poor} matrix from active rates
    matrix_map = {
        it['item_type_id']: {
            'item_type_id': it['item_type_id'],
            'item_name': it['item_name'],
            'category_name': it['category_name'],
            'good': None,
            'fair': None,
            'poor': None,
        }
        for it in item_types_list
    }
    grade_buckets = {'good': [], 'fair': [], 'poor': []}
    for r in rates_list:
        grade = (r.get('condition_grade') or '').lower()
        if grade not in grade_buckets:
            continue
        is_active = bool(r.get('is_active', 1))
        if is_active:
            grade_buckets[grade].append(r)
        item_entry = matrix_map.get(r['item_type_id'])
        if item_entry is not None and (item_entry[grade] is None or is_active):
            item_entry[grade] = r

    for grade in grade_buckets:
        grade_buckets[grade].sort(key=lambda x: (x.get('category_name', ''), x.get('item_name', '').lower()))

    grade_sections = [
        {
            'num': 1,
            'grade': 'good',
            'title': '1. Good',
            'badge': 'success',
            'icon': 'bi-award-fill',
            'description': 'High-grade or clean working scrap — highest market value',
            'rates': grade_buckets['good'],
        },
        {
            'num': 2,
            'grade': 'fair',
            'title': '2. Fair',
            'badge': 'warning',
            'icon': 'bi-check-circle-fill',
            'description': 'Average or mixed scrap — standard market rate',
            'rates': grade_buckets['fair'],
        },
        {
            'num': 3,
            'grade': 'poor',
            'title': '3. Poor',
            'badge': 'danger',
            'icon': 'bi-tools',
            'description': 'Damaged or low-recovery scrap — base salvage rate',
            'rates': grade_buckets['poor'],
        },
    ]

    return render_template(
        'admin/price_rates.html',
        rates=rates_list,
        item_types=item_types_list,
        item_matrix=list(matrix_map.values()),
        grade_sections=grade_sections,
    )


# ── 10. Update Price Rate ──────────────────────────────────────

@admin_bp.route('/price-rates/<int:rate_id>/update', methods=['POST'])
@login_required
@role_required('admin')
def update_price_rate(rate_id):
    """Update an existing rate per kg in price_rates."""
    rate_str = request.form.get('rate_per_kg', '').strip()

    try:
        rate_val = Decimal(rate_str)
        if rate_val <= 0:
            raise ValueError()
    except (ValueError, TypeError):
        flash('Please enter a valid positive number for rate per kg.', 'danger')
        return redirect(url_for('admin.price_rates'))

    # Verify rate exists
    rate_row = execute_query(
        """SELECT pr.rate_id, it.item_name, pr.condition_grade
           FROM price_rates pr
           JOIN item_types it ON pr.item_type_id = it.item_type_id
           WHERE pr.rate_id = %s""",
        (rate_id,),
        fetchone=True
    )
    if not rate_row:
        flash('Price rate record not found.', 'danger')
        return redirect(url_for('admin.price_rates'))

    try:
        execute_query(
            "UPDATE price_rates SET rate_per_kg = %s, updated_at = NOW() WHERE rate_id = %s",
            (rate_val, rate_id),
            commit=True
        )
        cache_delete_prefix('rate:')
        flash(f"Rate for {rate_row['item_name']} ({rate_row['condition_grade']}) updated to ₹{rate_val:.2f}/kg.", 'success')
    except Exception as e:
        flash(f'Failed to update price rate: {str(e)}', 'danger')

    return redirect(url_for('admin.price_rates'))


# ── 11. Add New Price Rate ─────────────────────────────────────

@admin_bp.route('/price-rates/add', methods=['POST'])
@login_required
@role_required('admin')
def add_price_rate():
    """Add a new baseline price rate."""
    item_type_id_str = request.form.get('item_type_id', '').strip()
    condition_grade = request.form.get('condition_grade', '').strip().lower()
    rate_str = request.form.get('rate_per_kg', '').strip()

    if not item_type_id_str or not item_type_id_str.isdigit():
        flash('Please select an item type.', 'danger')
        return redirect(url_for('admin.price_rates'))

    item_type_id = int(item_type_id_str)

    if condition_grade not in ('good', 'fair', 'poor'):
        flash('Please select a valid condition grade (good, fair, or poor).', 'danger')
        return redirect(url_for('admin.price_rates'))

    try:
        rate_val = Decimal(rate_str)
        if rate_val <= 0:
            raise ValueError()
    except (ValueError, TypeError):
        flash('Please enter a valid positive number for rate per kg.', 'danger')
        return redirect(url_for('admin.price_rates'))

    # Check if active rate already exists for this item and condition
    existing = execute_query(
        """SELECT rate_id FROM price_rates
           WHERE item_type_id = %s AND condition_grade = %s AND is_active = 1""",
        (item_type_id, condition_grade),
        fetchone=True
    )
    if existing:
        flash('An active price rate already exists for this item and condition. Please update the existing rate instead.', 'danger')
        return redirect(url_for('admin.price_rates'))

    try:
        execute_query(
            """INSERT INTO price_rates (item_type_id, condition_grade, rate_per_kg, valid_from, is_active)
               VALUES (%s, %s, %s, CURDATE(), 1)""",
            (item_type_id, condition_grade, rate_val),
            commit=True
        )
        cache_delete_prefix('rate:')
        flash('New price rate added successfully.', 'success')
    except Exception as e:
        flash(f'Failed to add price rate: {str(e)}', 'danger')

    return redirect(url_for('admin.price_rates'))


# ── 12. Monitor Listings ───────────────────────────────────────

@admin_bp.route('/listings', methods=['GET'])
@login_required
@role_required('admin')
def listings():
    """Monitor all listings across the platform with status filtering."""
    status_filter = request.args.get('status', '').strip().lower()

    valid_statuses = ('pending', 'available', 'bid_selected', 'pickup_scheduled', 'completed', 'cancelled')

    query = """SELECT l.listing_id, l.seller_id, l.item_type_id, l.image_path,
                      l.predicted_item_name, l.ai_confidence, l.identification_method,
                      l.weight_kg, l.condition_grade, l.estimated_rate_per_kg,
                      l.estimated_price, l.pickup_address, l.city, l.state, l.pincode,
                      l.listing_status, l.description, l.created_at,
                      it.item_name, c.category_name,
                      u.full_name AS seller_name, u.email AS seller_email
               FROM listings l
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users u ON l.seller_id = u.user_id
               WHERE 1=1"""
    params = []

    if status_filter in valid_statuses:
        query += " AND l.listing_status = %s"
        params.append(status_filter)
    else:
        status_filter = ''

    query += " ORDER BY l.created_at DESC"

    listing_list = execute_query(
        query,
        tuple(params) if params else None,
        fetchall=True
    ) or []

    return render_template(
        'admin/listings.html',
        listings=listing_list,
        current_status=status_filter
    )


# ── 13. Monitor Bids ───────────────────────────────────────────

@admin_bp.route('/bids', methods=['GET'])
@login_required
@role_required('admin')
def bids():
    """Monitor all bids across the platform with status filtering."""
    status_filter = request.args.get('status', '').strip().lower()

    valid_statuses = ('pending', 'accepted', 'rejected', 'withdrawn')

    query = """SELECT b.bid_id, b.listing_id, b.buyer_id, b.bid_amount, b.message,
                      b.bid_status, b.created_at,
                      it.item_name, c.category_name,
                      buyer.full_name AS buyer_name, buyer.email AS buyer_email,
                      seller.full_name AS seller_name, seller.email AS seller_email
               FROM bids b
               JOIN listings l ON b.listing_id = l.listing_id
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users buyer ON b.buyer_id = buyer.user_id
               JOIN users seller ON l.seller_id = seller.user_id
               WHERE 1=1"""
    params = []

    if status_filter in valid_statuses:
        query += " AND b.bid_status = %s"
        params.append(status_filter)
    else:
        status_filter = ''

    query += " ORDER BY b.created_at DESC"

    bid_list = execute_query(
        query,
        tuple(params) if params else None,
        fetchall=True
    ) or []

    return render_template(
        'admin/bids.html',
        bids=bid_list,
        current_status=status_filter
    )


# ── 14. Monitor Pickups ────────────────────────────────────────

@admin_bp.route('/pickups', methods=['GET'])
@login_required
@role_required('admin')
def pickups():
    """Monitor and manage all pickup logistics with status filtering."""
    status_filter = request.args.get('status', '').strip().lower()

    valid_statuses = ('not_scheduled', 'scheduled', 'collected', 'delivered', 'cancelled')

    query = """SELECT pd.pickup_id, pd.transaction_id, pd.pickup_address, pd.city, pd.pincode,
                      pd.latitude, pd.longitude, pd.scheduled_date, pd.pickup_status,
                      pd.pickup_notes, pd.created_at, pd.updated_at,
                      t.final_amount, t.transaction_status, t.payment_status,
                      l.listing_id, it.item_name, c.category_name,
                      buyer.user_id AS buyer_id, buyer.full_name AS buyer_name, buyer.phone AS buyer_phone,
                      seller.user_id AS seller_id, seller.full_name AS seller_name, seller.phone AS seller_phone
               FROM pickup_details pd
               JOIN transactions t ON pd.transaction_id = t.transaction_id
               JOIN listings l ON t.listing_id = l.listing_id
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users buyer ON t.buyer_id = buyer.user_id
               JOIN users seller ON t.seller_id = seller.user_id
               WHERE 1=1"""
    params = []

    if status_filter in valid_statuses:
        query += " AND pd.pickup_status = %s"
        params.append(status_filter)
    else:
        status_filter = ''

    query += " ORDER BY pd.created_at DESC"

    pickup_list = execute_query(
        query,
        tuple(params) if params else None,
        fetchall=True
    ) or []

    return render_template(
        'admin/pickups.html',
        pickups=pickup_list,
        current_status=status_filter
    )


# ── 15. Update Pickup Status ───────────────────────────────────

@admin_bp.route('/pickups/<int:pickup_id>/update-status', methods=['POST'])
@login_required
@role_required('admin')
def update_pickup_status(pickup_id):
    """Update pickup status, optional scheduled date, notifications, and cascade completions."""
    new_status = request.form.get('pickup_status', '').strip().lower()
    scheduled_date_raw = request.form.get('scheduled_date', '').strip()

    valid_statuses = ('not_scheduled', 'scheduled', 'collected', 'delivered', 'cancelled')
    if new_status not in valid_statuses:
        flash('Invalid pickup status selected.', 'danger')
        return redirect(url_for('admin.pickups'))

    # Retrieve pickup, transaction, and party details
    pickup = execute_query(
        """SELECT pd.pickup_id, pd.transaction_id, pd.pickup_status, pd.scheduled_date,
                  t.listing_id, t.seller_id, t.buyer_id, it.item_name
           FROM pickup_details pd
           JOIN transactions t ON pd.transaction_id = t.transaction_id
           JOIN listings l ON t.listing_id = l.listing_id
           JOIN item_types it ON l.item_type_id = it.item_type_id
           WHERE pd.pickup_id = %s""",
        (pickup_id,),
        fetchone=True
    )

    if not pickup:
        flash('Pickup details not found.', 'danger')
        return redirect(url_for('admin.pickups'))

    # Handle scheduled date if status is 'scheduled'
    scheduled_date_val = None
    if new_status == 'scheduled':
        if scheduled_date_raw:
            # datetime-local sends YYYY-MM-DDTHH:MM -> convert to YYYY-MM-DD HH:MM:SS
            scheduled_date_val = scheduled_date_raw.replace('T', ' ')
            if len(scheduled_date_val) == 16:
                scheduled_date_val += ':00'
        else:
            # retain existing scheduled_date if already set
            scheduled_date_val = pickup['scheduled_date']

    try:
        if new_status == 'scheduled' and scheduled_date_val:
            execute_query(
                """UPDATE pickup_details
                   SET pickup_status = %s, scheduled_date = %s, updated_at = NOW()
                   WHERE pickup_id = %s""",
                (new_status, scheduled_date_val, pickup_id),
                commit=True
            )
            # Update listing status to pickup_scheduled
            execute_query(
                "UPDATE listings SET listing_status = 'pickup_scheduled', updated_at = NOW() WHERE listing_id = %s",
                (pickup['listing_id'],),
                commit=True
            )
        else:
            execute_query(
                """UPDATE pickup_details
                   SET pickup_status = %s, updated_at = NOW()
                   WHERE pickup_id = %s""",
                (new_status, pickup_id),
                commit=True
            )

        # If delivered, mark transaction and listing as completed
        if new_status == 'delivered':
            execute_query(
                """UPDATE transactions
                   SET transaction_status = 'completed', completed_at = NOW()
                   WHERE transaction_id = %s""",
                (pickup['transaction_id'],),
                commit=True
            )
            execute_query(
                "UPDATE listings SET listing_status = 'completed', updated_at = NOW() WHERE listing_id = %s",
                (pickup['listing_id'],),
                commit=True
            )

        # Notify both seller and buyer
        status_readable = new_status.replace('_', ' ').title()
        item_title = pickup['item_name']
        title = f"Pickup Status: {status_readable}"
        message = f"The pickup status for your transaction on '{item_title}' has been updated to {status_readable}."
        if new_status == 'scheduled' and scheduled_date_val:
            message += f" Scheduled for: {scheduled_date_val}."

        create_notification(pickup['seller_id'], title, message, 'pickup_update')
        create_notification(pickup['buyer_id'], title, message, 'pickup_update')

        flash(f"Pickup status successfully updated to '{status_readable}'.", 'success')

    except Exception as e:
        flash(f'Failed to update pickup status: {str(e)}', 'danger')

    return redirect(url_for('admin.pickups'))


# ── 9. AI Feedback Quality-Control Review Queue ────────────────

@admin_bp.route('/ai-feedback', methods=['GET'])
@login_required
@role_required('admin')
def ai_feedback():
    """Review seller AI confirmations and corrections before future retraining."""
    status_filter = request.args.get('status', '').strip().lower()
    valid_statuses = ('pending_review', 'approved', 'rejected')
    if status_filter not in valid_statuses:
        status_filter = ''

    counts = {'pending_review': 0, 'approved': 0, 'rejected': 0}
    records = []
    try:
        cnt_rows = execute_query(
            "SELECT review_status, COUNT(*) AS c FROM ai_feedback GROUP BY review_status",
            fetchall=True
        ) or []
        for r in cnt_rows:
            st = (r.get('review_status') or '').lower()
            if st in counts:
                counts[st] = int(r.get('c') or 0)

        sql = """SELECT f.*, u.full_name AS seller_name
                 FROM ai_feedback f
                 LEFT JOIN users u ON f.seller_id = u.user_id"""
        params = []
        if status_filter:
            sql += " WHERE f.review_status = %s"
            params.append(status_filter)
        sql += " ORDER BY f.created_at DESC LIMIT 200"
        records = execute_query(sql, tuple(params), fetchall=True) or []
    except Exception as e:
        flash(f'AI feedback queue unavailable: {str(e)}', 'warning')

    return render_template(
        'admin/ai_feedback.html',
        records=records,
        counts=counts,
        status_filter=status_filter,
    )


@admin_bp.route('/ai-feedback/<int:feedback_id>/review', methods=['POST'])
@login_required
@role_required('admin')
def review_ai_feedback(feedback_id):
    """Approve or reject a seller feedback item after manual quality control."""
    decision = request.form.get('decision', '').strip().lower()
    notes = request.form.get('review_notes', '').strip() or None
    if decision not in ('approved', 'rejected'):
        flash('Invalid review decision.', 'danger')
        return redirect(url_for('admin.ai_feedback'))
    try:
        execute_query(
            """UPDATE ai_feedback
               SET review_status = %s, reviewed_by = %s, reviewed_at = NOW(), review_notes = %s
               WHERE feedback_id = %s""",
            (decision, session['user_id'], notes, feedback_id),
            commit=True
        )
        flash(f"Feedback #{feedback_id} marked as '{decision}'.", 'success')
    except Exception as e:
        flash(f'Failed to update feedback record: {str(e)}', 'danger')
    return redirect(url_for('admin.ai_feedback'))
