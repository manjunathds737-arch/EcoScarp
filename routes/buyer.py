"""
Buyer routes — Dashboard, Marketplace, Bidding, Pickups, and Notifications.
All routes are protected by @login_required and @role_required('buyer').
"""

import math
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, g, current_app
from db import execute_query, cache_get, cache_set, run_parallel
from utils.auth_helpers import login_required, role_required, validate_indian_mobile
from utils.notifications import (
    create_notification,
    get_notifications,
    get_unread_count,
    mark_all_read,
    mark_as_read
)

buyer_bp = Blueprint('buyer', __name__, url_prefix='/buyer')


# ── Context Processor & Hooks ─────────────────────────────────

@buyer_bp.before_request
def inject_unread():
    """Reuse consolidated unread notification count from session hook if already loaded."""
    if 'user_id' in session and getattr(g, 'unread_count', None) is None:
        g.unread_count = get_unread_count(session['user_id'])


@buyer_bp.context_processor
def buyer_context():
    """Inject unread_count into template context."""
    return {'unread_count': getattr(g, 'unread_count', 0)}


# ── 1. Buyer Dashboard ────────────────────────────────────────

@buyer_bp.route('/dashboard')
@login_required
@role_required('buyer')
def dashboard():
    """Buyer dashboard with key statistics, recent listings, and recent bids."""
    user_id = session['user_id']
    stats = {
        'available_listings': 0,
        'total_bids': 0,
        'accepted_bids': 0,
        'active_transactions': 0
    }

    buyer_phone = ''
    try:
        # Run 3 independent read queries concurrently (~3x faster over cross-region MySQL)
        summary_row, recent_listings, recent_bids = run_parallel([
            lambda: execute_query(
                """SELECT
                    (SELECT COUNT(*) FROM listings WHERE listing_status = 'available') AS available_listings,
                    (SELECT COUNT(*) FROM bids WHERE buyer_id = %s) AS total_bids,
                    (SELECT COUNT(*) FROM bids WHERE buyer_id = %s AND bid_status = 'accepted') AS accepted_bids,
                    (SELECT COUNT(*) FROM transactions WHERE buyer_id = %s AND transaction_status IN ('confirmed', 'pickup_pending', 'in_progress')) AS active_transactions,
                    (SELECT phone FROM users WHERE user_id = %s) AS buyer_phone""",
                (user_id, user_id, user_id, user_id),
                fetchone=True
            ) or {},
            lambda: execute_query(
                """SELECT l.listing_id, l.seller_id, l.image_path, l.weight_kg, l.condition_grade,
                          l.estimated_rate_per_kg, l.estimated_price, l.created_at, l.city, l.state,
                          it.item_name, c.category_name, u.full_name AS seller_name
                   FROM listings l
                   JOIN item_types it ON l.item_type_id = it.item_type_id
                   JOIN categories c ON it.category_id = c.category_id
                   JOIN users u ON l.seller_id = u.user_id
                   WHERE l.listing_status = 'available'
                   ORDER BY l.created_at DESC
                   LIMIT 5""",
                fetchall=True
            ) or [],
            lambda: execute_query(
                """SELECT b.bid_id, b.listing_id, b.bid_amount, b.bid_status, b.created_at,
                          l.estimated_price, l.weight_kg, l.condition_grade, l.listing_status,
                          it.item_name, c.category_name
                   FROM bids b
                   JOIN listings l ON b.listing_id = l.listing_id
                   JOIN item_types it ON l.item_type_id = it.item_type_id
                   JOIN categories c ON it.category_id = c.category_id
                   WHERE b.buyer_id = %s
                   ORDER BY b.created_at DESC
                   LIMIT 5""",
                (user_id,),
                fetchall=True
            ) or [],
        ])
        stats['available_listings'] = int(summary_row.get('available_listings') or 0)
        stats['total_bids'] = int(summary_row.get('total_bids') or 0)
        stats['accepted_bids'] = int(summary_row.get('accepted_bids') or 0)
        stats['active_transactions'] = int(summary_row.get('active_transactions') or 0)
        buyer_phone = summary_row.get('buyer_phone') or ''
    except Exception:
        recent_listings = []
        recent_bids = []

    return render_template(
        'buyer/dashboard.html',
        stats=stats,
        recent_listings=recent_listings,
        recent_bids=recent_bids,
        buyer_phone=buyer_phone
    )


@buyer_bp.route('/update-phone', methods=['POST'])
@login_required
@role_required('buyer')
def update_phone():
    """Allow buyer to add or update their contact mobile number."""
    user_id = session['user_id']
    raw_phone = request.form.get('phone', '').strip()

    is_valid, clean_10 = validate_indian_mobile(raw_phone)
    if not is_valid or not clean_10:
        flash('Please enter a valid 10-digit Indian mobile number (e.g. 9876543210).', 'danger')
        return redirect(url_for('buyer.dashboard'))

    candidates = (clean_10, f"0{clean_10}", f"+91{clean_10}", f"91{clean_10}")
    conflict = execute_query(
        "SELECT user_id FROM users WHERE user_id != %s AND phone IN (%s, %s, %s, %s)",
        (user_id, *candidates),
        fetchone=True
    )
    if conflict:
        flash('An account with this phone number already exists.', 'danger')
        return redirect(url_for('buyer.dashboard'))

    execute_query(
        "UPDATE users SET phone = %s, updated_at = NOW() WHERE user_id = %s",
        (clean_10, user_id),
        commit=True
    )
    flash('Your mobile number has been updated successfully.', 'success')
    return redirect(url_for('buyer.dashboard'))


# ── 2. Browse Marketplace ─────────────────────────────────────

@buyer_bp.route('/marketplace')
@login_required
@role_required('buyer')
def marketplace():
    """Browse all available listings with search and filter capabilities."""
    search_query = request.args.get('search', '').strip()
    category_id = request.args.get('category', '').strip()
    condition = request.args.get('condition', '').strip()
    min_price = request.args.get('min_price', '').strip()
    max_price = request.args.get('max_price', '').strip()

    # Pagination params
    try:
        page = max(1, int(request.args.get('page', 1)))
    except (ValueError, TypeError):
        page = 1
    per_page = 9

    # Build dynamic filter conditions
    where_clauses = ["l.listing_status = 'available'"]
    params = []

    if search_query:
        where_clauses.append("(it.item_name LIKE %s OR l.description LIKE %s OR l.city LIKE %s OR c.category_name LIKE %s)")
        like_term = f"%{search_query}%"
        params.extend([like_term, like_term, like_term, like_term])

    if category_id:
        try:
            cat_id_int = int(category_id)
            where_clauses.append("c.category_id = %s")
            params.append(cat_id_int)
        except (ValueError, TypeError):
            pass

    if condition in ('good', 'fair', 'poor'):
        where_clauses.append("l.condition_grade = %s")
        params.append(condition)

    if min_price:
        try:
            min_val = float(min_price)
            where_clauses.append("l.estimated_price >= %s")
            params.append(min_val)
        except (ValueError, TypeError):
            pass

    if max_price:
        try:
            max_val = float(max_price)
            where_clauses.append("l.estimated_price <= %s")
            params.append(max_val)
        except (ValueError, TypeError):
            pass

    where_sql = " AND ".join(where_clauses)

    try:
        # Fetch categories from cache (avoids redundant round-trip on every filter/page tap)
        use_cache = not current_app.config.get('TESTING', False)
        categories = cache_get('categories_list') if use_cache else None
        if categories is None:
            categories = execute_query(
                "SELECT category_id, category_name FROM categories ORDER BY category_name",
                fetchall=True
            ) or []
            if use_cache:
                cache_set('categories_list', categories, ttl=120)

        offset = (page - 1) * per_page

        # Fetch page listings + total count in ONE query using window function
        select_sql = f"""SELECT l.listing_id, l.seller_id, l.image_path, l.weight_kg, l.condition_grade,
                               l.estimated_rate_per_kg, l.estimated_price, l.city, l.state, l.pincode,
                               l.description, l.created_at,
                               it.item_name, c.category_id, c.category_name, u.full_name AS seller_name,
                               COUNT(*) OVER() AS _total_count
                        FROM listings l
                        JOIN item_types it ON l.item_type_id = it.item_type_id
                        JOIN categories c ON it.category_id = c.category_id
                        JOIN users u ON l.seller_id = u.user_id
                        WHERE {where_sql}
                        ORDER BY l.created_at DESC
                        LIMIT %s OFFSET %s"""
        query_params = tuple(params + [per_page, offset])
        listings = execute_query(select_sql, query_params, fetchall=True) or []

        if listings:
            total_items = int(listings[0].get('_total_count') or len(listings))
            total_pages = max(1, math.ceil(total_items / per_page))
        elif page > 1:
            count_sql = f"""SELECT COUNT(*) AS total
                            FROM listings l
                            JOIN item_types it ON l.item_type_id = it.item_type_id
                            JOIN categories c ON it.category_id = c.category_id
                            JOIN users u ON l.seller_id = u.user_id
                            WHERE {where_sql}"""
            count_res = execute_query(count_sql, tuple(params), fetchone=True)
            total_items = int(count_res['total']) if count_res else 0
            total_pages = max(1, math.ceil(total_items / per_page))
            if page > total_pages:
                page = total_pages
                offset = (page - 1) * per_page
                listings = execute_query(select_sql, tuple(params + [per_page, offset]), fetchall=True) or []
        else:
            total_items = 0
            total_pages = 1

    except Exception:
        categories = []
        listings = []
        total_items = 0
        total_pages = 1

    filters = {
        'search': search_query,
        'category': category_id,
        'condition': condition,
        'min_price': min_price,
        'max_price': max_price,
    }

    return render_template(
        'buyer/marketplace.html',
        listings=listings,
        categories=categories,
        filters=filters,
        page=page,
        total_pages=total_pages,
        total_items=total_items
    )


# ── 3. View Listing Details ───────────────────────────────────

@buyer_bp.route('/listings/<int:listing_id>')
@login_required
@role_required('buyer')
def listing_detail(listing_id):
    """View detailed information about a specific scrap listing."""
    user_id = session['user_id']

    try:
        listing = execute_query(
            """SELECT l.*, it.item_name, it.description AS item_description,
                      c.category_id, c.category_name,
                      u.full_name AS seller_name, u.phone AS seller_phone,
                      (SELECT phone FROM users WHERE user_id = %s) AS _buyer_phone,
                      (SELECT COUNT(*) FROM bids WHERE listing_id = l.listing_id AND bid_status != 'withdrawn') AS _bid_count
               FROM listings l
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users u ON l.seller_id = u.user_id
               WHERE l.listing_id = %s""",
            (user_id, listing_id),
            fetchone=True
        )

        if not listing:
            flash('Listing not found.', 'danger')
            return redirect(url_for('buyer.marketplace'))

        buyer_phone = listing.get('_buyer_phone') or ''
        bid_count = int(listing.get('_bid_count') or 0)

        # Check if this buyer has already bid
        existing_bid = execute_query(
            """SELECT * FROM bids
               WHERE listing_id = %s AND buyer_id = %s
               ORDER BY created_at DESC LIMIT 1""",
            (listing_id, user_id),
            fetchone=True
        )

        is_own_listing = (listing['seller_id'] == user_id)
        has_active_bid = (existing_bid is not None and existing_bid['bid_status'] != 'withdrawn')
        can_bid = (listing['listing_status'] == 'available' and not is_own_listing and not has_active_bid)

        return render_template(
            'buyer/listing_detail.html',
            listing=listing,
            bid_count=bid_count,
            existing_bid=existing_bid,
            is_own_listing=is_own_listing,
            can_bid=can_bid,
            buyer_phone=buyer_phone
        )

    except Exception:
        flash('An error occurred while loading the listing.', 'danger')
        return redirect(url_for('buyer.marketplace'))


# ── 4. Place a Bid ────────────────────────────────────────────

@buyer_bp.route('/bids', methods=['POST'])
@login_required
@role_required('buyer')
def place_bid():
    """Place a bid on an available listing."""
    user_id = session['user_id']
    listing_id = request.form.get('listing_id', type=int)
    bid_amount_str = request.form.get('bid_amount', '').strip()
    buyer_phone = request.form.get('buyer_phone', '').strip()
    message = request.form.get('message', '').strip() or None

    if not listing_id:
        flash('Invalid listing specified.', 'danger')
        return redirect(url_for('buyer.marketplace'))

    try:
        # Verify listing
        listing = execute_query(
            """SELECT l.*, it.item_name FROM listings l
               JOIN item_types it ON l.item_type_id = it.item_type_id
               WHERE l.listing_id = %s""",
            (listing_id,),
            fetchone=True
        )

        if not listing:
            flash('Listing not found.', 'danger')
            return redirect(url_for('buyer.marketplace'))

        if listing['listing_status'] != 'available':
            flash('This listing is no longer available for bidding.', 'warning')
            return redirect(url_for('buyer.listing_detail', listing_id=listing_id))

        if listing['seller_id'] == user_id:
            flash('You cannot bid on your own listing.', 'danger')
            return redirect(url_for('buyer.listing_detail', listing_id=listing_id))

        # Check if buyer already placed an active bid
        existing_bid = execute_query(
            "SELECT bid_id, bid_status FROM bids WHERE listing_id = %s AND buyer_id = %s AND bid_status != 'withdrawn'",
            (listing_id, user_id),
            fetchone=True
        )
        if existing_bid:
            flash('You have already placed an active bid on this listing.', 'warning')
            return redirect(url_for('buyer.listing_detail', listing_id=listing_id))

        # Validate bid amount
        try:
            bid_amount = float(bid_amount_str)
            if bid_amount <= 0:
                raise ValueError
        except (ValueError, TypeError):
            flash('Please enter a valid bid amount greater than ₹0.', 'danger')
            return redirect(url_for('buyer.listing_detail', listing_id=listing_id))

        # Validate / save buyer contact mobile number
        buyer_row = execute_query("SELECT phone FROM users WHERE user_id = %s", (user_id,), fetchone=True)
        existing_phone = (buyer_row['phone'] if buyer_row and buyer_row.get('phone') else '').strip()
        contact_phone = existing_phone

        if buyer_phone:
            is_valid_phone, clean_10 = validate_indian_mobile(buyer_phone)
            if not is_valid_phone or not clean_10:
                flash('Please enter a valid 10-digit Indian mobile number (e.g. 9876543210).', 'danger')
                return redirect(url_for('buyer.listing_detail', listing_id=listing_id))
            candidates = (clean_10, f"0{clean_10}", f"+91{clean_10}", f"91{clean_10}")
            conflict = execute_query(
                "SELECT user_id FROM users WHERE user_id != %s AND phone IN (%s, %s, %s, %s)",
                (user_id, *candidates),
                fetchone=True
            )
            if conflict:
                flash('An account with this phone number already exists.', 'danger')
                return redirect(url_for('buyer.listing_detail', listing_id=listing_id))
            if clean_10 != existing_phone:
                execute_query(
                    "UPDATE users SET phone = %s, updated_at = NOW() WHERE user_id = %s",
                    (clean_10, user_id),
                    commit=True
                )
            contact_phone = clean_10
        elif not existing_phone:
            flash('Please enter your 10-digit mobile number so the seller can contact you.', 'danger')
            return redirect(url_for('buyer.listing_detail', listing_id=listing_id))

        # Insert new bid
        execute_query(
            """INSERT INTO bids (listing_id, buyer_id, bid_amount, message, bid_status)
               VALUES (%s, %s, %s, %s, 'pending')""",
            (listing_id, user_id, bid_amount, message),
            commit=True
        )

        # Create notification for seller
        buyer_name = session.get('full_name', 'A buyer')
        notif_title = "New Bid Received"
        phone_note = f" Mobile: {contact_phone}." if contact_phone else ""
        notif_msg = f"{buyer_name} placed a bid of ₹{bid_amount:,.2f} on your listing '{listing['item_name']}'.{phone_note}"
        create_notification(
            user_id=listing['seller_id'],
            title=notif_title,
            message=notif_msg,
            notification_type='new_bid'
        )

        flash('Your bid has been placed successfully!', 'success')
        return redirect(url_for('buyer.listing_detail', listing_id=listing_id))

    except Exception:
        flash('An error occurred while placing your bid. Please try again.', 'danger')
        return redirect(url_for('buyer.listing_detail', listing_id=listing_id))


# ── 5. My Bids ────────────────────────────────────────────────

@buyer_bp.route('/bids', methods=['GET'])
@login_required
@role_required('buyer')
def my_bids():
    """Display all bids placed by the logged-in buyer."""
    user_id = session['user_id']

    try:
        bids = execute_query(
            """SELECT b.bid_id, b.listing_id, b.bid_amount, b.message, b.bid_status, b.created_at,
                      l.weight_kg, l.condition_grade, l.estimated_price, l.listing_status, l.image_path,
                      it.item_name, c.category_name, u.full_name AS seller_name
               FROM bids b
               JOIN listings l ON b.listing_id = l.listing_id
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users u ON l.seller_id = u.user_id
               WHERE b.buyer_id = %s
               ORDER BY b.created_at DESC""",
            (user_id,),
            fetchall=True
        ) or []
    except Exception:
        bids = []

    return render_template('buyer/my_bids.html', bids=bids)


# ── 6. Withdraw a Bid ─────────────────────────────────────────

@buyer_bp.route('/bids/<int:bid_id>/withdraw', methods=['POST'])
@login_required
@role_required('buyer')
def withdraw_bid(bid_id):
    """Withdraw a pending bid placed by the buyer."""
    user_id = session['user_id']

    try:
        bid = execute_query(
            "SELECT * FROM bids WHERE bid_id = %s",
            (bid_id,),
            fetchone=True
        )

        if not bid or bid['buyer_id'] != user_id:
            flash('Bid not found or you are not authorized to modify it.', 'danger')
            return redirect(url_for('buyer.my_bids'))

        if bid['bid_status'] != 'pending':
            flash(f"Cannot withdraw bid. It has already been {bid['bid_status']}.", 'warning')
            return redirect(url_for('buyer.my_bids'))

        execute_query(
            "UPDATE bids SET bid_status = 'withdrawn' WHERE bid_id = %s AND buyer_id = %s",
            (bid_id, user_id),
            commit=True
        )

        flash('Your bid has been withdrawn successfully.', 'success')
    except Exception:
        flash('An error occurred while withdrawing the bid.', 'danger')

    return redirect(url_for('buyer.my_bids'))


# ── 7. My Pickups ─────────────────────────────────────────────

@buyer_bp.route('/pickups', methods=['GET'])
@login_required
@role_required('buyer')
def my_pickups():
    """Display pickup details for the buyer's transactions."""
    user_id = session['user_id']

    try:
        pickups = execute_query(
            """SELECT t.transaction_id, t.listing_id, t.final_amount, t.transaction_status,
                      t.payment_status, t.transaction_date,
                      p.pickup_id, p.pickup_address, p.city, p.pincode, p.scheduled_date,
                      p.pickup_status, p.pickup_notes,
                      it.item_name, c.category_name, l.weight_kg, l.condition_grade,
                      u.full_name AS seller_name, u.phone AS seller_phone
               FROM transactions t
               JOIN listings l ON t.listing_id = l.listing_id
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users u ON t.seller_id = u.user_id
               LEFT JOIN pickup_details p ON t.transaction_id = p.transaction_id
               WHERE t.buyer_id = %s
               ORDER BY t.transaction_date DESC""",
            (user_id,),
            fetchall=True
        ) or []
    except Exception:
        pickups = []

    return render_template('buyer/pickups.html', pickups=pickups)


# ── 8. Buyer Notifications ────────────────────────────────────

@buyer_bp.route('/notifications', methods=['GET'])
@login_required
@role_required('buyer')
def notifications():
    """Display all notifications for the buyer."""
    user_id = session['user_id']
    try:
        user_notifications = get_notifications(user_id)
    except Exception:
        user_notifications = []

    return render_template('buyer/notifications.html', notifications=user_notifications)


# ── 9. Mark All Notifications as Read ─────────────────────────

@buyer_bp.route('/notifications/read-all', methods=['POST'])
@login_required
@role_required('buyer')
def mark_all_notifications_read():
    """Mark all notifications for the buyer as read."""
    user_id = session['user_id']
    try:
        mark_all_read(user_id)
        flash('All notifications marked as read.', 'success')
    except Exception:
        flash('Could not update notifications.', 'danger')

    return redirect(url_for('buyer.notifications'))


# ── Optional: Mark Single Notification Read ───────────────────

@buyer_bp.route('/notifications/<int:notification_id>/read', methods=['POST'])
@login_required
@role_required('buyer')
def mark_single_notification_read(notification_id):
    """Mark a specific notification as read."""
    user_id = session['user_id']
    try:
        mark_as_read(notification_id, user_id)
    except Exception:
        pass
    return redirect(url_for('buyer.notifications'))
