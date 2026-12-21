"""
Seller Blueprint for EcoScrap E-Waste Management System.
Handles seller dashboard, scrap listings creation/management,
incoming bids, pickup tracking, and notifications.
"""

import os
import logging
from uuid import uuid4
from decimal import Decimal
from flask import (
    Blueprint, render_template, request, redirect,
    url_for, flash, session, current_app, g
)
from werkzeug.utils import secure_filename

from db import execute_query, cache_get, cache_set, cache_delete, run_parallel


def _get_item_types_cached():
    """Fetch and briefly cache item types + categories for Sell Scrap form."""
    use_cache = not current_app.config.get('TESTING', False)
    if use_cache:
        cached = cache_get('item_types_list')
        if cached is not None:
            return cached
    rows = execute_query(
        """SELECT it.item_type_id, it.item_name, it.category_id, c.category_name
           FROM item_types it
           JOIN categories c ON it.category_id = c.category_id
           ORDER BY c.category_name, it.item_name""",
        fetchall=True
    ) or []
    if use_cache:
        cache_set('item_types_list', rows, ttl=120)
    return rows
from utils.auth_helpers import login_required, role_required, validate_indian_mobile
from utils.notifications import (
    create_notification, get_notifications, get_unread_count,
    mark_as_read, mark_all_read
)
from utils.price_estimator import estimate_price
from utils.ai_engine import classify_image, is_model_available

logger = logging.getLogger(__name__)

seller_bp = Blueprint('seller', __name__, url_prefix='/seller')


def allowed_file(filename):
    """Check if the uploaded file extension is allowed."""
    allowed = current_app.config.get('ALLOWED_EXTENSIONS', {'png', 'jpg', 'jpeg', 'gif', 'webp'})
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed


# ── 1. Seller Dashboard ─────────────────────────────────────────

@seller_bp.route('/dashboard', methods=['GET'])
@login_required
@role_required('seller')
def dashboard():
    """Seller dashboard with statistics and recent activity."""
    seller_id = session['user_id']

    # Run independent read queries concurrently to cut cross-region DB latency (~3x faster)
    summary, recent_listings, recent_bids = run_parallel([
        lambda: execute_query(
            """SELECT
                (SELECT COUNT(*) FROM listings WHERE seller_id = %s) AS total_listings,
                (SELECT COUNT(*) FROM listings WHERE seller_id = %s AND listing_status = 'available') AS active_listings,
                (SELECT COUNT(*) FROM bids b JOIN listings l ON b.listing_id = l.listing_id WHERE l.seller_id = %s) AS total_bids,
                (SELECT COUNT(*) FROM bids b JOIN listings l ON b.listing_id = l.listing_id WHERE l.seller_id = %s AND b.bid_status = 'pending') AS pending_bids,
                (SELECT phone FROM users WHERE user_id = %s) AS seller_phone""",
            (seller_id, seller_id, seller_id, seller_id, seller_id), fetchone=True
        ) or {},
        lambda: execute_query(
            """SELECT l.listing_id, l.image_path, l.weight_kg, l.estimated_price, l.listing_status,
                      it.item_name, c.category_name,
                      (SELECT COUNT(*) FROM bids b WHERE b.listing_id = l.listing_id) AS bid_count
               FROM listings l
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               WHERE l.seller_id = %s
               ORDER BY l.created_at DESC
               LIMIT 5""",
            (seller_id,), fetchall=True
        ) or [],
        lambda: execute_query(
            """SELECT b.bid_id, b.bid_amount, b.bid_status, l.listing_id, it.item_name,
                      c.category_name, u.full_name AS buyer_name
               FROM bids b
               JOIN listings l ON b.listing_id = l.listing_id
               JOIN item_types it ON l.item_type_id = it.item_type_id
               JOIN categories c ON it.category_id = c.category_id
               JOIN users u ON b.buyer_id = u.user_id
               WHERE l.seller_id = %s
               ORDER BY b.created_at DESC
               LIMIT 5""",
            (seller_id,), fetchall=True
        ) or [],
    ])
    seller_phone = summary.get('seller_phone') or ''

    stats = {
        'total_listings': int(summary.get('total_listings') or 0),
        'active_listings': int(summary.get('active_listings') or 0),
        'total_bids': int(summary.get('total_bids') or 0),
        'pending_bids': int(summary.get('pending_bids') or 0),
    }

    return render_template(
        'seller/dashboard.html',
        stats=stats,
        recent_listings=recent_listings,
        recent_bids=recent_bids,
        seller_phone=seller_phone
    )


@seller_bp.route('/update-phone', methods=['POST'])
@login_required
@role_required('seller')
def update_phone():
    """Allow seller to add or update their 10-digit Indian mobile number."""
    user_id = session['user_id']
    raw_phone = request.form.get('phone', '').strip()

    is_valid, clean_10 = validate_indian_mobile(raw_phone)
    if not is_valid or not clean_10:
        flash('Please enter a valid 10-digit Indian mobile number (e.g. 9876543210).', 'danger')
        return redirect(url_for('seller.dashboard'))

    candidates = (clean_10, f"0{clean_10}", f"+91{clean_10}", f"91{clean_10}")
    conflict = execute_query(
        "SELECT user_id FROM users WHERE user_id != %s AND phone IN (%s, %s, %s, %s)",
        (user_id, *candidates),
        fetchone=True
    )
    if conflict:
        flash('An account with this phone number already exists.', 'danger')
        return redirect(url_for('seller.dashboard'))

    execute_query(
        "UPDATE users SET phone = %s, updated_at = NOW() WHERE user_id = %s",
        (clean_10, user_id),
        commit=True
    )
    flash('Your mobile number has been updated successfully.', 'success')
    return redirect(url_for('seller.dashboard'))


# ── 2. Create Listing ──────────────────────────────────────────

@seller_bp.route('/listings/new', methods=['GET', 'POST'])
@login_required
@role_required('seller')
def new_listing():
    """Create a new scrap/e-waste listing with optional AI classification."""
    seller_id = session['user_id']

    if request.method == 'POST':
        item_type_id_raw = request.form.get('item_type_id', '').strip()
        weight_kg_raw    = request.form.get('weight_kg', '').strip()
        condition_grade  = request.form.get('condition_grade', '').strip().lower()
        description      = request.form.get('description', '').strip()
        pickup_address   = request.form.get('pickup_address', '').strip()
        city             = request.form.get('city', '').strip()
        state            = request.form.get('state', '').strip()
        pincode          = request.form.get('pincode', '').strip()
        # Temp filename left by AI analysis step (AJAX pre-upload)
        temp_filename    = request.form.get('temp_filename', '').strip()

        errors = []

        # --- Validate item type ---
        item_type_id = None
        try:
            item_type_id = int(item_type_id_raw)
            item_exists = execute_query(
                "SELECT item_type_id, item_name FROM item_types WHERE item_type_id = %s",
                (item_type_id,), fetchone=True
            )
            if not item_exists:
                errors.append('Selected item type is invalid.')
        except (ValueError, TypeError):
            errors.append('Please select an item type.')

        # --- Validate weight ---
        weight_kg = None
        try:
            weight_kg = float(weight_kg_raw)
            if weight_kg <= 0:
                errors.append('Weight must be greater than 0 kg.')
        except (ValueError, TypeError):
            errors.append('Please enter a valid weight in kg.')

        # --- Validate condition ---
        if condition_grade not in ('good', 'fair', 'poor'):
            errors.append('Please select a valid condition grade (Good, Fair, or Poor).')

        # --- Validate address ---
        if not pickup_address:
            errors.append('Pickup address is required.')
        if not city:
            errors.append('City is required.')
        if not pincode:
            errors.append('Pincode is required.')

        # --- Determine image source ---
        # Priority: temp file from AI pre-analysis > fresh upload
        image_file   = request.files.get('image')
        image_db_path = None
        save_path     = None

        upload_dir = os.path.join(current_app.root_path, current_app.config['UPLOAD_FOLDER'])
        os.makedirs(upload_dir, exist_ok=True)

        if temp_filename:
            # Image was uploaded during AI analysis — reuse it
            candidate_path = os.path.join(upload_dir, os.path.basename(temp_filename))
            if os.path.isfile(candidate_path):
                save_path     = candidate_path
                image_db_path = f"uploads/{os.path.basename(temp_filename)}"
            else:
                errors.append('Temporary image file not found. Please re-upload the image.')

        elif image_file and image_file.filename != '':
            if not allowed_file(image_file.filename):
                errors.append('Invalid file format. Allowed formats: PNG, JPG, JPEG, WEBP.')
            else:
                orig_filename = secure_filename(image_file.filename)
                prefix        = uuid4().hex[:8]
                unique_filename = f"{prefix}_{orig_filename}"
                save_path       = os.path.join(upload_dir, unique_filename)
                image_file.save(save_path)
                image_db_path   = f"uploads/{unique_filename}"
        else:
            errors.append('Please upload an image of the scrap item.')

        if errors:
            for err in errors:
                flash(err, 'danger')
            return render_template(
                'seller/new_listing.html',
                item_types=_get_item_types_cached(),
                model_ready=is_model_available(),
                form_data=request.form
            )

        # --- AI verification & classification metadata ---
        # Never auto-save an unverified or low-confidence prediction as a confirmed AI item.
        ai_action_raw = request.form.get('ai_verification_action', '').strip().lower()
        ai_pred_class = request.form.get('ai_predicted_class', '').strip()[:100]
        ai_pred_cat   = request.form.get('ai_predicted_category', '').strip()[:100]
        ai_pred_conf_raw = request.form.get('ai_predicted_confidence', '').strip()
        ai_model_ver  = request.form.get('ai_model_version', '').strip()[:80]
        ai_is_conf_flag = request.form.get('ai_is_confident', '').strip().lower() in ('1', 'true', 'yes')

        predicted_item_name   = ai_pred_class or None
        ai_confidence         = None
        if ai_pred_conf_raw:
            try:
                val = float(ai_pred_conf_raw)
                if 0.0 <= val <= 100.0:
                    ai_confidence = round(val, 2)
            except (ValueError, TypeError):
                ai_confidence = None

        identification_method = 'manual'
        if ai_action_raw == 'confirmed' and ai_is_conf_flag and predicted_item_name:
            identification_method = 'ai'
        elif ai_action_raw in ('corrected', 'manual_fallback'):
            identification_method = 'manual'
        elif save_path and is_model_available() and not ai_pred_class:
            # Direct form submit without AJAX pre-analysis: run model only to store diagnostic metadata,
            # keep identification_method='manual' unless model was confident and seller did not override.
            try:
                ai_res = classify_image(save_path)
                if ai_res and ai_res.get('success'):
                    predicted_item_name = (ai_res.get('predicted') or '')[:100] or None
                    ai_pred_cat = (ai_res.get('category') or '')[:100] or ''
                    ai_confidence = ai_res.get('confidence')
                    ai_model_ver = (ai_res.get('model_version') or '')[:80]
                    if ai_res.get('is_confident') and not ai_res.get('low_confidence'):
                        identification_method = 'ai'
            except Exception as e:
                logger.warning("AI classification error: %s", e)

        # --- Price estimation ---
        price_info = estimate_price(item_type_id, condition_grade, weight_kg)
        if price_info:
            estimated_rate_per_kg = price_info['rate_per_kg']
            estimated_price       = price_info['estimated_price']
        else:
            estimated_rate_per_kg = 0.0
            estimated_price       = 0.0

        # --- Save listing ---
        new_listing_id = execute_query(
            """INSERT INTO listings (
                seller_id, item_type_id, image_path, predicted_item_name,
                ai_confidence, identification_method, weight_kg, condition_grade,
                estimated_rate_per_kg, estimated_price, pickup_address,
                city, state, pincode, listing_status, description
            ) VALUES (
                %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s, 'available', %s
            )""",
            (
                seller_id, item_type_id, image_db_path, predicted_item_name,
                ai_confidence, identification_method, weight_kg, condition_grade,
                estimated_rate_per_kg, estimated_price, pickup_address,
                city, state if state else None, pincode,
                description if description else None
            ),
            commit=True
        )

        # --- Record human-in-the-loop feedback for review queue (never auto-used as ground truth) ---
        if ai_action_raw in ('confirmed', 'corrected', 'manual_fallback') or (predicted_item_name and item_exists):
            fb_action = ai_action_raw if ai_action_raw in ('confirmed', 'corrected', 'manual_fallback') else (
                'confirmed' if identification_method == 'ai' else 'manual_fallback'
            )
            try:
                execute_query(
                    """INSERT INTO ai_feedback (
                        listing_id, seller_id, image_path, model_version,
                        predicted_class, predicted_category, prediction_confidence,
                        seller_confirmed_class, seller_item_type_id, user_action, review_status
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending_review')""",
                    (
                        new_listing_id if isinstance(new_listing_id, int) else None,
                        seller_id,
                        image_db_path,
                        ai_model_ver or None,
                        predicted_item_name,
                        ai_pred_cat or None,
                        ai_confidence,
                        item_exists['item_name'] if item_exists else '',
                        item_type_id,
                        fb_action,
                    ),
                    commit=True
                )
            except Exception as fb_exc:
                logger.warning("Failed to persist AI feedback row: %s", fb_exc)

        cache_delete('landing_stats')
        flash('Listing published successfully! Buyers can now view and bid on your item.', 'success')
        return redirect(url_for('seller.my_listings'))

    # GET request
    return render_template(
        'seller/new_listing.html',
        item_types=_get_item_types_cached(),
        model_ready=is_model_available(),
        form_data={}
    )


# ── 3. My Listings ─────────────────────────────────────────────

@seller_bp.route('/listings', methods=['GET'])
@login_required
@role_required('seller')
def my_listings():
    """View all scrap listings posted by the logged-in seller."""
    seller_id = session['user_id']
    listings = execute_query(
        """SELECT l.*, it.item_name, c.category_name,
                  (SELECT COUNT(*) FROM bids b WHERE b.listing_id = l.listing_id) AS bid_count
           FROM listings l
           JOIN item_types it ON l.item_type_id = it.item_type_id
           JOIN categories c ON it.category_id = c.category_id
           WHERE l.seller_id = %s
           ORDER BY l.created_at DESC""",
        (seller_id,), fetchall=True
    ) or []

    return render_template('seller/my_listings.html', listings=listings)


# ── 4. Edit Listing ────────────────────────────────────────────

@seller_bp.route('/listings/<int:listing_id>/edit', methods=['GET', 'POST'])
@login_required
@role_required('seller')
def edit_listing(listing_id):
    """Edit an existing listing (allowed only if pending or available)."""
    seller_id = session['user_id']

    # Verify ownership
    listing = execute_query(
        """SELECT l.*, it.item_name, c.category_name
           FROM listings l
           JOIN item_types it ON l.item_type_id = it.item_type_id
           JOIN categories c ON it.category_id = c.category_id
           WHERE l.listing_id = %s AND l.seller_id = %s""",
        (listing_id, seller_id), fetchone=True
    )
    if not listing:
        flash('Listing not found or you do not have permission to edit it.', 'danger')
        return redirect(url_for('seller.my_listings'))

    if listing['listing_status'] not in ('pending', 'available'):
        flash(f"Cannot edit listing in status '{listing['listing_status']}'. Only available or pending listings can be edited.", 'warning')
        return redirect(url_for('seller.my_listings'))

    if request.method == 'POST':
        item_type_id_raw = request.form.get('item_type_id', listing['item_type_id'])
        weight_kg_raw = request.form.get('weight_kg', '').strip()
        condition_grade = request.form.get('condition_grade', '').strip().lower()
        description = request.form.get('description', '').strip()
        pickup_address = request.form.get('pickup_address', '').strip()
        city = request.form.get('city', '').strip()
        state = request.form.get('state', '').strip()
        pincode = request.form.get('pincode', '').strip()

        errors = []

        try:
            item_type_id = int(item_type_id_raw)
        except (ValueError, TypeError):
            item_type_id = listing['item_type_id']

        try:
            weight_kg = float(weight_kg_raw)
            if weight_kg <= 0:
                errors.append('Weight must be greater than 0 kg.')
        except (ValueError, TypeError):
            errors.append('Please enter a valid weight in kg.')

        if condition_grade not in ('good', 'fair', 'poor'):
            errors.append('Please select a valid condition grade.')

        if not pickup_address:
            errors.append('Pickup address is required.')
        if not city:
            errors.append('City is required.')
        if not pincode:
            errors.append('Pincode is required.')

        image_db_path = listing['image_path']
        image_file = request.files.get('image')
        if image_file and image_file.filename != '':
            if not allowed_file(image_file.filename):
                errors.append('Invalid file format. Allowed formats: PNG, JPG, JPEG, WEBP.')
            else:
                orig_filename = secure_filename(image_file.filename)
                prefix = uuid4().hex[:8]
                unique_filename = f"{prefix}_{orig_filename}"
                upload_dir = os.path.join(current_app.root_path, current_app.config['UPLOAD_FOLDER'])
                os.makedirs(upload_dir, exist_ok=True)
                save_path = os.path.join(upload_dir, unique_filename)
                image_file.save(save_path)
                image_db_path = f"uploads/{unique_filename}"

        if errors:
            for err in errors:
                flash(err, 'danger')
            item_types = execute_query(
                """SELECT it.item_type_id, it.item_name, it.category_id, c.category_name
                   FROM item_types it
                   JOIN categories c ON it.category_id = c.category_id
                   ORDER BY c.category_name, it.item_name""",
                fetchall=True
            ) or []
            return render_template('seller/edit_listing.html', listing=listing, item_types=item_types)

        # Recalculate price estimation
        price_info = estimate_price(item_type_id, condition_grade, weight_kg)
        if price_info:
            estimated_rate_per_kg = price_info['rate_per_kg']
            estimated_price = price_info['estimated_price']
        else:
            estimated_rate_per_kg = listing['estimated_rate_per_kg']
            estimated_price = listing['estimated_price']

        execute_query(
            """UPDATE listings SET
                item_type_id = %s,
                weight_kg = %s,
                condition_grade = %s,
                description = %s,
                pickup_address = %s,
                city = %s,
                state = %s,
                pincode = %s,
                estimated_rate_per_kg = %s,
                estimated_price = %s,
                image_path = %s,
                updated_at = NOW()
               WHERE listing_id = %s AND seller_id = %s""",
            (
                item_type_id, weight_kg, condition_grade, description,
                pickup_address, city, state if state else None, pincode,
                estimated_rate_per_kg, estimated_price, image_db_path,
                listing_id, seller_id
            ),
            commit=True
        )

        flash('Listing updated successfully!', 'success')
        return redirect(url_for('seller.my_listings'))

    # GET request
    item_types = execute_query(
        """SELECT it.item_type_id, it.item_name, it.category_id, c.category_name
           FROM item_types it
           JOIN categories c ON it.category_id = c.category_id
           ORDER BY c.category_name, it.item_name""",
        fetchall=True
    ) or []

    return render_template('seller/edit_listing.html', listing=listing, item_types=item_types)


# ── 5. Delete Listing ──────────────────────────────────────────

@seller_bp.route('/listings/<int:listing_id>/delete', methods=['POST'])
@login_required
@role_required('seller')
def delete_listing(listing_id):
    """Soft delete a listing by setting listing_status='cancelled'."""
    seller_id = session['user_id']

    listing = execute_query(
        "SELECT * FROM listings WHERE listing_id = %s AND seller_id = %s",
        (listing_id, seller_id), fetchone=True
    )
    if not listing:
        flash('Listing not found or access denied.', 'danger')
        return redirect(url_for('seller.my_listings'))

    if listing['listing_status'] not in ('pending', 'available'):
        flash(f"Cannot delete listing in status '{listing['listing_status']}'.", 'warning')
        return redirect(url_for('seller.my_listings'))

    # Verify no accepted bids exist
    accepted_bid = execute_query(
        "SELECT bid_id FROM bids WHERE listing_id = %s AND bid_status = 'accepted'",
        (listing_id,), fetchone=True
    )
    if accepted_bid:
        flash('Cannot cancel a listing that already has an accepted bid.', 'danger')
        return redirect(url_for('seller.my_listings'))

    # Soft delete listing
    execute_query(
        "UPDATE listings SET listing_status = 'cancelled', updated_at = NOW() WHERE listing_id = %s AND seller_id = %s",
        (listing_id, seller_id), commit=True
    )

    # Reject pending bids and notify buyers
    pending_bids = execute_query(
        """SELECT b.bid_id, b.buyer_id, it.item_name
           FROM bids b
           JOIN listings l ON b.listing_id = l.listing_id
           JOIN item_types it ON l.item_type_id = it.item_type_id
           WHERE b.listing_id = %s AND b.bid_status = 'pending'""",
        (listing_id,), fetchall=True
    ) or []

    if pending_bids:
        execute_query(
            "UPDATE bids SET bid_status = 'rejected', updated_at = NOW() WHERE listing_id = %s AND bid_status = 'pending'",
            (listing_id,), commit=True
        )
        for pb in pending_bids:
            create_notification(
                pb['buyer_id'],
                'Listing Cancelled',
                f"The listing for '{pb['item_name']}' was cancelled by the seller. Your pending bid has been closed.",
                'general'
            )

    flash('Listing cancelled successfully.', 'info')
    return redirect(url_for('seller.my_listings'))


# ── 6. Incoming Bids ───────────────────────────────────────────

@seller_bp.route('/bids', methods=['GET'], endpoint='my_bids')
@seller_bp.route('/bids', methods=['GET'], endpoint='bids')
@login_required
@role_required('seller')
def my_bids():
    """View all incoming bids for the seller's listings."""
    seller_id = session['user_id']
    listing_filter = request.args.get('listing_id', type=int)

    query = """
        SELECT b.bid_id, b.listing_id, b.buyer_id, b.bid_amount, b.message,
               b.bid_status, b.created_at, b.updated_at,
               l.image_path, l.weight_kg, l.condition_grade, l.estimated_price, l.listing_status,
               it.item_name, c.category_name,
               u.full_name AS buyer_name, u.email AS buyer_email, u.phone AS buyer_phone
        FROM bids b
        JOIN listings l ON b.listing_id = l.listing_id
        JOIN item_types it ON l.item_type_id = it.item_type_id
        JOIN categories c ON it.category_id = c.category_id
        JOIN users u ON b.buyer_id = u.user_id
        WHERE l.seller_id = %s
    """
    params = [seller_id]
    if listing_filter:
        query += " AND l.listing_id = %s"
        params.append(listing_filter)

    query += " ORDER BY b.created_at DESC"

    bids = execute_query(query, tuple(params), fetchall=True) or []
    return render_template('seller/bids.html', bids=bids, listing_filter=listing_filter)


# ── 7. Accept Bid ──────────────────────────────────────────────

@seller_bp.route('/bids/<int:bid_id>/accept', methods=['POST'])
@login_required
@role_required('seller')
def accept_bid(bid_id):
    """Accept a pending bid, create transaction, schedule pickup, and notify parties."""
    seller_id = session['user_id']

    # Verify bid belongs to seller's listing
    bid = execute_query(
        """SELECT b.*, l.seller_id, l.listing_status, l.pickup_address,
                  l.city, l.pincode, l.latitude, l.longitude,
                  it.item_name, u.full_name AS buyer_name
           FROM bids b
           JOIN listings l ON b.listing_id = l.listing_id
           JOIN item_types it ON l.item_type_id = it.item_type_id
           JOIN users u ON b.buyer_id = u.user_id
           WHERE b.bid_id = %s""",
        (bid_id,), fetchone=True
    )

    if not bid or bid['seller_id'] != seller_id:
        flash('Bid not found or access denied.', 'danger')
        return redirect(url_for('seller.my_bids'))

    if bid['bid_status'] != 'pending':
        flash(f"This bid is already '{bid['bid_status']}'. Only pending bids can be accepted.", 'warning')
        return redirect(url_for('seller.my_bids'))

    if bid['listing_status'] not in ('pending', 'available'):
        flash(f"This listing is already in status '{bid['listing_status']}'.", 'warning')
        return redirect(url_for('seller.my_bids'))

    listing_id = bid['listing_id']
    buyer_id = bid['buyer_id']
    bid_amount = bid['bid_amount']
    item_name = bid['item_name']

    try:
        # 1. Update this bid to 'accepted'
        execute_query(
            "UPDATE bids SET bid_status = 'accepted', updated_at = NOW() WHERE bid_id = %s",
            (bid_id,), commit=True
        )

        # 2. Get other pending bids on the same listing
        other_bids = execute_query(
            "SELECT bid_id, buyer_id FROM bids WHERE listing_id = %s AND bid_id != %s AND bid_status = 'pending'",
            (listing_id, bid_id), fetchall=True
        ) or []

        # 3. Reject all other pending bids
        if other_bids:
            execute_query(
                "UPDATE bids SET bid_status = 'rejected', updated_at = NOW() WHERE listing_id = %s AND bid_id != %s AND bid_status = 'pending'",
                (listing_id, bid_id), commit=True
            )

        # 4. Update listing status to 'bid_selected'
        execute_query(
            "UPDATE listings SET listing_status = 'bid_selected', updated_at = NOW() WHERE listing_id = %s",
            (listing_id,), commit=True
        )

        # 5. Create transaction record
        trans_id = execute_query(
            """INSERT INTO transactions (
                listing_id, accepted_bid_id, seller_id, buyer_id, final_amount,
                transaction_status, payment_status, transaction_date
            ) VALUES (%s, %s, %s, %s, %s, 'confirmed', 'pending', NOW())""",
            (listing_id, bid_id, seller_id, buyer_id, bid_amount),
            commit=True
        )

        # 6. Create initial pickup_details record
        execute_query(
            """INSERT INTO pickup_details (
                transaction_id, pickup_address, city, pincode,
                latitude, longitude, pickup_status
            ) VALUES (%s, %s, %s, %s, %s, %s, 'not_scheduled')""",
            (
                trans_id, bid['pickup_address'], bid['city'] or '',
                bid['pincode'] or '', bid.get('latitude'), bid.get('longitude')
            ),
            commit=True
        )

        # 7. Notify buyer of acceptance
        create_notification(
            buyer_id,
            'Bid Accepted!',
            f"Congratulations! Your bid of ₹{float(bid_amount):,.2f} for '{item_name}' was accepted. Pickup can now be arranged.",
            'bid_accepted'
        )

        # 8. Notify other bidders of rejection
        for ob in other_bids:
            create_notification(
                ob['buyer_id'],
                'Bid Not Selected',
                f"Your bid for '{item_name}' was not selected as the seller accepted another offer.",
                'bid_rejected'
            )

        flash(f"Bid of ₹{float(bid_amount):,.2f} from {bid['buyer_name']} accepted successfully!", 'success')

    except Exception as e:
        logger.error("Error accepting bid: %s", e)
        flash('An error occurred while accepting the bid. Please try again.', 'danger')

    return redirect(url_for('seller.my_bids'))


# ── 8. Reject Bid ──────────────────────────────────────────────

@seller_bp.route('/bids/<int:bid_id>/reject', methods=['POST'])
@login_required
@role_required('seller')
def reject_bid(bid_id):
    """Reject a pending bid."""
    seller_id = session['user_id']

    bid = execute_query(
        """SELECT b.*, l.seller_id, it.item_name
           FROM bids b
           JOIN listings l ON b.listing_id = l.listing_id
           JOIN item_types it ON l.item_type_id = it.item_type_id
           WHERE b.bid_id = %s""",
        (bid_id,), fetchone=True
    )

    if not bid or bid['seller_id'] != seller_id:
        flash('Bid not found or access denied.', 'danger')
        return redirect(url_for('seller.my_bids'))

    if bid['bid_status'] != 'pending':
        flash(f"This bid is already '{bid['bid_status']}'.", 'warning')
        return redirect(url_for('seller.my_bids'))

    execute_query(
        "UPDATE bids SET bid_status = 'rejected', updated_at = NOW() WHERE bid_id = %s",
        (bid_id,), commit=True
    )

    # Notify buyer
    create_notification(
        bid['buyer_id'],
        'Bid Declined',
        f"Your bid of ₹{float(bid['bid_amount']):,.2f} for '{bid['item_name']}' was declined by the seller.",
        'bid_rejected'
    )

    flash('Bid rejected.', 'info')
    return redirect(url_for('seller.my_bids'))


# ── 9. Pickups ─────────────────────────────────────────────────

@seller_bp.route('/pickups', methods=['GET'], endpoint='my_pickups')
@seller_bp.route('/pickups', methods=['GET'], endpoint='pickups')
@login_required
@role_required('seller')
def my_pickups():
    """View pickup details for accepted transactions."""
    seller_id = session['user_id']
    pickups = execute_query(
        """SELECT t.transaction_id, t.final_amount, t.transaction_status, t.payment_status, t.transaction_date,
                  p.pickup_id, p.pickup_address, p.city, p.pincode, p.scheduled_date, p.pickup_status, p.pickup_notes,
                  l.listing_id, l.image_path, l.weight_kg, l.condition_grade,
                  it.item_name, c.category_name,
                  u.full_name AS buyer_name, u.phone AS buyer_phone, u.email AS buyer_email
           FROM transactions t
           JOIN listings l ON t.listing_id = l.listing_id
           JOIN item_types it ON l.item_type_id = it.item_type_id
           JOIN categories c ON it.category_id = c.category_id
           JOIN users u ON t.buyer_id = u.user_id
           LEFT JOIN pickup_details p ON t.transaction_id = p.transaction_id
           WHERE t.seller_id = %s
           ORDER BY t.transaction_date DESC""",
        (seller_id,), fetchall=True
    ) or []

    return render_template('seller/pickups.html', pickups=pickups)


# ── 10. Notifications ──────────────────────────────────────────

@seller_bp.route('/notifications', methods=['GET'])
@login_required
@role_required('seller')
def notifications():
    """View recent seller notifications."""
    seller_id = session['user_id']
    user_notifs = get_notifications(seller_id, limit=50)
    return render_template('seller/notifications.html', notifications=user_notifs)


# ── 11. Mark All Notifications Read ────────────────────────────

@seller_bp.route('/notifications/read-all', methods=['POST'], endpoint='notifications_read_all')
@seller_bp.route('/notifications/read-all', methods=['POST'], endpoint='mark_all_read')
@login_required
@role_required('seller')
def notifications_read_all():
    """Mark all notifications as read for current seller."""
    seller_id = session['user_id']
    mark_all_read(seller_id)
    flash('All notifications marked as read.', 'success')
    return redirect(url_for('seller.notifications'))


@seller_bp.route('/notifications/<int:notification_id>/read', methods=['POST'])
@login_required
@role_required('seller')
def mark_single_notification_read(notification_id):
    """Mark a single notification as read."""
    seller_id = session['user_id']
    mark_as_read(notification_id, seller_id)
    return redirect(url_for('seller.notifications'))


# ── Context Processor & Hooks ──────────────────────────────────

@seller_bp.before_request
def inject_unread():
    """Reuse consolidated unread notification count from session hook if already loaded."""
    if 'user_id' in session and getattr(g, 'unread_count', None) is None:
        g.unread_count = get_unread_count(session['user_id'])


@seller_bp.context_processor
def seller_context():
    """Provide unread_count to seller templates."""
    return {'unread_count': getattr(g, 'unread_count', 0)}
