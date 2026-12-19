"""
Notification helper utilities.
Create, fetch, and manage user notifications.
"""

from db import execute_query, cache_delete


def create_notification(user_id, title, message, notification_type='general'):
    """
    Insert a new notification for a user.

    Args:
        user_id: Target user's ID.
        title: Short notification title.
        message: Notification body text.
        notification_type: One of 'new_bid', 'bid_accepted', 'bid_rejected',
                          'pickup_update', 'transaction_update', 'general'.
    Returns:
        The new notification_id or None on failure.
    """
    try:
        nid = execute_query(
            """INSERT INTO notifications (user_id, title, message, notification_type)
               VALUES (%s, %s, %s, %s)""",
            (user_id, title, message, notification_type),
            commit=True
        )
        cache_delete(f"user_nav:{user_id}")
        return nid
    except Exception:
        return None


def get_notifications(user_id, limit=50):
    """Fetch recent notifications for a user, newest first."""
    return execute_query(
        """SELECT * FROM notifications
           WHERE user_id = %s
           ORDER BY created_at DESC
           LIMIT %s""",
        (user_id, limit),
        fetchall=True
    ) or []


def get_unread_count(user_id):
    """Return the count of unread notifications."""
    result = execute_query(
        "SELECT COUNT(*) AS cnt FROM notifications WHERE user_id = %s AND is_read = 0",
        (user_id,),
        fetchone=True
    )
    return result['cnt'] if result else 0


def mark_as_read(notification_id, user_id):
    """Mark a single notification as read (owner-checked)."""
    execute_query(
        "UPDATE notifications SET is_read = 1 WHERE notification_id = %s AND user_id = %s",
        (notification_id, user_id),
        commit=True
    )
    cache_delete(f"user_nav:{user_id}")


def mark_all_read(user_id):
    """Mark all notifications for a user as read."""
    execute_query(
        "UPDATE notifications SET is_read = 1 WHERE user_id = %s AND is_read = 0",
        (user_id,),
        commit=True
    )
    cache_delete(f"user_nav:{user_id}")
