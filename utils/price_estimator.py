"""
Price estimation utility.
Calculates estimated scrap prices using the price_rates table.
"""

from decimal import Decimal
from db import execute_query, cache_get, cache_set


def get_rate(item_type_id, condition_grade):
    """
    Look up the active rate per kg for a given item type and condition.

    Returns:
        Decimal rate_per_kg or None if no matching rate exists.
    """
    cache_key = f"rate:{item_type_id}:{condition_grade}"
    cached = cache_get(cache_key)
    if cached is not None:
        return cached

    result = execute_query(
        """SELECT rate_per_kg FROM price_rates
           WHERE item_type_id = %s
             AND condition_grade = %s
             AND is_active = 1
             AND valid_from <= CURDATE()
             AND (valid_until IS NULL OR valid_until >= CURDATE())
           ORDER BY valid_from DESC
           LIMIT 1""",
        (item_type_id, condition_grade),
        fetchone=True
    )
    rate = result['rate_per_kg'] if result else None
    if rate is not None:
        cache_set(cache_key, rate, ttl=60)
    return rate


def estimate_price(item_type_id, condition_grade, weight_kg):
    """
    Calculate estimated price = rate_per_kg × weight_kg.

    Returns:
        dict with 'rate_per_kg', 'weight_kg', 'estimated_price'
        or None if no rate is found.
    """
    rate = get_rate(item_type_id, condition_grade)
    if rate is None:
        return None

    weight = Decimal(str(weight_kg))
    estimated = rate * weight

    return {
        'rate_per_kg': float(rate),
        'weight_kg': float(weight),
        'estimated_price': float(estimated),
    }


def get_all_rates():
    """Fetch all active price rates with item type and category names."""
    return execute_query(
        """SELECT pr.rate_id, pr.item_type_id, pr.condition_grade,
                  pr.rate_per_kg, pr.valid_from, pr.valid_until, pr.is_active,
                  it.item_name, c.category_name
           FROM price_rates pr
           JOIN item_types it ON pr.item_type_id = it.item_type_id
           JOIN categories c ON it.category_id = c.category_id
           ORDER BY c.category_name, it.item_name, pr.condition_grade""",
        fetchall=True
    ) or []
