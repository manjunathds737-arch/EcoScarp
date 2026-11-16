import mysql.connector
from mysql.connector import pooling, Error
from config import Config

# Connection pool — created once, reused across requests
_pool = None


def _get_pool():
    """Lazily initialise the connection pool."""
    global _pool
    if _pool is None:
        _pool = pooling.MySQLConnectionPool(
            pool_name="ewaste_pool",
            pool_size=Config.DB_POOL_SIZE,
            host=Config.DB_HOST,
            port=Config.DB_PORT,
            user=Config.DB_USER,
            password=Config.DB_PASSWORD,
            database=Config.DB_NAME,
            autocommit=False,
        )
    return _pool


def get_db():
    """Get a connection from the pool."""
    return _get_pool().get_connection()


def execute_query(query, params=None, fetchone=False, fetchall=False, commit=False):
    """
    Execute a SQL query and return the result.

    Args:
        query:    SQL string with %s placeholders.
        params:   Tuple of parameters.
        fetchone: Return a single row as dict.
        fetchall: Return all rows as list of dicts.
        commit:   Commit the transaction after execute.

    Returns:
        dict | list[dict] | lastrowid (on INSERT) | rowcount (on UPDATE/DELETE)
    """
    conn = None
    cursor = None
    try:
        conn = get_db()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(query, params)

        if fetchone:
            result = cursor.fetchone()
        elif fetchall:
            result = cursor.fetchall()
        elif commit:
            conn.commit()
            result = cursor.lastrowid if cursor.lastrowid else cursor.rowcount
        else:
            result = None

        return result

    except Error as e:
        if conn:
            conn.rollback()
        raise e

    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()  # returns to pool
