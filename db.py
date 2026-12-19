import time
import threading
import mysql.connector
from mysql.connector import pooling, Error
from config import Config

# Connection pool — created once, reused across requests
_pool = None

# Lightweight thread-safe TTL cache to eliminate redundant cross-region DB round-trips
_CACHE = {}
_CACHE_LOCK = threading.RLock()


def cache_get(key):
    """Return cached value if present and unexpired, else None."""
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _CACHE.get(key)
        if not entry:
            return None
        expires_at, val = entry
        if now >= expires_at:
            _CACHE.pop(key, None)
            return None
        return val


def cache_set(key, val, ttl=60):
    """Store value in memory cache for `ttl` seconds."""
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic() + ttl, val)
    return val


def cache_delete(key):
    """Remove a specific cache key."""
    with _CACHE_LOCK:
        _CACHE.pop(key, None)


def cache_delete_prefix(prefix):
    """Remove all cache keys matching `prefix`."""
    with _CACHE_LOCK:
        for k in [k for k in _CACHE if k.startswith(prefix)]:
            _CACHE.pop(k, None)


def _get_pool():
    """Lazily initialise the connection pool."""
    global _pool
    if _pool is None:
        pool_kwargs = {
            "pool_name": "ewaste_pool",
            "pool_size": Config.DB_POOL_SIZE,
            "pool_reset_session": False,
            "host": Config.DB_HOST,
            "port": Config.DB_PORT,
            "user": Config.DB_USER,
            "password": Config.DB_PASSWORD,
            "database": Config.DB_NAME,
            "autocommit": True,
            "connection_timeout": 5,
            "read_timeout": 10,
            "write_timeout": 10,
        }
        if getattr(Config, 'DB_SSL_DISABLED', None) is not None:
            pool_kwargs["ssl_disabled"] = Config.DB_SSL_DISABLED
        if getattr(Config, 'DB_SSL_CA', None):
            pool_kwargs["ssl_ca"] = Config.DB_SSL_CA
        if getattr(Config, 'DB_SSL_VERIFY_CERT', None) is not None:
            pool_kwargs["ssl_verify_cert"] = Config.DB_SSL_VERIFY_CERT
        if getattr(Config, 'DB_SSL_VERIFY_IDENTITY', None) is not None:
            pool_kwargs["ssl_verify_identity"] = Config.DB_SSL_VERIFY_IDENTITY
        _pool = pooling.MySQLConnectionPool(**pool_kwargs)
    return _pool


def get_db():
    """Get a connection from the pool without an extra blocking ping round-trip."""
    return _get_pool().get_connection()


def _is_transient_disconnect(err: Error) -> bool:
    """Return True when a MySQL error indicates a dropped/stale idle socket."""
    errno = getattr(err, 'errno', None)
    if errno in (2006, 2013, 2055):  # CR_SERVER_GONE_ERROR, CR_SERVER_LOST, CR_SERVER_LOST_EXTENDED
        return True
    return isinstance(err, (mysql.connector.InterfaceError, mysql.connector.OperationalError)) and 'gone away' in str(err).lower()


def execute_query(query, params=None, fetchone=False, fetchall=False, commit=False):
    """
    Execute a SQL query and return the result.
    Automatically retries once if a pooled socket went stale after server idle timeout.

    Args:
        query:    SQL string with %s placeholders.
        params:   Tuple of parameters.
        fetchone: Return a single row as dict.
        fetchall: Return all rows as list of dicts.
        commit:   Commit the transaction after execute.

    Returns:
        dict | list[dict] | lastrowid (on INSERT) | rowcount (on UPDATE/DELETE)
    """
    for attempt in range(2):
        conn = None
        cursor = None
        try:
            conn = get_db()
            if attempt == 1:
                try:
                    conn.ping(reconnect=True, attempts=2, delay=0)
                except Exception:
                    pass
            cursor = conn.cursor(dictionary=True)
            cursor.execute(query, params)

            if fetchone:
                result = cursor.fetchone()
            elif fetchall:
                result = cursor.fetchall()
            elif commit:
                if not getattr(conn, 'autocommit', False):
                    conn.commit()
                result = cursor.lastrowid if cursor.lastrowid else cursor.rowcount
            else:
                result = None

            return result

        except Error as e:
            if conn and not getattr(conn, 'autocommit', False):
                try:
                    conn.rollback()
                except Exception:
                    pass
            if attempt == 0 and _is_transient_disconnect(e):
                continue
            raise e

        finally:
            if cursor:
                try:
                    cursor.close()
                except Exception:
                    pass
            if conn:
                try:
                    conn.close()  # returns to pool
                except Exception:
                    pass
