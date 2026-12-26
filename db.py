import time
import threading
from concurrent.futures import ThreadPoolExecutor
import mysql.connector
from mysql.connector import pooling, Error
from mysql.connector.errors import PoolError
from config import Config

# Connection pool — created once, protected for thread-safe init/reset
_pool = None
_POOL_LOCK = threading.RLock()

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
    """Lazily initialise the connection pool in a thread-safe manner."""
    global _pool
    with _POOL_LOCK:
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
                "connection_timeout": 8,
                "read_timeout": 12,
                "write_timeout": 12,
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


def _reset_pool():
    """Drop the current pool reference so the next call builds fresh sockets."""
    global _pool
    with _POOL_LOCK:
        _pool = None


def get_db():
    """Get a connection from the pool without an extra blocking ping round-trip."""
    return _get_pool().get_connection()


def _is_transient_disconnect(err) -> bool:
    """Return True when an error indicates a dropped/stale idle socket or pool hiccup."""
    if isinstance(err, (PoolError, OSError, EOFError, TimeoutError)):
        return True
    errno = getattr(err, 'errno', None)
    if errno in (2003, 2006, 2013, 2055):  # CONN_HOST_ERROR, GONE_ERROR, LOST, LOST_EXTENDED
        return True
    msg = str(err).lower()
    if any(tok in msg for tok in ('gone away', 'lost connection', 'broken pipe', 'eof', 'timed out', 'ssl', 'not connected')):
        return True
    return isinstance(err, (mysql.connector.InterfaceError, mysql.connector.OperationalError))


def execute_query(query, params=None, fetchone=False, fetchall=False, commit=False, retries=2):
    """
    Execute a SQL query and return the result.
    Safely discards dead sockets and retries up to `retries` times on transient disconnects/SSL/pool errors.
    """
    last_err = None
    attempts = max(1, int(retries) + 1)
    for attempt in range(attempts):
        conn = None
        cursor = None
        discard_conn = False
        try:
            conn = get_db()
            if attempt > 0:
                try:
                    if not conn.is_connected():
                        conn.ping(reconnect=True, attempts=2, delay=0)
                except Exception:
                    discard_conn = True
                    raise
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

        except (Error, PoolError, OSError, EOFError, TimeoutError) as e:
            last_err = e
            if conn and not getattr(conn, 'autocommit', False):
                try:
                    conn.rollback()
                except Exception:
                    pass
            if _is_transient_disconnect(e):
                discard_conn = True
                if attempt < attempts - 1:
                    if isinstance(e, PoolError) or attempt == 1:
                        _reset_pool()
                    time.sleep(0.15 if attempt == 0 else 0.35)
                    continue
            raise e

        finally:
            if cursor:
                try:
                    cursor.close()
                except Exception:
                    pass
            if conn:
                if discard_conn:
                    try:
                        conn.disconnect()
                    except Exception:
                        pass
                try:
                    conn.close()  # returns healthy conn to pool (or drops disconnected one)
                except Exception:
                    pass

    raise last_err


def run_parallel(callables):
    """
    Run independent read-only DB callables concurrently to minimize cross-region latency.
    Returns results in the exact same order as `callables`.
    """
    if not callables:
        return []
    if len(callables) == 1:
        return [callables[0]()]
    max_workers = min(len(callables), max(1, Config.DB_POOL_SIZE))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(fn) for fn in callables]
        return [f.result() for f in futures]
