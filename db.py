import mysql.connector
from mysql.connector import pooling, Error
from config import Config

# Connection pool — created once, reused across requests
_pool = None


def _get_pool():
    """Lazily initialise the connection pool."""
    global _pool
    if _pool is None:
        pool_kwargs = {
            "pool_name": "ewaste_pool",
            "pool_size": Config.DB_POOL_SIZE,
            "host": Config.DB_HOST,
            "port": Config.DB_PORT,
            "user": Config.DB_USER,
            "password": Config.DB_PASSWORD,
            "database": Config.DB_NAME,
            "autocommit": False,
            "connection_timeout": 10,
            "read_timeout": 20,
            "write_timeout": 20,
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
                conn.commit()
                result = cursor.lastrowid if cursor.lastrowid else cursor.rowcount
            else:
                result = None

            return result

        except Error as e:
            if conn:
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
