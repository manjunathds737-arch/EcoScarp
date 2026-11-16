"""
Database Connectivity Test.
Uses connection parameters loaded securely from environment (.env).
"""

from db import execute_query
from config import Config

try:
    print(f"Connecting to database '{Config.DB_NAME}' on {Config.DB_HOST}:{Config.DB_PORT} as '{Config.DB_USER}'...")
    tables = execute_query("SHOW TABLES", fetchall=True)
    print("SUCCESS: MySQL connected successfully via connection pool!\n")
    print("Available Database Tables & Views:")
    for row in tables:
        name = list(row.values())[0]
        print(f"  - {name}")
except Exception as e:
    print("Database Connection Failed:", e)
