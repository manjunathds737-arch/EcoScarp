"""
Admin User Creation Script.
Create an administrator account securely from the command line.
Usage:
    python create_admin.py
"""

import sys
import getpass
from db import execute_query
from utils.auth_helpers import hash_password

def create_admin():
    print("=" * 50)
    print("EcoScrap -- Create Administrator Account")
    print("=" * 50)
    
    full_name = input("Enter Full Name [Default: Administrator]: ").strip() or "Administrator"
    email = input("Enter Email [e.g. admin@ecoscrap.com]: ").strip().lower()
    
    if not email:
        print("Error: Email is required.")
        return
        
    existing = execute_query("SELECT user_id FROM users WHERE email = %s", (email,), fetchone=True)
    if existing:
        print(f"Error: An account with email '{email}' already exists.")
        return
        
    phone = input("Enter Phone Number (optional): ").strip() or None
    password = getpass.getpass("Enter Password: ")
    confirm_pass = getpass.getpass("Confirm Password: ")
    
    if len(password) < 6:
        print("Error: Password must be at least 6 characters.")
        return
        
    if password != confirm_pass:
        print("Error: Passwords do not match.")
        return
        
    hashed = hash_password(password)
    
    execute_query(
        """INSERT INTO users (full_name, email, password_hash, phone, role, account_status)
           VALUES (%s, %s, %s, %s, 'admin', 'active')""",
        (full_name, email, hashed, phone),
        commit=True
    )
    print("\nSUCCESS: Admin user created successfully!")
    print(f"You can now login at: http://127.0.0.1:5000/auth/login using {email}")

if __name__ == '__main__':
    create_admin()
