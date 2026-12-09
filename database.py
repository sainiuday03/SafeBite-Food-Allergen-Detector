"""
database.py - users, passwords and login sessions.

Two storage backends with the SAME functions:
  * MongoDB Atlas (free)  - used when a MONGO_URI secret is set. Data survives restarts, so accounts persist online.
  * SQLite file users.db  - used when no MONGO_URI is set (local testing). On free hosting this file is wiped on restart.
"""
import hashlib
import hmac
import os
import secrets
import sqlite3
import time

DB = 'users.db'
ITERATIONS = 200_000
SESSION_DAYS = 7


# ------------------------------------------------------------------ passwords
def _hash(password, salt=None):
    """Salted PBKDF2 hash, stored as pbkdf2$salt$hash."""
    salt = salt or os.urandom(16).hex()
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), ITERATIONS).hex()
    return f"pbkdf2${salt}${digest}"


def _verify(password, stored):
    if stored.startswith('pbkdf2$'):
        salt = stored.split('$')[1]
        return hmac.compare_digest(_hash(password, salt).encode(), stored.encode())
    return hmac.compare_digest(stored.encode(), password.encode())     # old plain-text accounts


# ------------------------------------------------------------------ which backend?
def _mongo_uri():
    try:
        import streamlit as st
        uri = st.secrets.get("MONGO_URI")
        if uri:
            return str(uri)
    except Exception:
        pass
    return os.environ.get("MONGO_URI")


_mongo_db = None


def _mongo():
    """Returns the MongoDB database, or None when MONGO_URI is not set (SQLite is used instead)."""
    global _mongo_db
    if _mongo_db is None:
        uri = _mongo_uri()
        if not uri:
            return None
        from pymongo import MongoClient
        _mongo_db = MongoClient(uri, serverSelectionTimeoutMS=8000)["safebite"]
    return _mongo_db


def _is_duplicate(error):
    return error.__class__.__name__ == "DuplicateKeyError" or "duplicate" in str(error).lower()


# ------------------------------------------------------------------ users
def init_db():
    db = _mongo()
    if db is not None:
        db.command("ping")                       # fails early with a clear error if the connection string is wrong
        return
    conn = sqlite3.connect(DB)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT NOT NULL,
            allergies TEXT NOT NULL
        )
    ''')
    cursor.execute('CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, username TEXT NOT NULL, expires REAL NOT NULL)')
    conn.commit()
    conn.close()


def register_user(username, password, allergies_list):
    db = _mongo()
    if db is not None:
        try:
            db.users.insert_one({"_id": username, "password": _hash(password), "allergies": ",".join(allergies_list)})
            return True
        except Exception as e:
            if _is_duplicate(e):
                return False
            raise
    conn = sqlite3.connect(DB)
    cursor = conn.cursor()
    try:
        cursor.execute('INSERT INTO users (username, password, allergies) VALUES (?, ?, ?)',
                       (username, _hash(password), ",".join(allergies_list)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def authenticate_user(username, password):
    db = _mongo()
    if db is not None:
        user = db.users.find_one({"_id": username})
        if not user or not _verify(password, user["password"]):
            return None
        if not user["password"].startswith('pbkdf2$'):
            db.users.update_one({"_id": username}, {"$set": {"password": _hash(password)}})
        return user["allergies"].split(',') if user["allergies"] else []
    conn = sqlite3.connect(DB)
    cursor = conn.cursor()
    cursor.execute('SELECT password, allergies FROM users WHERE username = ?', (username,))
    row = cursor.fetchone()
    if not row or not _verify(password, row[0]):
        conn.close()
        return None
    if not row[0].startswith('pbkdf2$'):                              # upgrade an old plain-text password
        cursor.execute('UPDATE users SET password = ? WHERE username = ?', (_hash(password), username))
        conn.commit()
    conn.close()
    return row[1].split(',') if row[1] else []


def update_user_allergies(username, new_allergies_list):
    db = _mongo()
    if db is not None:
        db.users.update_one({"_id": username}, {"$set": {"allergies": ",".join(new_allergies_list)}})
        return True
    conn = sqlite3.connect(DB)
    cursor = conn.cursor()
    cursor.execute('UPDATE users SET allergies = ? WHERE username = ?', (",".join(new_allergies_list), username))
    conn.commit()
    conn.close()
    return True


# ------------------------------------------------------------------ login sessions (token kept in the page URL)
def create_session(username):
    token = secrets.token_urlsafe(32)
    expires = time.time() + SESSION_DAYS * 86400
    db = _mongo()
    if db is not None:
        db.sessions.delete_many({"expires": {"$lt": time.time()}})
        db.sessions.insert_one({"_id": token, "username": username, "expires": expires})
        return token
    conn = sqlite3.connect(DB)
    conn.execute('DELETE FROM sessions WHERE expires < ?', (time.time(),))
    conn.execute('INSERT INTO sessions (token, username, expires) VALUES (?, ?, ?)', (token, username, expires))
    conn.commit()
    conn.close()
    return token


def get_session_user(token):
    """Returns (username, allergies) for a valid, unexpired token, else None."""
    if not token:
        return None
    db = _mongo()
    if db is not None:
        session = db.sessions.find_one({"_id": token, "expires": {"$gt": time.time()}})
        user = db.users.find_one({"_id": session["username"]}) if session else None
        return (user["_id"], user["allergies"].split(',') if user["allergies"] else []) if user else None
    conn = sqlite3.connect(DB)
    row = conn.execute('SELECT u.username, u.allergies FROM sessions s JOIN users u ON u.username = s.username '
                       'WHERE s.token = ? AND s.expires > ?', (token, time.time())).fetchone()
    conn.close()
    return (row[0], row[1].split(',') if row[1] else []) if row else None


def delete_session(token):
    db = _mongo()
    if db is not None:
        db.sessions.delete_one({"_id": token})
        return
    conn = sqlite3.connect(DB)
    conn.execute('DELETE FROM sessions WHERE token = ?', (token,))
    conn.commit()
    conn.close()
