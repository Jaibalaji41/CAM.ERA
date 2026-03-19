import sqlite3
from datetime import datetime, timedelta
import os
import hashlib

DB_FILE = "events.db"
LOG_FILE = "log.txt"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            people_count INTEGER NOT NULL,
            crowd_level TEXT NOT NULL
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def log_event(user_id, people_count):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if people_count >= 7:
        crowd_level = "High"
    elif people_count >= 4:
        crowd_level = "Moderate"
    else:
        crowd_level = "Safe"
        
    # Log to database
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('INSERT INTO events (user_id, timestamp, people_count, crowd_level) VALUES (?, ?, ?, ?)', (user_id, timestamp, people_count, crowd_level))
    conn.commit()
    conn.close()

    # Log to file
    with open(LOG_FILE, "a") as f:
        f.write(f"User {user_id} | {timestamp} - People count: {people_count} ({crowd_level})\n")

def get_user_events(user_id, time_filter="all"):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    if time_filter == "today":
        today_start = datetime.now().strftime("%Y-%m-%d 00:00:00")
        cursor.execute('SELECT id, timestamp, people_count, crowd_level FROM events WHERE user_id = ? AND timestamp >= ? ORDER BY id DESC', (user_id, today_start))
    elif time_filter == "1h":
        one_hour_ago = (datetime.now() - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute('SELECT id, timestamp, people_count, crowd_level FROM events WHERE user_id = ? AND timestamp >= ? ORDER BY id DESC', (user_id, one_hour_ago))
    elif time_filter == "24h":
        tfh_ago = (datetime.now() - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute('SELECT id, timestamp, people_count, crowd_level FROM events WHERE user_id = ? AND timestamp >= ? ORDER BY id DESC', (user_id, tfh_ago))
    else:
        cursor.execute('SELECT id, timestamp, people_count, crowd_level FROM events WHERE user_id = ? ORDER BY id DESC', (user_id,))
        
    events = cursor.fetchall()
    conn.close()
    return events

def clear_user_data(user_id):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('DELETE FROM events WHERE user_id = ?', (user_id,))
    conn.commit()
    conn.close()

def get_filtered_dashboard_events(user_id, start_time=None, end_time=None, min_count=None, max_count=None):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    query = 'SELECT id, timestamp, people_count, crowd_level FROM events WHERE user_id = ?'
    params = [user_id]
    
    if start_time:
        query += ' AND timestamp >= ?'
        params.append(start_time.replace('T', ' ') + ':00')
    if end_time:
        query += ' AND timestamp <= ?'
        params.append(end_time.replace('T', ' ') + ':59')
    if min_count:
        query += ' AND people_count >= ?'
        params.append(int(min_count))
    if max_count:
        query += ' AND people_count <= ?'
        params.append(int(max_count))
        
    query += ' ORDER BY id DESC'
    
    cursor.execute(query, params)
    events = cursor.fetchall()
    conn.close()
    return events

def register_user(username, email, password):
    hashed_password = hashlib.sha256(password.encode()).hexdigest()
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute('INSERT INTO users (username, email, password) VALUES (?, ?, ?)', (username, email, hashed_password))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False

def verify_user(username, password):
    hashed_password = hashlib.sha256(password.encode()).hexdigest()
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('SELECT id FROM users WHERE username = ? AND password = ?', (username, hashed_password))
    user = cursor.fetchone()
    conn.close()
    if user:
        return user[0]
    return None
