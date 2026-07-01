"""
setup_database.py
─────────────────────────────────────────────────────────────────
Creates db/sales.db — a small but realistic SQLite database with
customers, products, and orders. Run this once before running
examples/07_sql_database_tool.py or examples/08_nl2sql_framework_tool.py.

Run:
    python db/setup_database.py
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sales.db")

# Start fresh each time this is run
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# ── Schema ──────────────────────────────────────────────────────
cur.executescript("""
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    city        TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    category   TEXT NOT NULL,
    price      REAL NOT NULL
);

CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    product_id  INTEGER NOT NULL,
    quantity    INTEGER NOT NULL,
    order_date  TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (product_id)  REFERENCES products(product_id)
);
""")

# ── Sample data: customers ──────────────────────────────────────
customers = [
    (1, "Ravi Kumar",     "Bengaluru", "2024-01-15"),
    (2, "Anita Sharma",   "Mumbai",    "2024-02-20"),
    (3, "Vikram Singh",   "Delhi",     "2024-03-05"),
    (4, "Priya Nair",     "Chennai",   "2024-04-10"),
    (5, "Karan Mehta",    "Pune",      "2024-05-18"),
]
cur.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)

# ── Sample data: products ────────────────────────────────────────
products = [
    (1, "Wireless Mouse",       "Electronics", 799.0),
    (2, "Mechanical Keyboard",  "Electronics", 3499.0),
    (3, "Office Chair",         "Furniture",   8999.0),
    (4, "Standing Desk",        "Furniture",   15999.0),
    (5, "Noise Cancelling Headphones", "Electronics", 5999.0),
    (6, "Desk Lamp",            "Furniture",   1299.0),
]
cur.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

# ── Sample data: orders ──────────────────────────────────────────
orders = [
    (1, 1, 1, 2, "2025-01-10"),
    (2, 1, 5, 1, "2025-01-15"),
    (3, 2, 3, 1, "2025-02-02"),
    (4, 2, 6, 3, "2025-02-05"),
    (5, 3, 2, 1, "2025-02-20"),
    (6, 3, 4, 1, "2025-03-01"),
    (7, 4, 1, 5, "2025-03-10"),
    (8, 4, 5, 2, "2025-03-12"),
    (9, 5, 2, 2, "2025-04-01"),
    (10, 5, 6, 4, "2025-04-05"),
    (11, 1, 4, 1, "2025-04-18"),
    (12, 2, 2, 1, "2025-05-02"),
    (13, 3, 5, 1, "2025-05-15"),
    (14, 4, 6, 2, "2025-05-20"),
    (15, 5, 1, 3, "2025-06-01"),
]
cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)

conn.commit()
conn.close()

print(f"✅ Created and seeded {DB_PATH}")
print("   Tables: customers (5 rows), products (6 rows), orders (15 rows)")
