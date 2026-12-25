"""Database schema setup and large-dataset seeding for SchemaPilot.

Creates e-commerce tables in PostgreSQL and injects three realistic
pipeline failure scenarios:
1. Null Spike: ~35% of today's orders have NULL total_amount (and missing customer_id)
   while order_items retains valid line-item quantities and prices.
2. Duplicate Keys: Duplicate external_order_ref rows in orders from a simulated
   double ETL run with later ingested_at timestamps.
3. Schema Drift: stg_payments uses drifted column names/types (VARCHAR amount
   with '$' formatting instead of integer amount_cents, and status_code instead
   of payment_status).
"""

from datetime import date, datetime, timedelta
from decimal import Decimal
import random

from src.db.connection import get_connection


SCHEMA_SQL = """
DROP TABLE IF EXISTS order_items CASCADE;
DROP TABLE IF EXISTS orders CASCADE;
DROP TABLE IF EXISTS customers CASCADE;
DROP TABLE IF EXISTS stg_orders_raw CASCADE;
DROP TABLE IF EXISTS stg_payments CASCADE;

CREATE TABLE customers (
    customer_id SERIAL PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    full_name VARCHAR(255) NOT NULL,
    country VARCHAR(100) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE TABLE orders (
    order_id SERIAL PRIMARY KEY,
    external_order_ref VARCHAR(64) NOT NULL,
    customer_id INTEGER NULL REFERENCES customers(customer_id),
    order_date DATE NOT NULL,
    status VARCHAR(32) NOT NULL,
    total_amount NUMERIC(12, 2) NULL,
    currency VARCHAR(10) NOT NULL DEFAULT 'USD',
    ingested_at TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_orders_order_date ON orders(order_date);
CREATE INDEX idx_orders_customer_id ON orders(customer_id);
CREATE INDEX idx_orders_external_ref ON orders(external_order_ref);

CREATE TABLE order_items (
    item_id SERIAL PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    sku VARCHAR(64) NOT NULL,
    product_name VARCHAR(255) NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price NUMERIC(10, 2) NOT NULL
);

CREATE INDEX idx_order_items_order_id ON order_items(order_id);

CREATE TABLE stg_orders_raw (
    raw_id SERIAL PRIMARY KEY,
    external_order_ref VARCHAR(64) NOT NULL,
    customer_id INTEGER NULL,
    order_date DATE NOT NULL,
    total_amount NUMERIC(12, 2) NULL,
    source_system VARCHAR(64) NOT NULL,
    ingested_at TIMESTAMP NOT NULL
);

CREATE TABLE stg_payments (
    payment_id SERIAL PRIMARY KEY,
    external_order_ref VARCHAR(64) NOT NULL,
    amount VARCHAR(32) NOT NULL,
    status_code VARCHAR(32) NOT NULL,
    paid_at TIMESTAMP NOT NULL
);
"""

FIRST_NAMES = [
    "Aarav", "Priya", "Liam", "Emma", "Noah", "Olivia", "Rohan", "Ananya",
    "Ethan", "Sophia", "Vivaan", "Mia", "Lucas", "Ava", "Kabir", "Ishita",
]
LAST_NAMES = [
    "Sharma", "Patel", "Johnson", "Williams", "Brown", "Verma", "Nair",
    "Garcia", "Miller", "Kapoor", "Mehta", "Davis", "Singh", "Wilson",
]
COUNTRIES = ["US", "IN", "UK", "CA", "DE", "AU", "SG"]
CATALOG = [
    ("SKU-1001", "Wireless Mechanical Keyboard", Decimal("89.99")),
    ("SKU-1002", "USB-C Docking Station", Decimal("129.50")),
    ("SKU-1003", "Ergonomic Mouse", Decimal("49.99")),
    ("SKU-1004", "27-Inch 4K Monitor", Decimal("349.00")),
    ("SKU-1005", "Noise-Cancelling Headphones", Decimal("199.00")),
    ("SKU-1006", "Laptop Stand Aluminum", Decimal("39.50")),
    ("SKU-1007", "Webcam HD 1080p", Decimal("64.00")),
    ("SKU-1008", "NVMe External SSD 1TB", Decimal("109.99")),
]
ORDER_STATUSES = ["completed", "shipped", "processing"]
PAYMENT_STATUS_CODES = ["CAPTURED", "CAPTURED", "CAPTURED", "PENDING", "FAILED"]


def _build_customers(num_customers: int, rng: random.Random) -> list[tuple]:
    """Generate deterministic sample customer rows."""
    base_dt = datetime.now().replace(microsecond=0) - timedelta(days=180)
    rows = []
    for cid in range(1, num_customers + 1):
        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        rows.append(
            (
                cid,
                f"{first.lower()}.{last.lower()}.{cid}@example.com",
                f"{first} {last}",
                rng.choice(COUNTRIES),
                base_dt + timedelta(hours=rng.randint(0, 180 * 24)),
            )
        )
    return rows


def _build_orders_and_related(
    num_customers: int,
    num_historical_orders: int,
    num_today_orders: int,
    num_duplicates: int,
    rng: random.Random,
) -> tuple[list[tuple], list[tuple], list[tuple], list[tuple]]:
    """Generate orders, order_items, stg_orders_raw, and stg_payments rows."""
    today = date.today()
    now_ts = datetime.now().replace(microsecond=0)

    orders_rows: list[tuple] = []
    order_items_rows: list[tuple] = []
    stg_raw_rows: list[tuple] = []
    stg_payment_rows: list[tuple] = []

    total_base_orders = num_historical_orders + num_today_orders
    null_total_indices = set(
        rng.sample(
            range(num_historical_orders + 1, total_base_orders + 1),
            k=int(num_today_orders * 0.35),
        )
    )
    null_customer_indices = set(
        rng.sample(
            range(num_historical_orders + 1, total_base_orders + 1),
            k=int(num_today_orders * 0.25),
        )
    )

    for oid in range(1, total_base_orders + 1):
        is_today = oid > num_historical_orders
        order_dt = today if is_today else today - timedelta(days=rng.randint(1, 45))
        ingested_ts = (
            now_ts - timedelta(minutes=rng.randint(5, 360))
            if is_today
            else datetime.combine(order_dt, datetime.min.time())
            + timedelta(hours=rng.randint(1, 22))
        )
        ext_ref = f"ORD-{order_dt.strftime('%Y%m%d')}-{oid:05d}"
        cust_id = rng.randint(1, num_customers)
        status = rng.choice(ORDER_STATUSES)

        # Build 2 to 4 line items per order so true total can always be recomputed
        num_items = rng.randint(2, 4)
        chosen_products = rng.sample(CATALOG, k=num_items)
        computed_total = Decimal("0.00")
        for sku, name, price in chosen_products:
            qty = rng.randint(1, 3)
            computed_total += price * qty
            order_items_rows.append((oid, sku, name, qty, price))

        # Inject Scenario 1 (Null Spike) on today's batch
        stored_total = None if oid in null_total_indices else computed_total
        stored_cust_id = None if oid in null_customer_indices else cust_id

        orders_rows.append(
            (
                oid,
                ext_ref,
                stored_cust_id,
                order_dt,
                status,
                stored_total,
                "USD",
                ingested_ts,
            )
        )
        stg_raw_rows.append(
            (
                ext_ref,
                stored_cust_id,
                order_dt,
                stored_total,
                "checkout_service_v2" if is_today else "checkout_service_v1",
                ingested_ts,
            )
        )

        # Inject Scenario 3 (Schema Drift): VARCHAR '$' amount and status_code
        stg_payment_rows.append(
            (
                ext_ref,
                f"${computed_total:.2f}",
                rng.choice(PAYMENT_STATUS_CODES),
                ingested_ts + timedelta(seconds=rng.randint(5, 120)),
            )
        )

    # Inject Scenario 2 (Duplicate Keys): repeat historical healthy orders with later ingested_at
    dup_source_indices = rng.sample(range(num_historical_orders), k=num_duplicates)
    next_oid = total_base_orders + 1
    for idx in dup_source_indices:
        _, ext_ref, cust_id, order_dt, status, total_amt, currency, ingested_ts = (
            orders_rows[idx]
        )
        orders_rows.append(
            (
                next_oid,
                ext_ref,
                cust_id,
                order_dt,
                status,
                total_amt,
                currency,
                ingested_ts + timedelta(minutes=15),
            )
        )
        next_oid += 1

    return orders_rows, order_items_rows, stg_raw_rows, stg_payment_rows


def seed_database(
    num_customers: int = 500,
    num_historical_orders: int = 1200,
    num_today_orders: int = 1000,
    num_duplicates: int = 120,
    seed: int = 42,
) -> dict[str, int]:
    """Recreate tables and populate them with large sample datasets + 3 failures."""
    rng = random.Random(seed)
    customers = _build_customers(num_customers, rng)
    orders, order_items, stg_orders_raw, stg_payments = _build_orders_and_related(
        num_customers=num_customers,
        num_historical_orders=num_historical_orders,
        num_today_orders=num_today_orders,
        num_duplicates=num_duplicates,
        rng=rng,
    )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)

            cur.executemany(
                """
                INSERT INTO customers (customer_id, email, full_name, country, created_at)
                VALUES (%s, %s, %s, %s, %s)
                """,
                customers,
            )
            cur.executemany(
                """
                INSERT INTO orders (
                    order_id, external_order_ref, customer_id, order_date,
                    status, total_amount, currency, ingested_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                orders,
            )
            cur.executemany(
                """
                INSERT INTO order_items (order_id, sku, product_name, quantity, unit_price)
                VALUES (%s, %s, %s, %s, %s)
                """,
                order_items,
            )
            cur.executemany(
                """
                INSERT INTO stg_orders_raw (
                    external_order_ref, customer_id, order_date,
                    total_amount, source_system, ingested_at
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                stg_orders_raw,
            )
            cur.executemany(
                """
                INSERT INTO stg_payments (external_order_ref, amount, status_code, paid_at)
                VALUES (%s, %s, %s, %s)
                """,
                stg_payments,
            )

            # Sync serial sequences after explicit ID inserts
            cur.execute(
                "SELECT setval(pg_get_serial_sequence('customers', 'customer_id'), "
                "COALESCE((SELECT MAX(customer_id) FROM customers), 1));"
            )
            cur.execute(
                "SELECT setval(pg_get_serial_sequence('orders', 'order_id'), "
                "COALESCE((SELECT MAX(order_id) FROM orders), 1));"
            )

            cur.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM customers) AS customers,
                    (SELECT COUNT(*) FROM orders) AS orders,
                    (SELECT COUNT(*) FROM order_items) AS order_items,
                    (SELECT COUNT(*) FROM stg_orders_raw) AS stg_orders_raw,
                    (SELECT COUNT(*) FROM stg_payments) AS stg_payments,
                    (SELECT COUNT(*) FROM orders WHERE total_amount IS NULL) AS null_total_orders,
                    (SELECT COUNT(*) FROM orders WHERE customer_id IS NULL) AS null_customer_orders,
                    (SELECT COUNT(*) - COUNT(DISTINCT external_order_ref) FROM orders) AS duplicate_orders
                """
            )
            summary = dict(cur.fetchone())
        conn.commit()

    return {k: int(v) for k, v in summary.items()}


if __name__ == "__main__":
    counts = seed_database()
    print("Database seeded successfully:")
    for key, value in counts.items():
        print(f"  {key}: {value}")
