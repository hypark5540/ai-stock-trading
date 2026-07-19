from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(StrEnum):
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class SubmissionState(StrEnum):
    NOT_SUBMITTED = "not_submitted"
    SUBMITTING = "submitting"
    ACKNOWLEDGED = "acknowledged"
    REJECTED = "rejected"


@dataclass(frozen=True)
class OrderIntent:
    idempotency_key: str
    ticker: str
    side: OrderSide
    quantity: int
    limit_price: float | None
    strategy: str
    model_version: str | None = None
    data_snapshot: str | None = None


@dataclass(frozen=True)
class OrderRecord:
    order_id: str
    intent: OrderIntent
    status: OrderStatus
    created_at: str
    submission_state: SubmissionState
    broker_order_number: str | None
    broker_order_time: str | None


@dataclass(frozen=True)
class Fill:
    fill_id: str
    order_id: str
    quantity: int
    price: float
    occurred_at: str


class PaperLedger:
    """Durable paper order/fill ledger with an idempotent acceptance boundary."""

    def __init__(self, path: str | Path = "data/paper_ledger.sqlite3") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    limit_price REAL,
                    strategy TEXT NOT NULL,
                    model_version TEXT,
                    data_snapshot TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    submission_state TEXT NOT NULL DEFAULT 'not_submitted'
                        CHECK (submission_state IN (
                            'not_submitted', 'submitting', 'acknowledged', 'rejected'
                        )),
                    broker_order_number TEXT,
                    broker_order_time TEXT
                );
                CREATE TABLE IF NOT EXISTS fills (
                    fill_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL REFERENCES orders(order_id),
                    quantity INTEGER NOT NULL CHECK (quantity > 0),
                    price REAL NOT NULL CHECK (price > 0),
                    occurred_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS fills_order_id_idx ON fills(order_id);
                """
            )
            columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(orders)").fetchall()
            }
            if "submission_state" not in columns:
                connection.execute(
                    "ALTER TABLE orders ADD COLUMN submission_state "
                    "TEXT NOT NULL DEFAULT 'not_submitted'"
                )
            if "broker_order_number" not in columns:
                connection.execute(
                    "ALTER TABLE orders ADD COLUMN broker_order_number TEXT"
                )
            if "broker_order_time" not in columns:
                connection.execute(
                    "ALTER TABLE orders ADD COLUMN broker_order_time TEXT"
                )

    @staticmethod
    def _row_to_order(row: sqlite3.Row) -> OrderRecord:
        intent = OrderIntent(
            idempotency_key=row["idempotency_key"],
            ticker=row["ticker"],
            side=OrderSide(row["side"]),
            quantity=int(row["quantity"]),
            limit_price=row["limit_price"],
            strategy=row["strategy"],
            model_version=row["model_version"],
            data_snapshot=row["data_snapshot"],
        )
        return OrderRecord(
            order_id=row["order_id"],
            intent=intent,
            status=OrderStatus(row["status"]),
            created_at=row["created_at"],
            submission_state=SubmissionState(row["submission_state"]),
            broker_order_number=row["broker_order_number"],
            broker_order_time=row["broker_order_time"],
        )

    def accept(self, intent: OrderIntent) -> OrderRecord:
        if intent.quantity <= 0:
            raise ValueError("Order quantity must be positive")
        if intent.limit_price is not None and intent.limit_price <= 0:
            raise ValueError("Limit price must be positive")
        now = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            order_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO orders (
                    order_id, idempotency_key, ticker, side, quantity, limit_price,
                    strategy, model_version, data_snapshot, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO NOTHING
                """,
                (
                    order_id,
                    intent.idempotency_key,
                    intent.ticker,
                    intent.side.value,
                    intent.quantity,
                    intent.limit_price,
                    intent.strategy,
                    intent.model_version,
                    intent.data_snapshot,
                    OrderStatus.ACCEPTED.value,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM orders WHERE idempotency_key = ?",
                (intent.idempotency_key,),
            ).fetchone()
        record = self._row_to_order(row)
        if record.intent != intent:
            raise ValueError(
                "Idempotency key is already bound to a different order intent"
            )
        return record

    def claim_submission(self, order_id: str) -> tuple[OrderRecord, bool]:
        """Atomically claim the one allowed broker submission attempt.

        A process crash or transport failure after this transition leaves the order in
        ``SUBMITTING``. Callers must reconcile it with the broker instead of retrying
        blindly and risking a duplicate order.
        """

        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown order_id: {order_id}")
            cursor = connection.execute(
                """
                UPDATE orders
                SET submission_state = ?
                WHERE order_id = ? AND submission_state = ?
                """,
                (
                    SubmissionState.SUBMITTING.value,
                    order_id,
                    SubmissionState.NOT_SUBMITTED.value,
                ),
            )
            claimed = cursor.rowcount == 1
            row = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        return self._row_to_order(row), claimed

    def record_broker_ack(
        self,
        order_id: str,
        broker_order_number: str,
        broker_order_time: str,
    ) -> OrderRecord:
        if not broker_order_number:
            raise ValueError("Broker order number is required")
        with self._connect() as connection:
            order = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if order is None:
                raise KeyError(f"Unknown order_id: {order_id}")
            record = self._row_to_order(order)
            if record.submission_state is SubmissionState.ACKNOWLEDGED:
                if (
                    record.broker_order_number != broker_order_number
                    or record.broker_order_time != broker_order_time
                ):
                    raise ValueError("Broker acknowledgement conflicts with persisted data")
                return record
            if record.submission_state is not SubmissionState.SUBMITTING:
                raise ValueError(
                    "Broker acknowledgement requires a claimed submission"
                )
            connection.execute(
                """
                UPDATE orders
                SET submission_state = ?, broker_order_number = ?, broker_order_time = ?
                WHERE order_id = ?
                """,
                (
                    SubmissionState.ACKNOWLEDGED.value,
                    broker_order_number,
                    broker_order_time,
                    order_id,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        return self._row_to_order(updated)

    def record_broker_rejection(self, order_id: str) -> OrderRecord:
        with self._connect() as connection:
            order = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if order is None:
                raise KeyError(f"Unknown order_id: {order_id}")
            record = self._row_to_order(order)
            if record.submission_state is SubmissionState.ACKNOWLEDGED:
                raise ValueError("An acknowledged order cannot be marked rejected")
            connection.execute(
                """
                UPDATE orders
                SET submission_state = ?, status = ?
                WHERE order_id = ?
                """,
                (
                    SubmissionState.REJECTED.value,
                    OrderStatus.REJECTED.value,
                    order_id,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
        return self._row_to_order(updated)

    def record_fill(self, fill: Fill) -> OrderRecord:
        if fill.quantity <= 0 or fill.price <= 0:
            raise ValueError("Fill quantity and price must be positive")
        with self._connect() as connection:
            order = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (fill.order_id,),
            ).fetchone()
            if order is None:
                raise KeyError(f"Unknown order_id: {fill.order_id}")
            existing_fill = connection.execute(
                "SELECT * FROM fills WHERE fill_id = ?",
                (fill.fill_id,),
            ).fetchone()
            if existing_fill is not None:
                persisted_fill = Fill(
                    fill_id=existing_fill["fill_id"],
                    order_id=existing_fill["order_id"],
                    quantity=int(existing_fill["quantity"]),
                    price=float(existing_fill["price"]),
                    occurred_at=existing_fill["occurred_at"],
                )
                if persisted_fill != fill:
                    raise ValueError(
                        "Fill ID is already bound to a different fill payload"
                    )
                return self._row_to_order(order)
            filled_before = connection.execute(
                "SELECT COALESCE(SUM(quantity), 0) FROM fills WHERE order_id = ?",
                (fill.order_id,),
            ).fetchone()[0]
            total_filled = int(filled_before) + fill.quantity
            if total_filled > int(order["quantity"]):
                raise ValueError("Fill quantity exceeds accepted order quantity")
            connection.execute(
                """
                INSERT INTO fills (fill_id, order_id, quantity, price, occurred_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (fill.fill_id, fill.order_id, fill.quantity, fill.price, fill.occurred_at),
            )
            status = (
                OrderStatus.FILLED
                if total_filled == int(order["quantity"])
                else OrderStatus.PARTIALLY_FILLED
            )
            connection.execute(
                "UPDATE orders SET status = ? WHERE order_id = ?",
                (status.value, fill.order_id),
            )
            updated = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (fill.order_id,),
            ).fetchone()
        return self._row_to_order(updated)

    def positions(self) -> dict[str, int]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT o.ticker,
                       SUM(CASE WHEN o.side = 'buy' THEN f.quantity ELSE -f.quantity END) AS qty
                FROM fills f
                JOIN orders o ON o.order_id = f.order_id
                GROUP BY o.ticker
                HAVING qty != 0
                ORDER BY o.ticker
                """
            ).fetchall()
        return {row["ticker"]: int(row["qty"]) for row in rows}
