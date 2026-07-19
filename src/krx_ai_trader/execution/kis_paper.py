from __future__ import annotations

import re
from dataclasses import dataclass

import requests

from krx_ai_trader.execution.ledger import (
    OrderIntent,
    OrderSide,
    PaperLedger,
    SubmissionState,
)


@dataclass(frozen=True)
class KISOrderAcknowledgement:
    broker_order_number: str
    broker_order_time: str
    raw: dict[str, object]


class AmbiguousSubmissionError(RuntimeError):
    """Raised when retrying could duplicate a broker order."""


class KISPaperClient:
    """Minimal KIS virtual-trading adapter.

    This class cannot target the production host. A successful response is an order
    acknowledgement, never a fill; fills must be reconciled through broker execution data.
    """

    base_url = "https://openapivts.koreainvestment.com:29443"

    def __init__(
        self,
        app_key: str,
        app_secret: str,
        account_number: str,
        product_code: str = "01",
    ) -> None:
        if not all((app_key, app_secret, account_number, product_code)):
            raise ValueError("KIS paper credentials and account fields are required")
        self.app_key = app_key
        self.app_secret = app_secret
        self.account_number = account_number
        self.product_code = product_code
        self._access_token: str | None = None

    def authenticate(self) -> str:
        response = requests.post(
            f"{self.base_url}/oauth2/tokenP",
            json={
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        token = payload.get("access_token")
        if not token:
            raise RuntimeError("KIS paper token response had no access token")
        self._access_token = str(token)
        return self._access_token

    def submit_cash_order(
        self,
        *,
        intent: OrderIntent,
        ledger: PaperLedger,
    ) -> KISOrderAcknowledgement:
        if not isinstance(intent.side, OrderSide):
            raise TypeError("OrderIntent.side must be an OrderSide")
        if not re.fullmatch(r"\d{6}", intent.ticker):
            raise ValueError("KRX ticker must contain exactly six digits")
        if intent.quantity <= 0:
            raise ValueError("Quantity must be positive")
        if intent.limit_price is not None and (
            intent.limit_price <= 0 or not float(intent.limit_price).is_integer()
        ):
            raise ValueError("Limit price must be a positive whole KRW amount")

        order = ledger.accept(intent)
        if order.submission_state is SubmissionState.ACKNOWLEDGED:
            return KISOrderAcknowledgement(
                broker_order_number=str(order.broker_order_number),
                broker_order_time=str(order.broker_order_time or ""),
                raw={"replayed_from_ledger": True},
            )
        if order.submission_state is SubmissionState.REJECTED:
            raise RuntimeError("KIS paper order was previously rejected")

        token = self._access_token or self.authenticate()
        order, claimed = ledger.claim_submission(order.order_id)
        if not claimed:
            if order.submission_state is SubmissionState.ACKNOWLEDGED:
                return KISOrderAcknowledgement(
                    broker_order_number=str(order.broker_order_number),
                    broker_order_time=str(order.broker_order_time or ""),
                    raw={"replayed_from_ledger": True},
                )
            raise AmbiguousSubmissionError(
                "Order submission outcome is unresolved; reconcile with KIS before retrying"
            )

        transaction_id = (
            "VTTC0012U" if intent.side is OrderSide.BUY else "VTTC0011U"
        )
        limit_price = 0 if intent.limit_price is None else int(intent.limit_price)
        response = requests.post(
            f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash",
            headers={
                "authorization": f"Bearer {token}",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
                "tr_id": transaction_id,
                "custtype": "P",
                "content-type": "application/json; charset=utf-8",
            },
            json={
                "CANO": self.account_number,
                "ACNT_PRDT_CD": self.product_code,
                "PDNO": intent.ticker,
                "ORD_DVSN": "00" if limit_price else "01",
                "ORD_QTY": str(intent.quantity),
                "ORD_UNPR": str(limit_price),
                "EXCG_ID_DVSN_CD": "KRX",
                "SLL_TYPE": "01" if intent.side is OrderSide.SELL else "",
                "CNDT_PRIC": "",
            },
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        if str(payload.get("rt_cd")) != "0":
            ledger.record_broker_rejection(order.order_id)
            raise RuntimeError(
                f"KIS paper order rejected with code {payload.get('msg_cd', 'unknown')}"
            )
        output = payload.get("output") or {}
        broker_order_number = str(output.get("ODNO", ""))
        broker_order_time = str(output.get("ORD_TMD", ""))
        if not broker_order_number:
            raise AmbiguousSubmissionError(
                "KIS reported success without an order number; reconciliation is required"
            )
        ledger.record_broker_ack(
            order.order_id,
            broker_order_number,
            broker_order_time,
        )
        return KISOrderAcknowledgement(
            broker_order_number=broker_order_number,
            broker_order_time=broker_order_time,
            raw=payload,
        )
