"""The fixed tool catalog. Each tool declares a JSON Schema, the OAuth2 scope it needs, and whether it writes.

Handlers receive the verified end-user principal and enforce data ownership themselves: a customer can only
ever see or act on their own orders, regardless of what the LLM asks for.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from .db import Database, new_id
from .security import Principal


class ToolError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    scope: str
    side_effect: str  # "read" | "write"
    requires_approval: bool
    handler: Callable[[Database, Principal, dict], dict]

    def public(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "scope": self.scope,
            "side_effect": self.side_effect,
            "requires_approval": self.requires_approval,
        }


ORDER_ID = {"type": "string", "pattern": "^ORD-[0-9]{4}$", "description": "Order ID, for example ORD-1001"}


def _owned_order(db: Database, user: Principal, order_id: str) -> dict:
    order = db.one("SELECT * FROM orders WHERE order_id = ?", (order_id,))
    # Identical response for "does not exist" and "belongs to someone else", so IDs cannot be probed.
    if not order or order["customer_id"] != user.customer_id:
        raise ToolError(404, f"Order {order_id} was not found on this customer's account")
    return order


def _public_order(db: Database, order: dict) -> dict:
    skus = json.loads(order["items"])
    names = (
        {
            r["sku"]: r["name"]
            for r in db.query(f"SELECT sku, name FROM products WHERE sku IN ({','.join('?' * len(skus))})", tuple(skus))
        }
        if skus
        else {}
    )
    return {
        "order_id": order["order_id"],
        "status": order["status"],
        "total": order["total"],
        "items": [names.get(s, s) for s in skus],
        "carrier": order["carrier"],
        "tracking_number": order["tracking_number"],
        "placed_at": order["placed_at"],
        "estimated_delivery": order["eta"],
    }


def search_products(db: Database, user: Principal, args: dict) -> dict:
    terms = [t for t in args["query"].lower().split() if len(t) > 1]
    scored = []
    for row in db.query("SELECT sku, name, description, price, in_stock FROM products"):
        haystack = f"{row['name']} {row['description']}".lower()
        score = sum(term in haystack for term in terms)
        if score:
            scored.append((score, row))
    scored.sort(key=lambda s: (-s[0], s[1]["sku"]))
    return {"products": [{**row, "in_stock": bool(row["in_stock"])} for _, row in scored[: args.get("max_results", 5)]]}


def get_order_status(db: Database, user: Principal, args: dict) -> dict:
    return _public_order(db, _owned_order(db, user, args["order_id"]))


def list_my_orders(db: Database, user: Principal, args: dict) -> dict:
    sql, params = "SELECT * FROM orders WHERE customer_id = ?", [user.customer_id]
    if args.get("status"):
        sql += " AND status = ?"
        params.append(args["status"])
    orders = db.query(sql + " ORDER BY placed_at DESC", tuple(params))
    return {"orders": [_public_order(db, o) for o in orders]}


def create_support_ticket(db: Database, user: Principal, args: dict) -> dict:
    if args.get("order_id"):
        _owned_order(db, user, args["order_id"])
    ticket_id = new_id("TCK")
    with db.tx() as c:
        c.execute(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, 'open', ?)",
            (
                ticket_id,
                user.customer_id,
                args.get("order_id"),
                args["subject"],
                args["description"],
                args.get("priority", "normal"),
                time.time(),
            ),
        )
    return {"ticket_id": ticket_id, "status": "open", "priority": args.get("priority", "normal")}


def request_refund(db: Database, user: Principal, args: dict) -> dict:
    order = _owned_order(db, user, args["order_id"])
    if order["status"] == "cancelled":
        raise ToolError(409, f"Order {order['order_id']} was cancelled, so there is nothing to refund")
    existing = db.one(
        "SELECT refund_id, status, amount FROM refund_requests "
        "WHERE order_id = ? AND status IN ('pending_approval', 'approved')",
        (order["order_id"],),
    )
    if existing:
        return {**existing, "order_id": order["order_id"], "note": "A refund request already exists for this order"}
    amount = float(args.get("amount", order["total"]))
    if amount > order["total"]:
        raise ToolError(422, f"Refund amount {amount:.2f} exceeds the order total {order['total']:.2f}")
    refund_id = new_id("RFD")
    with db.tx() as c:
        c.execute(
            "INSERT INTO refund_requests VALUES (?, ?, ?, ?, ?, 'pending_approval', NULL, NULL, ?)",
            (refund_id, user.customer_id, order["order_id"], amount, args["reason"], time.time()),
        )
    return {
        "refund_id": refund_id,
        "order_id": order["order_id"],
        "amount": amount,
        "status": "pending_approval",
        "note": "A human reviewer must approve this request before any money is refunded.",
    }


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            name="search_products",
            description="Search the product catalog by keywords. Returns name, price, description and stock status.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 100},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            scope="products:read",
            side_effect="read",
            requires_approval=False,
            handler=search_products,
        ),
        Tool(
            name="get_order_status",
            description="Get the status, items, carrier, tracking number and ETA of one of the customer's orders.",
            input_schema={
                "type": "object",
                "properties": {"order_id": ORDER_ID},
                "required": ["order_id"],
                "additionalProperties": False,
            },
            scope="orders:read",
            side_effect="read",
            requires_approval=False,
            handler=get_order_status,
        ),
        Tool(
            name="list_my_orders",
            description="List the customer's own orders, optionally filtered by status.",
            input_schema={
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["processing", "shipped", "delivered", "cancelled"]}
                },
                "additionalProperties": False,
            },
            scope="orders:read",
            side_effect="read",
            requires_approval=False,
            handler=list_my_orders,
        ),
        Tool(
            name="create_support_ticket",
            description="Open a support ticket for the customer, optionally linked to one of their orders.",
            input_schema={
                "type": "object",
                "properties": {
                    "order_id": ORDER_ID,
                    "subject": {"type": "string", "minLength": 5, "maxLength": 120},
                    "description": {"type": "string", "minLength": 10, "maxLength": 2000},
                    "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                },
                "required": ["subject", "description"],
                "additionalProperties": False,
            },
            scope="tickets:write",
            side_effect="write",
            requires_approval=False,
            handler=create_support_ticket,
        ),
        Tool(
            name="request_refund",
            description=(
                "Submit a refund request for one of the customer's orders. Refunds are held for human approval."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "order_id": ORDER_ID,
                    "reason": {"type": "string", "minLength": 10, "maxLength": 500},
                    "amount": {"type": "number", "exclusiveMinimum": 0},
                },
                "required": ["order_id", "reason"],
                "additionalProperties": False,
            },
            scope="refunds:request",
            side_effect="write",
            requires_approval=True,
            handler=request_refund,
        ),
    ]
}
