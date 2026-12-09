import os
from datetime import datetime
from langchain_core.tools import tool

from config import AUTO_LIMIT, ORDERS_DIR
from data import VENDORS, load_stock, save_stock


def match_item(name: str, stock: dict):
    key = name.strip().lower().replace(" ", "_")
    if key in stock:
        return key
    if key.endswith("y") and (key[:-1] + "ies") in stock:
        return key[:-1] + "ies"
    for k in stock:
        if key in k or k in key:
            return k
    return None


def pick_vendor(item_key: str, status: str, vendor_name: str = ""):
    options = VENDORS.get(item_key, [])
    if vendor_name:
        for v in options:
            if vendor_name.lower() in v["name"].lower():
                return v
        return None
    if "CRITICAL" in status:
        return min(options, key=lambda v: v["delivery_days"])
    return min(options, key=lambda v: v["unit_cost_inr"])


@tool
def check_stock(item: str = "all") -> str:
    """Check warehouse stock. Pass the item name (e.g. 'batteries', 'solar_panels') when asked about a specific item, 'low' only for low-stock items, or 'all'."""
    print(f"[Inventory] Checking {item}...")
    stock = load_stock()
    q = item.strip().lower()

    if q in ("all", ""):
        return "\n".join(f"{k}: have {v['have']}, need {v['need']} ({v['status']})" for k, v in stock.items())

    if q in ("low", "critical"):
        lines = [
            f"{k}: have {v['have']}, need {v['need']} ({v['status']})"
            for k, v in stock.items()
            if v["need"] > v["have"] and "RESTOCK ORDERED" not in v["status"]
        ]
        return "\n".join(lines) or "No low-stock items."

    key = match_item(item, stock)
    if not key:
        return f"Item '{item}' not found."
    v = stock[key]
    return f"{key}: have {v['have']}, need {v['need']} ({v['status']})"


@tool
def find_vendor(item: str) -> str:
    """Compare backup vendors and calculate total INR cost for a low-stock item."""
    print(f"[Procurement] Checking vendors for {item}...")
    stock = load_stock()
    key = match_item(item, stock)
    if not key:
        return f"Item '{item}' not found."

    info = stock[key]
    qty = max(0, info["need"] - info["have"])
    if qty == 0:
        return f"{key} has enough stock."

    best = pick_vendor(key, info["status"])
    lines = [f"Vendors for {key} (need {qty} units):"]
    for v in VENDORS.get(key, []):
        total = qty * v["unit_cost_inr"]
        tag = " [RECOMMENDED]" if v == best else ""
        lines.append(f"- {v['name']}{tag}: {v['delivery_days']} days, INR {v['unit_cost_inr']:,}/unit, total INR {total:,}")
    return "\n".join(lines)


@tool
def place_purchase_order(item: str, vendor_name: str = "", approved: bool = False) -> str:
    """Create a PO file and update stock status. Set approved=True only after user confirms orders over INR 80,000."""
    print(f"[Orders] Creating PO for {item}...")
    stock = load_stock()
    key = match_item(item, stock)
    if not key:
        return f"Item '{item}' not found."

    info = stock[key]
    qty = max(0, info["need"] - info["have"])
    if qty == 0 or "RESTOCK ORDERED" in info["status"]:
        return f"No new order needed for {key} ({info['status']})."

    vendor = pick_vendor(key, info["status"], vendor_name)
    if not vendor:
        return f"Vendor '{vendor_name}' not found for {key}."

    total = qty * vendor["unit_cost_inr"]
    if total > AUTO_LIMIT and not approved:
        return (
            f"APPROVAL_REQUIRED: {qty} {key} from {vendor['name']} costs INR {total:,} "
            f"(limit is INR {AUTO_LIMIT:,}). Ask user to confirm yes/no."
        )

    os.makedirs(ORDERS_DIR, exist_ok=True)
    po_id = f"PO_{len(os.listdir(ORDERS_DIR)) + 1:03d}"
    po_file = os.path.join(ORDERS_DIR, f"{po_id}.txt")
    mode = "USER-APPROVED" if total > AUTO_LIMIT else "AUTO-APPROVED"

    with open(po_file, "w") as f:
        f.write(
            f"PURCHASE ORDER: {po_id}\n"
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
            f"Item: {key}\nQuantity: {qty}\nVendor: {vendor['name']}\n"
            f"Delivery: {vendor['delivery_days']} days\n"
            f"Total Cost: INR {total:,}\nApproval: {mode}\n"
        )

    stock[key]["status"] = f"RESTOCK ORDERED ({po_id} - ETA {vendor['delivery_days']}d)"
    save_stock(stock)
    return f"Created {po_file} for INR {total:,} ({mode})."


TOOLS = [check_stock, find_vendor, place_purchase_order]
TOOLS_MAP = {t.name: t for t in TOOLS}
