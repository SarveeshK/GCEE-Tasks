import json
import os
from config import STOCK_FILE

STOCK = {
    "solar_panels": {"have": 12, "need": 50, "status": "CRITICAL LOW - Primary shipment delayed"},
    "batteries": {"have": 85, "need": 40, "status": "HEALTHY"},
    "inverters": {"have": 8, "need": 30, "status": "CRITICAL LOW - High regional demand"},
    "charge_controllers": {"have": 15, "need": 45, "status": "CRITICAL LOW - Monsoon surge demand"},
    "mounting_racks": {"have": 120, "need": 60, "status": "HEALTHY"},
    "dc_cables_100m": {"have": 18, "need": 40, "status": "LOW - Customs clearance pending"},
    "surge_protectors": {"have": 64, "need": 50, "status": "HEALTHY"},
    "smart_meters": {"have": 9, "need": 25, "status": "CRITICAL LOW - Supplier factory maintenance"},
    "junction_boxes": {"have": 95, "need": 70, "status": "HEALTHY"},
    "earthing_kits": {"have": 14, "need": 35, "status": "LOW - Regional grid project order"},
}

VENDORS = {
    "solar_panels": [
        {"name": "SunTech Coimbatore", "delivery_days": 2, "unit_cost_inr": 14500},
        {"name": "GreenGrid Chennai", "delivery_days": 4, "unit_cost_inr": 13800},
        {"name": "Kaveri Solar Trichy", "delivery_days": 3, "unit_cost_inr": 14100},
    ],
    "batteries": [
        {"name": "AmpereStore Hosur", "delivery_days": 2, "unit_cost_inr": 18500},
        {"name": "Deccan Cells Hyderabad", "delivery_days": 5, "unit_cost_inr": 17200},
    ],
    "inverters": [
        {"name": "VoltCore Bengaluru", "delivery_days": 1, "unit_cost_inr": 26000},
        {"name": "PowerMax Salem", "delivery_days": 3, "unit_cost_inr": 24500},
        {"name": "Southern Grid Madurai", "delivery_days": 4, "unit_cost_inr": 23900},
    ],
    "charge_controllers": [
        {"name": "VoltCore Bengaluru", "delivery_days": 2, "unit_cost_inr": 4800},
        {"name": "Erode Power Electronics", "delivery_days": 3, "unit_cost_inr": 4450},
        {"name": "GreenGrid Chennai", "delivery_days": 5, "unit_cost_inr": 4200},
    ],
    "dc_cables_100m": [
        {"name": "Metro Wires Chennai", "delivery_days": 1, "unit_cost_inr": 6200},
        {"name": "Kovai Cabling Co.", "delivery_days": 3, "unit_cost_inr": 5750},
    ],
    "smart_meters": [
        {"name": "GridSense Bengaluru", "delivery_days": 2, "unit_cost_inr": 3900},
        {"name": "MeterTech Pune", "delivery_days": 4, "unit_cost_inr": 3500},
        {"name": "PowerMax Salem", "delivery_days": 3, "unit_cost_inr": 3700},
    ],
    "earthing_kits": [
        {"name": "SafeGround Coimbatore", "delivery_days": 1, "unit_cost_inr": 2400},
        {"name": "Apex Electricals Vellore", "delivery_days": 3, "unit_cost_inr": 2150},
    ],
}


def load_stock():
    if not os.path.exists(STOCK_FILE):
        save_stock(STOCK)
    with open(STOCK_FILE, "r") as f:
        return json.load(f)


def save_stock(stock):
    with open(STOCK_FILE, "w") as f:
        json.dump(stock, f, indent=2)
