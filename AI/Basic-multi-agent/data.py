STOCK = {
    "solar_panels": {"have": 12, "need": 50, "status": "CRITICAL LOW - Primary shipment delayed"},
    "batteries": {"have": 85, "need": 40, "status": "HEALTHY"},
    "inverters": {"have": 8, "need": 30, "status": "CRITICAL LOW - High regional demand"},
}

VENDORS = {
    "solar_panels": [
        {"name": "SunTech Coimbatore", "delivery_days": 2, "unit_cost_inr": 14500},
        {"name": "GreenGrid Chennai", "delivery_days": 4, "unit_cost_inr": 13800},
    ],
    "inverters": [
        {"name": "VoltCore Bengaluru", "delivery_days": 1, "unit_cost_inr": 26000},
        {"name": "PowerMax Salem", "delivery_days": 3, "unit_cost_inr": 24500},
    ],
}