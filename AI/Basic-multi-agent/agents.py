from dotenv import load_dotenv
from google import genai
from google.genai import types
from data import STOCK, VENDORS

load_dotenv()

client = genai.Client()
MODEL = "gemini-2.5-flash"


def ask_agent(role: str, prompt: str) -> str:
    res = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=role, temperature=0.2),
    )
    return res.text


def check_stock(item: str) -> str:
    """Check warehouse stock levels and flag shortages or delays."""
    print(f"[Inventory] Checking {item}...")
    role = f"You are an Inventory Monitor. Stock data: {STOCK}. Report available vs required units."
    return ask_agent(role, item)


def find_vendor(shortage_info: str) -> str:
    """Find the best backup vendor based on delivery days and INR cost."""
    print("[Procurement] Checking backup vendors...")
    role = f"You are a Procurement Specialist. Vendors: {VENDORS}. Pick the best option by speed and cost."
    return ask_agent(role, shortage_info)


def create_manager():
    manager_role = (
        "You are the Supply Chain Manager.\n"
        "1. Always call check_stock() first.\n"
        "2. Call find_vendor() only if stock is below the required level.\n"
        "Give a short, clear restock plan."
    )
    return client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=manager_role,
            tools=[check_stock, find_vendor],
            temperature=0.2,
        ),
    )