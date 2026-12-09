import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

AUTO_LIMIT = 80000
STOCK_FILE = "warehouse_stock.json"
ORDERS_DIR = "orders"

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
