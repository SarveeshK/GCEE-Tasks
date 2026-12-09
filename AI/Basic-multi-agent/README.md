# Basic Multi-Agent Supply Chain System

A simple, modular multi-agent CLI built with **LangChain** (`langchain-core` + `langchain-google-genai` using `gemini-2.5-flash`). It handles warehouse stock audits, urgency-based vendor selection, live JSON stock updates, Purchase Order generation, and an **INR 80,000** auto-approval limit.

## How It Works

- **Manager Agent (`manager.py`)**: Uses `ChatPromptTemplate | llm.bind_tools(TOOLS)` with session history (`run_agent`) to route requests across three LangChain `@tool` specialists and reply normally to casual chat.
- **Inventory Tool (`check_stock`)**: Reads live stock from `warehouse_stock.json` (initialized from `data.py`) and checks specific items, low-stock items, or the full warehouse.
- **Procurement Tool (`find_vendor`)**: Applies urgency rules (`CRITICAL LOW` -> fastest delivery, `LOW` -> lowest INR cost) and computes exact totals.
- **Order Tool (`place_purchase_order`)**:
  - Auto-approves orders `<= INR 80,000`, saves `orders/PO_XXX.txt`, and updates `warehouse_stock.json` (`RESTOCK ORDERED`).
  - Pauses orders `> INR 80,000` and asks for `yes/no` confirmation before generating a PO.

## Project Structure

```text
Basic-multi-agent/
├── config.py          # API key setup, INR 80,000 limit, and Gemini LLM
├── data.py            # Warehouse stock, backup vendors, and JSON save/load
├── tools.py           # LangChain @tool functions (check_stock, find_vendor, place_purchase_order)
├── manager.py         # LangChain prompt, bind_tools chain, and run_agent loop
├── main.py            # Interactive CLI loop with chat history
├── requirements.txt   # Python dependencies
├── .env               # Local API key (ignored by Git)
└── .gitignore
```

## Setup & Run

1. Create and activate a virtual environment (Windows PowerShell):
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Add your Gemini API key to `.env`:
   ```text
   GEMINI_API_KEY=your_api_key_here
   ```

4. Run the application:
   ```powershell
   python main.py
   ```

## Example Flow

1. `hi` *(Replies normally without calling tools)*
2. `what is battery stock in the inventory` *(Checks `batteries` -> `HEALTHY`)*
3. `Order smart meters` *(INR 62,400 <= 80,000 -> auto-approved, creates `orders/PO_001.txt`, updates `warehouse_stock.json`)*
4. `Order solar panels` *(INR 551,000 > 80,000 -> asks for `yes/no` confirmation)*
5. `yes` *(Creates `orders/PO_002.txt` and updates `warehouse_stock.json`)*
