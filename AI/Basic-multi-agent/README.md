# Basic Multi-Agent Supply Chain System

A lightweight multi-agent CLI built with Python and the `google-genai` SDK (`gemini-2.5-flash`). It uses an orchestrator-and-tools pattern to check warehouse inventory levels and recommend backup vendors when stock runs low.

## Architecture

- **Manager Agent (`agents.py`)**: Interprets user queries, always checks inventory first, and calls the procurement agent only when an item is below its required stock.
- **Inventory Agent (`check_stock`)**: Reads current warehouse quantities from `data.py` and flags shortages or delays.
- **Procurement Agent (`find_vendor`)**: Compares alternate suppliers by delivery time (days) and unit cost (INR).

## Project Structure

```text
Basic-multi-agent/
├── agents.py          # Gemini setup, sub-agents, and manager chat
├── data.py            # In-memory warehouse stock and vendor catalog
├── main.py            # CLI loop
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

## Example Queries

- `Do we have enough batteries?` *(Triggers Inventory only)*
- `Check solar panels and suggest a restock plan.` *(Triggers Inventory, then Procurement)*
- `What is the status of inverters?` *(Triggers Inventory, then Procurement)*
