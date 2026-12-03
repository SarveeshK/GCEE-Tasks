from agents import create_manager

chat = create_manager()
print("Supply Chain System Ready (type 'exit' to quit)\n")

while True:
    query = input("Query: ").strip()
    if query.lower() in ("exit", "quit"):
        break
    if not query:
        continue

    response = chat.send_message(query)
    print(f"\nManager:\n{response.text}\n" + "-" * 40)