from manager import run_agent

history = []
print("Supply Chain Assistant Ready (type 'exit' to quit)\n")

while True:
    query = input("Query: ").strip()
    if query.lower() in ("exit", "quit"):
        break
    if not query:
        continue

    try:
        answer = run_agent(query, history)
        print(f"\nManager:\n{answer}\n" + "-" * 40)
    except Exception as e:
        print(f"\nError: {e}\n" + "-" * 40)
