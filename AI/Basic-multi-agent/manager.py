from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate

from config import AUTO_LIMIT, llm
from tools import TOOLS, TOOLS_MAP

SYSTEM_PROMPT = (
    "You are the Supply Chain Manager.\n"
    "- Reply normally to greetings like 'hi' or 'thanks' without calling any tools.\n"
    "- Use check_stock, find_vendor, and place_purchase_order for stock or order requests.\n"
    "- When asked about a specific item (like battery or solar panels), pass that item's name to check_stock (not 'low').\n"
    f"- Orders up to INR {AUTO_LIMIT:,} can be placed automatically.\n"
    f"- If place_purchase_order returns APPROVAL_REQUIRED, ask the user yes/no and only pass approved=True after they say yes.\n"
    "- Keep replies in plain text (no # or *)."
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("placeholder", "{messages}"),
])

chain = prompt | llm.bind_tools(TOOLS)


def clean_reply(content) -> str:
    if isinstance(content, list):
        text = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    else:
        text = str(content)
    return text.replace("**", "").replace("#", "").strip()


def run_agent(query: str, history: list) -> str:
    history.append(HumanMessage(content=query))

    for _ in range(6):
        reply = chain.invoke({"messages": history})
        history.append(reply)

        if not reply.tool_calls:
            return clean_reply(reply.content)

        for call in reply.tool_calls:
            tool_fn = TOOLS_MAP[call["name"]]
            result = tool_fn.invoke(call["args"])
            history.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Could not complete request in time."
