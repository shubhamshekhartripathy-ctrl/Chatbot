import sqlite3
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage
try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except ModuleNotFoundError:
    from langgraph_checkpoint_sqlite import SqliteSaver  # langgraph-checkpoint-sqlite >= 2.0
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from llm import llm
from tools import tools_list, _mcp_tools

llm_with_tools = llm.bind_tools(tools_list)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState, config=None):
    """LLM node that may answer or request a tool call."""
    thread_id = None
    if config and isinstance(config, dict):
        thread_id = config.get("configurable", {}).get("thread_id")

    # Build system prompt — mention GitHub tools only when they are loaded
    github_note = (
        "You also have access to GitHub tools (search repositories, list issues, "
        "get pull requests, read file contents, etc.) — use them when the user asks "
        "about code, repos, or GitHub in general. "
        if _mcp_tools
        else ""
    )

    system_message = SystemMessage(
        content=(
            "You are a helpful, knowledgeable assistant. "
            "Answer the user's questions using your tools when needed, or your general knowledge when sufficient. "
            f"{github_note}"
            "Always read tool outputs carefully before responding."
        )
    )

    # Keep the last 20 messages to stay within context limits.
    # Slicing from an even index ensures we never split a Human/AI pair.
    history = state["messages"]
    if len(history) > 20:
        history = history[-20:]
        # Make sure we start on a HumanMessage so the conversation is valid
        from langchain_core.messages import HumanMessage as HM
        while history and not isinstance(history[0], HM):
            history = history[1:]

    messages = [system_message, *history]
    response = llm_with_tools.invoke(messages, config=config)
    return {"messages": [response]}

tool_node = ToolNode(tools_list)

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False, timeout=10.0)
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)
