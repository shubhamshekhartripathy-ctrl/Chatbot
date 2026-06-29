import os
import requests
import numexpr as ne
from typing import Optional
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from document_store import _get_retriever, _THREAD_METADATA
from mcp_tools import get_mcp_tools

search_tool = DuckDuckGoSearchRun(region="us-en")
wikipedia_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

@tool
def calculator(expression: str) -> dict:
    """
    Evaluate any arithmetic expression, including complex ones like '(5 * 12) / 3 + 40'.
    Pass the full expression as a single string using operators +, -, *, /.
    """
    try:
        result = float(ne.evaluate(expression))
        return {"expression": expression, "result": result}
    except Exception as e:
        return {"error": str(e)}

@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage. Requires ALPHA_VANTAGE_API_KEY in environment.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {"error": "ALPHA_VANTAGE_API_KEY is not set in the environment."}
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    )
    r = requests.get(url)
    return r.json()

@tool
def rag_tool(query: str, thread_id: Optional[str] = None) -> dict:
    """
    Retrieve relevant information from the uploaded PDF for this chat thread.
    Always include the thread_id when calling this tool.
    """
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    context = [doc.page_content for doc in result]
    metadata = [doc.metadata for doc in result]

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }

# Core tools always available
_core_tools = [search_tool, wikipedia_tool, get_stock_price, calculator, rag_tool]

# GitHub MCP tools — empty list if token not set or npx unavailable
_mcp_tools = get_mcp_tools()

tools_list = _core_tools + _mcp_tools
