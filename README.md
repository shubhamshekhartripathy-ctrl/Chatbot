# 🤖 LangGraph Chatbot with RAG + MCP

A production-ready AI chatbot built with **LangGraph**, **RAG (Retrieval-Augmented Generation)**, and **MCP (Model Context Protocol)** — three of the most in-demand technologies in the Gen AI space today.

---

## ✨ Features

| Feature | Technology |
|---|---|
| Agentic reasoning loop | **LangGraph** (stateful graph) |
| PDF knowledge base | **RAG** via ChromaDB + HuggingFace embeddings |
| Persistent memory | **SQLite** LangGraph checkpointer |
| GitHub integration | **MCP** (Model Context Protocol) — GitHub MCP Server |
| Web search | DuckDuckGo search tool |
| Stock prices | Alpha Vantage API |
| LLM | **Llama 3.3 70B** via Groq |
| UI | **Streamlit** |

---

## 🚀 Quick Start

### Option 1 — Docker (Recommended)

> **Prerequisites:** Docker Desktop, Docker Compose

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd chatbot

# 2. Set up your secrets
cp .env.example .env
# Edit .env and fill in your GROQ_API_KEY and GITHUB_PERSONAL_ACCESS_TOKEN

# 3. Build and run
docker-compose up --build

# 4. Open in browser
# http://localhost:8501
```

To stop:
```bash
docker-compose down
```

Your conversation history and uploaded documents persist across restarts via Docker volumes.

---

### Option 2 — Local (Python)

> **Prerequisites:** Python 3.11+, Node.js 18+ (for GitHub MCP tools)

```bash
# 1. Create and activate virtual environment
python -m venv env
# Windows:
env\Scripts\activate
# macOS/Linux:
source env/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up your secrets
cp .env.example .env
# Edit .env with your keys

# 4. Run
streamlit run chatbot_frontend.py
```

---

## 🔑 Getting Your API Keys

### Groq API Key (Required)
1. Go to [console.groq.com](https://console.groq.com)
2. Create a free account
3. Generate an API key
4. Add to `.env` as `GROQ_API_KEY`

### GitHub Personal Access Token (Optional — for GitHub MCP tools)
1. Go to [github.com/settings/tokens](https://github.com/settings/tokens)
2. Click **Generate new token (classic)**
3. Select scopes: `repo` and `read:org`
4. Copy the token
5. Add to `.env` as `GITHUB_PERSONAL_ACCESS_TOKEN`

> **Note:** If this token is not set, the app starts normally without GitHub tools. All other features (RAG, web search, calculator, stock prices) work regardless.

---

## 🏗️ Architecture

```
chatbot_frontend.py   ← Streamlit UI
        │
chatbot_backend.py    ← Compatibility wrapper
        │
   graph.py           ← LangGraph stateful agent
   ├── chat_node       ← LLM reasoning node
   └── tools node      ← Executes tool calls
        │
   tools.py            ← Tool registry
   ├── rag_tool        ← PDF retrieval (ChromaDB)
   ├── search_tool     ← DuckDuckGo web search
   ├── get_stock_price ← Alpha Vantage
   ├── calculator      ← Basic arithmetic
   └── [GitHub MCP tools] ← search_repos, list_issues, get_pr, ...
        │
   mcp_tools.py        ← MCP client (background thread event loop)
        │ stdio
   npx @github/mcp-server  ← Official GitHub MCP Server (subprocess)
```

### How MCP Integration Works

`langchain-mcp-adapters` is fully async but Streamlit/LangGraph run synchronously. The solution:

1. A **daemon background thread** owns a persistent `asyncio` event loop
2. The GitHub MCP server runs as a subprocess connected via `stdio`
3. Each MCP tool is wrapped in a **sync shim** using `asyncio.run_coroutine_threadsafe`
4. The wrapped tools plug directly into LangGraph's existing `ToolNode` — no changes to the graph needed

---

## 📂 Project Structure

```
chatbot/
├── chatbot_frontend.py     # Streamlit UI
├── chatbot_backend.py      # Import compatibility layer
├── graph.py                # LangGraph agent definition
├── tools.py                # Tool registry (core + MCP)
├── mcp_tools.py            # MCP client lifecycle manager  ← NEW
├── document_store.py       # PDF ingestion + ChromaDB
├── llm.py                  # LLM + embeddings config
├── titles.py               # Auto-generates chat thread titles
├── Dockerfile              # Production Docker image        ← NEW
├── docker-compose.yml      # Compose orchestration          ← NEW
├── requirements.txt        # Python dependencies            ← NEW
├── .env.example            # Secrets template               ← NEW
├── .env                    # Your secrets (not committed)
└── .gitignore
```

---

## 💬 Example Prompts

**GitHub tools (requires PAT):**
- *"Search GitHub for LangGraph agent examples"*
- *"List open issues in the langchain-ai/langgraph repository"*
- *"What's in the README of the official FastAPI repo?"*

**RAG (upload a PDF first):**
- *"Summarise the key findings from the document"*
- *"What does the document say about X?"*

**Web search:**
- *"What's the latest news about OpenAI?"*

**Stock prices:**
- *"What's the current AAPL stock price?"*
