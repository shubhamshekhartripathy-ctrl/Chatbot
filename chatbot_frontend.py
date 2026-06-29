import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from chatbot_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
    get_thread_title,
    generate_title_if_needed,
)


# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
threads = st.session_state["chat_threads"][::-1]
selected_thread = None

# ============================ UI Styling =========================
def get_custom_css() -> str:
    return """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&display=swap');

/* ── Base ─────────────────────────────────────────────────────────────── */
.stApp {
    background: #12191a !important;
    color: #8fada9;
    font-family: 'Inter', sans-serif;
}
[data-testid="stAppViewContainer"] { background: #12191a !important; }
[data-testid="stMain"]             { background: #12191a !important; }
[data-testid="stAppViewBlockContainer"],
.stMainBlockContainer,
[data-testid="block-container"]    { background: #12191a !important; }

/* ── Header ───────────────────────────────────────────────────────────── */
[data-testid="stHeader"] {
    background: #12191a !important;
    border-bottom: 1px solid #1e2e2f !important;
}
[data-testid="stDecoration"] { background: #1a2526 !important; }
.stApp > header               { background: transparent !important; }

/* ── Sidebar ──────────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #0f1617 !important;
    border-right: 1px solid #1e2e2f !important;
}
[data-testid="stSidebar"] * { color: #6a8a86 !important; }

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #4a9e6a !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}

/* Sidebar conversation buttons */
[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #5a7a76 !important;
    border-radius: 7px !important;
    width: 100% !important;
    text-align: left !important;
    padding: 7px 10px !important;
    font-size: 0.8rem !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.15s ease !important;
    box-shadow: none !important;
    transform: none !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #1a2e28 !important;
    border-color: #4a9e6a33 !important;
    color: #7dba8c !important;
    transform: translateX(2px) !important;
    box-shadow: none !important;
}

/* ── Chat Messages ────────────────────────────────────────────────────── */
[data-testid="stChatMessage"] {
    border-radius: 10px !important;
    padding: 12px 16px !important;
    margin-bottom: 8px !important;
    border: 1px solid transparent !important;
    background: transparent !important;
}

/* User bubble — subtle green tint */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #1e3328 !important;
    border-color: #4a9e6a22 !important;
}

/* Assistant bubble — elevated dark teal */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: #1a2526 !important;
    border-color: #2a3a3a !important;
}

[data-testid="stChatMessage"]:hover {
    border-color: #4a9e6a33 !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
    color: #8fada9 !important;
    font-size: 0.9rem !important;
    line-height: 1.75 !important;
}

/* ── Chat Input — clearly visible against background ─────────────────── */
[data-testid="stBottom"] {
    background: #0f1617 !important;
    border-top: 1px solid #1e2e2f !important;
}
[data-testid="stBottom"] > div { background: #0f1617 !important; }

.stChatInputContainer {
    background: #0f1617 !important;
    border-top: 1px solid #1e2e2f !important;
    padding: 12px 16px !important;
}

/* Container for the chat input — fix for the white outer box */
.stChatInputContainer > div,
[data-testid="stChatInput"] > div,
div[data-baseweb="base-input"] {
    background-color: transparent !important;
}

[data-testid="stChatInput"] {
    background-color: #1e2625 !important; /* Grey background to replace white */
    border-radius: 12px !important;
    border: 1px solid #2e4040 !important;
}

/* Input box — noticeably lighter than page, no harsh contrast */
[data-testid="stChatInput"] textarea {
    background-color: transparent !important;
    border: none !important;
    color: #000000 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    caret-color: #4a9e6a !important;
    transition: box-shadow 0.2s ease !important;
}
[data-testid="stChatInput"] textarea:focus {
    box-shadow: 0 0 0 3px #4a9e6a10 !important;
    outline: none !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: #000000 !important; /* Black placeholder */
}

/* Send button */
[data-testid="stChatInput"] button {
    background: #4a9e6a !important;
    border: none !important;
    border-radius: 8px !important;
    color: #0a140e !important;
    font-weight: 600 !important;
    transition: background 0.15s ease !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] button:hover {
    background: #5ab87c !important;
    transform: none !important;
    box-shadow: none !important;
}

/* ── Generic Buttons ──────────────────────────────────────────────────── */
.stButton > button {
    font-family: 'Inter', sans-serif !important;
    border-radius: 8px !important;
    background: #1a2526 !important;
    border: 1px solid #2e4040 !important;
    color: #6a8a86 !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    background: #1e3328 !important;
    border-color: #4a9e6a55 !important;
    color: #7dba8c !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px #0a2a1a55 !important;
}

/* ── Tool Call Expanders ──────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: #141f20 !important;
    border: 1px solid #4a9e6a28 !important;
    border-radius: 8px !important;
    margin: 6px 0 !important;
}
[data-testid="stExpander"] summary {
    color: #4a9e6a !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    letter-spacing: 0.03em !important;
    padding: 8px 12px !important;
}
[data-testid="stExpander"] summary:hover { color: #7dba8c !important; }
[data-testid="stExpander"] > div[data-testid="stExpanderDetails"] {
    background: #0f1a18 !important;
    border-top: 1px solid #4a9e6a1a !important;
    padding: 10px 12px !important;
    font-size: 0.8rem !important;
    color: #5a8a78 !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* ── File Uploader ────────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: #141f20 !important;
    border: 1px dashed #2e4a40 !important;
    border-radius: 10px !important;
    padding: 1rem !important;
    transition: border-color 0.2s ease !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #4a9e6a55 !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: #141f20 !important;
    border: 1px dashed #2e4a40 !important;
    border-radius: 8px !important;
}
[data-testid="stFileUploader"] *,
[data-testid="stFileUploaderDropzone"] * { color: #5a7a76 !important; }

/* ── Selectbox ────────────────────────────────────────────────────────── */
[data-testid="stSelectbox"] > div > div {
    background: #1a2526 !important;
    border: 1px solid #2e4040 !important;
    border-radius: 8px !important;
    color: #8fada9 !important;
}

/* ── Code blocks ──────────────────────────────────────────────────────── */
[data-testid="stChatMessage"] code {
    background: #1a2e28 !important;
    border: 1px solid #4a9e6a28 !important;
    border-radius: 4px !important;
    padding: 0.1em 0.35em !important;
    font-size: 0.82em !important;
    color: #7dba8c !important;
    font-family: 'IBM Plex Mono', monospace !important;
}
[data-testid="stChatMessage"] pre {
    background: #0f1a18 !important;
    border: 1px solid #1e3030 !important;
    border-radius: 8px !important;
    padding: 1rem !important;
}

/* ── Status / Spinner ─────────────────────────────────────────────────── */
[data-testid="stStatusWidget"] {
    background: #141f20 !important;
    border: 1px solid #4a9e6a28 !important;
    border-radius: 8px !important;
    color: #4a9e6a !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.8rem !important;
}

/* ── Markdown in main area ────────────────────────────────────────────── */
.stMarkdown p, .stMarkdown li { color: #6a8a86 !important; }
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: #4a9e6a !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 500 !important;
}

/* ── Dividers ─────────────────────────────────────────────────────────── */
hr { border-color: #1e2e2f !important; }

/* ── Scrollbar ────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #2a3a3a; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #4a9e6a55; }
</style>
"""

st.markdown(get_custom_css(), unsafe_allow_html=True)

# ============================ Sidebar ============================
st.sidebar.markdown(f"**Current Session:** `{thread_key[:8]}`")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.success(
        f"Using `{latest_doc.get('filename')}` "
        f"({latest_doc.get('chunks')} chunks from {latest_doc.get('documents')} pages)"
    )
else:
    st.sidebar.info("No PDF indexed yet.")

uploaded_pdf = st.sidebar.file_uploader("Upload Document", type=["pdf"])
if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.info(f"`{uploaded_pdf.name}` already processed.")
    else:
        with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
            summary = ingest_pdf(
                uploaded_pdf.getvalue(),
                thread_id=thread_key,
                filename=uploaded_pdf.name,
            )
            thread_docs[uploaded_pdf.name] = summary
            status_box.update(label="PDF Indexed", state="complete", expanded=False)

st.sidebar.subheader("Recent")
if not threads:
    st.sidebar.write("No past conversations yet.")
else:
    for thread_id in threads:
        title = get_thread_title(thread_id)
        if st.sidebar.button(title, key=f"side-thread-{thread_id}"):
            selected_thread = thread_id

# ============================ Main Layout ========================
# Chat area
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type a message...")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    if len(st.session_state["message_history"]) == 1:
        generate_title_if_needed(thread_key, user_input)

    with st.chat_message("user"):
        st.text(user_input)

    CONFIG = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"Executing {tool_name}...", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"Executing {tool_name}...",
                            state="running",
                            expanded=True,
                        )

                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="Tool Execution Complete", state="complete", expanded=False
            )

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )

    doc_meta = thread_document_metadata(thread_key)
    if doc_meta:
        st.caption(
            f"Document indexed: {doc_meta.get('filename')} "
            f"(chunks: {doc_meta.get('chunks')}, pages: {doc_meta.get('documents')})"
        )

st.divider()

if selected_thread:
    st.session_state["thread_id"] = selected_thread
    messages = load_conversation(selected_thread)

    temp_messages = []
    for msg in messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        temp_messages.append({"role": role, "content": msg.content})
    st.session_state["message_history"] = temp_messages
    st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
    st.rerun()