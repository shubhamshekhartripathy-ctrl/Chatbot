import os
import json
from llm import llm

TITLES_FILE = "./thread_titles.json"

def load_titles():
    if os.path.exists(TITLES_FILE):
        try:
            with open(TITLES_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_titles(titles):
    with open(TITLES_FILE, "w") as f:
        json.dump(titles, f)

_THREAD_TITLES = load_titles()

def get_thread_title(thread_id: str) -> str:
    return _THREAD_TITLES.get(str(thread_id), str(thread_id)[:8])

def generate_title_if_needed(thread_id: str, first_message: str):
    thread_id = str(thread_id)
    if thread_id not in _THREAD_TITLES:
        try:
            prompt = f"Generate a very short 2 to 4 word summary title for a chat that starts with this message. Do not use quotes, punctuation, or prefixes like 'Title:'.\n\nUser Message: {first_message}"
            response = llm.invoke(prompt)
            title = response.content.strip().strip('"').strip("'")
            if len(title) > 30:
                title = title[:30] + "..."
            _THREAD_TITLES[thread_id] = title
            save_titles(_THREAD_TITLES)
        except Exception:
            pass
