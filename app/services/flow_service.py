import json
import os
import shelve
import logging
from typing import Any, Dict, Optional

from flask import current_app

from .qa_service import answer_question

_FLOW_CACHE: Dict[str, Any] = {}
_FLOW_CACHE_MTIME: Optional[float] = None


def _resolve_flow_path() -> str:
    # Prefer explicit env/config path; fallback to repo root flow.json
    path = current_app.config.get("FLOW_CONFIG_PATH")
    if path:
        return path
    default_path = os.path.join(os.getcwd(), "flow.json")
    return default_path


def _load_flow() -> Dict[str, Any]:
    global _FLOW_CACHE, _FLOW_CACHE_MTIME
    path = _resolve_flow_path()
    try:
        mtime = os.path.getmtime(path)
    except FileNotFoundError:
        logging.warning(f"Flow config not found at {path}")
        return {
            "start": "welcome",
            "states": {
                "welcome": {
                    "message": (
                        "Welcome!\n- Reply 'qa' to ask a Terms question.\n"
                        "- Reply 'menu' anytime to return here."
                    ),
                    "options": {"qa": "qa_entry"},
                },
                "qa_entry": {
                    "message": "What would you like to know about the Terms?",
                    "action": "qa",
                    "next": "welcome",
                },
            },
        }

    if _FLOW_CACHE and _FLOW_CACHE_MTIME == mtime:
        return _FLOW_CACHE

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        _FLOW_CACHE = data
        _FLOW_CACHE_MTIME = mtime
        return data


def _state_db() -> shelve.Shelf:
    return shelve.open("flow_state_db", writeback=True)


def _get_user_state(wa_id: str) -> str:
    flow = _load_flow()
    start_state = flow.get("start", "welcome")
    with _state_db() as db:
        return db.get(wa_id, start_state)


def _set_user_state(wa_id: str, state: str) -> None:
    with _state_db() as db:
        db[wa_id] = state


def reset_user_state(wa_id: str) -> str:
    flow = _load_flow()
    start = flow.get("start", "welcome")
    _set_user_state(wa_id, start)
    return _get_state_message(start)


def _get_state_message(state: str) -> str:
    flow = _load_flow()
    states: Dict[str, Any] = flow.get("states", {})
    node: Dict[str, Any] = states.get(state, {})
    return node.get("message", "")


def process_user_input(wa_id: str, text: str) -> str:
    text_norm = (text or "").strip().lower()

    # Global shortcuts
    if text_norm in {"menu", "restart", "/start"}:
        return reset_user_state(wa_id)

    flow = _load_flow()
    states: Dict[str, Any] = flow.get("states", {})

    current_state = _get_user_state(wa_id)
    node = states.get(current_state, {})

    # If this node expects a QA input, answer and move on
    if node.get("action") == "qa":
        answer = answer_question(text)
        next_state = node.get("next") or flow.get("start", "welcome")
        _set_user_state(wa_id, next_state)
        follow_up = _get_state_message(next_state)
        return f"{answer}\n\n{follow_up}" if follow_up else answer

    # Otherwise, resolve options
    options: Dict[str, str] = node.get("options", {})

    # Exact option match
    if text_norm in options:
        new_state = options[text_norm]
        _set_user_state(wa_id, new_state)
        return _get_state_message(new_state)

    # Implicit QA keyword
    if text_norm in {"qa", "question", "ask"}:
        qa_state = None
        for name, s in states.items():
            if s.get("action") == "qa":
                qa_state = name
                break
        if qa_state is None:
            # No explicit QA state; answer directly
            return answer_question(text)
        _set_user_state(wa_id, qa_state)
        return _get_state_message(qa_state)

    # If no match, if node has fallback 'else' option
    if "else" in options:
        new_state = options["else"]
        _set_user_state(wa_id, new_state)
        return _get_state_message(new_state)

    # Default: echo help or current message again
    help_hint = "Type 'menu' to return to start."
    message = _get_state_message(current_state)
    if message:
        return f"{message}\n\n{help_hint}"
    return help_hint
