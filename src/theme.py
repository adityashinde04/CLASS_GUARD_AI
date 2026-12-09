
import json
import streamlit as st
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

TOKENS_PATH = BASE_DIR / "theme" / "tokens.json"
BRAND_PATH = BASE_DIR / "theme" / "brand.json"


DEFAULT_TOKENS = {
    "light": {
        "background": "#FFFFFF",
        "surface": "#F5F7FA",
        "text": "#172033",
        "primary": "#2563EB",
        "border": "#E2E8F0"
    },
    "dark": {
        "background": "#0E1117",
        "surface": "#1B2230",
        "text": "#F8FAFC",
        "primary": "#60A5FA",
        "border": "#334155"
    }
}


def load_json(path, default):
    """Read a JSON file safely."""

    if not path.exists():
        return default

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return default


def load_theme(mode="dark"):

    tokens = load_json(TOKENS_PATH, DEFAULT_TOKENS)
    brand = load_json(BRAND_PATH, {})

    selected = tokens.get(mode, DEFAULT_TOKENS["dark"])

    return {
        **selected,
        **brand
    }


def inject_theme(mode="dark"):

    theme = load_theme(mode)

    background = theme.get("background", "#0E1117")
    surface = theme.get("surface", "#1B2230")
    text = theme.get("text", "#F8FAFC")
    primary = theme.get("primary", "#60A5FA")
    border = theme.get("border", "#334155")

    css = f"""
    <style>

    .stApp {{
        background-color: {background};
        color: {text};
    }}

    [data-testid="stSidebar"] {{
        background-color: {surface};
    }}

    h1, h2, h3, h4, p, label {{
        color: {text};
    }}

    .stButton > button {{
        background-color: {primary};
        color: white;
        border-radius: 10px;
        border: none;
        padding: 8px 18px;
        font-weight: 600;
    }}

    .stButton > button:hover {{
        opacity: 0.85;
        border: 1px solid {border};
    }}

    [data-testid="stMetric"] {{
        background-color: {surface};
        padding: 15px;
        border: 1px solid {border};
        border-radius: 12px;
    }}

    </style>
    """

    st.markdown(css, unsafe_allow_html=True)
