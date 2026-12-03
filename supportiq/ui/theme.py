"""'Calm Intelligence' visual theme: colours and a small amount of CSS."""
from __future__ import annotations

import streamlit as st

COLORS = {
    "background": "#F4F7F7",
    "card": "#FFFFFF",
    "sidebar": "#EAF1F0",
    "teal": "#0F8B8D",
    "violet": "#7C6CE7",
    "coral": "#F28C75",
    "amber": "#E7B95C",
    "text": "#30383A",
    "muted": "#5F6A6D",        # darkened from #778184 for 5.2:1 contrast on the background
    "teal_text": "#0B7A7C",    # teal for text/controls (5.1:1 with white)
    "border": "#E3EAEA",
}

_CSS = f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
h1, h2, h3 {{ color: {COLORS['text']}; letter-spacing: -0.01em; }}
section[data-testid="stSidebar"] {{ background-color: {COLORS['sidebar']}; }}

.siq-card {{
  background: {COLORS['card']}; border: 1px solid {COLORS['border']};
  border-radius: 14px; padding: 18px 20px; margin-bottom: 12px;
  box-shadow: 0 1px 3px rgba(48,56,58,0.06);
}}
.siq-card h4 {{ margin: 0 0 6px 0; font-size: 1.02rem; color: {COLORS['text']}; }}
.siq-card p {{ margin: 0; color: {COLORS['muted']}; font-size: 0.93rem; line-height: 1.45; }}
.siq-muted {{ color: {COLORS['muted']}; font-size: 0.95rem; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {COLORS['muted']}; }}
.siq-step-row {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 4px 0 12px; }}
.siq-pill {{ border: 1px solid {COLORS['border']}; background: {COLORS['card']}; border-radius: 999px;
  padding: 4px 12px; font-size: 0.88rem; color: {COLORS['text']}; }}
.siq-pill.done {{ border-color: #BFE3E3; background: #E3F3F3; color: #0B6668; }}
.siq-pill.now {{ border-color: {COLORS['teal_text']}; font-weight: 600; }}

.siq-badge {{
  display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
  font-weight: 600; border: 1px solid transparent; margin-right: 6px;
}}
.siq-badge.ml        {{ background: #E3F3F3; color: #0B6668; border-color: #BFE3E3; }}
.siq-badge.rule      {{ background: #FBF1DC; color: #7A5A12; border-color: #F1DDAE; }}
.siq-badge.stat      {{ background: #EEF1F2; color: #4C5558; border-color: #DCE2E3; }}
.siq-badge.ai        {{ background: #EEEBFC; color: #4B3DB8; border-color: #D8D2F7; }}
.siq-badge.template  {{ background: #FBF1DC; color: #7A5A12; border-color: #F1DDAE; }}
.siq-badge.synthetic {{ background: #FDEBE6; color: #9A3B24; border-color: #F7CFC4; }}

.siq-flow {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 6px 0 4px; }}
.siq-step {{
  background: {COLORS['card']}; border: 1px solid {COLORS['border']}; border-radius: 10px;
  padding: 8px 12px; font-size: 0.9rem; color: {COLORS['text']};
}}
.siq-arrow {{ color: {COLORS['muted']}; }}
</style>
"""


def apply() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
