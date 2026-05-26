\
from __future__ import annotations

import math
from typing import Iterable, List

import numpy as np
import streamlit as st


def inject_css() -> None:
    """
    Lightweight "2026-ish" styling:
    - subtle gradients
    - glassmorphism panels
    - nicer buttons + metrics
    """
    css = """
    <style>
      /* App background */
      .stApp {
        background:
          radial-gradient(1200px 600px at 10% 10%, rgba(96,165,250,0.16), transparent 55%),
          radial-gradient(900px 500px at 90% 20%, rgba(167,139,250,0.14), transparent 55%),
          radial-gradient(900px 500px at 60% 90%, rgba(52,211,153,0.10), transparent 55%),
          linear-gradient(180deg, rgba(15,23,42,0.92), rgba(2,6,23,0.92));
      }

      /* Header: remove hard border, keep clean */
      header[data-testid="stHeader"] {
        background: rgba(2,6,23,0.25);
        border-bottom: 1px solid rgba(148,163,184,0.12);
        backdrop-filter: blur(10px);
      }

      /* Sidebar: glass panel */
      section[data-testid="stSidebar"] {
        background: rgba(2,6,23,0.55);
        border-right: 1px solid rgba(148,163,184,0.14);
        backdrop-filter: blur(12px);
      }

      /* Main container padding */
      .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
      }

      /* Buttons */
      .stButton > button {
        border-radius: 14px !important;
        border: 1px solid rgba(148,163,184,0.22) !important;
        background: rgba(15,23,42,0.55) !important;
        box-shadow: 0 10px 26px rgba(0,0,0,0.22);
        transition: transform 120ms ease, box-shadow 120ms ease;
      }
      .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 18px 42px rgba(0,0,0,0.28);
      }

      /* Tabs */
      button[data-baseweb="tab"] {
        border-radius: 12px 12px 0 0 !important;
      }

      /* Dataframe container */
      div[data-testid="stDataFrame"] {
        border: 1px solid rgba(148,163,184,0.14);
        border-radius: 16px;
        overflow: hidden;
      }

      /* Metric cards */
      div[data-testid="stMetric"] {
        background: rgba(15,23,42,0.50);
        border: 1px solid rgba(148,163,184,0.14);
        border-radius: 16px;
        padding: 14px 14px 8px 14px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.22);
      }

      /* Hero */
      .cs-hero {
        padding: 22px 22px 18px 22px;
        border-radius: 22px;
        border: 1px solid rgba(148,163,184,0.16);
        background: rgba(15,23,42,0.50);
        box-shadow: 0 18px 50px rgba(0,0,0,0.28);
        margin-bottom: 1.0rem;
      }
      .cs-title {
        font-size: 42px;
        font-weight: 800;
        line-height: 1.05;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #34d399);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
        margin: 0;
        padding: 0;
      }
      .cs-subtitle {
        margin-top: 8px;
        color: rgba(226,232,240,0.86);
        font-size: 15.5px;
        line-height: 1.45;
        max-width: 74ch;
      }
      .cs-badge {
        display: inline-block;
        margin-top: 14px;
        padding: 6px 10px;
        border-radius: 999px;
        border: 1px solid rgba(148,163,184,0.22);
        background: rgba(2,6,23,0.35);
        color: rgba(226,232,240,0.90);
        font-size: 12px;
      }

      /* Footer */
      .cs-footer {
        margin-top: 2.0rem;
        padding: 14px 18px;
        border-radius: 18px;
        border: 1px solid rgba(148,163,184,0.14);
        background: rgba(15,23,42,0.40);
        color: rgba(226,232,240,0.75);
        font-size: 12.5px;
      }

      /* Chips */
      .cs-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 10px 12px;
        border-radius: 999px;
        border: 1px solid rgba(148,163,184,0.18);
        background: rgba(2,6,23,0.35);
        color: rgba(226,232,240,0.92);
        font-weight: 650;
        letter-spacing: 0.01em;
      }
      .cs-dot {
        width: 10px;
        height: 10px;
        border-radius: 999px;
        display: inline-block;
      }

      /* Make sidebar text slightly softer */
      section[data-testid="stSidebar"] * {
        color: rgba(226,232,240,0.88);
      }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, badge_text: str = "") -> None:
    badge_html = f'<div class="cs-badge">{badge_text}</div>' if badge_text else ""
    html = f"""
    <div class="cs-hero">
      <div class="cs-title">{title}</div>
      <div class="cs-subtitle">{subtitle}</div>
      {badge_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def risk_chip(prob: float, threshold: float) -> str:
    """
    Returns an HTML chip describing risk tier + decision threshold.
    """
    p = float(prob)
    t = float(threshold)

    if p >= max(t, 0.60):
        label = "High risk"
        dot = "rgba(248,113,113,0.95)"  # red-ish
    elif p >= t:
        label = "At risk"
        dot = "rgba(251,191,36,0.95)"  # amber-ish
    else:
        label = "Low risk"
        dot = "rgba(52,211,153,0.95)"  # green-ish

    return f"""
    <div class="cs-chip">
      <span class="cs-dot" style="background:{dot}; box-shadow: 0 0 18px {dot};"></span>
      <span>{label}</span>
      <span style="opacity:0.75; font-weight:600;">• p={p:.3f} • thr={t:.2f}</span>
    </div>
    """


def sparkline(values: List[float], width: int = 140, height: int = 30) -> str:
    """
    Tiny inline SVG sparkline. Returns HTML string.
    """
    if not values:
        return ""

    vals = np.array(values, dtype=float)
    # Avoid all-equal edge case
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if math.isclose(vmin, vmax):
        vmax = vmin + 1.0

    # Normalize to [0, 1]
    norm = (vals - vmin) / (vmax - vmin)
    # Build points
    xs = np.linspace(0, width, num=len(norm))
    ys = (1.0 - norm) * (height - 4) + 2
    pts = " ".join([f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)])

    # Gradient stroke
    return f"""
    <div style="margin: 8px 0 14px 0;">
      <svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" fill="none" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="csGrad" x1="0" y1="0" x2="{width}" y2="0" gradientUnits="userSpaceOnUse">
            <stop stop-color="#60a5fa"/>
            <stop offset="0.5" stop-color="#a78bfa"/>
            <stop offset="1" stop-color="#34d399"/>
          </linearGradient>
        </defs>
        <polyline points="{pts}" stroke="url(#csGrad)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.95"/>
      </svg>
    </div>
    """


def render_footer() -> None:
    st.markdown(
        """
        <div class="cs-footer">
          <b>ChurnSense</b> • Streamlit app template for Telco churn prediction.
          <span style="opacity:0.8;">Artifacts: <code>best_churn_model.joblib</code>, <code>metrics.json</code>, optional importance & drivers.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
