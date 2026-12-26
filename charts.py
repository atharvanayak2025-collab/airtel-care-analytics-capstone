"""Matplotlib chart factory functions for Part C (figures are returned, never saved)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets: pd.DataFrame) -> plt.Figure:
    """Return a bar chart of mean closed-ticket resolution hours by metro."""
    closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"], errors="raise")
    summary = (
        closed.loc[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary.index, summary.values)
    ax.set_title("1. Mean Ticket Resolution Time by Metro City")
    ax.set_xlabel("Metro city")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets: pd.DataFrame) -> plt.Figure:
    """Return a histogram showing the distribution of closed-ticket resolution time."""
    values = pd.to_numeric(
        tickets.loc[tickets["resolution_hours"].notna(), "resolution_hours"],
        errors="raise",
    ).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=20)
    ax.set_title("2. Distribution of Ticket Resolution Hours")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of closed tickets")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features: pd.DataFrame) -> plt.Figure:
    """Return a correlation heatmap for numeric subscriber-feature columns."""
    numeric = features.select_dtypes(include=[np.number, "bool"])
    if numeric.shape[1] < 2:
        raise ValueError("At least two numeric feature columns are required")
    corr = numeric.corr()
    width = max(9, min(16, 0.65 * len(corr.columns)))
    fig, ax = plt.subplots(figsize=(width, width * 0.8))
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=75, ha="right")
    ax.set_yticklabels(corr.index)
    ax.set_title("3. Correlation Matrix of Subscriber Features")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    return fig
