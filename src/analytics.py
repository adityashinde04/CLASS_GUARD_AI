"""Pandas/Plotly analytics and CSV exports for the monitoring history."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go

from config import ALERT, DROWSY, STATE_COLORS, UNCERTAIN
from src.database import ClassroomDatabase
from src.detections import PHONE_SOURCE


STATE_ORDER = (ALERT, DROWSY, UNCERTAIN)

SOURCE_COLORS = {PHONE_SOURCE: "#ef4444", "mirage": "#0ea5e9"}


def sessions_frame(database: ClassroomDatabase) -> pd.DataFrame:
    frame = pd.DataFrame(database.get_sessions(limit=None))

    if frame.empty:
        return frame

    for column in ("started_at", "ended_at"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")

    return frame


def observations_frame(
    database: ClassroomDatabase,
    session_id: Optional[int] = None,
) -> pd.DataFrame:
    frame = pd.DataFrame(database.get_observations(session_id=session_id))

    if frame.empty:
        return frame

    frame["observed_at"] = pd.to_datetime(frame["observed_at"], errors="coerce")

    for column in ("ear_left", "ear_right", "ear", "closure_seconds", "drowsiness_score"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame


def objects_frame(
    database: ClassroomDatabase,
    session_id: Optional[int] = None,
) -> pd.DataFrame:
    frame = pd.DataFrame(database.get_objects(session_id=session_id))

    if frame.empty:
        return frame

    frame["observed_at"] = pd.to_datetime(frame["observed_at"], errors="coerce")
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")

    return frame


def phone_events_frame(
    database: ClassroomDatabase,
    session_id: Optional[int] = None,
) -> pd.DataFrame:
    frame = objects_frame(database, session_id=session_id)

    if frame.empty:
        return frame

    return frame[frame["source"] == PHONE_SOURCE]


def object_counts_figure(objects: pd.DataFrame, top: int = 12) -> go.Figure:
    figure = go.Figure()

    if objects.empty:
        figure.update_layout(
            title="Objects detected",
            height=320,
            annotations=[
                dict(
                    text="No object detections logged yet",
                    showarrow=False,
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                )
            ],
        )
        return figure

    counts = (
        objects.groupby(["label", "source"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(top)
    )

    figure.add_trace(
        go.Bar(
            x=counts["label"] + " (" + counts["source"] + ")",
            y=counts["count"],
            marker_color=[SOURCE_COLORS.get(source, "#64748b") for source in counts["source"]],
            text=counts["count"],
            textposition="auto",
        )
    )

    figure.update_layout(
        title="Objects detected (count of stored boxes)",
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Boxes logged",
    )

    return figure


def overview(database: ClassroomDatabase) -> dict:
    sessions = sessions_frame(database)
    observations = observations_frame(database)
    objects = objects_frame(database)
    phones = (
        objects[objects["source"] == PHONE_SOURCE] if not objects.empty else objects
    )

    if observations.empty:
        totals = {state: 0 for state in STATE_ORDER}
    else:
        totals = observations["state"].value_counts().to_dict()

    return {
        "sessions": 0 if sessions.empty else len(sessions),
        "observations": 0 if observations.empty else len(observations),
        ALERT: int(totals.get(ALERT, 0)),
        DROWSY: int(totals.get(DROWSY, 0)),
        UNCERTAIN: int(totals.get(UNCERTAIN, 0)),
        "students_tracked": (
            0 if observations.empty else int(observations["track_id"].nunique())
        ),
        "last_session": (
            None
            if sessions.empty
            else sessions.iloc[0].get("started_at")
        ),
        "phone_events": 0 if phones.empty else len(phones),
        "objects_logged": 0 if objects.empty else len(objects),
    }


def state_distribution_figure(observations: pd.DataFrame) -> go.Figure:
    counts = (
        observations["state"].value_counts().reindex(STATE_ORDER).fillna(0)
        if not observations.empty
        else pd.Series({state: 0 for state in STATE_ORDER})
    )

    figure = go.Figure(
        go.Bar(
            x=list(STATE_ORDER),
            y=[int(value) for value in counts.values],
            marker_color=[STATE_COLORS[state] for state in STATE_ORDER],
            text=[int(value) for value in counts.values],
            textposition="auto",
        )
    )

    figure.update_layout(
        title="Observations by state",
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Observations",
    )

    return figure


def timeline_figure(observations: pd.DataFrame, frequency: str = "1min") -> go.Figure:
    figure = go.Figure()

    if observations.empty or observations["observed_at"].isna().all():
        figure.update_layout(
            title="Drowsiness over time",
            height=340,
            annotations=[
                dict(
                    text="No observations yet",
                    showarrow=False,
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                )
            ],
        )
        return figure

    frame = observations.dropna(subset=["observed_at"]).set_index("observed_at")

    for state in STATE_ORDER:
        series = (
            frame[frame["state"] == state]
            .resample(frequency)
            .size()
            .reindex(frame.resample(frequency).size().index, fill_value=0)
        )

        figure.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=state,
                line=dict(color=STATE_COLORS[state], width=2),
                stackgroup="one",
            )
        )

    figure.update_layout(
        title="Observations over time",
        height=340,
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Observations",
        legend=dict(orientation="h"),
    )

    return figure


def sessions_figure(sessions: pd.DataFrame) -> go.Figure:
    figure = go.Figure()

    if sessions.empty:
        figure.update_layout(title="Sessions", height=320)
        return figure

    ordered = sessions.sort_values("id")

    for state, column in (
        (ALERT, "alert_observations"),
        (DROWSY, "drowsy_observations"),
        (UNCERTAIN, "uncertain_observations"),
    ):
        figure.add_trace(
            go.Bar(
                x=[f"#{int(value)}" for value in ordered["id"]],
                y=ordered[column].fillna(0).astype(int),
                name=state,
                marker_color=STATE_COLORS[state],
            )
        )

    figure.update_layout(
        title="Per-session observations",
        barmode="stack",
        height=320,
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis_title="Observations",
        legend=dict(orientation="h"),
    )

    return figure


def drowsy_timeline(observations: pd.DataFrame) -> pd.DataFrame:
    """Drowsy observations ordered in time, for the reports page."""

    if observations.empty:
        return observations

    return observations[observations["state"] == DROWSY].sort_values("observed_at")


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")
