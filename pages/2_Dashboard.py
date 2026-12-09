"""Session dashboard with state analytics."""

import sys
from pathlib import Path

# Allow `streamlit run pages/2_Dashboard.py` as well as the main app.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from config import ALERT, DROWSY, UNCERTAIN
from src.analytics import (
    object_counts_figure,
    objects_frame,
    observations_frame,
    overview,
    sessions_frame,
    sessions_figure,
    state_distribution_figure,
    timeline_figure,
)
from src.database import ClassroomDatabase


st.set_page_config(
    page_title="Dashboard | Classroom Drowsiness",
    page_icon="📊",
    layout="wide",
)


st.title("📊 Dashboard")
st.write(
    "Observation history stored in SQLite. Counts come from the live session "
    "writes, not from re-running the model."
)

database = ClassroomDatabase()
stats = overview(database)

top = st.columns(5)
top[0].metric("Sessions", stats["sessions"])
top[1].metric("Observations", stats["observations"])
top[2].metric("Alert", stats[ALERT])
top[3].metric("Drowsy", stats[DROWSY])
top[4].metric("Uncertain", stats[UNCERTAIN])

objects = objects_frame(database)
phones = objects[objects["source"] == "phone"] if not objects.empty else objects

object_row = st.columns(3)
object_row[0].metric("Phone detections", stats["phone_events"])
object_row[1].metric("Objects logged", stats["objects_logged"])
object_row[2].metric(
    "Phone sessions",
    0 if phones.empty else int(phones["session_id"].nunique()),
)

sessions = sessions_frame(database)
observations = observations_frame(database)

st.divider()

if observations.empty:
    st.info(
        "No observations yet. Start a session on the Live Monitoring page: every "
        "tracked face writes a throttled observation while monitoring runs."
    )
else:
    with st.sidebar:
        st.header("Filter")

        choices = ["All sessions"] + [
            f"#{int(row['id'])} · {row['started_at']}"
            for _, row in sessions.iterrows()
        ]

        selection = st.selectbox("Session", choices)
        frequency = st.selectbox("Chart resolution", ["1min", "5min", "15min"], index=1)

    selected_id = None

    if selection == "All sessions":
        filtered = observations
    else:
        selected_id = int(selection.split("·")[0].strip().lstrip("#"))
        filtered = observations[observations["session_id"] == selected_id]

    filtered_objects = (
        objects
        if selected_id is None
        else objects[objects["session_id"] == selected_id]
    )

    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.plotly_chart(
            state_distribution_figure(filtered), use_container_width=True
        )

    with chart_right:
        st.plotly_chart(timeline_figure(filtered, frequency), use_container_width=True)

    st.plotly_chart(sessions_figure(sessions), use_container_width=True)

    st.divider()
    st.subheader("Phones and objects")

    if filtered_objects.empty:
        st.info(
            "No object detections in this selection. Start monitoring with the "
            "phone model and Mirage enabled to record them."
        )
    else:
        st.plotly_chart(object_counts_figure(filtered_objects), use_container_width=True)

        recent = filtered_objects.head(200).copy()
        recent["observed_at"] = recent["observed_at"].astype(str)

        st.dataframe(
            recent[
                ["session_id", "observed_at", "source", "label", "score"]
            ].rename(
                columns={
                    "session_id": "Session",
                    "observed_at": "Time",
                    "source": "Detector",
                    "label": "Object",
                    "score": "Score",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader("Sessions")

    if not sessions.empty:
        display = sessions.copy()

        if "started_at" in display:
            display["started_at"] = display["started_at"].astype(str)

        if "ended_at" in display:
            display["ended_at"] = display["ended_at"].astype(str)

        columns = [
            column
            for column in (
                "id",
                "started_at",
                "ended_at",
                "camera_source",
                "frames_processed",
                "fps",
                "total_observations",
                "alert_observations",
                "drowsy_observations",
                "uncertain_observations",
                "model_status",
                "mirage_status",
            )
            if column in display.columns
        ]

        st.dataframe(
            display[columns].rename(
                columns={
                    "id": "ID",
                    "started_at": "Started",
                    "ended_at": "Ended",
                    "camera_source": "Camera",
                    "frames_processed": "Frames",
                    "fps": "FPS",
                    "total_observations": "Observations",
                    "alert_observations": ALERT.title(),
                    "drowsy_observations": DROWSY.title(),
                    "uncertain_observations": UNCERTAIN.title(),
                    "model_status": "Model",
                    "mirage_status": "Mirage",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader("Recent observations")

    recent = filtered.head(200).copy()

    if not recent.empty:
        recent["observed_at"] = recent["observed_at"].astype(str)

        st.dataframe(
            recent[
                [
                    "session_id",
                    "observed_at",
                    "track_id",
                    "state",
                    "ear_left",
                    "ear_right",
                    "closure_seconds",
                    "drowsiness_score",
                ]
            ].rename(
                columns={
                    "session_id": "Session",
                    "observed_at": "Time",
                    "track_id": "Student",
                    "state": "State",
                    "ear_left": "EAR left",
                    "ear_right": "EAR right",
                    "closure_seconds": "Closure (s)",
                    "drowsiness_score": "Score",
                }
            ),
            width="stretch",
            hide_index=True,
        )

st.divider()
st.caption(
    "Counts include ALERT, DROWSY and UNCERTAIN observations only. Frames with "
    "no face are not written per frame."
)
