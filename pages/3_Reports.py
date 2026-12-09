"""Session reports and CSV exports."""

import sys
from pathlib import Path

# Allow `streamlit run pages/3_Reports.py` as well as the main app.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from config import ALERT, DROWSY, UNCERTAIN
from src.analytics import (
    drowsy_timeline,
    objects_frame,
    observations_frame,
    sessions_frame,
    to_csv_bytes,
)
from src.database import ClassroomDatabase


st.set_page_config(
    page_title="Reports | Classroom Drowsiness",
    page_icon="🧾",
    layout="wide",
)


st.title("🧾 Reports")
st.write(
    "Session-level summaries and CSV exports. Nothing here contains images or "
    "biometric data: only timestamps, temporary track IDs, EAR values and states."
)

database = ClassroomDatabase()
sessions = sessions_frame(database)

if sessions.empty:
    st.info("No sessions yet. Start monitoring to create one.")
    st.stop()

labels = [
    f"#{int(row['id'])} · {row['started_at']} · {row.get('camera_source') or 'camera'}"
    for _, row in sessions.iterrows()
]

with st.sidebar:
    st.header("Report")
    selection = st.selectbox("Session", labels)
    st.caption(
        "A drowsy observation is one sampled moment where the state machine "
        "held DROWSY. It is a signal for a human to review, not a penalty."
    )

session_id = int(selection.split("·")[0].strip().lstrip("#"))
session = sessions[sessions["id"] == session_id].iloc[0]
observations = observations_frame(database, session_id=session_id)

st.subheader(f"Session #{session_id}")

left, right = st.columns(2)

with left:
    st.write(f"**Started:** {session['started_at']}")
    st.write(f"**Ended:** {session['ended_at'] or 'still running'}")
    st.write(f"**Camera:** {session.get('camera_source') or '-'}")

with right:
    st.write(f"**Frames processed:** {int(session.get('frames_processed') or 0)}")
    st.write(f"**Average FPS:** {float(session.get('fps') or 0):.1f}")
    st.write(
        f"**Model / Mirage:** {session.get('model_status') or '-'} / "
        f"{session.get('mirage_status') or '-'}"
    )

if observations.empty:
    st.warning("This session has no stored observations.")
    st.stop()

drowsy = drowsy_timeline(observations)
objects = objects_frame(database, session_id=session_id)
phones = objects[objects["source"] == "phone"] if not objects.empty else objects

metrics = st.columns(5)
metrics[0].metric("Observations", len(observations))
metrics[1].metric(ALERT.title(), int((observations["state"] == ALERT).sum()))
metrics[2].metric(DROWSY.title(), len(drowsy))
metrics[3].metric(UNCERTAIN.title(), int((observations["state"] == UNCERTAIN).sum()))
metrics[4].metric("Phone boxes", 0 if phones.empty else len(phones))

st.divider()
st.subheader("Drowsy events")

if drowsy.empty:
    st.success("No drowsy observations in this session.")
else:
    events = drowsy.copy()
    events["observed_at"] = events["observed_at"].astype(str)

    st.dataframe(
        events[
            [
                "observed_at",
                "track_id",
                "ear_left",
                "ear_right",
                "closure_seconds",
                "drowsiness_score",
                "faces_visible",
            ]
        ].rename(
            columns={
                "observed_at": "Time",
                "track_id": "Student",
                "ear_left": "EAR left",
                "ear_right": "EAR right",
                "closure_seconds": "Closure (s)",
                "drowsiness_score": "Score",
                "faces_visible": "Faces visible",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Track IDs are temporary. Two different observations with the same ID "
        "in one session are the same tracked face, not an identified student."
    )

st.divider()
st.subheader("Phone detections")

if phones.empty:
    st.success("No phone detections stored for this session.")
else:
    events = phones.copy()
    events["observed_at"] = events["observed_at"].astype(str)

    st.dataframe(
        events[["observed_at", "label", "score", "x1", "y1", "x2", "y2"]].rename(
            columns={
                "observed_at": "Time",
                "label": "Object",
                "score": "Confidence",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Rows are sampled boxes from the local phone model, not per-frame "
        "counts. Boxes are in pixel coordinates of the analysed frame."
    )

st.divider()
st.subheader("Exports")

all_observations = observations_frame(database)

export_left, export_right = st.columns(2)

with export_left:
    st.download_button(
        "⬇️ Download this session's observations (CSV)",
        data=to_csv_bytes(observations),
        file_name=f"classroom_session_{session_id}_observations.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )

with export_right:
    st.download_button(
        "⬇️ Download all sessions (CSV)",
        data=to_csv_bytes(sessions),
        file_name="classroom_sessions.csv",
        mime="text/csv",
        width="stretch",
    )

if not objects.empty:
    st.download_button(
        "⬇️ Download this session's detected objects (CSV)",
        data=to_csv_bytes(objects),
        file_name=f"classroom_session_{session_id}_objects.csv",
        mime="text/csv",
        width="stretch",
    )

with st.expander("All observations for this session"):
    full = observations.copy()
    full["observed_at"] = full["observed_at"].astype(str)
    st.dataframe(full, width="stretch", hide_index=True)

st.divider()
st.caption(
    "Drowsiness estimates are not definitive evidence. Review flagged moments "
    "with the students involved and follow your institution's policy."
)
