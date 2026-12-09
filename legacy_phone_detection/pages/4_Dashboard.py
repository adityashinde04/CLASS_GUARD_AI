import streamlit as st
import pandas as pd

from src.db import get_database
from src.report import export_pdf


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Detection Dashboard",
    page_icon="📊",
    layout="wide",
)


# ==========================================
# HEADER
# ==========================================

st.title("📊 Detection Dashboard")

st.write(
    "Monitor phone detection activity, "
    "view detection history and export reports."
)

st.divider()


# ==========================================
# LOAD HISTORY
# ==========================================

try:
    records = get_database().get_history()
except Exception as error:
    st.error(f"Could not load detection history: {error}")
    st.stop()

df = pd.DataFrame(records)


# ==========================================
# EMPTY DATABASE
# ==========================================

if df.empty:

    st.info(
        "No detection history found yet. "
        "Run image, video or live detection to start collecting records."
    )

    st.metric("Total Detection Sessions", 0)
    st.metric("Total Phones Detected", 0)

    st.divider()

    st.subheader("Detection History")

    st.write("Your detection records will appear here.")

    st.stop()


# ==========================================
# DATA CLEANING
# ==========================================

df["total_detections"] = (
    pd.to_numeric(df["total_detections"], errors="coerce")
    .fillna(0)
    .astype(int)
)

df["avg_confidence"] = (
    pd.to_numeric(df["avg_confidence"], errors="coerce")
    .fillna(0)
    .clip(0, 1)
)

df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")


# ==========================================
# FILTERS
# ==========================================

st.sidebar.header("🔎 Dashboard Filters")

source_options = ["All"] + sorted(
    df["source_type"].dropna().unique().tolist()
)

selected_source = st.sidebar.selectbox(
    "Detection Type",
    source_options,
)

if selected_source != "All":
    filtered_df = df[df["source_type"] == selected_source].copy()
else:
    filtered_df = df.copy()

if filtered_df.empty:
    st.warning("No records found for this filter.")
    st.stop()


# ==========================================
# KEY STATISTICS
# ==========================================

st.header("Overview")

total_sessions = len(filtered_df)
total_detections = int(filtered_df["total_detections"].sum())
average_confidence = filtered_df["avg_confidence"].mean() * 100

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Sessions", total_sessions)

with col2:
    st.metric("Total Detections", total_detections)

with col3:
    st.metric("Average Confidence", f"{average_confidence:.2f}%")


# ==========================================
# DETECTION CHARTS
# ==========================================

st.divider()

st.header("📈 Detection Analytics")

chart1, chart2 = st.columns(2)

with chart1:

    st.subheader("Detections by Type")

    type_data = (
        filtered_df.groupby("source_type")["total_detections"]
        .sum()
        .sort_values(ascending=False)
    )

    st.bar_chart(type_data)

with chart2:

    st.subheader("Detection Sessions by Type")

    session_data = filtered_df["source_type"].value_counts()

    st.bar_chart(session_data)


# ==========================================
# DAILY DETECTION HISTORY
# ==========================================

st.divider()

st.subheader("Daily Detection Activity")

daily_df = filtered_df.dropna(subset=["created_at"]).copy()

if not daily_df.empty:

    daily_df["Date"] = daily_df["created_at"].dt.strftime("%Y-%m-%d")

    daily_data = (
        daily_df.groupby("Date")["total_detections"]
        .sum()
        .sort_index()
    )

    st.line_chart(daily_data)

else:

    st.info("No valid dates available for the chart.")


# ==========================================
# DETECTION HISTORY TABLE
# ==========================================

st.divider()

st.header("📋 Detection History")

display_df = filtered_df[
    [
        "id",
        "created_at",
        "source_type",
        "source_name",
        "total_detections",
        "avg_confidence",
    ]
].copy()

display_df["avg_confidence"] = (
    display_df["avg_confidence"] * 100
).round(2).astype(str) + "%"

display_df["created_at"] = display_df["created_at"].astype(str)

display_df = display_df.rename(
    columns={
        "id": "ID",
        "created_at": "Date & Time",
        "source_type": "Detection Type",
        "source_name": "Source",
        "total_detections": "Detections",
        "avg_confidence": "Average Confidence",
    }
)

st.dataframe(
    display_df,
    width="stretch",
    hide_index=True,
)


# ==========================================
# REPORT EXPORT
# ==========================================

st.divider()

st.header("📥 Export Reports")

report_records = filtered_df.to_dict("records")

csv_records = [
    {
        **record,
        "created_at": (
            record["created_at"].isoformat(timespec="seconds")
            if pd.notna(record["created_at"])
            else ""
        ),
        "avg_confidence": round(record["avg_confidence"] * 100, 2),
    }
    for record in report_records
]

csv_data = pd.DataFrame(csv_records).to_csv(index=False).encode("utf-8")

try:
    pdf_data = export_pdf(report_records)
except Exception as error:
    pdf_data = None
    st.warning(f"PDF report could not be generated: {error}")

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        label="⬇️ Download CSV Report",
        data=csv_data,
        file_name="phone_detection_report.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )

with col2:

    if pdf_data is not None:

        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_data,
            file_name="phone_detection_report.pdf",
            mime="application/pdf",
            width="stretch",
        )

    if st.button("🔄 Refresh Dashboard", width="stretch"):
        st.rerun()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Based Phone Detection System | "
    "Detection Analytics & Reports"
)
