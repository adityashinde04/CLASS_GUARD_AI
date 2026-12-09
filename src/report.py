
import csv
import io
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet


def export_csv(records):
    """Generate CSV data from detection records."""

    if not records:
        raise ValueError("No detection records available.")

    output = io.StringIO()

    fieldnames = list(records[0].keys())

    writer = csv.DictWriter(
        output,
        fieldnames=fieldnames,
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(records)

    return output.getvalue().encode("utf-8")


def export_pdf(records, title="Phone Detection Report"):
    """Generate a PDF report from detection records."""

    if not records:
        raise ValueError("No detection records available.")

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=30,
        leftMargin=30,
        topMargin=35,
        bottomMargin=35
    )

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(title, styles["Title"])
    )

    elements.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    total_sessions = len(records)

    total_detections = sum(
        int(record.get("total_detections", 0) or 0)
        for record in records
    )

    elements.append(
        Paragraph(
            f"Total Sessions: {total_sessions}",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f"Total Phone Detections: {total_detections}",
            styles["Heading2"]
        )
    )

    elements.append(Spacer(1, 15))

    columns = [
        "ID",
        "Date",
        "Type",
        "Source",
        "Detections",
        "Confidence"
    ]

    table_data = [columns]

    for record in records:

        confidence = float(
            record.get("avg_confidence", 0) or 0
        ) * 100

        created_at = str(record.get("created_at", ""))

        table_data.append([
            str(record.get("id", "")),
            created_at[:16],
            str(record.get("source_type", "")),
            str(record.get("source_name", ""))[:22],
            str(record.get("total_detections", 0)),
            f"{confidence:.1f}%"
        ])

    table = Table(
        table_data,
        repeatRows=1,
        colWidths=[30, 85, 55, 130, 55, 65]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B64")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white,
            colors.HexColor("#EEF2F7")
        ]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7)
    ]))

    elements.append(table)

    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()
