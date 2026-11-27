
import os
import re
import sqlite3
from pathlib import Path
from datetime import datetime
from xml.sax.saxutils import escape

import gradio as gr
import pandas as pd
import numpy as np
import joblib

from dotenv import load_dotenv
from google import genai

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ============================================
# CONFIGURATION
# ============================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "liver_cancer.db"
CSV_PATH = BASE_DIR / "clinical_data.csv"
MODEL_PATH = BASE_DIR / "smote_bclc_model.pkl"
TEST_RESULTS_PATH = BASE_DIR / "smote_test_results.csv"
TEST_PATIENTS_PATH = BASE_DIR / "test_patients.csv"

OLD_TABLE = "clinical_patients"
NEW_TABLE = "new_patients"
ID_FIELD = "anonymized_patient_id"

FEATURES = [
    "tumor_size_cm",
    "afp_ng_ml",
    "albumin_g_dl",
    "bilirubin_total_mg_dl",
    "portal_vein_thrombosis",
]

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

# ============================================
# DATABASE CONNECTION
# ============================================

def connect():
    return sqlite3.connect(DB_PATH)


def initialize_database():

    if not DB_PATH.exists():

        if not CSV_PATH.exists():
            raise FileNotFoundError(
                "Database and clinical_data.csv not found."
            )

        df = pd.read_csv(CSV_PATH)

        with connect() as conn:
            df.to_sql(
                OLD_TABLE,
                conn,
                if_exists="fail",
                index=False,
            )

    with connect() as conn:

        exists = conn.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type='table' AND name=?
            """,
            (OLD_TABLE,)
        ).fetchone()

        if not exists:
            raise RuntimeError(
                "clinical_patients table not found."
            )

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {NEW_TABLE}
            AS SELECT * FROM {OLD_TABLE} WHERE 0
            """
        )

        conn.execute(
            f"""
            CREATE UNIQUE INDEX IF NOT EXISTS
            idx_new_patients_id
            ON {NEW_TABLE} ({ID_FIELD})
            """
        )

    print("Database connected successfully.")


def get_patient_ids(table):

    if table not in (OLD_TABLE, NEW_TABLE):
        raise ValueError("Invalid patient table")

    with connect() as conn:

        rows = conn.execute(
            f"""
            SELECT DISTINCT {ID_FIELD}
            FROM {table}
            WHERE {ID_FIELD} IS NOT NULL
            ORDER BY {ID_FIELD}
            """
        ).fetchall()

    return [str(row[0]) for row in rows]


def get_patient(patient_id, table):

    if table not in (OLD_TABLE, NEW_TABLE):
        raise ValueError("Invalid patient table")

    if not patient_id:
        raise gr.Error("Please select a patient ID.")

    with connect() as conn:

        conn.row_factory = sqlite3.Row

        row = conn.execute(
            f"""
            SELECT * FROM {table}
            WHERE {ID_FIELD}=?
            LIMIT 1
            """,
            (patient_id,)
        ).fetchone()

    if row is None:
        raise gr.Error("Patient not found.")

    return dict(row)


# ============================================
# HELPER FUNCTIONS
# ============================================

def display_value(value):

    if value is None:
        return "Not recorded"

    try:
        if pd.isna(value):
            return "Not recorded"
    except (ValueError, TypeError):
        pass

    if str(value).strip() == "":
        return "Not recorded"

    return str(value)


def field(record, name):
    return display_value(record.get(name))


def get_stage(record):

    stage = field(record, "bclc_stage").upper()

    if stage in ("0", "A0"):
        return "A"

    if stage.startswith("A"):
        return "A"

    if stage.startswith("B"):
        return "B"

    if stage.startswith("C"):
        return "C"

    if stage.startswith("D"):
        return "D"

    return "Not recorded"


# ============================================
# LOAD TRAINED MACHINE LEARNING MODEL
# ============================================

def load_ml_model():

    if not MODEL_PATH.exists():
        print("WARNING: smote_bclc_model.pkl not found.")
        return None

    try:

        # Load only your own trusted model file.
        saved = joblib.load(MODEL_PATH)

        if isinstance(saved, dict):
            model = saved["model"]
            saved_features = saved["features"]
        else:
            model = saved
            saved_features = FEATURES

        if list(saved_features) != FEATURES:
            raise ValueError(
                "Saved model feature order does not match."
            )

        print("Machine learning model loaded.")

        return model

    except Exception as error:

        print("Model loading error:", error)
        return None


ML_MODEL = load_ml_model()


# ============================================
# MACHINE LEARNING PREDICTION
# ============================================

def predict_bclc(
    tumor_size,
    afp,
    albumin,
    bilirubin,
    portal_vein,
):

    if ML_MODEL is None:

        return (
            "Model not available. Check smote_bclc_model.pkl.",
            pd.DataFrame(),
        )

    try:

        values = [
            tumor_size,
            afp,
            albumin,
            bilirubin,
            portal_vein,
        ]

        # AFP can be missing in held-out patients; the trained pipeline
        # imputes missing AFP values. Other required fields must be present.
        if any(value is None for value in [tumor_size, albumin, bilirubin, portal_vein]):
            return (
                "Please enter tumor size, albumin, bilirubin and portal vein status.",
                pd.DataFrame(),
            )

        if (
            tumor_size <= 0
            or (afp is not None and afp < 0)
            or albumin <= 0
            or bilirubin < 0
        ):
            return (
                "Please enter valid clinical measurements.",
                pd.DataFrame(),
            )

        # Match the numeric portal vein encoding used during SMOTENC training.
        portal_text = str(portal_vein).strip().lower()
        if portal_text in ("present", "yes", "true", "1", "1.0"):
            portal_numeric = 1.0
        elif portal_text in ("absent", "no", "false", "0", "0.0"):
            portal_numeric = 0.0
        else:
            return "Select a valid portal vein thrombosis value.", pd.DataFrame()

        input_df = pd.DataFrame(
            [[tumor_size, np.nan if afp is None else afp, albumin, bilirubin, portal_numeric]],
            columns=FEATURES
        ).astype(float)

        prediction = ML_MODEL.predict(input_df)[0]

        stage = str(prediction).upper()

        result = f"""
MACHINE LEARNING PREDICTION

Predicted BCLC Category: {stage}

Input Measurements

Tumor Size: {tumor_size} cm
AFP: {"Missing (imputed by model)" if afp is None else afp} ng/mL
Albumin: {albumin} g/dL
Bilirubin: {bilirubin} mg/dL

Portal Vein Thrombosis:
{"Yes" if portal_vein == 1 else "No"}

Model: Random Forest + SMOTENC

Original Training Patients: 83
Augmented Training Samples: 208 (includes synthetic samples)
Testing Patients: 10

IMPORTANT:
This is an educational machine learning estimate.

It is not a medical diagnosis.

Actual BCLC staging requires additional clinical
information and assessment by qualified specialists.
"""

        probability_df = pd.DataFrame()

        if hasattr(ML_MODEL, "predict_proba"):

            probabilities = ML_MODEL.predict_proba(
                input_df
            )[0]

            classes = (
                ML_MODEL.classes_
                if hasattr(ML_MODEL, "classes_")
                else ML_MODEL.named_steps["classifier"].classes_
            )

            probability_df = pd.DataFrame({
                "BCLC Category": classes,
                "Model Score (%)": [
                    round(float(p) * 100, 2)
                    for p in probabilities
                ],
            })

        return result.strip(), probability_df

    except Exception as error:

        return (
            f"Prediction error: {error}",
            pd.DataFrame(),
        )


# ============================================
# TEST PATIENT AUTO-FILL (HELD-OUT DATA ONLY)
# ============================================

def load_test_patient_ids():
    if not TEST_PATIENTS_PATH.exists():
        return []
    df = pd.read_csv(TEST_PATIENTS_PATH)
    if ID_FIELD not in df.columns:
        return []
    return df[ID_FIELD].dropna().astype(str).tolist()


def fill_test_patient(patient_id):
    if not patient_id:
        raise gr.Error("Select a testing patient first.")
    if not TEST_PATIENTS_PATH.exists():
        raise gr.Error("test_patients.csv is missing from the project folder.")
    df = pd.read_csv(TEST_PATIENTS_PATH)
    matches = df[df[ID_FIELD].astype(str) == str(patient_id)]
    if matches.empty:
        raise gr.Error("Testing patient ID not found.")
    record = matches.iloc[0]

    def numeric_value(column):
        val = pd.to_numeric(record[column], errors="coerce")
        return None if pd.isna(val) else float(val)

    portal = str(record["portal_vein_thrombosis"]).strip().lower()
    if portal in ("present", "yes", "1", "1.0", "true"):
        portal_value = 1
    elif portal in ("absent", "no", "0", "0.0", "false"):
        portal_value = 0
    else:
        raise gr.Error("Portal vein thrombosis value is missing or invalid.")

    raw_stage = str(record["bclc_stage"]).strip().upper()
    actual_stage = "A" if raw_stage.startswith("A") else raw_stage
    note = (f"Selected held-out test patient: {patient_id}\n"
            f"Recorded BCLC stage: {raw_stage} (model category {actual_stage})\n"
            "Click Predict BCLC Stage to run the trained model.")
    if pd.isna(record["afp_ng_ml"]):
        note += ("\nAFP is missing for this patient. "
                 "The trained pipeline will impute the missing value.")
    return (numeric_value("tumor_size_cm"), numeric_value("afp_ng_ml"),
            numeric_value("albumin_g_dl"),
            numeric_value("bilirubin_total_mg_dl"), portal_value, note)


# ============================================
# MODEL TESTING RESULTS
# ============================================

def get_model_results():

    if not TEST_RESULTS_PATH.exists():

        return (
            pd.DataFrame(),
            "Testing results file not found."
        )

    df = pd.read_csv(TEST_RESULTS_PATH)

    if not all(
        col in df.columns
        for col in [
            "Actual Stage",
            "Predicted Stage",
        ]
    ):
        return (
            df,
            "Required testing columns are missing."
        )

    correct = (
        df["Actual Stage"].astype(str)
        == df["Predicted Stage"].astype(str)
    ).sum()

    total = len(df)

    accuracy = (
        correct / total * 100
        if total else 0
    )

    summary = f"""
MODEL TESTING RESULTS

Original Training Patients: 83
Augmented Training Samples: 208 (synthetic + original)
Testing Patients: {total}

Correct Predictions: {correct}
Incorrect Predictions: {total - correct}

Testing Accuracy: {accuracy:.2f}%

Note:
The test set contains only 10 patients.
This accuracy is preliminary and does not
establish clinical reliability.
"""

    return df, summary.strip()


# ============================================
# PATIENT MEDICAL HISTORY
# ============================================

HISTORY_FIELDS = {
    "etiology_hbv": "Hepatitis B Etiology",
    "etiology_hcv": "Hepatitis C Etiology",
    "etiology_alcohol": "Alcohol-related Etiology",
    "hbsag": "HBsAg",
    "anti_hcv": "Anti-HCV",
    "hypertension": "Hypertension",
    "diabetes_mellitus": "Diabetes",
    "cirrhosis": "Cirrhosis",
    "child_pugh": "Child-Pugh Class",
    "ascites_grade": "Ascites Grade",
}

CURRENT_FIELDS = {
    "tumor_size_cm": "Tumor Size (cm)",
    "afp_ng_ml": "AFP (ng/mL)",
    "alt_u_l": "ALT (U/L)",
    "ast_u_l": "AST (U/L)",
    "bilirubin_total_mg_dl": "Bilirubin (mg/dL)",
    "albumin_g_dl": "Albumin (g/dL)",
    "portal_vein_thrombosis": "Portal Vein Thrombosis",
    "ptnm_stage": "pTNM Stage",
    "bclc_stage": "Recorded BCLC Stage",
}

BINARY_FIELDS = {
    "etiology_hbv",
    "etiology_hcv",
    "etiology_alcohol",
    "hbsag",
    "anti_hcv",
    "hypertension",
    "diabetes_mellitus",
    "cirrhosis",
    "portal_vein_thrombosis",
}


def history_value(name, value):

    text = display_value(value)

    if text == "Not recorded":
        return text

    raw = text.strip().lower()

    if name in BINARY_FIELDS:

        if raw in (
            "1", "1.0", "yes", "true", "positive"
        ):
            return "Yes"

        if raw in (
            "0", "0.0", "no", "false", "negative"
        ):
            return "No"

    return text


def patient_history(patient_id, group):

    table = (
        OLD_TABLE
        if group == "Existing"
        else NEW_TABLE
    )

    record = get_patient(patient_id, table)

    past_rows = []

    for name, label in HISTORY_FIELDS.items():

        past_rows.append({
            "Medical History": label,
            "Recorded Value": history_value(
                name,
                record.get(name)
            ),
        })

    current_rows = []

    for name, label in CURRENT_FIELDS.items():

        current_rows.append({
            "Clinical Measurement": label,
            "Recorded Value": history_value(
                name,
                record.get(name)
            ),
        })

    past_df = pd.DataFrame(past_rows)
    current_df = pd.DataFrame(current_rows)

    summary = f"PATIENT ID: {patient_id}\n\n"

    summary += "PAST MEDICAL HISTORY\n\n"

    for row in past_rows:

        summary += (
            f"{row['Medical History']}: "
            f"{row['Recorded Value']}\n"
        )

    summary += "\nCURRENT CLINICAL RECORD\n\n"

    for row in current_rows:

        summary += (
            f"{row['Clinical Measurement']}: "
            f"{row['Recorded Value']}\n"
        )

    summary += """
    
This summary uses recorded database fields.

A patient's medical history does not mean
they visited the hospital multiple times.

Missing information is not treated as
absence of a medical condition.
"""

    return past_df, current_df, summary.strip()


# ============================================
# PATIENT EXPLANATION
# ============================================

def explain_patient(record):

    return f"""
PATIENT ID: {field(record, ID_FIELD)}

CLINICAL RECORD SUMMARY

Age Band: {field(record, "age_band_5y")}
Sex: {field(record, "sex")}

Tumor Size:
{field(record, "tumor_size_cm")} cm

AFP:
{field(record, "afp_ng_ml")} ng/mL

Albumin:
{field(record, "albumin_g_dl")} g/dL

Bilirubin:
{field(record, "bilirubin_total_mg_dl")} mg/dL

ALT:
{field(record, "alt_u_l")} U/L

AST:
{field(record, "ast_u_l")} U/L

Portal Vein Thrombosis:
{field(record, "portal_vein_thrombosis")}

Recorded BCLC Stage:
{field(record, "bclc_stage")}

BCLC Category:
{get_stage(record)}

All values are read from the patient database.

No new diagnosis has been made.
""".strip()


def recommendations():

    return """
1. Review the patient's recorded medical history.

2. Review liver function measurements.

3. Understand the recorded BCLC stage.

4. Discuss findings with a qualified specialist.

5. Follow the healthcare team's advice.

6. Ask about available treatment and supportive
   care options.

Educational information only.
""".strip()


def motivation(stage):

    messages = {
        "A": "Discuss the recorded findings and care options.",
        "B": "Review the available care options with specialists.",
        "C": "Discuss treatment and supportive care planning.",
        "D": "Support, comfort, and communication are important.",
    }

    message = messages.get(
        stage,
        "Professional guidance is important."
    )

    return (
        f"Recorded BCLC Category: {stage}\n\n"
        f"{message}"
    )


# ============================================
# PDF REPORT GENERATION
# ============================================

def create_pdf(
    record,
    explanation,
    recommendation,
    message,
):

    report_dir = BASE_DIR / "reports"
    report_dir.mkdir(exist_ok=True)

    patient_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        str(record.get(ID_FIELD, "patient"))
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    pdf_path = report_dir / (
        f"{patient_id}_{timestamp}.pdf"
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=(8.5 * inch, 11 * inch),
        leftMargin=40,
        rightMargin=40,
    )

    styles = getSampleStyleSheet()

    story = [
        Paragraph(
            "Liver Cancer Patient Report",
            styles["Title"]
        ),
        Spacer(1, 15),
    ]

    table_data = [
        ["Clinical Field", "Recorded Value"]
    ]

    for key, value in record.items():

        table_data.append([
            Paragraph(
                escape(
                    key.replace("_", " ").title()
                ),
                styles["BodyText"]
            ),
            Paragraph(
                escape(display_value(value)),
                styles["BodyText"]
            ),
        ])

    table = Table(
        table_data,
        colWidths=[230, 270],
        repeatRows=1,
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightblue
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.3,
                colors.grey
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP"
            ),
        ])
    )

    story.append(table)

    sections = [
        ("Patient Explanation", explanation),
        ("Recommendations", recommendation),
        ("BCLC Stage Information", message),
    ]

    for title, content in sections:

        story.append(Spacer(1, 15))

        story.append(
            Paragraph(
                escape(title),
                styles["Heading2"]
            )
        )

        for line in content.splitlines():

            if line.strip():

                story.append(
                    Paragraph(
                        escape(line),
                        styles["BodyText"]
                    )
                )

                story.append(Spacer(1, 5))

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Educational report only. "
            "Not a medical diagnosis.",
            styles["Italic"]
        )
    )

    doc.build(story)

    return str(pdf_path)


# ============================================
# PATIENT REPORT
# ============================================

def generate_report(patient_id, table):

    record = get_patient(patient_id, table)

    rows = []

    for key, value in record.items():

        rows.append({
            "Clinical Field": (
                key.replace("_", " ").title()
            ),
            "Recorded Value": display_value(value),
        })

    dataframe = pd.DataFrame(rows)

    explanation = explain_patient(record)

    recommendation = recommendations()

    stage = get_stage(record)

    message = motivation(stage)

    pdf_path = create_pdf(
        record,
        explanation,
        recommendation,
        message,
    )

    return (
        dataframe,
        pdf_path,
        explanation,
        recommendation,
        message,
    )


def existing_report(patient_id):

    return generate_report(
        patient_id,
        OLD_TABLE
    )


def new_report(patient_id):

    return generate_report(
        patient_id,
        NEW_TABLE
    )


# ============================================
# GEMINI AI CHATBOT
# ============================================

def ask_gemini(question):

    if not question or not question.strip():

        return "Please enter a question."

    if not GEMINI_API_KEY:

        return (
            "Gemini API key not found. "
            "Check your .env file."
        )

    prompt = f"""
You are an educational Liver Cancer AI Assistant.

Explain topics using simple English.

You can explain:
- Liver cancer
- BCLC stages
- AFP
- ALT and AST
- Bilirubin
- Albumin
- Tumor size
- Machine learning predictions

Rules:
- Do not invent patient records.
- Do not diagnose patients.
- Do not prescribe personalized treatment.
- Explain that ML predictions are estimates.
- Encourage professional medical assessment.

Question:
{question}
"""

    try:

        client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        return (
            response.text
            or "No response received."
        )

    except Exception as error:

        return f"Gemini error: {error}"


# ============================================
# PATIENT DROPDOWN REFRESH
# ============================================

def refresh_new_patients():

    ids = get_patient_ids(NEW_TABLE)

    return gr.update(
        choices=ids,
        value=ids[0] if ids else None
    )


def change_history_group(group):

    table = (
        OLD_TABLE
        if group == "Existing"
        else NEW_TABLE
    )

    ids = get_patient_ids(table)

    return gr.update(
        choices=ids,
        value=ids[0] if ids else None
    )


# ============================================
# GRADIO DASHBOARD
# ============================================

def main():

    initialize_database()

    existing_ids = get_patient_ids(OLD_TABLE)

    with gr.Blocks(
        title="Liver Cancer AI Patient System",
        theme=gr.themes.Soft()
    ) as demo:

        gr.Markdown(
            "# Liver Cancer AI Patient Management System"
        )

        gr.Markdown(
            """
            **Machine Learning | SQLite | Patient History |
            BCLC Stage | Gemini AI | PDF Reports**
            
            Educational demonstration only.
            Not for clinical diagnosis.
            """
        )

        # ====================================
        # TAB 1 - ML PREDICTION
        # ====================================

        with gr.Tab("ML Stage Prediction"):

            gr.Markdown(
                "## Liver Cancer BCLC Stage Prediction"
            )

            gr.Markdown(
                """
                Enter five clinical measurements.

                The experimental Random Forest + SMOTENC model
                estimates BCLC category A, B, C, or D.
                """
            )

            gr.Markdown("### Auto-fill from the 10 held-out testing patients")
            test_patient_dropdown = gr.Dropdown(
                choices=load_test_patient_ids(),
                value=None,
                label="Select Testing Patient ID",
                info="Select a test patient to fill the five model inputs automatically."
            )
            test_patient_note = gr.Textbox(
                label="Selected Test Patient / Actual Stage",
                lines=4,
                interactive=False
            )

            with gr.Row():

                tumor_input = gr.Number(
                    label="Tumor Size (cm)",
                    value=4.5
                )

                afp_input = gr.Number(
                    label="AFP (ng/mL)",
                    value=250
                )

            with gr.Row():

                albumin_input = gr.Number(
                    label="Albumin (g/dL)",
                    value=3.5
                )

                bilirubin_input = gr.Number(
                    label="Bilirubin (mg/dL)",
                    value=1.2
                )

            portal_input = gr.Radio(
                choices=[
                    ("No", 0),
                    ("Yes", 1),
                ],
                value=0,
                label="Portal Vein Thrombosis"
            )

            test_patient_dropdown.change(
                fn=fill_test_patient,
                inputs=[test_patient_dropdown],
                outputs=[
                    tumor_input, afp_input, albumin_input,
                    bilirubin_input, portal_input, test_patient_note
                ]
            )

            predict_button = gr.Button(
                "Predict BCLC Stage",
                variant="primary"
            )

            prediction_output = gr.Textbox(
                label="Machine Learning Prediction",
                lines=15,
                interactive=False
            )

            probability_output = gr.Dataframe(
                label="Model Class Scores",
                interactive=False
            )

            predict_button.click(
                fn=predict_bclc,
                inputs=[
                    tumor_input,
                    afp_input,
                    albumin_input,
                    bilirubin_input,
                    portal_input,
                ],
                outputs=[
                    prediction_output,
                    probability_output,
                ]
            )

            gr.Markdown(
                """
                **Important:** The prediction is based
                on a small educational dataset and is
                not a substitute for clinical BCLC staging.
                """
            )

        # ====================================
        # TAB 2 - MODEL RESULTS
        # ====================================

        with gr.Tab("Model Testing Results"):

            gr.Markdown(
                "## Machine Learning Testing Results"
            )

            gr.Markdown(
                """
                **Original training patients:** 83

                **Training samples after SMOTENC:** 208 (includes synthetic samples)

                **Testing patients:** 10

                **Algorithm:** Random Forest + SMOTENC

                **Input Features:** 5

                **Note:** Model scores are not calibrated clinical probabilities.
                """
            )

            results_button = gr.Button(
                "View Testing Results",
                variant="primary"
            )

            results_table = gr.Dataframe(
                label="Actual vs Predicted BCLC Stage",
                interactive=False
            )

            results_summary = gr.Textbox(
                label="Model Performance",
                lines=10,
                interactive=False
            )

            results_button.click(
                fn=get_model_results,
                inputs=[],
                outputs=[
                    results_table,
                    results_summary,
                ]
            )

        # ====================================
        # TAB 3 - EXISTING PATIENTS
        # ====================================

        with gr.Tab("Existing Patients"):

            gr.Markdown(
                "## Existing Patient Records"
            )

            existing_dropdown = gr.Dropdown(
                choices=existing_ids,
                value=(
                    existing_ids[0]
                    if existing_ids else None
                ),
                label="Select Existing Patient ID"
            )

            existing_button = gr.Button(
                "View Existing Patient Report",
                variant="primary"
            )

            existing_table = gr.Dataframe(
                label="Complete Clinical Record",
                interactive=False
            )

            existing_pdf = gr.File(
                label="Download Patient PDF Report"
            )

            existing_explanation = gr.Textbox(
                label="Patient Explanation",
                lines=12,
                interactive=False
            )

            existing_recommendation = gr.Textbox(
                label="Recommendations",
                lines=8,
                interactive=False
            )

            existing_motivation = gr.Textbox(
                label="BCLC Stage Information",
                lines=5,
                interactive=False
            )

            existing_button.click(
                fn=existing_report,
                inputs=[existing_dropdown],
                outputs=[
                    existing_table,
                    existing_pdf,
                    existing_explanation,
                    existing_recommendation,
                    existing_motivation,
                ]
            )

        # ====================================
        # TAB 4 - PATIENT MEDICAL HISTORY
        # ====================================

        with gr.Tab("Patient Medical History"):

            gr.Markdown(
                "## Patient Medical History Analysis"
            )

            gr.Markdown(
                """
                View recorded past medical conditions
                and current clinical information.

                No second hospital visit is required.
                """
            )

            history_group = gr.State("Existing")

            history_patient = gr.Dropdown(
                choices=existing_ids,
                value=(
                    existing_ids[0]
                    if existing_ids else None
                ),
                label="Select Patient ID"
            )

            history_button = gr.Button(
                "View Patient Medical History",
                variant="primary"
            )

            past_output = gr.Dataframe(
                label="Past Medical History",
                interactive=False
            )

            current_output = gr.Dataframe(
                label="Current Clinical Record",
                interactive=False
            )

            history_summary = gr.Textbox(
                label="Medical History Summary",
                lines=18,
                interactive=False
            )

            history_button.click(
                fn=patient_history,
                inputs=[
                    history_patient,
                    history_group,
                ],
                outputs=[
                    past_output,
                    current_output,
                    history_summary,
                ]
            )

        # ====================================
        # TAB 5 - GEMINI AI CHATBOT
        # ====================================

        with gr.Tab("Gemini AI Assistant"):

            gr.Markdown(
                "## Gemini AI Liver Cancer Assistant"
            )

            gr.Markdown(
                """
                Ask educational questions about
                liver cancer, BCLC stages,
                clinical measurements, and ML.
                """
            )

            question = gr.Textbox(
                label="Ask Gemini AI",
                placeholder=(
                    "Example: What is BCLC Stage B?"
                ),
                lines=3
            )

            ask_button = gr.Button(
                "Ask Gemini AI",
                variant="primary"
            )

            ai_response = gr.Textbox(
                label="Gemini AI Response",
                lines=12,
                interactive=False
            )

            ask_button.click(
                fn=ask_gemini,
                inputs=[question],
                outputs=[ai_response]
            )

    # ====================================
    # START DASHBOARD
    # ====================================

    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        inbrowser=True
    )


if __name__ == "__main__":
    main()
