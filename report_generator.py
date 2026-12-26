from fpdf import FPDF
from datetime import datetime
from pathlib import Path

# ------------------------------
# Reports Folder
# ------------------------------
REPORTS_DIR = Path("streamlit_app/reports/generated_pdfs")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------
# Clinical Suggestions (FIXED)
# ------------------------------
def get_clinical_suggestions(severity):
    suggestions = {
        "No DR": (
            "- No signs of diabetic retinopathy detected.\n"
            "- Maintain healthy blood sugar levels.\n"
            "- Annual eye check-up is recommended."
        ),
        "Mild DR": (
            "- Early signs of diabetic retinopathy detected.\n"
            "- Monitor blood glucose and blood pressure.\n"
            "- Eye examination recommended every 6-12 months." 
        ),
        "Moderate DR": (
            "- Clear diabetic retinopathy signs observed.\n"
            "- Consult an ophthalmologist.\n"
            "- Regular retinal monitoring is advised."
        ),
        "Severe DR": (
            "- High risk of vision-threatening retinopathy.\n"
            "- Immediate referral to a retina specialist.\n"
            "- Urgent clinical intervention may be required."
        )
    }
    return suggestions.get(severity, "Clinical guidance not available.")

# ------------------------------
# Create Medical Report Text
# ------------------------------
def generate_report_text(
    doctor_name,
    patient_name,
    age,
    gender,
    medical_history,
    prediction,
    confidence,
    severity
):
    date = datetime.now().strftime("%d-%b-%Y")
    suggestions = get_clinical_suggestions(severity)

    report_text = f"""
DIABETIC RETINOPATHY MEDICAL REPORT
--------------------------------------------

Doctor Name:
{doctor_name}

Patient Details:
Name   : {patient_name}
Age    : {age}
Gender : {gender}

Medical History:
{medical_history}

Test Details:
Model Used : ResNet50 (Fine-Tuned)
Image Type : Retinal Fundus Image

Diagnosis Result:
Prediction : {prediction}
Confidence : {confidence:.2f}
Severity   : {severity}

Clinical Recommendations:
{suggestions}

Report Date:
{date}

--------------------------------------------
NOTE:
This report is generated using an AI-based
diagnostic support system and should be
reviewed by a qualified medical professional.
"""

    return report_text.strip()

# ------------------------------
# Generate PDF (FINAL FIXED)
# ------------------------------
def generate_pdf(report_text, patient_name):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Arial", size=12)

    # ✅ HANDLE UNICODE ISSUE
    report_text = report_text.replace("–", "-")
    report_text = report_text.encode("latin-1", "replace").decode("latin-1")

    for line in report_text.split("\n"):
        pdf.multi_cell(0, 8, line)

    file_name = f"{patient_name.replace(' ', '_')}_DR_Report.pdf"
    file_path = REPORTS_DIR / file_name

    pdf.output(str(file_path))
    return file_path