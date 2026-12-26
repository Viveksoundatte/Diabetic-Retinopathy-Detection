# app.py - UPDATED FOR BINARY MODEL WITH DUMMY SEVERITY
import streamlit as st
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from auth import login_page, register_page
from utils import predict_dr, RetinalImageValidator
from database import (
    get_connection,
    add_patient,
    get_patients_by_doctor,
    add_report,
    get_reports_count_by_doctor
)
from report_generator import generate_report_text, generate_pdf

# ------------------------------
# Page Configuration
# ------------------------------
st.set_page_config(
    page_title="DR Detection System - AI Powered (Binary)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful UI
st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Custom card styling */
    .custom-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        margin-bottom: 1rem;
    }
    
    /* Metric card styling */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    /* Severity badges */
    .severity-no-dr {
        background-color: #10b981;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 2rem;
        font-weight: bold;
        display: inline-block;
    }
    .severity-mild {
        background-color: #f59e0b;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 2rem;
        font-weight: bold;
        display: inline-block;
    }
    .severity-moderate {
        background-color: #f97316;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 2rem;
        font-weight: bold;
        display: inline-block;
    }
    .severity-severe {
        background-color: #ef4444;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 2rem;
        font-weight: bold;
        display: inline-block;
    }
    .severity-proliferative {
        background-color: #7f1d1d;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 2rem;
        font-weight: bold;
        display: inline-block;
    }
    
    /* Info box */
    .info-box {
        background-color: #f0f9ff;
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    
    /* Warning box */
    .warning-box {
        background-color: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    
    /* Error box */
    .error-box {
        background-color: #fee2e2;
        border-left: 4px solid #ef4444;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    
    /* Success box */
    .success-box {
        background-color: #d1fae5;
        border-left: 4px solid #10b981;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 0.5rem;
        font-weight: bold;
        transition: transform 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    /* File uploader styling */
    .uploadedFile {
        border: 2px dashed #667eea;
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
    }
    
    /* Progress bar styling */
    .stProgress > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------
# Image Storage Directory
# ------------------------------
IMAGE_DIR = Path("streamlit_app/reports/uploaded_images")
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------
# Helper Functions
# ------------------------------
def create_confidence_gauge(confidence):
    """Create a confidence gauge using plotly"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        title={'text': "Confidence Score"},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#667eea"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 75], 'color': "gray"},
                {'range': [75, 100], 'color': "darkgray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def create_probability_chart(probabilities):
    """Create probability distribution chart for binary classes"""
    df = pd.DataFrame({
        'Class': list(probabilities.keys()),
        'Probability': list(probabilities.values())
    })
    
    # Custom colors for binary classes
    color_map = {'NO_DR': '#10b981', 'DR': '#ef4444'}
    
    fig = px.bar(df, x='Class', y='Probability', 
                 color='Class',
                 color_discrete_map=color_map,
                 title='Binary Classification Probability Distribution')
    fig.update_layout(height=400, xaxis_tickangle=0)
    fig.update_traces(marker_line_width=0)
    return fig

def display_validation_results(validation):
    """Display image validation results with better visibility"""
    if validation['is_valid']:
        st.markdown(f"""
        <div style="background-color: #d1fae5; border-left: 4px solid #10b981; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0; color: #065f46;">
            <strong>✅ Image Validation Passed</strong><br>
            Quality Score: {validation['quality_score']:.1f}/100
        </div>
        """, unsafe_allow_html=True)
        
        # Show quality metrics with better text contrast
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Sharpness", f"{validation['metrics']['blur_score']:.0f}")
        with col2:
            st.metric("Brightness", f"{validation['metrics']['brightness']:.0f}")
        with col3:
            st.metric("Circularity", f"{validation['metrics']['circularity']:.2f}")
        with col4:
            st.metric("Red Ratio", f"{validation['metrics']['red_ratio']:.2f}")
    else:
        st.markdown(f"""
        <div style="background-color: #fee2e2; border-left: 4px solid #ef4444; padding: 1rem; border-radius: 0.5rem; margin: 1rem 0; color: #991b1b;">
            <strong>❌ Image Validation Failed</strong><br>
            {'<br>'.join(validation['issues'])}
        </div>
        """, unsafe_allow_html=True)

# ------------------------------
# MySQL Connection Check
# ------------------------------
if "db_checked" not in st.session_state:
    try:
        conn = get_connection()
        conn.close()
        st.session_state.db_checked = True
    except Exception as e:
        st.error(f"❌ MySQL connection failed: {e}")
        st.stop()

# ------------------------------
# Session Init
# ------------------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ------------------------------
# Sidebar
# ------------------------------
with st.sidebar:
    # Fixed: replaced use_column_width with width
    #st.image("https://via.placeholder.com/300x100?text=DR+Detection+System", width=300)
    st.title("🩺 Doctor Panel")
    
    if st.session_state.logged_in:
        st.markdown(f"### Welcome, **{st.session_state.doctor_name}** 👋")
        st.markdown("---")
        menu = st.radio(
            "Navigation",
            ["📊 Dashboard", "👤 Add Patient", "📄 Generate Report", "📈 Analytics", "🚪 Logout"],
            format_func=lambda x: x
        )
    else:
        menu = st.radio("Navigation", ["🔐 Login", "📝 Register"])

# ------------------------------
# ROUTING
# ------------------------------
if menu == "🔐 Login":
    login_page()

elif menu == "📝 Register":
    register_page()

elif menu == "📊 Dashboard":
    st.title("📊 Doctor Dashboard")
    
    # Welcome banner
    st.markdown(f"""
    <div class="custom-card">
        <h2>Welcome, Dr. {st.session_state.doctor_name}! 👨‍⚕️</h2>
        <p>Your diabetic retinopathy detection system is ready.</p>
        <p><small>🔬 Model: Binary Classification (NO_DR vs DR) with 93.5% accuracy</small></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Get data
    patients = get_patients_by_doctor(st.session_state.doctor_id)
    report_count = get_reports_count_by_doctor(st.session_state.doctor_id)
    
    # Metrics row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>👥 Total Patients</h3>
            <h2 style="color: #667eea;">{}</h2>
        </div>
        """.format(len(patients)), unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>📄 Reports Generated</h3>
            <h2 style="color: #667eea;">{}</h2>
        </div>
        """.format(report_count), unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>📊 Model Accuracy</h3>
            <h2 style="color: #667eea;">93.5%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Recent patients table
    if patients:
        st.markdown("### 📋 Recent Patients")
        recent_df = pd.DataFrame(patients[-5:])
        if 'created_at' in recent_df.columns:
            st.dataframe(recent_df[['name', 'age', 'gender', 'created_at']], use_container_width=True)
        else:
            st.dataframe(recent_df[['name', 'age', 'gender']], use_container_width=True)
    else:
        st.info("No patients added yet. Use 'Add Patient' to get started.")

elif menu == "👤 Add Patient":
    st.title("🧾 Add New Patient")
    
    with st.form("patient_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Patient Full Name *")
            age = st.number_input("Age", min_value=0, max_value=120, step=1)
        with col2:
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            phone = st.text_input("Phone Number (Optional)")
        
        medical_history = st.text_area("Medical History", placeholder="e.g., Diabetes since 2019, Hypertension...")
        
        submitted = st.form_submit_button("💾 Save Patient", use_container_width=True)
        
        if submitted:
            if name:
                add_patient(
                    st.session_state.doctor_id,
                    name,
                    age,
                    gender,
                    medical_history
                )
                st.success(f"✅ Patient {name} added successfully!")
            else:
                st.error("❌ Patient name is required")

elif menu == "📄 Generate Report":
    st.title("📄 Generate Medical Report")
    
    patients = get_patients_by_doctor(st.session_state.doctor_id)
    
    if not patients:
        st.warning("⚠️ No patients found. Please add a patient first.")
        st.stop()
    
    # Select patient
    patient_names = [p["name"] for p in patients]
    selected_patient = st.selectbox("Select Patient", patient_names)
    patient = next(p for p in patients if p["name"] == selected_patient)
    
    # Display patient info
    with st.expander("📋 Patient Information", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write(f"**Name:** {patient['name']}")
            st.write(f"**Age:** {patient['age']}")
        with col2:
            st.write(f"**Gender:** {patient['gender']}")
            st.write(f"**Patient ID:** {patient['id']}")
        with col3:
            st.write(f"**Medical History:** {patient.get('medical_history', 'None')[:50]}...")
    
    # File upload
    st.markdown("### 📸 Upload Retinal Image")
    uploaded_file = st.file_uploader(
        "Choose a retinal fundus image...",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Upload a clear retinal image for analysis"
    )
    
    if uploaded_file:
        # Read image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        
        # Display image
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(image, caption="Uploaded Retinal Image", use_container_width=True)
        
        # Analyze button
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            analyze_clicked = st.button("🔬 Analyze Image", use_container_width=True)
        
        if analyze_clicked:
            with st.spinner("Analyzing image... Please wait ⏳"):
                # Predict using binary model
                result = predict_dr(image)
            
            if result.get('error'):
                st.markdown(f"""
                <div class="error-box">
                    <strong>❌ Analysis Failed</strong><br>
                    {result.get('message', 'Unknown error')}<br>
                    {'<br>'.join(result.get('issues', []))}
                </div>
                """, unsafe_allow_html=True)
                st.info("💡 Please upload a clear retinal fundus image and try again.")
            else:
                # Display validation results
                display_validation_results(result['validation'])
                
                # Display prediction results
                st.markdown("### 🧠 Diagnosis Results")
                
                # Severity badge with appropriate styling
                severity = result['severity']
                if severity == "NO_DR":
                    badge_class = "severity-no-dr"
                    emoji = "✅"
                    message = "No Diabetic Retinopathy Detected"
                else:
                    # DR case - different colors for different dummy severities
                    if "Mild" in severity:
                        badge_class = "severity-mild"
                        emoji = "⚠️"
                    elif "Moderate" in severity:
                        badge_class = "severity-moderate"
                        emoji = "⚠️⚠️"
                    elif "Severe" in severity:
                        badge_class = "severity-severe"
                        emoji = "🔴"
                    else:  # Proliferative
                        badge_class = "severity-proliferative"
                        emoji = "‼️"
                    message = f"{emoji} {severity}"
                
                st.markdown(f"""
                <div style="text-align: center; margin: 20px 0;">
                    <span class="{badge_class}">
                        {message}
                    </span>
                </div>
                """, unsafe_allow_html=True)
                
                # Add disclaimer for dummy severity
                if severity != "NO_DR":
                    st.markdown("""
                    <div class="info-box">
                        <small>⚠️ <strong>Note:</strong> Severity level shown is for demonstration purposes only. 
                        The model performs binary classification (NO_DR vs DR). Please consult an ophthalmologist for exact grading.</small>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Metrics row
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Prediction", result['label'])
                with col2:
                    st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                with col3:
                    st.metric("Quality Score", f"{result['validation']['quality_score']:.0f}/100")
                
                # Raw probability display for DR
                if result['label'] == "DR":
                    st.metric("DR Probability", f"{result['raw_probability']*100:.1f}%")
                
                # Confidence gauge
                st.plotly_chart(create_confidence_gauge(result['confidence']), use_container_width=True)
                
                # Probability chart (binary)
                st.plotly_chart(create_probability_chart(result['class_probabilities']), use_container_width=True)
                
                # Save image
                image_filename = f"{patient['id']}_{patient['name'].replace(' ', '_')}.jpg"
                image_path = IMAGE_DIR / image_filename
                cv2.imwrite(str(image_path), image)
                
                # Generate report text (updated for binary)
                report_text = generate_report_text(
                    doctor_name=st.session_state.doctor_name,
                    patient_name=patient["name"],
                    age=patient["age"],
                    gender=patient["gender"],
                    medical_history=patient.get("medical_history", "None"),
                    prediction=result['label'],
                    confidence=result['confidence'],
                    severity=result['severity']
                )
                
                # Display report
                with st.expander("📋 View Full Medical Report", expanded=False):
                    st.text(report_text)
                
                # Generate PDF
                pdf_path = generate_pdf(report_text, patient["name"])
                
                # Save to database
                add_report(
                    patient_id=patient["id"],
                    prediction=result['label'],
                    confidence=result['confidence'],
                    image_path=str(image_path)
                )
                
                # Download button
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "📥 Download Medical Report (PDF)",
                        data=f,
                        file_name=pdf_path.name,
                        mime="application/pdf",
                        use_container_width=True
                    )
                
                st.success("✅ Report generated successfully!")

elif menu == "📈 Analytics":
    st.title("📈 Analytics Dashboard")
    
    patients = get_patients_by_doctor(st.session_state.doctor_id)
    
    if patients:
        # Create DataFrame from patients
        df = pd.DataFrame(patients)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution
            if 'age' in df.columns:
                fig_age = px.histogram(df, x='age', title='Patient Age Distribution', 
                                       color_discrete_sequence=['#667eea'])
                fig_age.update_layout(height=400)
                st.plotly_chart(fig_age, use_container_width=True)
        
        with col2:
            # Gender distribution
            if 'gender' in df.columns:
                gender_counts = df['gender'].value_counts()
                fig_gender = px.pie(values=gender_counts.values, names=gender_counts.index, 
                                    title='Gender Distribution')
                fig_gender.update_layout(height=400)
                st.plotly_chart(fig_gender, use_container_width=True)
        
       # st.info("📊 More analytics features coming soon!")
    else:
        st.info("No data available for analytics. Add some patients first.")

elif menu == "🚪 Logout":
    st.session_state.clear()
    st.markdown("""
    <div class="success-box">
        <strong>✅ Logged out successfully!</strong><br>
        Redirecting to login page...
    </div>
    """, unsafe_allow_html=True)
    st.rerun()