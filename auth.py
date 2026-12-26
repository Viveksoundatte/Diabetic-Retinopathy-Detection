import streamlit as st
from werkzeug.security import check_password_hash
from database import add_doctor, get_doctor_by_email

# ------------------------------
# LOGIN PAGE
# ------------------------------
def login_page():
    st.title("🔐 Doctor Login")

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if not email or not password:
            st.error("Please enter email & password")
            return

        doctor = get_doctor_by_email(email)

        if not doctor:
            st.error("Doctor not found")
            return

        if not check_password_hash(doctor["password"], password):
            st.error("Incorrect password")
            return

        # ✅ LOGIN SUCCESS
        st.session_state.logged_in = True
        st.session_state.doctor_id = doctor["id"]
        st.session_state.doctor_name = doctor["name"]

        st.success("Login successful ✅")
        st.rerun()

# ------------------------------
# REGISTER PAGE
# ------------------------------
def register_page():
    st.title("📝 Doctor Registration")

    name = st.text_input("Full Name")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Register"):
        if not name or not email or not password:
            st.error("All fields are required")
            return

        existing = get_doctor_by_email(email)
        if existing:
            st.error("Email already registered")
            return

        add_doctor(name, email, password)
        st.success("Registered successfully ✅ Please login")
