import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash

# ------------------------------
# MySQL Configuration
# ------------------------------
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "megaProject@123",
    "database": "dr_detection_db"
}

# ------------------------------
# Get Connection
# ------------------------------
def get_connection():
    return mysql.connector.connect(**DB_CONFIG)

# ------------------------------
# Doctor Functions
# ------------------------------
def add_doctor(name, email, password):
    conn = get_connection()
    cursor = conn.cursor()

    hashed_password = generate_password_hash(password)

    query = """
    INSERT INTO doctors (name, email, password)
    VALUES (%s, %s, %s)
    """
    cursor.execute(query, (name, email, hashed_password))

    conn.commit()
    cursor.close()
    conn.close()

def get_doctor_by_email(email):
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    query = "SELECT * FROM doctors WHERE email = %s"
    cursor.execute(query, (email,))
    doctor = cursor.fetchone()

    cursor.close()
    conn.close()
    return doctor

# ------------------------------
# Patient Functions
# ------------------------------
def add_patient(doctor_id, name, age, gender, medical_history):
    conn = get_connection()
    cursor = conn.cursor()

    query = """
    INSERT INTO patients (doctor_id, name, age, gender, medical_history)
    VALUES (%s, %s, %s, %s, %s)
    """
    cursor.execute(query, (doctor_id, name, age, gender, medical_history))

    conn.commit()
    cursor.close()
    conn.close()

def get_patients_by_doctor(doctor_id):
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    query = "SELECT * FROM patients WHERE doctor_id = %s"
    cursor.execute(query, (doctor_id,))
    patients = cursor.fetchall()

    cursor.close()
    conn.close()
    return patients
def get_reports_count_by_doctor(doctor_id):
    conn = get_connection()
    cursor = conn.cursor()

    query = """
    SELECT COUNT(r.id)
    FROM reports r
    JOIN patients p ON r.patient_id = p.id
    WHERE p.doctor_id = %s
    """
    cursor.execute(query, (doctor_id,))
    count = cursor.fetchone()[0]

    cursor.close()
    conn.close()
    return count


# ------------------------------
# Report Functions
# ------------------------------
def add_report(patient_id, prediction, confidence, image_path):
    conn = get_connection()
    cursor = conn.cursor()

    query = """
    INSERT INTO reports (patient_id, prediction, confidence, report_date, image_path)
    VALUES (%s, %s, %s, NOW(), %s)
    """
    cursor.execute(query, (patient_id, prediction, confidence, image_path))

    conn.commit()
    cursor.close()
    conn.close()

