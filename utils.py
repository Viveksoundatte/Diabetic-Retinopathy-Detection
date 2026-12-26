# utils.py - UPDATED FOR BINARY MODEL
import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from pathlib import Path
import logging
import random

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------
# Constants
# ------------------------------
IMG_SIZE = 224
MODEL_PATH = Path(__file__).parent.parent / "models/dr_binary_mobilenetv2.keras"  # Updated path
THRESHOLD = 0.5  # Binary threshold

# Binary class mapping
DR_CLASSES = {
    0: "NO_DR",
    1: "DR"
}

# Dummy severity levels for DR cases (for display only - NOT clinically accurate)
DUMMY_DR_SEVERITIES = ["Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]

# Severity levels for clinical recommendations (simplified for binary)
SEVERITY_LEVELS = {
    "NO_DR": 0,
    "Mild DR": 1,
    "Moderate DR": 2,
    "Severe DR": 3,
    "Proliferative DR": 4
}

# ------------------------------
# Retinal Image Validator
# ------------------------------
class RetinalImageValidator:
    """Validate if an image is a proper retinal fundus image"""
    
    @staticmethod
    def check_blur(image, threshold=50):
        """Detect blurry images using Laplacian variance"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        return variance >= threshold, variance
    
    @staticmethod
    def check_brightness(image, min_bright=40, max_bright=220):
        """Check if image has appropriate brightness"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        is_good = min_bright <= mean_brightness <= max_bright
        return is_good, mean_brightness
    
    @staticmethod
    def check_circularity(image, min_circularity=0.6):
        """Check if image is roughly circular (retinal fundus characteristic)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return False, 0
        
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        if perimeter == 0:
            return False, 0
        
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        return circularity >= min_circularity, circularity
    
    @staticmethod
    def check_color_distribution(image, min_red_ratio=0.3):
        """Check if image has typical retinal colors"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hue_channel = hsv[:, :, 0]
        
        # Retinal images typically have red/orange hues (0-30 degrees)
        red_pixels = np.sum((hue_channel >= 0) & (hue_channel <= 30))
        total_pixels = hue_channel.size
        red_ratio = red_pixels / total_pixels
        
        return red_ratio >= min_red_ratio, red_ratio
    
    @staticmethod
    def validate(image):
        """Complete validation pipeline"""
        results = {
            'is_valid': True,
            'issues': [],
            'metrics': {},
            'quality_score': 0.0
        }
        
        # Check blur
        is_sharp, blur_val = RetinalImageValidator.check_blur(image)
        if not is_sharp:
            results['is_valid'] = False
            results['issues'].append(f"⚠️ Image is blurry (sharpness: {blur_val:.1f})")
        results['metrics']['blur_score'] = blur_val
        
        # Check brightness
        is_bright, brightness = RetinalImageValidator.check_brightness(image)
        if not is_bright:
            results['is_valid'] = False
            results['issues'].append(f"⚠️ Poor brightness (level: {brightness:.1f})")
        results['metrics']['brightness'] = brightness
        
        # Check circularity
        is_circular, circularity = RetinalImageValidator.check_circularity(image)
        if not is_circular:
            results['is_valid'] = False
            results['issues'].append(f"⚠️ Not a typical retinal image (circularity: {circularity:.2f})")
        results['metrics']['circularity'] = circularity
        
        # Check color distribution
        has_red, red_ratio = RetinalImageValidator.check_color_distribution(image)
        if not has_red:
            results['is_valid'] = False
            results['issues'].append(f"⚠️ Color pattern doesn't match retinal images")
        results['metrics']['red_ratio'] = red_ratio
        
        # Calculate overall quality score (0-100)
        if results['is_valid']:
            quality_score = 0
            quality_score += min(blur_val / 100, 1.0) * 25
            quality_score += (1 - abs(brightness - 130) / 130) * 25
            quality_score += circularity * 25
            quality_score += red_ratio * 25
            results['quality_score'] = min(quality_score, 100)
        
        return results

# ------------------------------
# Load Model (Cached)
# ------------------------------
@st.cache_resource
def load_dr_model():
    """Load the trained binary MobileNetV2 model"""
    try:
        if not MODEL_PATH.exists():
            st.error(f"Model not found at {MODEL_PATH}")
            logger.error(f"Model not found at {MODEL_PATH}")
            return None
        model = load_model(str(MODEL_PATH))
        logger.info("Binary model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        st.error(f"Failed to load model: {e}")
        return None

# ------------------------------
# Image Preprocessing
# ------------------------------
def preprocess_image(image):
    """Preprocess image for model input"""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ------------------------------
# Prediction Function (UPDATED FOR BINARY)
# ------------------------------
def predict_dr(image):
    """
    Predict diabetic retinopathy from retinal image (BINARY: NO_DR vs DR)
    
    Returns:
    - label: 'NO_DR' or 'DR'
    - severity: Dummy severity for DR cases, 'NO_DR' for healthy
    - confidence: Confidence score
    - raw_prob: Raw probability (0-1) for DR class
    - validation: Image validation results
    """
    # Step 1: Validate image
    validator = RetinalImageValidator()
    validation = validator.validate(image)
    
    if not validation['is_valid']:
        return {
            'error': True,
            'message': 'Invalid retinal image',
            'issues': validation['issues'],
            'validation': validation
        }
    
    # Step 2: Load model
    model = load_dr_model()
    if model is None:
        return {
            'error': True,
            'message': 'Model loading failed',
            'issues': ['Model could not be loaded'],
            'validation': validation
        }
    
    # Step 3: Preprocess and predict (binary output - sigmoid)
    processed = preprocess_image(image)
    dr_probability = float(model.predict(processed, verbose=0)[0][0])  # Probability of DR
    
    # Step 4: Binary classification
    if dr_probability >= THRESHOLD:
        label = "DR"
        # Assign dummy severity for DR cases (random for demo)
        dummy_severity = random.choice(DUMMY_DR_SEVERITIES)
        severity = dummy_severity
        confidence = dr_probability
    else:
        label = "NO_DR"
        severity = "NO_DR"
        confidence = 1 - dr_probability
    
    # Step 5: Quality-adjusted confidence
    quality_penalty = (100 - validation['quality_score']) / 100
    adjusted_confidence = confidence * (1 - quality_penalty * 0.3)
    
    # Step 6: Class probabilities for display
    class_probabilities = {
        "NO_DR": 1 - dr_probability,
        "DR": dr_probability
    }
    
    return {
        'error': False,
        'label': label,
        'confidence': adjusted_confidence,
        'raw_confidence': confidence,
        'raw_probability': dr_probability,
        'severity': severity,
        'predicted_class': 1 if label == "DR" else 0,
        'validation': validation,
        'class_probabilities': class_probabilities
    }

# ------------------------------
# Helper function for backward compatibility
# ------------------------------
def predict_dr_simple(image):
    """Simplified version for backward compatibility"""
    result = predict_dr(image)
    if result.get('error'):
        return "Invalid", 0.0, 0.0, "Invalid", result.get('issues', [])
    
    return (
        result['label'],
        result['confidence'],
        result['raw_confidence'],
        result['severity']
    )