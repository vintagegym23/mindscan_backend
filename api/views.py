from rest_framework import generics, permissions, viewsets
from django.contrib.auth.models import User
from .models import Assessment, Appointment, Treatment
from .serializers import (
    RegisterSerializer,
    AssessmentSerializer,
    AppointmentSerializer,
    TreatmentSerializer
)

# --- New Imports for the ML Model ---
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2  # This is the opencv-python library
from django.conf import settings
import os
import io # For handling the in-memory image file

# --- Load Your Trained Model ---
MODEL_PATH = os.path.join(settings.BASE_DIR, 'mindscan_transfer_model.h5')
try:
    model = load_model(MODEL_PATH)
    print(f"Successfully loaded model from {MODEL_PATH}")
except Exception as e:
    print(f"--- ERROR LOADING MODEL ---")
    print(f"Could not load model from {MODEL_PATH}: {e}")
    print("API will use placeholder data.")
    model = None

# These labels MUST match the order they were trained on (alphabetical order)
CLASS_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
# --- End Model Loading ---


def preprocess_image(image_file):
    """
    Converts an in-memory image file into the 48x48 RGB
    format the VGG16 model expects.
    """
    # Read the file's content into memory
    in_memory_file = io.BytesIO(image_file.read())
    
    # Decode it as an image using OpenCV
    file_bytes = np.asarray(bytearray(in_memory_file.read()), dtype=np.uint8)
    
    # 1. Decode the byte array into a COLOR image (IMREAD_COLOR)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        print("--- ERROR: Could not decode image ---")
        return None

    # 2. Resize to 48x48
    resized_img = cv2.resize(img, (48, 48))
    
    # 3. Normalize pixel values
    normalized_img = resized_img / 255.0
    
    # 4. Reshape for the model
    reshaped_img = np.expand_dims(normalized_img, axis=0) 
    
    return reshaped_img

def get_assessment_details(emotion_label):
    """
    Converts a predicted emotion label into the score, severity,
    and recommendations for the frontend.
    """
    if emotion_label == 'happy':
        return {
            "score": 15,
            "severity": "Minimal",
            "reco": [
                "You seem to be in a good place! Keep up the great work.",
                "Continue practicing mindfulness and engaging in hobbies you enjoy."
            ]
        }
    elif emotion_label == 'neutral' or emotion_label == 'surprise':
        return {
            "score": 40,
            "severity": "Minimal",
            "reco": [
                "Your expression appears neutral. It's a good time to check in with yourself.",
                "Consider taking a short walk or journaling your thoughts."
            ]
        }
    elif emotion_label == 'sad' or emotion_label == 'fear':
        return {
            "score": 65,
            "severity": "Moderate",
            "reco": [
                "It seems like you might be feeling down or anxious.",
                "Consider reaching out to a friend or family member for support.",
                "Scheduling an appointment with a therapist could be beneficial."
            ]
        }
    elif emotion_label == 'angry' or emotion_label == 'disgust':
        return {
            "score": 85,
            "severity": "Severe",
            "reco": [
                "Your expression suggests strong feelings of distress or anger.",
                "It's important to talk to someone right away.",
                "Please consider scheduling an appointment with a psychiatrist or therapist soon."
            ]
        }
    else:
        # A fallback just in case
        return {
            "score": 50,
            "severity": "Moderate",
            "reco": ["Could not determine specific recommendations.", "Please try again."]
        }


class RegisterView(generics.CreateAPIView):
    queryset = User.objects.all()
    serializer_class = RegisterSerializer
    permission_classes = [permissions.AllowAny] # Anyone can register

# --- ADDED ListAssessmentView ---
class ListAssessmentView(generics.ListAPIView):
    """
    Provides a read-only endpoint to list all assessments
    for the currently authenticated user.
    """
    serializer_class = AssessmentSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return Assessment.objects.filter(user=self.request.user).order_by('-created_at')
# --- END of ListAssessmentView ---

class CreateAssessmentView(generics.CreateAPIView):
    queryset = Assessment.objects.all()
    serializer_class = AssessmentSerializer
    permission_classes = [permissions.IsAuthenticated]

    # --- THIS METHOD INCLUDES DEBUGGING PRINT STATEMENTS ---
    def perform_create(self, serializer):
        image = self.request.data.get('image')

        print("\n--- New Request ---")
        if not image:
            print("ERROR: No image received!")
            serializer.save(user=self.request.user, score=0, severity="Error", recommendations=["No image provided."])
            return

        print(f"Received image: {image.name}, size: {image.size} bytes")

        if model:
            try:
                processed_img = preprocess_image(image)

                if processed_img is None:
                    print("ERROR: Image preprocessing failed.")
                    raise ValueError("Could not process the uploaded image.")

                print(f"Preprocessed image shape: {processed_img.shape}, min value: {np.min(processed_img):.4f}, max value: {np.max(processed_img):.4f}")

                prediction = model.predict(processed_img)
                formatted_prediction = [f"{p:.4f}" for p in prediction[0]]
                print(f"Raw prediction array: {formatted_prediction}")

                predicted_index = np.argmax(prediction)
                predicted_emotion = CLASS_LABELS[predicted_index]
                print(f"Predicted index: {predicted_index}, Predicted emotion: {predicted_emotion}")

                details = get_assessment_details(predicted_emotion)
                print(f"Mapped details: {details}")

                serializer.save(
                    user=self.request.user,
                    score=details["score"],
                    severity=details["severity"],
                    recommendations=details["reco"]
                )
            except Exception as e:
                print(f"--- ERROR during prediction: {e} ---")
                serializer.save(
                    user=self.request.user,
                    score=0,
                    severity="Error",
                    recommendations=["An error occurred during analysis."]
                )
        else:
            print("Warning: Model not found. Using placeholder data.")
            serializer.save(
                user=self.request.user,
                score=50,
                severity="Moderate",
                recommendations=["Placeholder: Model not loaded."]
            )

# --- THESE ARE YOUR VIEWSETS FOR APPOINTMENTS/TREATMENTS ---
class AppointmentViewSet(viewsets.ModelViewSet):
    serializer_class = AppointmentSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return Appointment.objects.filter(user=self.request.user).order_by('-appointment_date')

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)

class TreatmentViewSet(viewsets.ModelViewSet):
    serializer_class = TreatmentSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return Treatment.objects.filter(user=self.request.user).order_by('-start_date')

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)