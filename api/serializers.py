# api/serializers.py
from rest_framework import serializers
from django.contrib.auth.models import User
# Make sure to import all your models
from .models import Assessment, Appointment, Treatment 

class RegisterSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ('id', 'username', 'email', 'password')
        extra_kwargs = {'password': {'write_only': True}}

    def create(self, validated_data):
        user = User.objects.create_user(
            validated_data['username'],
            validated_data['email'],
            validated_data['password']
        )
        return user

class UserSerializer(serializers.ModelSerializer):
    class Meta:
        model = User
        fields = ['id', 'username']

# Updated to use 'image.url' to provide a URL string to the frontend
class AssessmentSerializer(serializers.ModelSerializer):
    user = UserSerializer(read_only=True)
    image_url = serializers.ImageField(source='image', read_only=True)

    class Meta:
        model = Assessment
        fields = [
            'id',
            'user',
            'image',            # For write operations (uploading)
            'image_url',        # For read operations (displaying)
            'score',
            'severity',
            'recommendations',
            'created_at'
        ]
        # 'image' is now write_only as the frontend will read from 'image_url'
        extra_kwargs = {
            'image': {'write_only': True},
            'score': {'read_only': True},
            'severity': {'read_only': True},
            'recommendations': {'read_only': True}
        }

# --- This is the class you were missing ---
# New serializer for the Appointment model
class AppointmentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Appointment
        fields = '__all__'
        read_only_fields = ['user'] # User will be set automatically

# --- This is also the class you were missing ---
# New serializer for the Treatment model
class TreatmentSerializer(serializers.ModelSerializer):
    class Meta:
        model = Treatment
        fields = '__all__'
        read_only_fields = ['user'] # User will be set automatically