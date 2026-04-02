# api/models.py
from django.db import models
from django.contrib.auth.models import User

# Updated Assessment model
class Assessment(models.Model):
    # Field name changed from severity_level to severity to match the frontend
    SEVERITY_CHOICES = [
        ('Minimal', 'Minimal'),
        ('Moderate', 'Moderate'),
        ('Severe', 'Severe'),
    ]
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    image = models.ImageField(upload_to='assessments/')
    score = models.IntegerField()
    severity = models.CharField(max_length=50, choices=SEVERITY_CHOICES)
    # Changed to JSONField to store the list of recommendations
    recommendations = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f'Assessment for {self.user.username} on {self.created_at.strftime("%Y-%m-%d")}'

# New Appointment model
class Appointment(models.Model):
    STATUS_CHOICES = [
        ('Upcoming', 'Upcoming'),
        ('Completed', 'Completed'),
        ('Cancelled', 'Cancelled'),
    ]
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    doctor_name = models.CharField(max_length=255)
    appointment_date = models.DateTimeField()
    status = models.CharField(max_length=50, choices=STATUS_CHOICES, default='Upcoming')
    notes = models.TextField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f'Appointment for {self.user.username} with {self.doctor_name}'

# New Treatment model
class Treatment(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, default='')
    start_date = models.DateTimeField(auto_now_add=True)
    has_feedback = models.BooleanField(default=False)
    feedback_text = models.TextField(blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f'Treatment "{self.name}" for {self.user.username}'