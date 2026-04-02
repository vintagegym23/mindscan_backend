from django.contrib import admin

# Register your models here.
from django.contrib import admin
from .models import Assessment # Import our Assessment model

# Register the model with the admin site
admin.site.register(Assessment)