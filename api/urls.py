# api/urls.py
from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import (
    CreateAssessmentView, 
    ListAssessmentView,
    RegisterView, 
    AppointmentViewSet,
    TreatmentViewSet
)
from rest_framework_simplejwt.views import (
    TokenObtainPairView,
    TokenRefreshView,
)

# This router creates the /appointments/ and /treatments/ URLs
router = DefaultRouter()
router.register(r'appointments', AppointmentViewSet, basename='appointment')
router.register(r'treatments', TreatmentViewSet, basename='treatment')

urlpatterns = [
    # Auth
    path('register/', RegisterView.as_view(), name='register'),
    path('token/', TokenObtainPairView.as_view(), name='token_obtain_pair'),
    path('token/refresh/', TokenRefreshView.as_view(), name='token_refresh'),

    # Assessments
    path('assessments/create/', CreateAssessmentView.as_view(), name='create-assessment'),
    path('assessments/', ListAssessmentView.as_view(), name='list-assessments'), # <-- This fixes the 404
    
    # Router URLs
    path('', include(router.urls)), # <-- This adds the router
]