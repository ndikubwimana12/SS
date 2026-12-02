from django.urls import path
from . import views

urlpatterns = [
    path('',                        views.dashboard,   name='dashboard'),
    path('dashboard-data/',         views.dashboard_data, name='dashboard_data'),
    path('alerts/',                 views.get_alerts,  name='get_alerts'),
    path('sensors/',                views.get_sensors, name='get_sensors'),
    path('sensors/snapshot/',       views.get_sensors_snapshot, name='get_sensors_snapshot'),
    path('report/<str:report_id>/', views.get_report,  name='get_report'),
    path('report-summary/',         views.get_report_summary, name='get_report_summary'),
    path('incident-action/',        views.log_incident_action, name='log_incident_action'),
    path('stream/',                 views.live_stream, name='live_stream'),
    path('stream/<int:camera_id>/', views.live_stream, name='live_stream_cam'),
]
