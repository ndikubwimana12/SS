# Power Infrastructure Vandalism Detection Prototype

This project demonstrates an AI-based system for detecting vandalism in power infrastructure using video surveillance, anomaly detection, GPS tracking, and instant alerts.

## Features

- **AI-Powered Video Surveillance**: Uses YOLOv8 for real-time object detection (person, car, motorcycle, truck, bus).
- **Anomaly Detection**: Identifies suspicious patterns like multiple detections in a short time window.
- **GPS Location Tracking**: Simulates precise GPS coordinates for infrastructure sites.
- **Instant Alerts**: Sends email notifications (SMS via Twilio can be added).
- **Centralized Dashboard**: Web interface for monitoring detections with location data.
- **Remote Deployment**: Containerized with Docker for edge deployment in remote environments.

## Setup

1. open terminal and type cd SS
2. type this **.venv\Scripts\Activate**
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. then type again cd SIS

5. Run the application:
   ```
   python manage.py runserver
   ```

6. Access the dashboard at `http://127.0.0.1:8000`.

## Docker Deployment

For remote environments:

1. Build and run with Docker Compose:
   ```
   docker-compose up --build
   ```

2. Access at `http://localhost:8000`.

## Configuration

- **Anomaly Thresholds**: Adjust `ANOMALY_WINDOW` and `MAX_DETECTIONS_IN_WINDOW` in `detector.py`.
- **GPS Location**: Update `INFRASTRUCTURE_LOCATION` in `detector.py` for real coordinates.
- **Alerts**: Configure Twilio for SMS in `settings.py`.

## Prototype Notes

- Uses mock GPS and video file for demonstration.
- Email alerts are implemented; SMS can be added with Twilio.
- Designed for power infrastructure sites but adaptable to other use cases.