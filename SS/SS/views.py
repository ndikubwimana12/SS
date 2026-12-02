import time
from django.shortcuts import render
from django.http import JsonResponse, StreamingHttpResponse

try:
    from SS.core import detector
except ImportError:
    import threading
    detector = None
    fallback_lock = threading.Lock()
    fallback_alerts = []
    fallback_reports = []
    fallback_sensor_state = {'pir':0,'vib':0,'sound':0,'connected':False}


def dashboard(request):
    return render(request, 'dashboard.html')

def get_alerts(request):
    source_lock = detector.lock if detector else fallback_lock
    with source_lock:
        data = list(reversed((detector.alerts if detector else fallback_alerts)[-100:]))
    return JsonResponse({'alerts': data})

def get_sensors(request):
    source_lock = detector.lock if detector else fallback_lock
    with source_lock:
        s = dict(detector.sensor_state if detector else fallback_sensor_state)
    return JsonResponse({'sensors': s})

def get_report(request, report_id):
    source_lock = detector.lock if detector else fallback_lock
    with source_lock:
        report_source = detector.reports if detector else fallback_reports
        rpt = next((r for r in report_source if r.get('report_id') == report_id), None)
    if rpt:
        return JsonResponse(rpt)
    return JsonResponse({'error': 'Not found'}, status=404)

def _frame_generator():
    while True:
        source_lock = detector.lock if detector else fallback_lock
        with source_lock:
            frame = detector.stream_frame if detector else None
        if frame:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
        time.sleep(0.05)

def live_stream(request):
    return StreamingHttpResponse(
        _frame_generator(),
        content_type='multipart/x-mixed-replace; boundary=frame'
    )
