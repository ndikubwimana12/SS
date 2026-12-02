import json
import logging
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from django.views.decorators.http import require_GET, require_POST


logger = logging.getLogger(__name__)

fallback_lock = threading.Lock()
fallback_alerts = []
fallback_reports = []
fallback_sensor_state = {'pir': 0, 'vib': 0, 'sound': 0, 'connected': False}
try:
    import core.detector as detector
except Exception as e:
    detector = None
    detector_error = str(e)


MEDIA_ROOT = Path(settings.MEDIA_ROOT)
REPORT_DIR = MEDIA_ROOT / 'reports'
ACTION_LOG_FILE = REPORT_DIR / 'incident_actions.json'
STREAM_URL = '/stream/'
LIVE_CAMERA_FRESH_SECONDS = 25
CAMERA_OFFLINE_GRACE_SECONDS = 10
DEFAULT_RANGE = 'day'
DEFAULT_CAMERA_ORDER = [1, 2, 3, 4, 'live']
DEFAULT_CAMERA_LABELS = {
    1: 'USB Camera 1',
    2: 'USB Camera 2',
    3: 'USB Camera 3',
    4: 'USB Camera 4',
    'live': 'Live Camera',
}

RANGE_WINDOWS = {
    'day': timedelta(days=1),
    'week': timedelta(days=7),
    'month': timedelta(days=30),
    'year': timedelta(days=365),
}

RANGE_LABELS = {
    'day': 'Daily',
    'week': 'Weekly',
    'month': 'Monthly',
    'year': 'Yearly',
}

VIDEO_FILE_EXTENSIONS = {'.mp4', '.webm', '.ogg', '.mov', '.m4v', '.avi', '.mkv'}

ACTION_LABELS = {
    'resolve': 'Marked Resolved',
    'followup': 'Follow Up Required',
    'cancel': 'Marked False Alarm',
    'dispatch': 'Security Team Dispatched',
}


def _is_live_camera_source(source):
    if isinstance(source, int):
        return True
    if isinstance(source, str):
        value = source.strip().lower()
        return value.startswith('usb:') or value.startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))
    return False


def _source_display_name(source):
    return f'USB:{source}' if isinstance(source, int) else str(source)


def _camera_key_variants(value):
    if value in (None, ''):
        return []

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        variants = []
        if stripped.lstrip('-').isdigit():
            try:
                variants.append(int(stripped))
            except ValueError:
                pass
        variants.append(stripped)
        return variants

    variants = [value]
    if isinstance(value, int) and not isinstance(value, bool):
        variants.append(str(value))
    return variants


def _camera_config_map():
    try:
        if detector and hasattr(detector, 'get_video_sources_config'):
            source_map = detector.get_video_sources_config()
        else:
            source_map = getattr(detector, 'VIDEO_SOURCES_CONFIG', {}) if detector else {}
    except Exception:
        source_map = {}
    return source_map or {}


def _camera_lookup(mapping, key, default=None):
    if not mapping:
        return default
    for candidate in _camera_key_variants(key):
        if candidate in mapping:
            return mapping.get(candidate)
    return default


def _configured_camera_order():
    source_map = _camera_config_map()
    ordered_keys = list(source_map.keys()) or list(DEFAULT_CAMERA_ORDER)
    order = []
    for key in ordered_keys:
        variants = _camera_key_variants(key)
        if not variants:
            continue
        normalized = variants[0]
        if normalized not in order:
            order.append(normalized)
    return order or list(DEFAULT_CAMERA_ORDER)


def dashboard(request):
    return render(request, 'dashboard.html')


def dashboard_data(request):
    alerts, sensors, cameras = _collect_dashboard_state()
    return JsonResponse({
        'alerts': alerts,
        'sensors': sensors,
        'cameras': cameras,
        'detector': {
            'available': detector is not None,
            'error': detector_error,
        },
    })


def get_alerts(request):
    alerts, _, _ = _collect_dashboard_state()
    return JsonResponse({'alerts': alerts})


def get_sensors(request):
    _, sensors, _ = _collect_dashboard_state()
    return JsonResponse({'sensors': sensors})


def get_sensors_snapshot(request):
    """Get current sensor state snapshot (PIR, vibration, sound, connection status)."""
    _, sensors, _ = _collect_dashboard_state()
    return JsonResponse({
        'snapshot': sensors,
        'timestamp': timezone.localtime().isoformat(),
    })


def get_report(request, report_id):
    raw_report = _find_report(report_id)
    if raw_report:
        payload = _normalize_report_payload(raw_report)
        return JsonResponse(payload)

    alerts, _, _ = _collect_dashboard_state()
    alert = next((item for item in alerts if item.get('report_id') == report_id), None)
    if alert:
        return JsonResponse(alert)

    return JsonResponse({'error': 'Not found'}, status=404)


def get_report_summary(request):
    range_key = _normalize_range_key(request.GET.get('range'))
    payload = _build_summary_report(range_key)
    return JsonResponse(payload)


@csrf_exempt
@require_http_methods(['POST'])
def log_incident_action(request):
    try:
        body = json.loads(request.body.decode('utf-8') or '{}')
    except (TypeError, ValueError, UnicodeDecodeError):
        body = {}

    report_id = str(body.get('report_id') or '').strip()
    action = str(body.get('action') or '').strip().lower()
    note = str(body.get('note') or '').strip()

    if not report_id:
        return JsonResponse({'error': 'Missing report_id'}, status=400)
    if not action:
        return JsonResponse({'error': 'Missing action'}, status=400)

    entry, action_logs = _record_action(report_id, action, note)
    return JsonResponse({
        'ok': True,
        'entry': entry,
        'action_logs': action_logs,
    })


def _frame_generator(camera_id=1):
    """Generate MJPEG frames for a specific camera."""
    max_retries = 3
    retry_count = 0
    fallback_count = 0
    
    # Create a placeholder in case detector doesn't have one
    placeholder = None
    try:
        import numpy as np
        placeholder_arr = np.zeros((240, 320, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', placeholder_arr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        placeholder = jpeg.tobytes()
    except Exception:
        pass
    
    last_frame_id = 0
    while retry_count < max_retries:
        try:
            while True:
                source_lock = detector.lock if detector else fallback_lock
                with source_lock:
                    frame = None
                    if detector:
                        # Try to get frame from stream_frames dict
                        if hasattr(detector, 'stream_frames'):
                            frame = detector.stream_frames.get(camera_id)
                        # Fallback to old stream_frame variable for camera 1
                        if not frame and camera_id == 1 and hasattr(detector, 'stream_frame'):
                            frame = detector.stream_frame
                
                if frame and id(frame) != last_frame_id:
                    last_frame_id = id(frame)
                    fallback_count = 0
                    yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
                elif not frame:
                    # No frame available - use placeholder
                    fallback_count += 1
                    if fallback_count > 100:  # Log every 100 no-frame iterations
                        logger.warning(f'No frame available for camera {camera_id} after 100 iterations')
                        fallback_count = 0
                    
                    if placeholder and id(placeholder) != last_frame_id:
                        last_frame_id = id(placeholder)
                        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + placeholder + b'\r\n'
                
                time.sleep(0.02)
        except GeneratorExit:
            break
        except Exception as e:
            logger.warning(f'Stream {camera_id} error: {e}')
            retry_count += 1
            time.sleep(1)
            continue
        break


def live_stream(request, camera_id=1):
    """Stream MJPEG for a specific camera."""
    default_camera_id = _configured_camera_order()[0] if _configured_camera_order() else 1
    cam_id = _normalize_camera_key(request.GET.get('cam', camera_id), default=default_camera_id)
    
    logger.info(f'Live stream requested for camera {cam_id}')
    response = StreamingHttpResponse(
        _frame_generator(cam_id),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )
    response['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    response['X-Accel-Buffering'] = 'no'
    return response


def _collect_dashboard_state(limit=100):
    raw_alerts, raw_reports, raw_sensors = _get_live_snapshot(limit=limit)
    saved_reports = _load_saved_reports(limit=limit)
    action_map = _load_action_log()

    report_lookup = {}
    for report in [*saved_reports, *raw_reports]:
        report_id = report.get('report_id')
        if report_id:
            report_lookup[report_id] = report

    normalized = {}
    for alert in raw_alerts:
        item = _normalize_alert(alert, report_lookup, action_map)
        key = item.get('report_id') or f"alert-{item.get('ts', 0)}-{len(normalized)}"
        normalized[key] = item

    for report in [*saved_reports, *raw_reports]:
        item = _report_to_alert(report, action_map.get(report.get('report_id'), []))
        key = item.get('report_id')
        if key and key not in normalized:
            normalized[key] = item

    alerts = sorted(
        normalized.values(),
        key=lambda item: item.get('ts') or 0,
        reverse=True,
    )[:limit]

    sensors = _build_sensor_payload(raw_sensors)
    cameras = _build_camera_tiles(alerts)
    return alerts, sensors, cameras


def _get_live_snapshot(limit=100):
    source_lock = detector.lock if detector else fallback_lock
    with source_lock:
        raw_alerts = list((detector.alerts if detector else fallback_alerts)[-limit:])
        raw_reports = list((detector.reports if detector else fallback_reports)[-limit:])
        raw_sensors = dict(detector.sensor_state if detector else fallback_sensor_state)
    return raw_alerts, raw_reports, raw_sensors


def _load_saved_reports(limit=100):
    if not REPORT_DIR.exists():
        return []

    reports = []
    report_paths = sorted(
        REPORT_DIR.glob('report_*.json'),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )[:limit]

    for report_path in report_paths:
        try:
            with report_path.open('r', encoding='utf-8') as handle:
                report = json.load(handle)
        except Exception as exc:  # pragma: no cover - defensive file handling
            logger.warning('Failed to load saved report %s: %s', report_path, exc)
            continue
        if isinstance(report, dict):
            reports.append(report)
    return reports


def _load_action_log():
    if not ACTION_LOG_FILE.exists():
        return {}

    try:
        with ACTION_LOG_FILE.open('r', encoding='utf-8') as handle:
            payload = json.load(handle)
    except Exception as exc:  # pragma: no cover - defensive file handling
        logger.warning('Failed to read action log %s: %s', ACTION_LOG_FILE, exc)
        return {}

    if not isinstance(payload, dict):
        return {}

    action_map = {}
    for report_id, entries in payload.items():
        action_map[str(report_id)] = _normalize_action_logs(entries)
    return action_map


def _record_action(report_id, action, note):
    action_map = _load_action_log()
    entry = {
        'action': action,
        'label': _action_label(action),
        'note': note,
        'timestamp': timezone.localtime().strftime('%Y-%m-%d %H:%M:%S'),
    }

    entries = action_map.setdefault(report_id, [])
    entries.insert(0, entry)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with ACTION_LOG_FILE.open('w', encoding='utf-8') as handle:
        json.dump(action_map, handle, indent=2)

    return entry, entries


def _find_report(report_id):
    _, raw_reports, _ = _get_live_snapshot(limit=200)
    report = next((item for item in raw_reports if item.get('report_id') == report_id), None)
    if report:
        return report

    saved_report = next(
        (item for item in _load_saved_reports(limit=200) if item.get('report_id') == report_id),
        None,
    )
    return saved_report


def _normalize_report_payload(report):
    action_map = _load_action_log()
    alert = _report_to_alert(report, action_map.get(report.get('report_id'), []))
    payload = dict(report)
    payload.update({
        'camera_id': alert.get('camera_id'),
        'threat': alert.get('threat'),
        'description': alert.get('description'),
        'time': alert.get('time'),
        'actions': alert.get('actions'),
        'detections': alert.get('detections'),
        'image': alert.get('image'),
        'action_logs': alert.get('action_logs'),
    })
    return payload


def _normalize_alert(alert, report_lookup, action_map):
    report_id = alert.get('report_id')
    report = report_lookup.get(report_id, {})
    first_detection = (report.get('detections') or [{}])[0]
    location = _normalize_location(_pick(alert.get('location'), report.get('location'), {'site': report.get('site')}))
    timestamp = _pick(alert.get('timestamp'), report.get('timestamp'))

    normalized = {
        'report_id': report_id,
        'camera_id': _normalize_camera_key(_pick(alert.get('camera_id'), report.get('camera_id'))),
        'label': _pick(
            alert.get('label'),
            first_detection.get('label'),
            'sensor_event' if alert.get('category') == 'sensor' else 'incident',
        ),
        'category': _pick(alert.get('category'), first_detection.get('category'), 'sensor'),
        'behaviour': _pick(
            alert.get('behaviour'),
            alert.get('activity'),
            first_detection.get('activity'),
            (report.get('activities') or [None])[0],
            'monitoring',
        ),
        'threat': _pick(alert.get('threat'), alert.get('threat_level'), report.get('threat_level'), 'low'),
        'description': _pick(
            alert.get('description'),
            report.get('scene_description'),
            report.get('description'),
            'No analysis available yet.',
        ),
        'confidence': _pick(alert.get('confidence'), first_detection.get('confidence'), 0),
        'image': _normalize_image(_pick(alert.get('image'), report.get('image'), '')),
        'time': _format_time(timestamp),
        'ts': _coerce_ts(alert.get('ts'), report.get('ts'), timestamp),
        'location': location,
        'is_anomaly': bool(_pick(alert.get('is_anomaly'), report.get('is_anomaly'), False)),
        'sensor_raw': _normalize_sensor_raw(_pick(alert.get('sensor_raw'), report.get('sensor_raw'), {})),
        'evidence': _pick(alert.get('evidence'), report.get('evidence'), []),
        'risk_factors': _pick(alert.get('risk_factors'), report.get('risk_factors'), []),
        'actions': _pick(
            alert.get('actions'),
            alert.get('recommended_actions'),
            report.get('recommended_actions'),
            [],
        ),
        'sensor_summary': _pick(alert.get('sensor_summary'), report.get('sensor_summary'), []),
        'person_count': _pick(alert.get('person_count'), report.get('person_count'), 0),
        'vehicle_count': _pick(alert.get('vehicle_count'), report.get('vehicle_count'), 0),
        'activities': _pick(alert.get('activities'), report.get('activities'), []),
        'detections': _normalize_detections(_pick(alert.get('detections'), report.get('detections'), [])),
        'action_logs': _normalize_action_logs(action_map.get(report_id, [])),
    }
    return normalized


def _report_to_alert(report, action_logs=None):
    first_detection = (report.get('detections') or [{}])[0]
    timestamp = report.get('timestamp')
    return {
        'report_id': report.get('report_id'),
        'camera_id': _normalize_camera_key(report.get('camera_id')),
        'label': _pick(first_detection.get('label'), 'sensor_event'),
        'category': _pick(first_detection.get('category'), 'sensor'),
        'behaviour': _pick(first_detection.get('activity'), (report.get('activities') or [None])[0], 'monitoring'),
        'threat': _pick(report.get('threat_level'), 'low'),
        'description': _pick(report.get('scene_description'), 'No analysis available yet.'),
        'confidence': _pick(first_detection.get('confidence'), 0),
        'image': _normalize_image(report.get('image')),
        'time': _format_time(timestamp),
        'ts': _coerce_ts(report.get('ts'), timestamp),
        'location': _normalize_location(_pick(report.get('location'), {'site': report.get('site')})),
        'is_anomaly': bool(report.get('is_anomaly', False)),
        'sensor_raw': _normalize_sensor_raw(report.get('sensor_raw', {})),
        'evidence': report.get('evidence', []),
        'risk_factors': report.get('risk_factors', []),
        'actions': report.get('recommended_actions', []),
        'sensor_summary': report.get('sensor_summary', []),
        'person_count': report.get('person_count', 0),
        'vehicle_count': report.get('vehicle_count', 0),
        'activities': report.get('activities', []),
        'detections': _normalize_detections(report.get('detections', [])),
        'action_logs': _normalize_action_logs(action_logs or []),
    }


def _normalize_detections(detections):
    normalized = []
    for detection in detections or []:
        bbox_rel = detection.get('bbox_rel')
        if isinstance(bbox_rel, (list, tuple)) and len(bbox_rel) == 4:
            try:
                bbox_rel = [max(0.0, min(1.0, float(value))) for value in bbox_rel]
            except (TypeError, ValueError):
                bbox_rel = None
        else:
            bbox_rel = None

        normalized.append({
            'label': detection.get('label'),
            'category': detection.get('category'),
            'activity': detection.get('activity'),
            'threat_level': detection.get('threat_level'),
            'confidence': detection.get('confidence'),
            'bbox_rel': bbox_rel,
        })
    return normalized


def _build_sensor_payload(raw_sensors):
    connected = bool(raw_sensors.get('connected'))
    sound = _safe_int(raw_sensors.get('sound'))
    pir_values = _expand_sensor_values(raw_sensors.get('pir'))
    vib_values = _expand_sensor_values(raw_sensors.get('vib'))

    return {
        'connected': connected,
        'status_text': 'ESP32 OK' if connected else 'OFFLINE',
        'sound': sound,
        'sound_state': (
            'critical' if sound >= 2500 else
            'high' if sound >= 1200 else
            'normal'
        ),
        'pir_nodes': _build_pir_nodes(pir_values, connected),
        'vibration_nodes': _build_vibration_nodes(vib_values, connected),
        'raw': raw_sensors,
    }


def _build_pir_nodes(values, connected, count=5):
    offline = not connected and not values
    nodes = []
    for index in range(count):
        value = values[index] if index < len(values) else 0
        state = 'offline' if offline else ('triggered' if _is_truthy(value) else 'clear')
        nodes.append({
            'label': f'PIR-{index + 1}',
            'state': state,
        })
    return nodes


def _build_vibration_nodes(values, connected, count=4):
    offline = not connected and not values
    nodes = []
    for index in range(count):
        value = values[index] if index < len(values) else 0
        if offline:
            state = 'offline'
        else:
            state = _normalize_vibration_state(value)
        nodes.append({
            'label': f'VIB-{index + 1}',
            'state': state,
        })
    return nodes


def _camera_registry():
    runtime_map = getattr(detector, 'camera_runtime', {}) if detector else {}
    source_map = _camera_config_map()
    label_map = getattr(detector, 'CAMERA_LABELS', {}) if detector else {}
    ordered_keys = _configured_camera_order()

    registry = []
    for camera_key in ordered_keys:
        runtime = _camera_lookup(runtime_map, camera_key, {}) or {}
        source = _camera_lookup(source_map, camera_key, '')
        registry.append({
            'camera_key': camera_key,
            'label': runtime.get('label') or _camera_lookup(label_map, camera_key) or DEFAULT_CAMERA_LABELS.get(camera_key, f'Camera {camera_key}'),
            'source': source,
            'source_name': runtime.get('source_name') or _source_display_name(source),
            'is_live_source': bool(runtime.get('is_live_source')) or _is_live_camera_source(runtime.get('source_name')) or _is_live_camera_source(source),
            'connected': bool(runtime.get('connected')),
            'last_frame_ts': runtime.get('last_frame_ts') or 0,
        })
    return registry


def _camera_online(camera_meta, now_ts):
    last_frame_ts = float(camera_meta.get('last_frame_ts') or 0)
    if not camera_meta.get('connected'):
        return False
    if not last_frame_ts:
        return True
    return now_ts - last_frame_ts <= CAMERA_OFFLINE_GRACE_SECONDS


def _normalize_camera_key(value, default=None):
    configured = _configured_camera_order()
    for candidate in _camera_key_variants(value):
        if candidate in configured:
            return candidate
    return default


def _stream_source(camera_id):
    return f'{STREAM_URL}?cam={camera_id}'


def _camera_display_source(camera_meta, camera_id):
    source = camera_meta.get('source')
    if isinstance(source, str) and source and not camera_meta.get('is_live_source'):
        if Path(source).suffix.lower() in VIDEO_FILE_EXTENSIONS:
            normalized_source = _normalize_image(source)
            if normalized_source:
                return normalized_source, 'video'
    return _stream_source(camera_id), 'stream'


def _build_camera_tiles(alerts):
    now_ts = time.time()
    tiles = []
    alert_map = {}

    for alert in alerts:
        if not _is_camera_alert(alert):
            continue
        camera_key = _normalize_camera_key(alert.get('camera_id'))
        if camera_key is None or camera_key in alert_map:
            continue
        alert_map[camera_key] = alert

    for slot, camera_meta in enumerate(_camera_registry(), start=1):
        camera_key = camera_meta['camera_key']
        alert = alert_map.get(camera_key)
        has_recent_alert = _is_recent_alert(alert, now_ts)
        is_online = _camera_online(camera_meta, now_ts) or has_recent_alert
        has_detection = bool(is_online and _has_detection(alert) and has_recent_alert)
        status_label = 'LIVE DETECTING' if has_detection else 'LIVE MONITORING' if is_online else 'OFFLINE'
        display_source, render_mode = _camera_display_source(camera_meta, camera_key)

        if is_online or camera_meta.get('connected'):
            tiles.append({
                'camera_id': camera_key,
                'slot': slot,
                'label': camera_meta['label'],
                'source': display_source if is_online else '',
                'preview_source': (alert or {}).get('image', ''),
                'is_live': bool(is_online),
                'is_stream': bool(is_online),
                'render_mode': render_mode,
                'has_detection': has_detection,
                'state': 'alarm' if has_detection else 'clear' if is_online else 'offline',
                'threat': (alert or {}).get('threat', 'low'),
                'badge': ((alert or {}).get('behaviour') or 'monitoring').replace('_', ' ').upper(),
                'status_label': status_label,
                'connection_label': 'ONLINE' if is_online else 'OFFLINE',
                'report_id': (alert or {}).get('report_id', ''),
                'overlay': _build_camera_overlay(alert) if has_detection else None,
                'captured_at': (alert or {}).get('time', ''),
                'is_live_source': camera_meta['is_live_source'],
            })

    tiles.sort(key=lambda item: (not item['has_detection'], not item['is_live'], item['slot']))
    return tiles


def _build_camera_overlay(alert):
    if not alert:
        return None

    detection = next(
        (item for item in alert.get('detections', []) if item.get('bbox_rel')),
        None,
    )
    if not detection:
        return None

    left, top, right, bottom = detection['bbox_rel']
    return {
        'left': round(left * 100, 2),
        'top': round(top * 100, 2),
        'width': round(max(0.06, right - left) * 100, 2),
        'height': round(max(0.08, bottom - top) * 100, 2),
        'label': f"{(detection.get('label') or alert.get('label') or 'Object').title()} {round(detection.get('confidence') or alert.get('confidence') or 0)}%",
    }


def _build_summary_report(range_key):
    incidents, _, _ = _collect_dashboard_state(limit=500)
    now = timezone.localtime()
    start = now - RANGE_WINDOWS[range_key]
    filtered = [
        item for item in incidents
        if (_incident_datetime(item) and _incident_datetime(item) >= start)
    ]

    filtered.sort(key=lambda item: item.get('ts') or 0, reverse=True)

    site_rollup = defaultdict(lambda: {
        'site': 'Unknown Site',
        'incidents': 0,
        'critical': 0,
        'high': 0,
        'medium': 0,
        'low': 0,
        'images': 0,
        'persons': 0,
        'vehicles': 0,
        'actions_logged': 0,
    })
    threat_counter = Counter()
    action_counter = Counter()

    for incident in filtered:
        site = ((incident.get('location') or {}).get('site') or 'Unknown Site').strip() or 'Unknown Site'
        threat = incident.get('threat') or 'low'
        stats = site_rollup[site]
        stats['site'] = site
        stats['incidents'] += 1
        stats[threat] += 1
        stats['images'] += 1 if incident.get('image') else 0
        stats['persons'] += _safe_int(incident.get('person_count'))
        stats['vehicles'] += _safe_int(incident.get('vehicle_count'))
        stats['actions_logged'] += len(incident.get('action_logs') or [])
        threat_counter[threat] += 1
        for entry in incident.get('action_logs') or []:
            action_counter[entry.get('action') or 'logged'] += 1

    site_stats = sorted(
        site_rollup.values(),
        key=lambda item: (-item['incidents'], item['site']),
    )

    incidents_payload = [_report_incident_payload(item) for item in filtered]

    return {
        'range': range_key,
        'range_label': RANGE_LABELS[range_key],
        'generated_at': now.strftime('%Y-%m-%d %H:%M:%S'),
        'generated_date': now.strftime('%d %b %Y'),
        'summary': {
            'total_incidents': len(filtered),
            'critical': threat_counter.get('critical', 0),
            'high': threat_counter.get('high', 0),
            'medium': threat_counter.get('medium', 0),
            'low': threat_counter.get('low', 0),
            'sites': len(site_stats),
            'with_images': sum(1 for incident in filtered if incident.get('image')),
            'logged_actions': sum(len(incident.get('action_logs') or []) for incident in filtered),
            'persons': sum(_safe_int(incident.get('person_count')) for incident in filtered),
            'vehicles': sum(_safe_int(incident.get('vehicle_count')) for incident in filtered),
        },
        'threat_stats': [
            {'key': 'critical', 'label': 'Critical', 'value': threat_counter.get('critical', 0), 'color': '#ef4444'},
            {'key': 'high', 'label': 'High', 'value': threat_counter.get('high', 0), 'color': '#f97316'},
            {'key': 'medium', 'label': 'Medium', 'value': threat_counter.get('medium', 0), 'color': '#eab308'},
            {'key': 'low', 'label': 'Low', 'value': threat_counter.get('low', 0), 'color': '#22c55e'},
        ],
        'site_stats': site_stats,
        'action_stats': [
            {'key': key, 'label': _action_label(key), 'value': value}
            for key, value in action_counter.most_common()
        ],
        'timeline': _build_timeline(filtered, range_key, now, start),
        'incidents': incidents_payload,
    }


def _report_incident_payload(incident):
    location = incident.get('location') or {}
    return {
        'report_id': incident.get('report_id'),
        'camera_id': incident.get('camera_id'),
        'threat': incident.get('threat'),
        'label': incident.get('label'),
        'category': incident.get('category'),
        'behaviour': incident.get('behaviour'),
        'confidence': incident.get('confidence'),
        'time': incident.get('time'),
        'description': incident.get('description'),
        'image': incident.get('image'),
        'location': location,
        'person_count': incident.get('person_count', 0),
        'vehicle_count': incident.get('vehicle_count', 0),
        'sensor_raw': incident.get('sensor_raw') or {},
        'evidence': incident.get('evidence') or [],
        'risk_factors': incident.get('risk_factors') or [],
        'actions': incident.get('actions') or [],
        'action_logs': incident.get('action_logs') or [],
    }


def _build_timeline(incidents, range_key, now, start):
    buckets = {}
    labels = []

    if range_key == 'day':
        current = start.replace(minute=0, second=0, microsecond=0)
        for _ in range(24):
            label = current.strftime('%H:%M')
            buckets[label] = 0
            labels.append((label, current))
            current += timedelta(hours=1)
        formatter = lambda moment: moment.strftime('%H:%M')
    elif range_key == 'week':
        current = start.replace(hour=0, minute=0, second=0, microsecond=0)
        for _ in range(8):
            label = current.strftime('%d %b')
            buckets[label] = 0
            labels.append((label, current))
            current += timedelta(days=1)
        formatter = lambda moment: moment.strftime('%d %b')
    elif range_key == 'month':
        current = start.replace(hour=0, minute=0, second=0, microsecond=0)
        for _ in range(31):
            label = current.strftime('%d %b')
            buckets[label] = 0
            labels.append((label, current))
            current += timedelta(days=1)
        formatter = lambda moment: moment.strftime('%d %b')
    else:
        current = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        current = current.replace(year=current.year - 1) + timedelta(days=1)
        for _ in range(13):
            label = current.strftime('%b %Y')
            buckets[label] = 0
            labels.append((label, current))
            next_month = current.replace(day=28) + timedelta(days=4)
            current = next_month.replace(day=1)
        formatter = lambda moment: moment.strftime('%b %Y')

    for incident in incidents:
        moment = _incident_datetime(incident)
        if not moment:
            continue
        label = formatter(moment)
        if label in buckets:
            buckets[label] += 1

    return [{'label': label, 'value': buckets[label]} for label, _ in labels if label in buckets]


def _incident_datetime(incident):
    ts = incident.get('ts')
    if ts:
        try:
            return timezone.localtime(datetime.fromtimestamp(float(ts), tz=timezone.get_current_timezone()))
        except (TypeError, ValueError, OSError):
            pass

    return _parse_datetime(incident.get('time'))


def _normalize_action_logs(entries):
    normalized = []
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        action = str(entry.get('action') or '').strip().lower()
        normalized.append({
            'action': action,
            'label': entry.get('label') or _action_label(action),
            'note': str(entry.get('note') or '').strip(),
            'timestamp': _format_time(entry.get('timestamp')),
        })
    return normalized


def _normalize_location(value):
    if isinstance(value, dict):
        return {
            'lat': value.get('lat'),
            'lon': value.get('lon'),
            'site': value.get('site') or 'REG Site',
        }
    if value:
        return {'lat': None, 'lon': None, 'site': str(value)}
    return {'lat': None, 'lon': None, 'site': 'REG Site'}


def _normalize_sensor_raw(value):
    if isinstance(value, dict):
        return value
    return {}


def _expand_sensor_values(value):
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, (list, tuple)):
        return list(value)
    if value in (None, ''):
        return []
    return [value]


def _normalize_vibration_state(value):
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {'triggered', 'alarm', 'critical'}:
            return 'triggered'
        if lowered in {'high', 'warn', 'warning'}:
            return 'high'
        return 'normal'
    if isinstance(value, (int, float)):
        if value > 1:
            return 'high'
        return 'triggered' if value else 'normal'
    return 'triggered' if _is_truthy(value) else 'normal'


def _normalize_image(value):
    if not value:
        return ''

    image = str(value)
    if image.startswith(('http://', 'https://', '/media/', '/stream/', 'data:')):
        return image

    try:
        relative = Path(image).resolve().relative_to(MEDIA_ROOT.resolve())
    except Exception:
        return ''
    return f"{settings.MEDIA_URL}{relative.as_posix()}"


def _normalize_range_key(value):
    return value if value in RANGE_WINDOWS else DEFAULT_RANGE


def _parse_datetime(value):
    if not value:
        return None

    if isinstance(value, datetime):
        moment = value
        if timezone.is_naive(moment):
            moment = timezone.make_aware(moment, timezone.get_current_timezone())
        return timezone.localtime(moment)

    text = str(value).strip().replace('T', ' ').replace('_', ' ')
    for fmt in ('%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M', '%d %b %Y %H:%M:%S'):
        try:
            moment = datetime.strptime(text, fmt)
            return timezone.make_aware(moment, timezone.get_current_timezone())
        except ValueError:
            continue
    return None


def _coerce_ts(*values):
    for value in values:
        if value in (None, '', [], {}):
            continue
        if isinstance(value, (int, float)):
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        parsed = _parse_datetime(value)
        if parsed:
            return parsed.timestamp()
    return 0


def _format_time(value):
    if not value:
        return '—'
    if isinstance(value, datetime):
        return timezone.localtime(value).strftime('%Y-%m-%d %H:%M:%S')
    text = str(value).replace('T', ' ').replace('_', ' ')
    return text


def _is_camera_alert(alert):
    if not alert:
        return False
    if alert.get('image') or alert.get('detections'):
        return True
    return (alert.get('category') or '').lower() != 'sensor'


def _is_recent_alert(alert, now_ts):
    if not alert:
        return False
    ts = alert.get('ts') or _coerce_ts(alert.get('time'))
    return bool(ts and now_ts - float(ts) <= LIVE_CAMERA_FRESH_SECONDS)


def _has_detection(alert):
    if not alert:
        return False
    if alert.get('detections'):
        return True
    if alert.get('image'):
        return True
    return (alert.get('category') or '').lower() != 'sensor'


def _action_label(action):
    if action in ACTION_LABELS:
        return ACTION_LABELS[action]
    return str(action or 'Action Logged').replace('_', ' ').title()


def _pick(*values):
    for value in values:
        if value not in (None, '', [], {}):
            return value
    return values[-1] if values else None


def _is_truthy(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'on', 'triggered', 'high', 'active'}
    return bool(value)


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


















"""
views_patch.py — Django Dashboard View Patch
=============================================
Replace / update your existing dashboard_data view with this version.
This ensures the frontend receives is_detecting per camera so the live feed
only shows cameras that are actively detecting someone.

Key additions vs original:
  - camera_runtime dict is sent as 'camera_runtime' in JSON response
  - Each camera object includes 'is_detecting' from detector.camera_runtime
  - 'has_detection' is set from the same source (legacy compat)
  - 'threat' field shows the last threat level for that camera
  - 'source' is set to the MJPEG stream URL for that camera
"""



# ── import from your detector module ──────────────────────────────────────────
# Adjust the import path to match your project structure
from .detector import (
    alerts, reports, stream_frames, stream_frame,
    sensor_state, camera_runtime, camera_is_detecting,
    VIDEO_SOURCES_CONFIG, CAMERA_LABELS,
    lock,
)


def _last_threat_for_camera(camera_id):
    """Return the most recent threat level recorded for a given camera_id."""
    cam_id_str = str(camera_id)
    with lock:
        # Walk alerts in reverse to find latest for this camera
        for alert in reversed(alerts):
            if str(alert.get('camera_id', '')) == cam_id_str:
                return alert.get('threat', 'low')
    return 'low'


def _last_report_id_for_camera(camera_id):
    """Return the most recent report_id for a camera."""
    cam_id_str = str(camera_id)
    with lock:
        for alert in reversed(alerts):
            if str(alert.get('camera_id', '')) == cam_id_str:
                return alert.get('report_id', '')
    return ''


def _build_camera_list(request):
    """Build the camera list with live is_detecting state from detector."""
    cam_list = []
    cam_ids  = list(VIDEO_SOURCES_CONFIG.keys())

    with lock:
        runtime_snapshot = dict(camera_runtime)
        detecting_snapshot = dict(camera_is_detecting)

    for slot_idx, cam_id in enumerate(cam_ids):
        rt = runtime_snapshot.get(cam_id, {})
        is_detecting = rt.get('is_detecting', False) or detecting_snapshot.get(cam_id, False)
        is_live_src  = rt.get('is_live_source', cam_id == 'live')
        is_connected = rt.get('connected', False)
        last_threat  = _last_threat_for_camera(cam_id) if is_detecting else 'low'
        report_id    = _last_report_id_for_camera(cam_id) if is_detecting else ''

        # Stream URL for this camera — used as the <img src> in the live feed
        # Adjust the stream URL pattern to match your Django URL config
        stream_url = request.build_absolute_uri(f'/stream/?cam={cam_id}')

        cam_obj = {
            'camera_id':        cam_id,
            'slot':             slot_idx + 1,
            'label':            CAMERA_LABELS.get(cam_id, f'Camera {cam_id}'),
            'source':           stream_url if is_connected else '',
            'preview_source':   stream_url if is_connected else '',
            'render_mode':      'stream',          # 'stream' = <img> MJPEG, 'video' = <video>
            'is_live':          is_connected,
            'is_live_source':   is_live_src,
            'is_stream':        True,
            'connected':        is_connected,

            # ← KEY FIELDS for live feed gating
            'is_detecting':     is_detecting,
            'has_detection':    is_detecting,      # legacy compat

            'threat':           last_threat,
            'report_id':        report_id,

            # UI labels
            'status_label':     'LIVE DETECTING' if is_detecting else ('MONITORING' if is_connected else 'OFFLINE'),
            'connection_label': 'ONLINE' if is_connected else 'OFFLINE',
            'badge':            last_threat.upper() if is_detecting else ('MONITORING' if is_connected else 'NO SIGNAL'),

            # Overlay placeholder (set by detection logic if needed)
            'overlay':          None,
        }
        cam_list.append(cam_obj)

    return cam_list


def _build_sensor_snapshot():
    """Build the sensor snapshot dict for the frontend."""
    with lock:
        s = dict(sensor_state)

    connected = s.get('connected', False)
    raw_pir   = int(s.get('pir', 0))
    raw_vib   = int(s.get('vib', 0))
    raw_sound = int(s.get('sound', 0))

    SOUND_THRESHOLD = 2500
    sound_state = (
        'critical' if raw_sound >= SOUND_THRESHOLD else
        'high'     if raw_sound >= 1200            else
        'normal'
    )

    # Build per-node states
    pir_nodes = []
    for i in range(5):
        pir_nodes.append({
            'label': f'PIR-{i+1}',
            'state': 'triggered' if raw_pir else ('normal' if connected else 'offline'),
        })

    vib_nodes = []
    for i in range(4):
        vib_nodes.append({
            'label': f'VIB-{i+1}',
            'state': 'triggered' if raw_vib else ('normal' if connected else 'offline'),
        })

    return {
        'connected':      connected,
        'status_text':    'ESP32 OK' if connected else 'OFFLINE',
        'sound':          raw_sound,
        'sound_state':    sound_state,
        'pir_nodes':      pir_nodes,
        'vibration_nodes': vib_nodes,
        'raw': {
            'pir':       raw_pir,
            'vib':       raw_vib,
            'sound':     raw_sound,
            'connected': connected,
        },
    }


@require_GET
def dashboard_data(request):
    """
    Main dashboard polling endpoint.
    Returns: alerts, cameras (with is_detecting), sensors, camera_runtime, detector meta.
    """
    with lock:
        alerts_snapshot = list(alerts[-100:])   # last 100 alerts
        rt_snapshot     = {str(k): dict(v) for k, v in camera_runtime.items()}

    return JsonResponse({
        'alerts':          alerts_snapshot,
        'cameras':         _build_camera_list(request),
        'sensors':         _build_sensor_snapshot(),
        'camera_runtime':  rt_snapshot,          # ← NEW: JS reads is_detecting from here
        'detector': {
            'available': True,
            'error':     '',
        },
    })


# ── MJPEG stream endpoint — one per camera_id ────────────────────────────────
def _mjpeg_generator(camera_id):
    """Generator for MJPEG stream. Yields frames from stream_frames dict."""
    BOUNDARY = b'--frame\r\n'
    HEADER   = b'Content-Type: image/jpeg\r\n\r\n'
    EMPTY_JPEG = _make_empty_jpeg()

    last_ts = 0.0
    while True:
        with lock:
            jpeg = stream_frames.get(camera_id)

        if jpeg and id(jpeg) != last_ts:
            last_ts = id(jpeg)
            yield BOUNDARY + HEADER + jpeg + b'\r\n'
        else:
            # Send empty frame to keep connection alive
            yield BOUNDARY + HEADER + EMPTY_JPEG + b'\r\n'
            import time; time.sleep(0.05)


def _make_empty_jpeg():
    """Return a minimal valid JPEG (black 4x4 pixel)."""
    import cv2
    import numpy as np
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    _, buf = cv2.imencode('.jpg', frame)
    return buf.tobytes()


def camera_stream(request, camera_id):
    """
    MJPEG stream for a single camera.
    URL: /stream/<camera_id>/
    Only streams frames when detector has a frame; otherwise sends keepalive.
    """
    # Normalise camera_id — could be int or 'live'
    try:
        cam_id = int(camera_id)
    except (ValueError, TypeError):
        cam_id = camera_id

    return StreamingHttpResponse(
        _mjpeg_generator(cam_id),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )


# ── Incident action endpoint (unchanged) ─────────────────────────────────────
@csrf_exempt
@require_POST
def incident_action(request):
    """
    POST /incident-action/
    Body: { report_id, action, note }
    Appends action log to the matching alert entry.
    """
    try:
        body = json.loads(request.body)
    except Exception:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    report_id = body.get('report_id', '')
    action    = body.get('action', '')
    note      = body.get('note', '')

    if not report_id or not action:
        return JsonResponse({'error': 'Missing report_id or action'}, status=400)

    from datetime import datetime
    action_labels = {
        'resolve':  'Incident Resolved',
        'followup': 'Follow-Up Assigned',
        'cancel':   'Marked as False Alarm',
        'dispatch': 'Security Dispatched',
    }
    log_entry = {
        'action':    action,
        'label':     action_labels.get(action, action.title()),
        'note':      note,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }

    updated = None
    with lock:
        for alert in alerts:
            if alert.get('report_id') == report_id:
                if 'action_logs' not in alert:
                    alert['action_logs'] = []
                alert['action_logs'].append(log_entry)
                updated = alert
                break

    if updated is None:
        return JsonResponse({'error': 'Report not found'}, status=404)

    return JsonResponse({
        'ok':          True,
        'report_id':   report_id,
        'action_logs': updated.get('action_logs', []),
    })


# ── Report summary endpoint (unchanged structure) ────────────────────────────
@require_GET
def report_summary(request):
    """
    GET /report-summary/?range=day|week|month|year
    Returns aggregated report data for the selected time range.
    """
    from datetime import datetime, timedelta

    range_param = request.GET.get('range', 'day')
    now         = datetime.now()
    range_map   = {'day': 1, 'week': 7, 'month': 30, 'year': 365}
    days        = range_map.get(range_param, 1)
    cutoff      = (now - timedelta(days=days)).timestamp()

    with lock:
        filtered = [a for a in alerts if float(a.get('ts', 0)) >= cutoff]

    threat_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
    sites         = {}
    for a in filtered:
        thr = a.get('threat', 'low')
        if thr in threat_counts: threat_counts[thr] += 1
        site = (a.get('location') or {}).get('site', 'Unknown')
        if site not in sites:
            sites[site] = {'site': site, 'incidents': 0, 'critical': 0, 'high': 0,
                           'medium': 0, 'low': 0, 'persons': 0, 'vehicles': 0}
        sites[site]['incidents'] += 1
        if thr in sites[site]: sites[site][thr] += 1
        sites[site]['persons']  += a.get('person_count', 0)
        sites[site]['vehicles'] += a.get('vehicle_count', 0)

    range_labels = {'day': 'Daily', 'week': 'Weekly', 'month': 'Monthly', 'year': 'Annual'}
    return JsonResponse({
        'range':       range_param,
        'range_label': range_labels.get(range_param, 'Report'),
        'generated_at': now.strftime('%Y-%m-%d %H:%M:%S'),
        'generated_date': now.strftime('%d %B %Y'),
        'summary': {
            'total_incidents': len(filtered),
            **threat_counts,
        },
        'threat_stats': [
            {'key': 'critical', 'label': 'Critical', 'value': threat_counts['critical'], 'color': '#ef4444'},
            {'key': 'high',     'label': 'High',     'value': threat_counts['high'],     'color': '#f97316'},
            {'key': 'medium',   'label': 'Medium',   'value': threat_counts['medium'],   'color': '#eab308'},
            {'key': 'low',      'label': 'Low',      'value': threat_counts['low'],      'color': '#22c55e'},
        ],
        'site_stats': list(sites.values()),
        'incidents':  filtered[-50:],   # last 50 for the report
    })


"""
─────────────────────────────────────────────────────────────────────
DJANGO urls.py — add these URL patterns
─────────────────────────────────────────────────────────────────────
from django.urls import path
from . import views

urlpatterns = [
    path('dashboard-data/',    views.dashboard_data,   name='dashboard_data'),
    path('stream/<camera_id>/',views.camera_stream,    name='camera_stream'),
    path('incident-action/',   views.incident_action,  name='incident_action'),
    path('report-summary/',    views.report_summary,   name='report_summary'),
]
─────────────────────────────────────────────────────────────────────
"""
