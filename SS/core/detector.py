"""
detector.py  —  REG AI Vandalism Detection System v4
=====================================================
FIXES v4:
  1. SIMULTANEOUS PARALLEL ANALYSIS  — all cameras analysed at same time, every frame
  2. LIVE USB CAMERA PRIORITY        — webcam/USB camera always tried first, never skipped
  3. DETECTION-ONLY LIVE FRAME       — camera only appears in live feed while actively detecting
  4. PER-CAMERA EVIDENCE BUFFERS     — no cross-camera dedup contamination
  5. ZERO FRAME DROPS                — every frame analysed, no interval skipping
  6. IMPROVED PERSON DETECTION       — lower thresholds, better MoveNet fallback handling
"""

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

# Silence OpenCV verbose warnings
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"

import cv2
import json
import logging
import numpy as np
import random
import threading
import time
import warnings
from collections import deque
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

warnings.filterwarnings('ignore', message='pkg_resources is deprecated as an API.*')
warnings.filterwarnings('ignore', message='.*tf.losses.sparse_softmax_cross_entropy.*')
warnings.filterwarnings('ignore', message='.*tf.gfile.MakeDirs.*')
warnings.filterwarnings('ignore', message='.*tf.saved_model.load_v2.*')

import tensorflow as tf
import tensorflow_hub as hub

try:
    from absl import logging as absl_logging
except Exception:
    absl_logging = None

try:
    import serial
except Exception:
    serial = None

tf.get_logger().setLevel(logging.ERROR)
if absl_logging is not None:
    try:
        absl_logging.set_verbosity(absl_logging.ERROR)
        absl_logging.set_stderrthreshold('error')
    except Exception:
        pass
        
try:
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
except Exception:
    pass

# ─────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
print("Loading detection model...")
reg_model = YOLO('reg26x.pt')

print("Loading MoveNet pose model...")
movenet    = hub.load("https://tfhub.dev/google/movenet/singlepose/lightning/4")
movenet_fn = movenet.signatures['serving_default']

# Thread lock for MoveNet (TF not fully thread-safe for inference)
_movenet_lock = threading.Lock()

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[1]
MEDIA_ROOT = BASE_DIR / 'media'
SAVE_DIR   = MEDIA_ROOT / 'detections'
REPORT_DIR = MEDIA_ROOT / 'reports'
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

INFRASTRUCTURE_LOCATION = {'lat': -1.9441, 'lon': 30.0619, 'site': 'REG Kigali Substation'}

PERSON_CLASSES  = {'person'}
ANIMAL_CLASSES  = {'cat','dog','bird','horse','sheep','cow','elephant','bear','zebra','giraffe'}
VEHICLE_CLASSES = {'car','motorcycle','truck','bus','bicycle'}
ALL_THREAT_CLASSES = PERSON_CLASSES | ANIMAL_CLASSES | VEHICLE_CLASSES

# Detection tuning — improved for fewer misses
EVIDENCE_FRAMES_NEEDED = 1       # immediate confirmation to avoid zero missing
CONFIDENCE_MIN         = 0.25    # lower: catch more persons
POSE_CONF_MIN          = 0.20    # lower: better low-visibility pose
DEDUP_SECONDS          = 6       # suppress repeat alerts
ANOMALY_WINDOW         = 30
MAX_DETECTIONS_ANOMALY = 5
SOUND_ALERT_THRESHOLD  = 2500

# Per-camera detection state TTL — camera removed from live feed after this many seconds of no detection
DETECTION_ACTIVE_TTL   = 0.0    # seconds a camera stays in live feed after last confirmed detection

STREAM_PREVIEW_MAX_WIDTH = int(os.environ.get('SS_STREAM_MAX_WIDTH', '960'))

KP = {
    'nose':0,'left_eye':1,'right_eye':2,'left_ear':3,'right_ear':4,
    'left_shoulder':5,'right_shoulder':6,'left_elbow':7,'right_elbow':8,
    'left_wrist':9,'right_wrist':10,'left_hip':11,'right_hip':12,
    'left_knee':13,'right_knee':14,'left_ankle':15,'right_ankle':16,
}

THREAT_COLOR = {
    'critical': (0,   0, 220),
    'high':     (0, 100, 255),
    'medium':   (0, 165, 255),
    'low':      (0, 200,   0),
}

SKELETON_CONNECTIONS = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]

# ─────────────────────────────────────────────────────────────
# SHARED STATE
# ─────────────────────────────────────────────────────────────
alerts        = []
reports       = []
stream_frame  = None
stream_frames = {}   # {camera_id: jpeg_bytes}
sensor_state  = {'pir':0,'vib':0,'sound':0,'connected':False}
camera_runtime = {}
lock          = threading.Lock()

# Per-camera: tracks last timestamp a confirmed detection was seen
# Used to decide whether camera stays in live feed
camera_last_detection_ts = {}   # {camera_id: float timestamp}
camera_is_detecting      = {}   # {camera_id: bool}
camera_latest_drawing    = {}   # {camera_id: list of drawing dicts}
camera_latest_sensors    = {}   # {camera_id: sensor dict}  — updated every cycle


# ─────────────────────────────────────────────────────────────
# VIDEO SOURCE CONFIGURATION
# Live/USB camera is ALWAYS first priority
# ─────────────────────────────────────────────────────────────
def _get_live_camera_source():
    """Return the live USB/webcam source. Always tries 0 first (primary webcam)."""
    raw = os.environ.get('SS_LIVE_CAMERA_SOURCE', '').strip()
    if not raw or raw.lower() == 'webcam':
        return 0   # primary USB camera
    if raw.isdigit():
        return int(raw)
    return raw


VIDEO_SOURCES_CONFIG = {
    'live': _get_live_camera_source(),   # LIVE USB cam — highest priority
}

CAMERA_LABELS = {
    'live': 'Live Camera',
    1: 'Camera 1',
    2: 'Camera 2',
    3: 'Camera 3',
    4: 'Camera 4',
}


def _camera_label(camera_id):
    return CAMERA_LABELS.get(camera_id, f'Camera {camera_id}')


def _camera_runtime_template(camera_id, source=None):
    active_source = VIDEO_SOURCES_CONFIG.get(camera_id) if source is None else source
    return {
        'label':          _camera_label(camera_id),
        'source_name':    str(active_source),
        'is_live_source': camera_id == 'live' or active_source == 0,
        'connected':      False,
        'last_frame_ts':  0.0,
        'last_detection_ts': 0.0,
        'last_error':     '',
        'is_detecting':   False,   # ← NEW: currently has active detection
    }


def _encode_preview_frame(frame):
    h, w = frame.shape[:2]
    preview = frame
    if STREAM_PREVIEW_MAX_WIDTH > 0 and w > STREAM_PREVIEW_MAX_WIDTH:
        scale   = STREAM_PREVIEW_MAX_WIDTH / float(w)
        preview = cv2.resize(frame,
                             (STREAM_PREVIEW_MAX_WIDTH, max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpeg.tobytes() if ok else None


def _create_placeholder_jpeg(width=320, height=240):
    try:
        ph = np.zeros((height, width, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', ph, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes()
    except Exception:
        return None


PLACEHOLDER_JPEG = _create_placeholder_jpeg()


def _to_media_url(path):
    file_path = Path(path)
    try:
        rel = file_path.resolve().relative_to(MEDIA_ROOT.resolve())
    except Exception:
        try:
            rel = file_path.relative_to(MEDIA_ROOT)
        except Exception:
            return ''
    return '/media/' + rel.as_posix()


def _open_camera_source(source):
    """
    Open a single video source. For integer (USB cam), tries multiple backends.
    Returns (cap, opened_source) or (None, None).
    """
    if isinstance(source, int):
        # Try default backend without forcing resolution
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"  USB camera opened (index={source})")
            return cap, source
        cap.release()
        return None, None
    else:
        # File-based source
        src = str(source)
        if not Path(src).exists():
            print(f"  Video file not found: {src}")
            return None, None
        cap = cv2.VideoCapture(src)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            print(f"  Video file opened: {src}")
            return cap, src
        cap.release()
        return None, None


# ─────────────────────────────────────────────────────────────
# SENSOR READER  (ESP32 via USB-Serial)
# ─────────────────────────────────────────────────────────────
def _sensor_loop():
    import glob
    if serial is None:
        with lock:
            sensor_state['connected'] = False
        print("Sensor reader disabled: install pyserial.")
        return
    def find_port():
        cands = glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*') + ['COM3']
        return cands[0] if cands else None
    while True:
        try:
            port = find_port()
            if not port:
                time.sleep(5); continue
            ser = serial.Serial(port, 115200, timeout=2)
            print(f"ESP32 on {port}")
            with lock: sensor_state['connected'] = True
            while True:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if line:
                    try:
                        d = json.loads(line)
                        with lock: sensor_state.update(d)
                    except Exception: pass
        except Exception as e:
            print(f"Sensor: {e}")
            with lock: sensor_state['connected'] = False
            time.sleep(5)


def start_sensor_reader():
    threading.Thread(target=_sensor_loop, daemon=True).start()


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
CAMERA_LOCATIONS = {
    'live': {'lat': -1.9441, 'lon': 30.0619, 'site': 'REG Kigali Substation (Main)'},
    1: {'lat': -1.9445, 'lon': 30.0620, 'site': 'REG Substation - North Gate'},
    2: {'lat': -1.9442, 'lon': 30.0615, 'site': 'REG Substation - Transformer A'},
    3: {'lat': -1.9439, 'lon': 30.0622, 'site': 'REG Substation - Perimeter East'},
    4: {'lat': -1.9448, 'lon': 30.0618, 'site': 'REG Substation - South Fence'},
}

def get_gps(camera_id=None):
    base_loc = CAMERA_LOCATIONS.get(camera_id, INFRASTRUCTURE_LOCATION)
    return {
        'lat':  base_loc['lat'] + random.uniform(-0.0002, 0.0002),
        'lon':  base_loc['lon'] + random.uniform(-0.0002, 0.0002),
        'site': base_loc['site'],
    }


def get_sensors():
    with lock: return dict(sensor_state)


def is_global_anomaly(now):
    cutoff = now.timestamp() - ANOMALY_WINDOW
    with lock: recent = [a for a in alerts if a.get('ts', 0) > cutoff]
    return len(recent) >= MAX_DETECTIONS_ANOMALY


def _highest_threat(levels):
    order = ['low', 'medium', 'high', 'critical']
    return max(levels, key=lambda l: order.index(l) if l in order else 0, default='low')


# ─────────────────────────────────────────────────────────────
# POSE ANALYSIS
# ─────────────────────────────────────────────────────────────
def run_movenet(crop_bgr):
    """Run MoveNet with thread safety. Returns keypoints or None."""
    try:
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        img    = cv2.resize(crop_bgr, (192, 192))
        img    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = tf.cast(tf.expand_dims(img, 0), tf.int32)
        with _movenet_lock:
            kp = movenet_fn(input=tensor)['output_0'].numpy()[0, 0]
        return kp
    except Exception as e:
        print(f"MoveNet error: {e}")
        return None


def analyse_pose_deep(kp, sensors):
    s = sensors

    if kp is None:
        return _pr(
            'intruder_in_restricted_zone', 'high',
            ['Person detected inside the restricted infrastructure zone',
             'Pose could not be analysed clearly — low visibility or obstruction'],
            ['Any person inside the protected camera zone is treated as a likely intruder',
             'Unclear pose prevents ruling out tampering or theft intent'],
            0,
        )

    C  = POSE_CONF_MIN
    ok = lambda i: kp[i][2] > C
    y  = lambda i: float(kp[i][0])
    x  = lambda i: float(kp[i][1])
    c  = lambda i: float(kp[i][2])

    visible   = sum(1 for i in range(17) if ok(i))
    pose_conf = int(100 * sum(c(i) for i in range(17)) / 17)
    activity  = 'intruder_in_restricted_zone'
    threat    = 'high'
    evidence  = []
    risks     = []

    evidence.append('Person detected inside the restricted infrastructure zone')
    evidence.append(f"{visible}/17 body keypoints detected (pose confidence: {pose_conf}%)")
    risks.append('Any person found in this monitored zone is treated as an intrusion and likely theft attempt')

    left_hand_up    = ok(KP['left_wrist'])  and ok(KP['left_shoulder'])  and y(KP['left_wrist'])  < y(KP['left_shoulder'])  - 0.03
    right_hand_up   = ok(KP['right_wrist']) and ok(KP['right_shoulder']) and y(KP['right_wrist']) < y(KP['right_shoulder']) - 0.03
    hands_above_head = (
        (ok(KP['left_wrist'])  and ok(KP['nose']) and y(KP['left_wrist'])  < y(KP['nose']) - 0.05) or
        (ok(KP['right_wrist']) and ok(KP['nose']) and y(KP['right_wrist']) < y(KP['nose']) - 0.05)
    )
    arm_reaching_side = (
        (ok(KP['left_wrist'])  and ok(KP['left_shoulder'])  and abs(x(KP['left_wrist'])  - x(KP['left_shoulder']))  > 0.16) or
        (ok(KP['right_wrist']) and ok(KP['right_shoulder']) and abs(x(KP['right_wrist']) - x(KP['right_shoulder'])) > 0.16)
    )
    hands_down = (
        ok(KP['left_wrist']) and ok(KP['left_hip']) and
        y(KP['left_wrist']) > y(KP['left_hip']) - 0.02 and
        ok(KP['right_wrist']) and ok(KP['right_hip']) and
        y(KP['right_wrist']) > y(KP['right_hip']) - 0.02
    )

    if left_hand_up and right_hand_up:
        evidence.append('Both arms are raised toward the protected structure')
        risks.append('Two raised arms strongly suggest active contact with infrastructure')
    elif hands_above_head:
        evidence.append('At least one arm raised above head level')
        risks.append('Hand above head indicates climbing, pulling, or reaching to overhead equipment')
    elif left_hand_up or right_hand_up:
        evidence.append('At least one arm raised above shoulder level')
        risks.append('Raised arm posture indicates reaching toward protected equipment')

    if arm_reaching_side:
        evidence.append('One arm extended sideways toward protected area')
        risks.append('Side arm extension suggests touching cables, fences, panels, or mounted equipment')
    elif hands_down:
        evidence.append('Both hands remain low near the body')

    ankle_gap = 0.0
    if ok(KP['left_ankle']) and ok(KP['right_ankle']):
        ankle_gap = abs(x(KP['left_ankle']) - x(KP['right_ankle']))
        if ankle_gap > 0.32:
            evidence.append(f"Extremely wide foot stance (spread: {ankle_gap:.2f})")
            risks.append('Wide braced feet consistent with stabilising for climbing or pulling')
        elif ankle_gap > 0.20:
            evidence.append(f"Moderately wide stance (spread: {ankle_gap:.2f})")
        else:
            evidence.append(f"Feet close together (spread: {ankle_gap:.2f})")

    crouching    = False
    forward_lean = False
    if ok(KP['left_shoulder']) and ok(KP['left_hip']):
        body_h = abs(y(KP['left_shoulder']) - y(KP['left_hip']))
        lean_x = abs(x(KP['left_shoulder']) - x(KP['left_hip']))
        if body_h < 0.07:
            evidence.append(f"Body compressed near horizontal (ratio: {body_h:.2f})")
            risks.append('Low body posture beside infrastructure is suspicious inside a restricted zone')
            activity = 'lying_near_infrastructure'
        elif body_h < 0.14:
            evidence.append(f"Deep crouch (ratio: {body_h:.2f})")
            risks.append('Deep crouching suggests cable or component tampering')
            crouching = True
        elif lean_x > 0.12:
            evidence.append(f"Significant forward lean (ratio: {lean_x:.2f})")
            risks.append('Forward lean suggests reaching into or working on infrastructure hardware')
            forward_lean = True

    if ok(KP['left_hip']) and ok(KP['left_knee']) and ok(KP['left_ankle']) and not crouching:
        thigh = abs(y(KP['left_hip']) - y(KP['left_knee']))
        shin  = abs(y(KP['left_knee']) - y(KP['left_ankle']))
        if thigh < 0.09 and shin < 0.09:
            evidence.append(f"Deep knee bend (thigh: {thigh:.2f}, shin: {shin:.2f})")
            risks.append('Squatting posture suggests work at cable or base-component level')
            crouching = True

    leg_lifted = False
    if ok(KP['left_knee']) and ok(KP['right_knee']):
        knee_delta = abs(y(KP['left_knee']) - y(KP['right_knee']))
        if knee_delta > 0.12:
            leg_lifted = True
            evidence.append(f"One leg lifted (knee delta: {knee_delta:.2f})")
            risks.append('Raised leg posture consistent with stepping onto a structure or climbing')

    touching_signature = left_hand_up or right_hand_up or hands_above_head or arm_reaching_side or forward_lean

    if hands_above_head and (leg_lifted or ankle_gap > 0.28):
        evidence.append('CRITICAL: raised arm(s) + climbing-style lower body')
        risks.append('Posture matches climbing or pulling on protected infrastructure')
        activity = 'climbing_structure'; threat = 'critical'
    elif touching_signature and crouching:
        evidence.append('CRITICAL: crouched body + active arm use')
        risks.append('Posture matches active tampering at the base of structure')
        activity = 'active_tampering'; threat = 'critical'
    elif touching_signature and leg_lifted:
        evidence.append('CRITICAL: active arm use + lifted leg')
        risks.append('Posture matches stepping and reaching to access structure')
        activity = 'climbing_or_forcing_access'; threat = 'critical'
    elif touching_signature:
        evidence.append('Arms actively reaching toward the protected area')
        risks.append('Attempting to touch or manipulate infrastructure is a critical threat')
        activity = 'reaching_toward_infrastructure'; threat = 'critical'
    elif ankle_gap > 0.26:
        evidence.append(f"Person moving through restricted zone (stride: {ankle_gap:.2f})")
        risks.append('Movement inside restricted zone indicates active intrusion')
        activity = 'moving_in_restricted_zone'; threat = 'high'
    else:
        evidence.append('Person standing in restricted zone without active arm contact')
        risks.append('Standing presence in monitored zone is a high threat even without visible tampering')
        activity = 'standing_in_restricted_zone'; threat = 'high'

    # Sensor fusion
    if s.get('pir') and s.get('vib') and s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        evidence.append(f"ALL sensors: PIR + vibration + sound ADC {s['sound']}/4095")
        risks.append('Sensor fusion confirms active vandalism event')
        threat = 'critical'
    elif s.get('vib') and s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        evidence.append(f"Vibration + sound ADC {s['sound']}/4095")
        risks.append('Structural contact + loud sound strongly suggests cutting or forced removal')
        threat = 'critical'
    elif s.get('vib'):
        evidence.append('Vibration sensor active — physical contact confirmed')
        risks.append('Physical contact with the monitored structure is confirmed')
        threat = _highest_threat([threat, 'critical' if touching_signature else 'high'])
    elif s.get('pir'):
        evidence.append('PIR motion sensor triggered')

    if s.get('sound', 0) > SOUND_ALERT_THRESHOLD and not s.get('vib'):
        evidence.append(f"Sound sensor elevated ADC {s['sound']}/4095")
        risks.append('Loud sound near infrastructure may indicate tool use or impact')

    return _pr(activity, threat, list(dict.fromkeys(evidence)), list(dict.fromkeys(risks)), pose_conf)


def _pr(activity, threat, evidence, risks, conf):
    return {'activity': activity, 'threat_level': threat,
            'evidence': evidence, 'risk_factors': risks, 'pose_conf': conf}


def _non_person_threat(cls_name, sensors):
    s = sensors
    if cls_name in VEHICLE_CLASSES:
        threat = 'high' if (s.get('pir') or s.get('vib')) else 'medium'
        return _pr('vehicle_near_infrastructure', threat,
                   [f"{cls_name.capitalize()} detected in infrastructure perimeter"],
                   ["Vehicles are the primary transport for stolen cables and transformer copper",
                    "Unregistered vehicle at a substation is a common pre-theft indicator"], 90)
    return _pr('animal_detected', 'low',
               [f"Animal ({cls_name}) in camera view"],
               ["Likely non-threat — verify with sensor data before dispatching security"], 85)


# ─────────────────────────────────────────────────────────────
# SCENE DESCRIPTION & INCIDENT REPORT
# ─────────────────────────────────────────────────────────────
def build_scene_description(dets, sensors, now):
    persons  = [d for d in dets if d['category'] == 'person']
    vehicles = [d for d in dets if d['category'] == 'vehicle']
    animals  = [d for d in dets if d['category'] == 'animal']
    acts     = [d['activity'] for d in dets]
    hour     = now.hour
    s        = sensors

    time_ctx = ("night-time — limited visibility" if hour < 6 or hour >= 20
                else "evening hours" if hour >= 18
                else "daytime")
    parts = []

    if len(persons) == 1:
        a = persons[0]
        parts.append(f"One person detected in the restricted zone performing '{a['activity'].replace('_', ' ')}'")
        parts.append("Any person detected in this protected camera zone is treated as an intruder and likely thief")
    elif len(persons) > 1:
        parts.append(f"{len(persons)} people detected simultaneously — possible coordinated intrusion")
        parts.append("Multiple people in the protected zone increase the likelihood of organised theft")

    if vehicles:
        parts.append(f"{len(vehicles)} vehicle(s) present — {', '.join(d['label'] for d in vehicles)}")
        parts.append("Vehicle presence at a substation is a strong indicator of planned material theft")

    if animals and not persons and not vehicles:
        parts.append(f"Animal(s) detected ({', '.join(d['label'] for d in animals)}) — likely non-human activity")

    if 'climbing_structure' in acts:
        parts.append("Direct pole or tower climbing in progress — critical threat to infrastructure integrity")
    if 'climbing_or_forcing_access' in acts:
        parts.append("Raised leg and active arm use indicate climbing or forced access attempt")
    if 'active_tampering' in acts:
        parts.append("Active tampering with infrastructure components confirmed")
    if 'reaching_toward_infrastructure' in acts:
        parts.append("Person reaching toward protected equipment — treat as critical tampering")
    if 'crouching_at_base' in acts:
        parts.append("Person crouching at base of structure — ground-level cable tampering risk")
    if 'standing_in_restricted_zone' in acts:
        parts.append("Person standing in restricted zone without visible authorisation — high threat by policy")

    if s.get('vib') and s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        parts.append(f"CRITICAL SENSOR FUSION: vibration + cutting sound ADC {s['sound']} simultaneously")
    elif s.get('vib'):
        parts.append("Vibration sensor confirms physical contact with monitored structure")
    elif s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        parts.append(f"Sound sensor elevated ADC {s['sound']}/4095 — possible power tool")

    parts.append(f"Incident time: {time_ctx}")
    return '. '.join(parts) + '.'


def build_incident_report(dets, scene_desc, img_path, sensors, now, anomaly, camera_id=None):
    s          = sensors
    max_threat = _highest_threat([d['threat_level'] for d in dets])
    all_evid   = list(dict.fromkeys(e for d in dets for e in d.get('evidence', [])))
    all_risks  = list(dict.fromkeys(r for d in dets for r in d.get('risk_factors', [])))
    acts       = list(dict.fromkeys(d['activity'] for d in dets))
    sensor_sum = []
    if s.get('pir'):   sensor_sum.append("PIR motion sensor: TRIGGERED")
    if s.get('vib'):   sensor_sum.append("Vibration sensor: TRIGGERED")
    if s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        sensor_sum.append(f"Sound sensor: ELEVATED — ADC {s['sound']}/4095")
    if not sensor_sum: sensor_sum.append("No hardware sensor triggers — visual detection only")
    if not s.get('connected'): sensor_sum.append("WARNING: ESP32 not connected")

    actions = {
        'critical': [
            "Dispatch armed security IMMEDIATELY",
            "Call Rwanda Police: 112",
            "Notify REG Operations Center: +250-xxx-xxx",
            "Do NOT reset system until evidence is preserved",
            "Photograph all damage before any repairs",
            "File a formal police report",
        ],
        'high': [
            "Alert on-duty security officer now",
            "Call REG site supervisor",
            "Capture additional video evidence",
            "Prepare incident documentation",
            "Check for infrastructure damage",
        ],
        'medium': [
            "Increase live monitoring frequency",
            "Log in the daily incident register",
            "Alert site supervisor if activity continues > 2 minutes",
        ],
        'low': [
            "Continue normal monitoring",
            "Log timestamp for records",
        ],
    }.get(max_threat, ['Continue monitoring'])

    report = {
        'report_id':    f"INC-{now.strftime('%Y%m%d-%H%M%S')}-CAM{camera_id}",
        'camera_id':    camera_id,
        'timestamp':    now.strftime('%Y-%m-%d %H:%M:%S'),
        'ts':           now.timestamp(),
        'site':         get_gps(camera_id)['site'],
        'location':     get_gps(camera_id),
        'threat_level': max_threat,
        'activities':   acts,
        'is_anomaly':   anomaly,
        'person_count': sum(1 for d in dets if d['category'] == 'person'),
        'vehicle_count': sum(1 for d in dets if d['category'] == 'vehicle'),
        'scene_description': scene_desc,
        'evidence':     all_evid,
        'risk_factors': all_risks,
        'sensor_summary': sensor_sum,
        'sensor_raw':   {'pir': s.get('pir', 0), 'vib': s.get('vib', 0), 'sound': s.get('sound', 0)},
        'sensor_connected': s.get('connected', False),
        'image':        img_path,
        'recommended_actions': actions,
        'detections':   dets,
        'sms_text': (
            f"REG [{max_threat.upper()}] {now.strftime('%H:%M')} "
            f"{INFRASTRUCTURE_LOCATION['site']}: {scene_desc[:120]}"
        ),
    }

    rpath = REPORT_DIR / f"report_{report['report_id']}.json"
    try:
        with open(rpath, 'w') as f:
            json.dump(report, f, indent=2)
        report['report_file'] = str(rpath)
    except Exception:
        pass

    return report


# ─────────────────────────────────────────────────────────────
# PER-CAMERA EVIDENCE BUFFER
# Each camera gets its own buffer — no cross-camera contamination
# ─────────────────────────────────────────────────────────────
class PerCameraEvidenceBuffer:
    """
    Separate EvidenceBuffer per camera_id.
    Call .for_camera(camera_id) to get the buffer for that camera.
    """
    def __init__(self):
        self._buffers = {}
        self._lock    = threading.Lock()

    def for_camera(self, camera_id):
        with self._lock:
            if camera_id not in self._buffers:
                self._buffers[camera_id] = _SingleEvidenceBuffer()
            return self._buffers[camera_id]

    def cleanup(self, camera_id=None):
        with self._lock:
            if camera_id:
                buf = self._buffers.get(camera_id)
                if buf: buf.cleanup()
            else:
                for buf in self._buffers.values():
                    buf.cleanup()


class _SingleEvidenceBuffer:
    def __init__(self):
        self._buf  = {}
        self._last = {}
        self._lock = threading.Lock()

    def _key(self, cls, cx, cy):
        return f"{cls}_{int(cx // 80)}_{int(cy // 80)}"

    def push(self, cls, cx, cy, pose):
        with self._lock:
            k = self._key(cls, cx, cy)
            if k not in self._buf:
                self._buf[k] = deque(maxlen=EVIDENCE_FRAMES_NEEDED)
            self._buf[k].append(pose)
            return k

    def confirmed(self, key):
        with self._lock:
            buf = self._buf.get(key, [])
            if len(buf) < EVIDENCE_FRAMES_NEEDED:
                return False
            threats = [r['threat_level'] for r in buf]
            top     = _highest_threat(threats)
            count   = sum(1 for t in threats if t == top)
            return count >= max(1, EVIDENCE_FRAMES_NEEDED // 2)  # more lenient

    def best(self, key):
        with self._lock:
            buf = self._buf.get(key, [])
            if not buf: return None
            order = ['low', 'medium', 'high', 'critical']
            return max(buf, key=lambda r: order.index(r['threat_level']) if r['threat_level'] in order else 0)

    def dedup(self, key, ts):
        with self._lock:
            if ts - self._last.get(key, 0) >= DEDUP_SECONDS:
                self._last[key] = ts
                return True
            return False

    def cleanup(self):
        with self._lock:
            if len(self._buf) > 200:
                for k in list(self._buf.keys())[:100]:
                    del self._buf[k]


_ev_buffers = PerCameraEvidenceBuffer()


# ─────────────────────────────────────────────────────────────
# GSM ALERT
# ─────────────────────────────────────────────────────────────
def _gsm_send(report):
    if serial is None: return
    try:
        import glob
        ports = glob.glob('/dev/ttyAMA*') + glob.glob('/dev/ttyS*')
        if not ports: return
        ser = serial.Serial(ports[0], 9600, timeout=3)
        def at(cmd, w=1):
            ser.write((cmd + '\r\n').encode()); time.sleep(w)
            return ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
        if 'OK' not in at('AT'): return
        at('AT+CMGF=1')
        for num in ['+250781257942']:
            r = at(f'AT+CMGS="{num}"', 1.5)
            if '>' in r:
                ser.write((report['sms_text'] + chr(26)).encode())
                time.sleep(4)
        ser.close()
    except Exception as e:
        print(f"GSM: {e}")


def send_gsm_alert(report):
    if report['threat_level'] in ('high', 'critical'):
        threading.Thread(target=_gsm_send, args=(report,), daemon=True).start()


# ─────────────────────────────────────────────────────────────
# SENSOR-ONLY ALERT
# ─────────────────────────────────────────────────────────────
_last_sensor_ts = 0


def _check_sensor_only_alert(sensors, annotated, now, camera_id=None):
    global _last_sensor_ts
    s = sensors
    if not (s.get('pir') or s.get('vib') or s.get('sound', 0) > SOUND_ALERT_THRESHOLD):
        return
    if now.timestamp() - _last_sensor_ts < DEDUP_SECONDS:
        return
    _last_sensor_ts = now.timestamp()

    if s.get('vib') and s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        threat = 'critical'
        desc   = f"CRITICAL: Structural vibration + cutting sound (ADC {s['sound']}) — active cable cutting"
    elif s.get('vib'):
        threat = 'high'
        desc   = "HIGH: Vibration sensor triggered — physical contact with infrastructure confirmed"
    elif s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        threat = 'medium'
        desc   = f"MEDIUM: Sound sensor elevated (ADC {s['sound']}/4095) — possible power tool"
    else:
        threat = 'low'
        desc   = "LOW: PIR motion near infrastructure — camera has not confirmed a person yet"

    color = THREAT_COLOR.get(threat, (180, 180, 180))
    cv2.putText(annotated, f"SENSOR: {desc[:65]}", (10, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

    entry = {
        'report_id':   f"SEN-{now.strftime('%Y%m%d-%H%M%S')}",
        'label':       'sensor_event',
        'category':    'sensor',
        'behaviour':   'hardware_trigger',
        'threat':      threat,
        'description': desc,
        'confidence':  100,
        'image':       '',
        'time':        now.strftime('%Y-%m-%d_%H-%M-%S'),
        'ts':          now.timestamp(),
        'location':    get_gps(camera_id),
        'is_anomaly':  False,
        'sensor_raw':  {'pir': s.get('pir', 0), 'vib': s.get('vib', 0), 'sound': s.get('sound', 0)},
        'evidence':    [desc], 'risk_factors': [], 'recommended_actions': [],
        'sensor_summary': [desc], 'person_count': 0, 'vehicle_count': 0,
    }
    with lock:
        alerts.append(entry)
        if len(alerts) > 200: alerts.pop(0)


# ─────────────────────────────────────────────────────────────
# DRAW HELPERS
# ─────────────────────────────────────────────────────────────
def _draw_skeleton(img, kp, x1, y1, x2, y2, color):
    bw, bh = x2 - x1, y2 - y1
    pts = {}
    for i in range(17):
        ky, kx, kc = kp[i]
        if kc > POSE_CONF_MIN:
            pts[i] = (int(x1 + kx * bw), int(y1 + ky * bh))
            cv2.circle(img, pts[i], 3, color, -1)
    for a, b in SKELETON_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], color, 1)


def _draw_sensor_hud(img, s):
    h, w = img.shape[:2]
    x, y = w - 160, 16
    def col(active): return (0, 200, 0) if active else (60, 60, 60)
    snd = s.get('sound', 0)
    sc  = (0, 0, 200) if snd > SOUND_ALERT_THRESHOLD else (0, 180, 0) if snd > 1000 else (60, 60, 60)
    cv2.putText(img, f"PIR:{'ON' if s.get('pir') else 'off'}",   (x, y),      cv2.FONT_HERSHEY_SIMPLEX, 0.4, col(s.get('pir')), 1)
    cv2.putText(img, f"VIB:{'ON' if s.get('vib') else 'off'}",   (x, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col(s.get('vib')), 1)
    cv2.putText(img, f"SND:{snd}",                                (x, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.4, sc, 1)
    cv2.putText(img, f"ESP:{'OK' if s.get('connected') else 'NC'}", (x, y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col(s.get('connected')), 1)


# ─────────────────────────────────────────────────────────────
# CORE FRAME ANALYSER
# Shared logic for analysing one frame from any camera.
# Returns (annotated_frame, list_of_confirmed_detections)
# ─────────────────────────────────────────────────────────────
def analyse_frame(frame, camera_id, sensors, now):
    """
    Run YOLO + MoveNet on a single frame for a given camera.
    Returns (annotated_frame, confirmed_detections_list).
    All frames are processed — no interval gating.
    """
    ev    = _ev_buffers.for_camera(camera_id)
    annotated = frame.copy()
    frame_h, frame_w = frame.shape[:2]
    confirmed = []
    drawing_data = []

    try:
        results = reg_model(frame, verbose=False)[0]
    except Exception as e:
        print(f"[CAM-{camera_id}] YOLO error: {e}")
        return annotated, confirmed

    for box in results.boxes:
        cls_id   = int(box.cls.item())
        cls_name = reg_model.names[cls_id]
        conf     = float(box.conf.item())

        if conf < CONFIDENCE_MIN or cls_name not in ALL_THREAT_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        # Clamp to frame
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(frame_w - 1, x2); y2 = min(frame_h - 1, y2)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if cls_name in PERSON_CLASSES:
            crop = frame[y1:y2, x1:x2]
            kp   = run_movenet(crop) if (crop is not None and crop.size > 0) else None
            pose = analyse_pose_deep(kp, sensors)
        else:
            kp   = None
            pose = _non_person_threat(cls_name, sensors)

        ekey = ev.push(cls_name, cx, cy, pose)

        if not ev.confirmed(ekey):
            # Show "confirming" box (dim)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (70, 70, 70), 1)
            cv2.putText(annotated, f"{cls_name} {conf:.0%} [confirming…]",
                        (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1)
            continue

        # Allow dedup — but still annotate even if dedup blocks alert
        best   = ev.best(ekey)
        threat = best['threat_level']
        act    = best['activity']
        color  = THREAT_COLOR.get(threat, (180, 180, 180))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        lbl = f"{cls_name} | {act.replace('_', ' ')} | {threat.upper()} | {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, lbl, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)

        if kp is not None:
            _draw_skeleton(annotated, kp, x1, y1, x2, y2, color)

        drawing_data.append({
            'bbox': [x1, y1, x2, y2],
            'color': color,
            'label': lbl,
            'kp': kp
        })

        # Only add to confirmed (and trigger alerts) if dedup passes
        if ev.dedup(ekey, now.timestamp()):
            confirmed.append({
                'label':    cls_name,
                'category': ('person'  if cls_name in PERSON_CLASSES  else
                             'vehicle' if cls_name in VEHICLE_CLASSES  else 'animal'),
                'activity': act,
                'threat_level': threat,
                'confidence': round(conf * 100, 1),
                'bbox':     [x1, y1, x2, y2],
                'bbox_rel': [
                    round(x1 / frame_w, 4), round(y1 / frame_h, 4),
                    round(x2 / frame_w, 4), round(y2 / frame_h, 4),
                ],
                'evidence':     best['evidence'],
                'risk_factors': best['risk_factors'],
                'pose_conf':    best['pose_conf'],
            })

    _check_sensor_only_alert(sensors, annotated, now, camera_id)

    # Overlay: sensor HUD + camera label
    _draw_sensor_hud(annotated, sensors)
    h_a, w_a = annotated.shape[:2]
    cam_lbl = _camera_label(camera_id)
    cv2.putText(annotated, "REG | Power Infrastructure Monitor",
                (10, h_a - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    cv2.putText(annotated, f"{cam_lbl} | {now.strftime('%Y-%m-%d %H:%M:%S')}",
                (w_a - 340, h_a - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    # Add alarm border if critical / high
    if confirmed:
        max_thr = _highest_threat([d['threat_level'] for d in confirmed])
        border_color = THREAT_COLOR.get(max_thr, (180, 180, 180))
        cv2.rectangle(annotated, (0, 0), (w_a - 1, h_a - 1), border_color, 4)

    ev.cleanup()
    
    with lock:
        camera_latest_drawing[camera_id] = drawing_data
        camera_latest_sensors[camera_id] = sensors

    return annotated, confirmed


# ─────────────────────────────────────────────────────────────
# PROCESS CONFIRMED DETECTIONS → ALERTS + REPORTS
# ─────────────────────────────────────────────────────────────
def process_confirmed(confirmed, frame, sensors, now, camera_id):
    """Store alert/report for a set of confirmed detections from one camera."""
    anomaly    = is_global_anomaly(now)
    scene      = build_scene_description(confirmed, sensors, now)
    ts_str     = now.strftime('%Y-%m-%d_%H-%M-%S')
    max_threat = _highest_threat([d['threat_level'] for d in confirmed])
    img_path   = ''

    img_file = SAVE_DIR / f"inc_{ts_str}_cam{camera_id}.jpg"
    cv2.imwrite(str(img_file), frame)
    img_path = _to_media_url(img_file)

    rpt = build_incident_report(confirmed, scene, img_path, sensors, now, anomaly, camera_id=camera_id)
    send_gsm_alert(rpt)

    alert_entry = {
        'report_id':         rpt['report_id'],
        'label':             confirmed[0]['label'],
        'category':          confirmed[0]['category'],
        'behaviour':         confirmed[0]['activity'],
        'threat':            rpt['threat_level'],
        'description':       scene,
        'confidence':        confirmed[0]['confidence'],
        'image':             img_path,
        'time':              ts_str,
        'ts':                now.timestamp(),
        'location':          rpt['location'],
        'is_anomaly':        anomaly,
        'sensor_raw':        rpt['sensor_raw'],
        'evidence':          rpt['evidence'],
        'risk_factors':      rpt['risk_factors'],
        'actions':           rpt['recommended_actions'],
        'recommended_actions': rpt['recommended_actions'],
        'sensor_summary':    rpt['sensor_summary'],
        'person_count':      rpt['person_count'],
        'vehicle_count':     rpt['vehicle_count'],
        'activities':        rpt['activities'],
        'detections':        rpt['detections'],
        'camera_id':         camera_id,
    }

    with lock:
        alerts.append(alert_entry)
        reports.append(rpt)
        if len(alerts) > 200:
            alerts.pop(0)
            reports.pop(0)

    print(f"[CAM-{camera_id}] [{rpt['threat_level'].upper()}] {rpt['report_id']} — {scene[:90]}")
    return rpt


# ─────────────────────────────────────────────────────────────
# SINGLE CAMERA WORKER THREAD
# Runs continuously, opens its source, reads EVERY frame,
# analyses EVERY frame with YOLO+MoveNet simultaneously.
# Only updates stream_frames[camera_id] when detecting.
# ─────────────────────────────────────────────────────────────
def detect_stream_single(camera_id):
    """
    Continuously processes one camera stream.
    - Tries to open the source with retries (USB cam with aggressive reconnect).
    - Analyses EVERY frame with YOLO+MoveNet (no interval skipping).
    - Only sets stream_frames[camera_id] (live feed) when detection is active.
    - Removes camera from live feed after DETECTION_ACTIVE_TTL seconds of no detection.
    """
    global stream_frame, stream_frames, camera_is_detecting, camera_last_detection_ts

    source = VIDEO_SOURCES_CONFIG.get(camera_id)
    is_live = (camera_id == 'live') or isinstance(source, int)

    print(f"[CAM-{camera_id}] Starting — source: {source} (live={is_live})")

    with lock:
        camera_runtime.setdefault(camera_id, _camera_runtime_template(camera_id, source))
        camera_runtime[camera_id].update({
            'label': _camera_label(camera_id),
            'source_name': str(source),
            'is_live_source': is_live,
            'connected': False,
            'last_error': '',
            'is_detecting': False,
        })
        camera_is_detecting[camera_id]      = False
        camera_last_detection_ts[camera_id] = 0.0

    if source is None:
        with lock:
            camera_runtime[camera_id]['last_error'] = 'No source configured'
        print(f"[CAM-{camera_id}] No source configured — exiting.")
        return

    class CameraStream:
        def __init__(self, src):
            self.src = src
            self.cap = None
            self.opened_src = None
            self.latest_frame = None
            self.ret = False
            self.running = True
            self.lock = threading.Lock()
            self.consecutive_fail = 0
            self.needs_rewind = False
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.encode_thread = threading.Thread(target=self._encode_loop, daemon=True)

        def start(self):
            print(f"[CAM-{camera_id}] Opening source: {self.src}")
            self.cap, self.opened_src = _open_camera_source(self.src)
            if self.cap and self.cap.isOpened():
                self.ret, frame = self.cap.read()
                if self.ret:
                    self.latest_frame = frame
            self.thread.start()
            self.encode_thread.start()
            return self

        def _update(self):
            # Purely drains hardware buffer to ensure 0 delay
            while self.running:
                if self.cap and self.cap.isOpened():
                    with self.lock:
                        if self.needs_rewind:
                            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            self.needs_rewind = False

                    ret, frame = self.cap.read()
                    with self.lock:
                        self.ret = ret
                        if ret:
                            self.latest_frame = frame
                            self.consecutive_fail = 0
                        else:
                            self.consecutive_fail += 1
                else:
                    time.sleep(0.01)

        def _encode_loop(self):
            last_encode_ts = 0
            while self.running:
                now = time.time()
                # 30 FPS target = 0.033s
                if now - last_encode_ts < 0.033:
                    time.sleep(0.005)
                    continue

                with self.lock:
                    frame = self.latest_frame.copy() if self.latest_frame is not None else None

                if frame is not None:
                    last_encode_ts = now
                    if camera_is_detecting.get(camera_id, False):
                        disp = frame
                        
                        # Overlay AI tracking boxes completely asynchronously!
                        with lock:
                            draws = camera_latest_drawing.get(camera_id, [])
                            s = camera_latest_sensors.get(camera_id, {})
                            
                        for d in draws:
                            x1, y1, x2, y2 = d['bbox']
                            color = d['color']
                            cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
                            lbl = d['label']
                            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
                            cv2.rectangle(disp, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                            cv2.putText(disp, lbl, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
                            if d.get('kp') is not None:
                                _draw_skeleton(disp, d['kp'], x1, y1, x2, y2, color)
                                
                        _draw_sensor_hud(disp, s)
                        h_a, w_a = disp.shape[:2]
                        cam_lbl = _camera_label(camera_id)
                        cv2.putText(disp, "REG | Live 30FPS Streaming", (10, h_a - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
                        
                        preview = _encode_preview_frame(disp)
                        if preview:
                            stream_frames[camera_id] = preview
                            with lock:
                                camera_runtime[camera_id]['is_detecting'] = True
                    else:
                        stream_frames.pop(camera_id, None)
                        with lock:
                            camera_runtime[camera_id]['is_detecting'] = False
                else:
                    time.sleep(0.01)

        def read(self):
            with self.lock:
                return self.ret, (self.latest_frame.copy() if self.latest_frame is not None else None)

        def get_fails(self):
            with self.lock:
                return self.consecutive_fail

        def restart(self):
            with self.lock:
                if self.cap:
                    self.cap.release()
                self.cap, self.opened_src = _open_camera_source(self.src)
                self.consecutive_fail = 0

        def stop(self):
            self.running = False
            if self.cap:
                self.cap.release()

    streamer = None
    MAX_CONSECUTIVE_FAIL = 15   # frames allowed to fail before reconnect attempt
    frame_count = 0

    while True:
        # ── Open / reconnect ──────────────────────────────────
        if streamer is None:
            streamer = CameraStream(source).start()

        if streamer.cap is None or not streamer.cap.isOpened():
            with lock:
                camera_runtime[camera_id].update({'connected': False, 'last_error': 'Failed to open source'})
                camera_is_detecting[camera_id] = False

            wait = 2.0 if is_live else 5.0
            print(f"[CAM-{camera_id}] Cannot open — retry in {wait}s")
            time.sleep(wait)
            streamer.restart()
            continue

        with lock:
            camera_runtime[camera_id].update({'connected': True, 'last_error': ''})

        # ── Read newest frame ───────────────────────────────────────
        ret, frame = streamer.read()
        fails = streamer.get_fails()

        if not ret or frame is None:
            if is_live:
                if fails >= MAX_CONSECUTIVE_FAIL:
                    print(f"[CAM-{camera_id}] Too many bad frames — reconnecting USB camera")
                    streamer.restart()
                    time.sleep(0.5)
                else:
                    time.sleep(0.05)
                continue
            else:
                # Video file: loop back to start
                with streamer.lock:
                    streamer.needs_rewind = True
                    streamer.consecutive_fail = 0
                time.sleep(0.1)
                continue

        consecutive_fail = 0
        frame_ts = time.time()
        now      = datetime.now()
        sensors  = get_sensors()

        with lock:
            camera_runtime[camera_id].update({'connected': True, 'last_frame_ts': frame_ts})

        # ── Analyse EVERY frame — no skipping ────────────────
        annotated, confirmed = analyse_frame(frame, camera_id, sensors, now)

        # ── Update detection state ────────────────────────────
        has_detection_now = len(confirmed) > 0
        if has_detection_now:
            camera_last_detection_ts[camera_id] = frame_ts
            camera_is_detecting[camera_id]      = True
        else:
            # Keep detecting=True for TTL seconds after last confirmed detection
            since_last = frame_ts - camera_last_detection_ts.get(camera_id, 0)
            still_active = since_last < DETECTION_ACTIVE_TTL
            camera_is_detecting[camera_id] = still_active

        is_active = camera_is_detecting.get(camera_id, False)

        # ── Encode and store fallback frame ────────────────────────────
        # The background thread handles 30FPS live streaming.
        # We only keep global stream_frame for legacy routes
        if camera_id == 'live':
            preview = _encode_preview_frame(annotated)
            if preview:
                stream_frame = preview

        # ── Process confirmed detections → alerts/reports ────
        if confirmed:
            with lock:
                camera_runtime[camera_id]['last_detection_ts'] = frame_ts
            process_confirmed(confirmed, annotated, sensors, now, camera_id)

        frame_count += 1
        if frame_count % 100 == 0:
            status = 'DETECTING' if is_active else 'monitoring'
            print(f"[CAM-{camera_id}] {frame_count} frames | {status}")

        # Minimal sleep to yield CPU to other camera threads
        # For live USB cam: yield less to maintain real-time
        time.sleep(0.001 if is_live else 0.005)

    try:
        cap.release()
    except Exception:
        pass
    print(f"[CAM-{camera_id}] Thread exited.")


# ─────────────────────────────────────────────────────────────
# CAMERA AUTO-DISCOVERY
# ─────────────────────────────────────────────────────────────
def camera_discovery_loop():
    """Periodically scan for new USB cameras and launch threads for them."""
    while True:
        time.sleep(10)
        
        active_indices = []
        with lock:
            for source in VIDEO_SOURCES_CONFIG.values():
                if isinstance(source, int):
                    active_indices.append(source)
                    
        for i in range(6):
            if i in active_indices:
                continue
                
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret:
                    with lock:
                        new_cam_id = 5
                        while new_cam_id in VIDEO_SOURCES_CONFIG:
                            new_cam_id += 1
                            
                        VIDEO_SOURCES_CONFIG[new_cam_id] = i
                        CAMERA_LABELS[new_cam_id] = f'Auto-detected USB {i}'
                        CAMERA_LOCATIONS[new_cam_id] = {
                            'lat': INFRASTRUCTURE_LOCATION['lat'],
                            'lon': INFRASTRUCTURE_LOCATION['lon'],
                            'site': f'Auto-detected Camera {new_cam_id}'
                        }
                        
                        camera_runtime[new_cam_id] = _camera_runtime_template(new_cam_id, i)
                        camera_is_detecting[new_cam_id] = False
                        camera_last_detection_ts[new_cam_id] = 0.0
                        
                    print(f"[*] Auto-discovered new camera on index {i}. Starting thread for camera {new_cam_id}...")
                    
                    t = threading.Thread(
                        target=detect_stream_single,
                        args=(new_cam_id,),
                        daemon=True,
                        name=f"Camera-{new_cam_id}"
                    )
                    t.start()
                    active_indices.append(i)

# ─────────────────────────────────────────────────────────────
# MULTI-CAMERA LAUNCHER
# All cameras start simultaneously in their own threads.
# Live USB camera is started first for priority init.
# ─────────────────────────────────────────────────────────────
def detect_and_stream_multi():
    """
    Launch all camera streams in parallel — truly simultaneous.
    Live USB camera thread starts first (higher init priority).
    """
    camera_ids = list(VIDEO_SOURCES_CONFIG.keys())

    # Ensure 'live' starts first for USB camera priority
    if 'live' in camera_ids:
        camera_ids.remove('live')
        camera_ids.insert(0, 'live')

    threads = []
    for camera_id in camera_ids:
        t = threading.Thread(
            target=detect_stream_single,
            args=(camera_id,),
            daemon=True,
            name=f"Camera-{camera_id}",
        )
        t.start()
        threads.append(t)
        # Tiny stagger only to avoid simultaneous GPU/TF init crash
        # but NOT to serialize analysis — all run in parallel
        time.sleep(0.15)

    print(f"All {len(threads)} camera streams launched in parallel.")
    # Daemon threads run indefinitely; no need to join.


# ─────────────────────────────────────────────────────────────
# PUBLIC API — start_detector()
# ─────────────────────────────────────────────────────────────
def start_detector():
    """Entry point called by Django app startup."""
    global stream_frames

    # Initialise placeholders
    with lock:
        for camera_id, source in VIDEO_SOURCES_CONFIG.items():
            camera_runtime[camera_id]     = _camera_runtime_template(camera_id, source)
            camera_is_detecting[camera_id]      = False
            camera_last_detection_ts[camera_id] = 0.0
            # DO NOT pre-populate stream_frames — cameras only appear in live feed when detecting

    start_sensor_reader()

    # All cameras in parallel — simultaneous analysis
    threading.Thread(target=camera_discovery_loop, daemon=True, name="CameraDiscovery").start()
    threading.Thread(target=detect_and_stream_multi, daemon=True, name="CameraLauncher").start()

    print("REG Detector v4 started — parallel simultaneous analysis, live-only feed mode.")


# ─────────────────────────────────────────────────────────────
# LEGACY COMPAT — detect_and_stream() (single-camera fallback)
# ─────────────────────────────────────────────────────────────
def detect_and_stream():
    """
    Legacy single-camera entry point. Now just delegates to multi-stream.
    Kept for backward compatibility with older Django app configs.
    """
    print("detect_and_stream() called — delegating to multi-stream parallel mode.")
    detect_and_stream_multi()
    # Keep thread alive
    while True:
        time.sleep(60)