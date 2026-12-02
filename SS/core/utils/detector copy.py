"""
detector.py  —  REG AI Vandalism Detection System v3
=====================================================
Improvements:
  1. DEEP SCENE ANALYSIS  — multi-frame evidence accumulation, rich descriptions
  2. SMART CAPTURE GATING — only save/alert after N consistent frames
  3. SENSOR FUSION        — PIR + vibration + sound escalate threat levels
  4. FULL INCIDENT REPORT — structured, detailed, saved as JSON per event
"""

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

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

# ─────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────
print("Loading detection model...")
reg_model = YOLO('reg26x.pt')

print(" Loading MoveNet pose model...")
movenet    = hub.load("https://tfhub.dev/google/movenet/singlepose/lightning/4")
movenet_fn = movenet.signatures['serving_default']

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[2]
MEDIA_ROOT = BASE_DIR / 'media'
SAVE_DIR = MEDIA_ROOT / 'detections'
REPORT_DIR = MEDIA_ROOT / 'reports'
DEFAULT_VIDEO_FILE = MEDIA_ROOT / 'test2.mp4'
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

INFRASTRUCTURE_LOCATION = {'lat': -1.9441, 'lon': 30.0619, 'site': 'REG Kigali Substation'}

PERSON_CLASSES  = {'person'}
ANIMAL_CLASSES  = {'cat','dog','bird','horse','sheep','cow','elephant','bear','zebra','giraffe'}
VEHICLE_CLASSES = {'car','motorcycle','truck','bus','bicycle'}
ALL_THREAT_CLASSES = PERSON_CLASSES | ANIMAL_CLASSES | VEHICLE_CLASSES

# Deep-analysis tuning
EVIDENCE_FRAMES_NEEDED = 4      # consecutive frames before confirming alert
CONFIDENCE_MIN         = 0.45   # minimum YOLO confidence to process
POSE_CONF_MIN          = 0.30   # MoveNet keypoint confidence threshold
DEDUP_SECONDS          = 8      # suppress repeat alerts for same object
ANOMALY_WINDOW         = 30     # seconds
MAX_DETECTIONS_ANOMALY = 5
SOUND_ALERT_THRESHOLD  = 2500   # ADC 0-4095
STREAM_ANALYSIS_INTERVAL_SECONDS = float(os.environ.get('SS_ANALYSIS_INTERVAL_SECONDS', '0.35'))
STREAM_PREVIEW_MAX_WIDTH = int(os.environ.get('SS_STREAM_MAX_WIDTH', '960'))

KP = {
    'nose':0,'left_eye':1,'right_eye':2,'left_ear':3,'right_ear':4,
    'left_shoulder':5,'right_shoulder':6,'left_elbow':7,'right_elbow':8,
    'left_wrist':9,'right_wrist':10,'left_hip':11,'right_hip':12,
    'left_knee':13,'right_knee':14,'left_ankle':15,'right_ankle':16,
}

THREAT_COLOR = {
    'critical': (0,  0, 220),
    'high':     (0,100, 255),
    'medium':   (0,165, 255),
    'low':      (0,200,   0),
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
alerts       = []
reports      = []
stream_frame = None
stream_frames = {}  # {1: jpeg, 2: jpeg, 3: jpeg, 4: jpeg, 'live': jpeg}
sensor_state = {'pir':0,'vib':0,'sound':0,'connected':False}
camera_runtime = {}
lock         = threading.Lock()

# Video source configuration
def _get_live_camera_source():
    raw_source = os.environ.get('SS_LIVE_CAMERA_SOURCE', '').strip()
    if not raw_source or raw_source.lower() == 'webcam':
        return 0
    if raw_source.isdigit():
        return int(raw_source)
    return raw_source


VIDEO_SOURCES_CONFIG = {
    1: str(MEDIA_ROOT / 'videotest.mp4'),
    2: str(MEDIA_ROOT / 'test2.mp4'),
    3: str(MEDIA_ROOT / 'test.mp4'),
    4: str(MEDIA_ROOT / 'sample_video.mp4'),
    'live': _get_live_camera_source(),
}

CAMERA_LABELS = {
    1: 'Camera 1',
    2: 'Camera 2',
    3: 'Camera 3',
    4: 'Camera 4',
    'live': 'Live Camera',
}

# Initialize placeholder JPEG (black frame 320x240)
def _create_placeholder_jpeg(width=320, height=240):
    """Create a placeholder black JPEG frame."""
    try:
        placeholder = np.zeros((height, width, 3), dtype=np.uint8)
        _, jpeg = cv2.imencode('.jpg', placeholder, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes()
    except:
        return None

PLACEHOLDER_JPEG = _create_placeholder_jpeg()


def _camera_label(camera_id):
    return CAMERA_LABELS.get(camera_id, f'Camera {camera_id}')


def _camera_runtime_template(camera_id, source=None):
    active_source = VIDEO_SOURCES_CONFIG.get(camera_id) if source is None else source
    return {
        'label': _camera_label(camera_id),
        'source_name': str(active_source),
        'is_live_source': camera_id == 'live' or active_source == 0,
        'connected': False,
        'last_frame_ts': 0.0,
        'last_detection_ts': 0.0,
        'last_error': '',
    }


def _encode_preview_frame(frame):
    preview = frame
    height, width = frame.shape[:2]
    if STREAM_PREVIEW_MAX_WIDTH > 0 and width > STREAM_PREVIEW_MAX_WIDTH:
        scale = STREAM_PREVIEW_MAX_WIDTH / float(width)
        preview = cv2.resize(
            frame,
            (STREAM_PREVIEW_MAX_WIDTH, max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpeg.tobytes() if ok else None


def _get_configured_video_source():
    raw_source = os.environ.get('SS_VIDEO_SOURCE')
    if raw_source:
        raw_source = raw_source.strip()
        if raw_source.lower() == 'webcam':
            return 0
        if raw_source.isdigit():
            return int(raw_source)
        return raw_source
    if DEFAULT_VIDEO_FILE.exists():
        return str(DEFAULT_VIDEO_FILE)
    return 0


def _candidate_video_sources():
    source = _get_configured_video_source()
    candidates = [source]
    if source == 0:
        candidates.extend([1, 2])
    elif DEFAULT_VIDEO_FILE.exists() and str(DEFAULT_VIDEO_FILE) != str(source):
        candidates.append(str(DEFAULT_VIDEO_FILE))
        candidates.extend([0, 1, 2])
    return candidates


def _open_video_capture():
    for source in _candidate_video_sources():
        if isinstance(source, int):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"Detector video source → {source}")
            return cap, source
        cap.release()
    return None, None


def _to_media_url(path):
    file_path = Path(path)
    try:
        relative_path = file_path.resolve().relative_to(MEDIA_ROOT.resolve())
    except Exception:
        try:
            relative_path = file_path.relative_to(MEDIA_ROOT)
        except Exception:
            return ''
    return '/media/' + relative_path.as_posix()

# ─────────────────────────────────────────────────────────────
# SENSOR READER  (ESP32 via USB-Serial)
# ─────────────────────────────────────────────────────────────
def _sensor_loop():
    import glob

    if serial is None:
        with lock:
            sensor_state['connected'] = False
        print("Sensor reader disabled: install pyserial to enable ESP32 input.")
        return

    def find_port():
        candidates = glob.glob('/dev/ttyUSB*') + glob.glob('/dev/ttyACM*') + ['COM3']
        return candidates[0] if candidates else None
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
            print(f"  Sensor: {e}")
            with lock: sensor_state['connected'] = False
            time.sleep(5)

def start_sensor_reader():
    threading.Thread(target=_sensor_loop, daemon=True).start()

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def get_gps():
    return {
        'lat':  INFRASTRUCTURE_LOCATION['lat'] + random.uniform(-0.0002, 0.0002),
        'lon':  INFRASTRUCTURE_LOCATION['lon'] + random.uniform(-0.0002, 0.0002),
        'site': INFRASTRUCTURE_LOCATION['site'],
    }

def get_sensors():
    with lock: return dict(sensor_state)

def is_global_anomaly(now):
    cutoff = now.timestamp() - ANOMALY_WINDOW
    with lock: recent = [a for a in alerts if a.get('ts',0) > cutoff]
    return len(recent) >= MAX_DETECTIONS_ANOMALY

def _highest_threat(levels):
    order = ['low','medium','high','critical']
    return max(levels, key=lambda l: order.index(l), default='low')

# ─────────────────────────────────────────────────────────────
# POSE ANALYSIS  — deep, factual, evidence-based
# ─────────────────────────────────────────────────────────────
def run_movenet(crop_bgr):
    try:
        img    = cv2.resize(crop_bgr, (192,192))
        img    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = tf.cast(tf.expand_dims(img,0), tf.int32)
        kp     = movenet_fn(input=tensor)['output_0'].numpy()[0,0]
        return kp
    except Exception as e:
        print(f"MoveNet: {e}")
        return None

def analyse_pose_deep(kp, sensors):
    """
    Restricted-zone decision rules:
      - any person is at least HIGH
      - reaching, climbing, crouching, or touching-style arm use is CRITICAL
    """
    s = sensors
    evidence, risks = [], []

    if kp is None:
        return _pr(
            'intruder_in_restricted_zone',
            'high',
            [
                'Person detected inside the restricted infrastructure zone',
                'Pose could not be analysed clearly because of low visibility or obstruction',
            ],
            [
                'Any person inside the protected camera zone is treated as a likely thief',
                'Unclear pose prevents ruling out tampering or theft intent',
            ],
            0,
        )

    C = POSE_CONF_MIN
    ok = lambda i: kp[i][2] > C
    y = lambda i: float(kp[i][0])
    x = lambda i: float(kp[i][1])
    c = lambda i: float(kp[i][2])

    visible = sum(1 for i in range(17) if ok(i))
    pose_conf = int(100 * sum(c(i) for i in range(17)) / 17)
    activity = 'intruder_in_restricted_zone'
    threat = 'high'

    evidence.append('Person detected inside the restricted infrastructure zone')
    evidence.append(f"{visible}/17 body keypoints detected (pose confidence: {pose_conf}%)")
    risks.append('Any person found in this monitored zone is treated as an intrusion and likely theft attempt')

    left_hand_up = ok(KP['left_wrist']) and ok(KP['left_shoulder']) and y(KP['left_wrist']) < y(KP['left_shoulder']) - 0.03
    right_hand_up = ok(KP['right_wrist']) and ok(KP['right_shoulder']) and y(KP['right_wrist']) < y(KP['right_shoulder']) - 0.03
    hands_above_head = (
        (ok(KP['left_wrist']) and ok(KP['nose']) and y(KP['left_wrist']) < y(KP['nose']) - 0.05) or
        (ok(KP['right_wrist']) and ok(KP['nose']) and y(KP['right_wrist']) < y(KP['nose']) - 0.05)
    )
    arm_reaching_side = (
        (ok(KP['left_wrist']) and ok(KP['left_shoulder']) and abs(x(KP['left_wrist']) - x(KP['left_shoulder'])) > 0.16) or
        (ok(KP['right_wrist']) and ok(KP['right_shoulder']) and abs(x(KP['right_wrist']) - x(KP['right_shoulder'])) > 0.16)
    )
    hands_down = (
        ok(KP['left_wrist']) and ok(KP['left_hip']) and y(KP['left_wrist']) > y(KP['left_hip']) - 0.02 and
        ok(KP['right_wrist']) and ok(KP['right_hip']) and y(KP['right_wrist']) > y(KP['right_hip']) - 0.02
    )

    if left_hand_up and right_hand_up:
        evidence.append('Both arms are raised toward the protected structure')
        risks.append('Two raised arms strongly suggest active contact with infrastructure')
    elif hands_above_head:
        evidence.append('At least one arm is raised above head level')
        risks.append('Hand above head level indicates climbing, pulling, or reaching to overhead equipment')
    elif left_hand_up or right_hand_up:
        evidence.append('At least one arm is raised above shoulder level')
        risks.append('Raised arm posture indicates reaching toward protected equipment')

    if arm_reaching_side:
        evidence.append('One arm is extended away from the body toward the side')
        risks.append('Side arm extension suggests touching cables, fences, panels, or mounted equipment')
    elif hands_down:
        evidence.append('Both hands remain low near the body')

    ankle_gap = 0.0
    if ok(KP['left_ankle']) and ok(KP['right_ankle']):
        ankle_gap = abs(x(KP['left_ankle']) - x(KP['right_ankle']))
        if ankle_gap > 0.32:
            evidence.append(f"Extremely wide foot stance (spread index: {ankle_gap:.2f})")
            risks.append('Wide braced feet are consistent with stabilising for climbing or pulling')
        elif ankle_gap > 0.20:
            evidence.append(f"Moderately wide stance (spread index: {ankle_gap:.2f})")
        else:
            evidence.append(f"Feet close together (spread index: {ankle_gap:.2f})")

    crouching = False
    forward_lean = False
    if ok(KP['left_shoulder']) and ok(KP['left_hip']):
        body_h = abs(y(KP['left_shoulder']) - y(KP['left_hip']))
        lean_x = abs(x(KP['left_shoulder']) - x(KP['left_hip']))

        if body_h < 0.07:
            evidence.append(f"Body compressed close to horizontal (height ratio: {body_h:.2f})")
            risks.append('Low body posture beside infrastructure is suspicious inside a restricted zone')
            activity = 'lying_near_infrastructure'
        elif body_h < 0.14:
            evidence.append(f"Body in deep crouch (height ratio: {body_h:.2f})")
            risks.append('Deep crouching at the base of the structure suggests cable or component tampering')
            crouching = True
        elif lean_x > 0.12:
            evidence.append(f"Body leaning forward significantly (lean ratio: {lean_x:.2f})")
            risks.append('Forward lean suggests reaching into or working on infrastructure hardware')
            forward_lean = True

    if ok(KP['left_hip']) and ok(KP['left_knee']) and ok(KP['left_ankle']) and not crouching:
        thigh = abs(y(KP['left_hip']) - y(KP['left_knee']))
        shin = abs(y(KP['left_knee']) - y(KP['left_ankle']))
        if thigh < 0.09 and shin < 0.09:
            evidence.append(f"Deep knee bend confirmed (thigh: {thigh:.2f}, shin: {shin:.2f})")
            risks.append('Squatting posture suggests work at cable or base-component level')
            crouching = True

    leg_lifted = False
    if ok(KP['left_knee']) and ok(KP['right_knee']):
        knee_delta = abs(y(KP['left_knee']) - y(KP['right_knee']))
        if knee_delta > 0.12:
            leg_lifted = True
            evidence.append(f"One leg is lifted higher than the other (knee delta: {knee_delta:.2f})")
            risks.append('Raised leg posture is consistent with stepping onto a structure or climbing support')

    touching_signature = left_hand_up or right_hand_up or hands_above_head or arm_reaching_side or forward_lean

    if hands_above_head and (leg_lifted or ankle_gap > 0.28):
        evidence.append('Critical pose combination: raised arm(s) with climbing-style lower-body support')
        risks.append('This posture matches climbing or pulling on protected infrastructure')
        activity = 'climbing_structure'
        threat = 'critical'
    elif touching_signature and crouching:
        evidence.append('Critical pose combination: crouched body with active arm use')
        risks.append('This posture matches active tampering at the base of the structure')
        activity = 'active_tampering'
        threat = 'critical'
    elif touching_signature and leg_lifted:
        evidence.append('Critical pose combination: active arm use with lifted leg')
        risks.append('This posture matches stepping and reaching while trying to access the structure')
        activity = 'climbing_or_forcing_access'
        threat = 'critical'
    elif touching_signature:
        evidence.append('Arms are actively reaching toward the protected area')
        risks.append('Attempting to touch, pull, or manipulate infrastructure is treated as an immediate critical threat')
        activity = 'reaching_toward_infrastructure'
        threat = 'critical'
    elif ankle_gap > 0.26:
        evidence.append(f"Person moving through restricted zone (stride index: {ankle_gap:.2f})")
        risks.append('Movement inside the restricted zone indicates active intrusion')
        activity = 'moving_in_restricted_zone'
        threat = 'high'
    else:
        evidence.append('Person is standing inside the restricted zone without active arm contact')
        risks.append('Standing presence inside the monitored zone remains a high threat even without visible tampering')
        activity = 'standing_in_restricted_zone'
        threat = 'high'

    if s.get('pir') and s.get('vib') and s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        evidence.append(f"All three sensors triggered: PIR + vibration + loud sound (ADC {s['sound']}/4095)")
        risks.append('Sensor fusion confirms an active vandalism event')
        threat = 'critical'
    elif s.get('vib') and s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        evidence.append(f"Vibration sensor active with elevated sound level (ADC {s['sound']}/4095)")
        risks.append('Structural contact plus loud sound strongly suggests cutting or forced removal')
        threat = 'critical'
    elif s.get('vib'):
        evidence.append('Vibration sensor active')
        risks.append('Physical contact with the monitored structure is confirmed')
        threat = _highest_threat([threat, 'critical' if touching_signature else 'high'])
    elif s.get('pir'):
        evidence.append('PIR motion sensor triggered')

    if s.get('sound', 0) > SOUND_ALERT_THRESHOLD and not s.get('vib'):
        evidence.append(f"Sound sensor elevated (ADC {s['sound']}/4095)")
        risks.append('Loud sound near infrastructure may indicate tool use or impact')

    return _pr(activity, threat, list(dict.fromkeys(evidence)), list(dict.fromkeys(risks)), pose_conf)

def _pr(activity, threat, evidence, risks, conf):
    return {'activity':activity,'threat_level':threat,'evidence':evidence,'risk_factors':risks,'pose_conf':conf}

def _non_person_threat(cls_name, sensors):
    s = sensors
    if cls_name in VEHICLE_CLASSES:
        threat = 'high' if (s.get('pir') or s.get('vib')) else 'medium'
        return _pr('vehicle_near_infrastructure', threat,
                   [f"{cls_name.capitalize()} detected in infrastructure perimeter"],
                   ["Vehicles are the primary transport method for stolen cables and transformer copper",
                    "Unregistered vehicle at a substation is a common pre-theft indicator"], 90)
    return _pr('animal_detected', 'low',
               [f"Animal ({cls_name}) detected in camera view"],
               ["Likely non-threat — verify with sensor data before dispatching security"], 85)

# ─────────────────────────────────────────────────────────────
# SCENE CONTEXT BUILDER & INCIDENT REPORT BUILDER
# ─────────────────────────────────────────────────────────────
def build_scene_description(dets, sensors, now):
    persons = [d for d in dets if d['category'] == 'person']
    vehicles = [d for d in dets if d['category'] == 'vehicle']
    animals = [d for d in dets if d['category'] == 'animal']
    acts     = [d['activity'] for d in dets]
    hour     = now.hour
    s        = sensors

    time_ctx = ("night-time — limited visibility" if hour < 6 or hour >= 20
                else "evening hours" if hour >= 18 else "daytime")

    parts = []

    if len(persons) == 1:
        a = persons[0]
        parts.append(f"One person detected in the restricted zone performing '{a['activity'].replace('_',' ')}'")
        parts.append("Any person detected in this protected camera zone is treated as an intruder and likely thief")
    elif len(persons) > 1:
        parts.append(f"{len(persons)} people detected simultaneously — possible coordinated intrusion")

    if vehicles:
        parts.append(f"{len(vehicles)} vehicle(s) present — {', '.join(d['label'] for d in vehicles)}")
        parts.append("Vehicle presence at a substation is a strong indicator of planned material theft")

    if animals and not persons and not vehicles:
        parts.append(f"Animal(s) detected ({', '.join(d['label'] for d in animals)}) — likely false alarm")

    if 'climbing_structure' in acts:
        parts.append("Direct pole/tower climbing in progress — critical threat to infrastructure integrity")
    if 'active_tampering' in acts:
        parts.append("Active tampering with infrastructure components confirmed")
    if 'crouching_at_base' in acts:
        parts.append("Person crouching at base of structure — ground-level cable tampering risk")
    if 'fleeing_scene' in acts:
        parts.append("Suspect attempting to flee — confirms awareness of wrongdoing")

    if s.get('vib') and s.get('sound',0) > SOUND_ALERT_THRESHOLD:
        parts.append(f"CRITICAL SENSOR FUSION: Structural vibration + cutting sound (ADC {s['sound']}) active simultaneously")
    elif s.get('vib'):
        parts.append("Vibration sensor confirms physical contact with monitored structure")
    elif s.get('sound',0) > SOUND_ALERT_THRESHOLD:
        parts.append(f"Sound sensor elevated (ADC {s['sound']}/4095) — possible power tool")

    parts.append(f"Incident time: {time_ctx}")
    return '. '.join(parts) + '.'

# ─────────────────────────────────────────────────────────────
# INCIDENT REPORT BUILDER
# ─────────────────────────────────────────────────────────────
def build_scene_description(dets, sensors, now):
    persons = [d for d in dets if d['category'] == 'person']
    vehicles = [d for d in dets if d['category'] == 'vehicle']
    animals = [d for d in dets if d['category'] == 'animal']
    acts = [d['activity'] for d in dets]
    hour = now.hour
    s = sensors

    time_ctx = (
        "night-time â€” limited visibility" if hour < 6 or hour >= 20
        else "evening hours" if hour >= 18
        else "daytime"
    )

    parts = []

    if len(persons) == 1:
        a = persons[0]
        parts.append(f"One person detected in the restricted zone performing '{a['activity'].replace('_', ' ')}'")
        parts.append("Any person detected in this protected camera zone is treated as an intruder and likely thief")
    elif len(persons) > 1:
        parts.append(f"{len(persons)} people detected simultaneously â€” possible coordinated intrusion")
        parts.append("Multiple people in the protected zone increase the likelihood of organised theft")

    if vehicles:
        parts.append(f"{len(vehicles)} vehicle(s) present â€” {', '.join(d['label'] for d in vehicles)}")
        parts.append("Vehicle presence at a substation is a strong indicator of planned material theft")

    if animals and not persons and not vehicles:
        parts.append(f"Animal(s) detected ({', '.join(d['label'] for d in animals)}) â€” likely non-human activity")

    if 'climbing_structure' in acts:
        parts.append("Direct pole or tower climbing in progress â€” critical threat to infrastructure integrity")
    if 'climbing_or_forcing_access' in acts:
        parts.append("Raised leg and active arm use indicate climbing or forced access attempt")
    if 'active_tampering' in acts:
        parts.append("Active tampering with infrastructure components confirmed")
    if 'reaching_toward_infrastructure' in acts:
        parts.append("Person is reaching toward protected equipment â€” treat as critical tampering behaviour")
    if 'crouching_at_base' in acts:
        parts.append("Person crouching at base of structure â€” ground-level cable tampering risk")
    if 'standing_in_restricted_zone' in acts:
        parts.append("Person is standing in the restricted zone without visible authorisation â€” high threat by policy")

    if s.get('vib') and s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        parts.append(f"CRITICAL SENSOR FUSION: Structural vibration + cutting sound (ADC {s['sound']}) active simultaneously")
    elif s.get('vib'):
        parts.append("Vibration sensor confirms physical contact with monitored structure")
    elif s.get('sound', 0) > SOUND_ALERT_THRESHOLD:
        parts.append(f"Sound sensor elevated (ADC {s['sound']}/4095) â€” possible power tool")

    parts.append(f"Incident time: {time_ctx}")
    return '. '.join(parts) + '.'

def build_incident_report(dets, scene_desc, img_path, sensors, now, anomaly, camera_id=None):
    s         = sensors
    max_threat = _highest_threat([d['threat_level'] for d in dets])
    all_evid   = list(dict.fromkeys(e for d in dets for e in d.get('evidence',[])))
    all_risks  = list(dict.fromkeys(r for d in dets for r in d.get('risk_factors',[])))
    acts       = list(dict.fromkeys(d['activity'] for d in dets))
    sensor_sum = []
    if s.get('pir'):   sensor_sum.append("PIR motion sensor: TRIGGERED")
    if s.get('vib'):   sensor_sum.append("Vibration sensor: TRIGGERED")
    if s.get('sound',0) > SOUND_ALERT_THRESHOLD:
        sensor_sum.append(f"Sound sensor: ELEVATED — ADC {s['sound']}/4095")
    if not sensor_sum: sensor_sum.append("No hardware sensor triggers — visual detection only")
    if not s.get('connected'): sensor_sum.append("WARNING: ESP32 not connected — sensor data unavailable")

    actions = {
        'critical': [
            "Dispatch armed security IMMEDIATELY to the site",
            "Call Rwanda Police: 112",
            "Notify REG Operations Center: +250-xxx-xxx",
            "Do NOT reset the system until evidence is preserved",
            "Photograph all damage before any repairs begin",
            "File a formal police report and attach system images",
        ],
        'high': [
            "Alert on-duty security officer now",
            "Call REG site supervisor",
            "Capture additional video evidence",
            "Prepare incident documentation form",
            "Check for infrastructure damage (cables, insulators, enclosures)",
        ],
        'medium': [
            "Increase live monitoring frequency",
            "Log in the daily incident register with timestamp",
            "Alert site supervisor if activity continues for more than 2 minutes",
            "Verify sensor readings are accurate",
        ],
        'low': [
            "Continue normal monitoring",
            "Log timestamp for records",
            "No immediate action required",
        ],
    }.get(max_threat, ['Continue monitoring'])

    report = {
        'report_id':    f"INC-{now.strftime('%Y%m%d-%H%M%S')}",
        'camera_id':    camera_id,
        'timestamp':    now.strftime('%Y-%m-%d %H:%M:%S'),
        'ts':           now.timestamp(),
        'site':         INFRASTRUCTURE_LOCATION['site'],
        'location':     get_gps(),
        'threat_level': max_threat,
        'activities':   acts,
        'is_anomaly':   anomaly,
        'person_count': sum(1 for d in dets if d['category']=='person'),
        'vehicle_count': sum(1 for d in dets if d['category']=='vehicle'),
        'scene_description': scene_desc,
        'evidence':     all_evid,
        'risk_factors': all_risks,
        'sensor_summary': sensor_sum,
        'sensor_raw':   {'pir':s.get('pir',0),'vib':s.get('vib',0),'sound':s.get('sound',0)},
        'sensor_connected': s.get('connected',False),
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
    except Exception: pass

    return report

# ─────────────────────────────────────────────────────────────
# EVIDENCE BUFFER  — multi-frame confirmation
# ─────────────────────────────────────────────────────────────
class EvidenceBuffer:
    def __init__(self):
        self._buf   = {}
        self._last  = {}
        self._lock  = threading.Lock()

    def _key(self, cls, cx, cy):
        return f"{cls}_{int(cx//80)}_{int(cy//80)}"

    def push(self, cls, cx, cy, pose):
        with self._lock:
            k = self._key(cls, cx, cy)
            if k not in self._buf:
                self._buf[k] = deque(maxlen=EVIDENCE_FRAMES_NEEDED)
            self._buf[k].append(pose)
            return k

    def confirmed(self, key):
        with self._lock:
            buf = self._buf.get(key,[])
            if len(buf) < EVIDENCE_FRAMES_NEEDED: return False
            threats = [r['threat_level'] for r in buf]
            top     = _highest_threat(threats)
            count   = sum(1 for t in threats if t == top)
            return count >= max(2, EVIDENCE_FRAMES_NEEDED//2)

    def best(self, key):
        with self._lock:
            buf = self._buf.get(key,[])
            if not buf: return None
            order = ['low','medium','high','critical']
            return max(buf, key=lambda r: order.index(r['threat_level']))

    def dedup(self, key, ts):
        with self._lock:
            if ts - self._last.get(key,0) >= DEDUP_SECONDS:
                self._last[key] = ts
                return True
            return False

    def cleanup(self):
        with self._lock:
            if len(self._buf) > 200:
                for k in list(self._buf.keys())[:100]: del self._buf[k]

_ev = EvidenceBuffer()

# ─────────────────────────────────────────────────────────────
# GSM ALERT
# ─────────────────────────────────────────────────────────────
def _gsm_send(report):
    if serial is None:
        return
    try:
        import glob
        ports = glob.glob('/dev/ttyAMA*') + glob.glob('/dev/ttyS*')
        if not ports: return
        ser = serial.Serial(ports[0], 9600, timeout=3)
        def at(cmd, w=1):
            ser.write((cmd+'\r\n').encode()); time.sleep(w)
            return ser.read(ser.in_waiting).decode('utf-8',errors='ignore')
        if 'OK' not in at('AT'): return
        at('AT+CMGF=1')
        for num in ['+250780000001']:
            r = at(f'AT+CMGS="{num}"', 1.5)
            if '>' in r:
                ser.write((report['sms_text']+chr(26)).encode())
                time.sleep(4)
                print(f" SMS → {num}")
        ser.close()
    except Exception as e:
        print(f" GSM: {e}")

def send_gsm_alert(report):
    if report['threat_level'] in ('high','critical'):
        threading.Thread(target=_gsm_send, args=(report,), daemon=True).start()

# ─────────────────────────────────────────────────────────────
# SENSOR-ONLY ALERT
# ─────────────────────────────────────────────────────────────
_last_sensor_ts = 0

def _check_sensor_only_alert(sensors, annotated, now):
    global _last_sensor_ts
    s = sensors
    if not (s.get('pir') or s.get('vib') or s.get('sound',0) > SOUND_ALERT_THRESHOLD):
        return
    if now.timestamp() - _last_sensor_ts < DEDUP_SECONDS:
        return
    _last_sensor_ts = now.timestamp()

    if s.get('vib') and s.get('sound',0) > SOUND_ALERT_THRESHOLD:
        threat = 'critical'
        desc   = f"CRITICAL: Structural vibration + cutting sound (ADC {s['sound']}) — active cable cutting with no visual person yet detected"
    elif s.get('vib'):
        threat = 'high'
        desc   = "HIGH: Vibration sensor triggered — physical contact with infrastructure confirmed, no visual yet"
    elif s.get('sound',0) > SOUND_ALERT_THRESHOLD:
        threat = 'medium'
        desc   = f"MEDIUM: Sound sensor elevated (ADC {s['sound']}/4095) — possible power tool near infrastructure"
    else:
        threat = 'low'
        desc   = "LOW: PIR motion near infrastructure — camera has not confirmed a person yet"

    color = THREAT_COLOR.get(threat, (180,180,180))
    cv2.putText(annotated, f"SENSOR EVENT: {desc[:65]}",
                (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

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
        'location':    get_gps(),
        'is_anomaly':  False,
        'sensor_raw':  {'pir':s.get('pir',0),'vib':s.get('vib',0),'sound':s.get('sound',0)},
        'evidence':    [desc],
        'risk_factors':[],
        'recommended_actions':[],
        'sensor_summary':[desc],
        'person_count': 0,
        'vehicle_count': 0,
    }
    with lock:
        alerts.append(entry)
        if len(alerts) > 200: alerts.pop(0)

    print(f"📡 [{threat.upper()}] Sensor: {desc[:70]}")

# ─────────────────────────────────────────────────────────────
# DRAW HELPERS
# ─────────────────────────────────────────────────────────────
def _draw_skeleton(img, kp, x1, y1, x2, y2, color):
    bw, bh = x2-x1, y2-y1
    pts = {}
    for i in range(17):
        ky,kx,kc = kp[i]
        if kc > POSE_CONF_MIN:
            pts[i] = (int(x1+kx*bw), int(y1+ky*bh))
            cv2.circle(img, pts[i], 3, color, -1)
    for a,b in SKELETON_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], color, 1)

def _draw_sensor_hud(img, s):
    h,w = img.shape[:2]
    x,y = w-160, 16
    def col(active): return (0,200,0) if active else (60,60,60)
    snd = s.get('sound',0)
    sc  = (0,0,200) if snd>SOUND_ALERT_THRESHOLD else (0,180,0) if snd>1000 else (60,60,60)
    cv2.putText(img,f"PIR:{'ON' if s.get('pir') else 'off'}",(x,y),  cv2.FONT_HERSHEY_SIMPLEX,0.4,col(s.get('pir')),1)
    cv2.putText(img,f"VIB:{'ON' if s.get('vib') else 'off'}",(x,y+16),cv2.FONT_HERSHEY_SIMPLEX,0.4,col(s.get('vib')),1)
    cv2.putText(img,f"SND:{snd}",                            (x,y+32),cv2.FONT_HERSHEY_SIMPLEX,0.4,sc,1)
    cv2.putText(img,f"ESP:{'OK' if s.get('connected') else 'NC'}",(x,y+48),cv2.FONT_HERSHEY_SIMPLEX,0.4,col(s.get('connected')),1)

# ─────────────────────────────────────────────────────────────
# MAIN DETECTION LOOP
# ─────────────────────────────────────────────────────────────
def detect_and_stream():
    global stream_frame
    cap, active_source = _open_video_capture()
    if cap is None:
        print("Cannot open any camera or fallback video source.")
        return
    print(f"Detector running -> {active_source}")

    while True:
        ret, frame = cap.read()
        if not ret:
            if isinstance(active_source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.3)
                continue

            cap.release()
            time.sleep(0.5)
            cap, active_source = _open_video_capture()
            if cap is None:
                print("Lost video source and could not reconnect.")
                return
            continue

        annotated = frame.copy()
        frame_h, frame_w = frame.shape[:2]
        now       = datetime.now()
        sensors   = get_sensors()
        results   = reg_model(frame, verbose=False)[0]
        confirmed = []

        for box in results.boxes:
            cls_id   = int(box.cls.item())
            cls_name = reg_model.names[cls_id]
            conf     = float(box.conf.item())
            if conf < CONFIDENCE_MIN or cls_name not in ALL_THREAT_CLASSES: continue

            x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
            cx,cy = (x1+x2)//2,(y1+y2)//2

            if cls_name in PERSON_CLASSES:
                crop = frame[max(0,y1):y2, max(0,x1):x2]
                kp   = run_movenet(crop) if crop.size > 0 else None
                pose = analyse_pose_deep(kp, sensors)
            else:
                kp   = None
                pose = _non_person_threat(cls_name, sensors)

            ekey = _ev.push(cls_name, cx, cy, pose)

            if not _ev.confirmed(ekey):
                cv2.rectangle(annotated,(x1,y1),(x2,y2),(70,70,70),1)
                cv2.putText(annotated,f"{cls_name} {conf:.0%} [confirming...]",
                            (x1,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.38,(90,90,90),1)
                continue

            if not _ev.dedup(ekey, now.timestamp()): continue

            best  = _ev.best(ekey)
            threat = best['threat_level']
            act    = best['activity']
            color  = THREAT_COLOR.get(threat,(180,180,180))

            cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
            lbl = f"{cls_name} | {act.replace('_',' ')} | {threat.upper()} | {conf:.0%}"
            (tw,th),_ = cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.46,1)
            cv2.rectangle(annotated,(x1,y1-th-8),(x1+tw+4,y1),color,-1)
            cv2.putText(annotated,lbl,(x1+2,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.46,(255,255,255),1)
            if kp is not None: _draw_skeleton(annotated,kp,x1,y1,x2,y2,color)

            confirmed.append({
                'label':    cls_name,
                'category': ('person' if cls_name in PERSON_CLASSES else
                             'vehicle' if cls_name in VEHICLE_CLASSES else 'animal'),
                'activity': act,
                'threat_level': threat,
                'confidence': round(conf*100,1),
                'bbox':     [x1,y1,x2,y2],
                'bbox_rel': [
                    round(x1 / frame_w, 4),
                    round(y1 / frame_h, 4),
                    round(x2 / frame_w, 4),
                    round(y2 / frame_h, 4),
                ],
                'evidence': best['evidence'],
                'risk_factors': best['risk_factors'],
                'pose_conf': best['pose_conf'],
            })

        _check_sensor_only_alert(sensors, annotated, now)

        if confirmed:
            anomaly    = is_global_anomaly(now)
            scene      = build_scene_description(confirmed, sensors, now)
            ts_str     = now.strftime('%Y-%m-%d_%H-%M-%S')
            max_threat = _highest_threat([d['threat_level'] for d in confirmed])
            img_path   = ''
            if max_threat in ('high', 'critical'):
                img_file = SAVE_DIR / f"inc_{ts_str}.jpg"
                cv2.imwrite(str(img_file), frame)
                img_path = _to_media_url(img_file)

            rpt = build_incident_report(confirmed, scene, img_path, sensors, now, anomaly)
            send_gsm_alert(rpt)

            alert_entry = {
                'report_id':    rpt['report_id'],
                'label':        confirmed[0]['label'],
                'category':     confirmed[0]['category'],
                'behaviour':    confirmed[0]['activity'],
                'threat':       rpt['threat_level'],
                'description':  scene,
                'confidence':   confirmed[0]['confidence'],
                'image':        img_path,
                'time':         ts_str,
                'ts':           now.timestamp(),
                'location':     rpt['location'],
                'is_anomaly':   anomaly,
                'sensor_raw':   rpt['sensor_raw'],
                'evidence':     rpt['evidence'],
                'risk_factors': rpt['risk_factors'],
                'actions':      rpt['recommended_actions'],
                'recommended_actions': rpt['recommended_actions'],
                'sensor_summary': rpt['sensor_summary'],
                'person_count': rpt['person_count'],
                'vehicle_count': rpt['vehicle_count'],
                'activities':   rpt['activities'],
                'detections':   rpt['detections'],
            }
            with lock:
                alerts.append(alert_entry)
                reports.append(rpt)
                if len(alerts) > 200: alerts.pop(0); reports.pop(0)

            print(f" [{rpt['threat_level'].upper()}] {rpt['report_id']} — {scene[:90]}")

        _draw_sensor_hud(annotated, sensors)
        h,w = annotated.shape[:2]
        cv2.putText(annotated,"REG | Power Infrastructure Monitor",
                    (10,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,200),1)
        cv2.putText(annotated,now.strftime('%Y-%m-%d  %H:%M:%S'),
                    (w-195,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1)

        _,jpeg = cv2.imencode('.jpg',annotated,[cv2.IMWRITE_JPEG_QUALITY,85])
        with lock: stream_frame = jpeg.tobytes()
        _ev.cleanup()
        time.sleep(0.01)

    cap.release()

def detect_stream_single(camera_id):
    """Process a single camera stream with its own video source."""
    global stream_frames, stream_frame
    
    source = VIDEO_SOURCES_CONFIG.get(camera_id)
    with lock:
        runtime = camera_runtime.setdefault(camera_id, _camera_runtime_template(camera_id, source))
        runtime.update({
            'label': _camera_label(camera_id),
            'source_name': str(source),
            'is_live_source': camera_id == 'live' or source == 0,
            'connected': False,
            'last_error': '',
        })
    if source is None:
        print(f"  Camera {camera_id}: No source configured")
        with lock:
            camera_runtime[camera_id]['last_error'] = 'No source configured'
        return
    
    print(f"🎥 Camera {camera_id} initializing source: {source}")
    
    try:
        if isinstance(source, int):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(str(source))
        
        if not cap.isOpened():
            print(f" Camera {camera_id}: Failed to open {source}")
            with lock:
                camera_runtime[camera_id].update({
                    'connected': False,
                    'last_error': f'Failed to open {source}',
                })
            return
        
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"Camera {camera_id} started → {source}")
        with lock:
            camera_runtime[camera_id].update({
                'connected': True,
                'last_error': '',
            })
        
        frame_count = 0
        last_analysis_ts = 0.0
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, str):
                    # Restart video file from beginning
                    print(f"↻ Camera {camera_id} restarting video file")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.5)
                    continue
                else:
                    # Webcam disconnected
                    print(f"  Camera {camera_id} lost connection, reconnecting...")
                    with lock:
                        camera_runtime[camera_id].update({
                            'connected': False,
                            'last_error': 'Connection lost',
                        })
                    cap.release()
                    time.sleep(1)
                    cap = cv2.VideoCapture(source)
                    if not cap.isOpened():
                        print(f" Camera {camera_id}: Reconnection failed")
                        with lock:
                            camera_runtime[camera_id].update({
                                'connected': False,
                                'last_error': 'Reconnection failed',
                            })
                        return
                    with lock:
                        camera_runtime[camera_id].update({
                            'connected': True,
                            'last_error': '',
                        })
                    continue
            frame_ts = time.time()
            with lock:
                camera_runtime[camera_id].update({
                    'connected': True,
                    'last_frame_ts': frame_ts,
                    'last_error': '',
                })

            preview_jpeg = _encode_preview_frame(frame)
            if preview_jpeg:
                with lock:
                    stream_frames[camera_id] = preview_jpeg
                    if camera_id == 1:
                        stream_frame = preview_jpeg
            
            annotated = frame.copy()
            frame_h, frame_w = frame.shape[:2]
            now       = datetime.now()
            sensors   = get_sensors()
            should_analyse = (frame_ts - last_analysis_ts) >= STREAM_ANALYSIS_INTERVAL_SECONDS

            if not should_analyse:
                _ev.cleanup()
                frame_count += 1
                if frame_count % 180 == 0:
                    print(f" Camera {camera_id} processed {frame_count} frames")
                time.sleep(0.01)
                continue

            last_analysis_ts = frame_ts
            
            try:
                results   = reg_model(frame, verbose=False)[0]
                confirmed = []
                
                for box in results.boxes:
                    cls_id   = int(box.cls.item())
                    cls_name = reg_model.names[cls_id]
                    conf     = float(box.conf.item())
                    if conf < CONFIDENCE_MIN or cls_name not in ALL_THREAT_CLASSES: 
                        continue
                    
                    x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                    cx,cy = (x1+x2)//2,(y1+y2)//2
                    
                    if cls_name in PERSON_CLASSES:
                        crop = frame[max(0,y1):y2, max(0,x1):x2]
                        kp   = run_movenet(crop) if crop.size > 0 else None
                        pose = analyse_pose_deep(kp, sensors)
                    else:
                        kp   = None
                        pose = _non_person_threat(cls_name, sensors)
                    
                    ekey = _ev.push(cls_name, cx, cy, pose)
                    
                    if not _ev.confirmed(ekey):
                        cv2.rectangle(annotated,(x1,y1),(x2,y2),(70,70,70),1)
                        cv2.putText(annotated,f"{cls_name} {conf:.0%} [confirming...]",
                                    (x1,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.38,(90,90,90),1)
                        continue
                    
                    if not _ev.dedup(ekey, now.timestamp()): 
                        continue
                    
                    best  = _ev.best(ekey)
                    threat = best['threat_level']
                    act    = best['activity']
                    color  = THREAT_COLOR.get(threat,(180,180,180))
                    
                    cv2.rectangle(annotated,(x1,y1),(x2,y2),color,2)
                    lbl = f"{cls_name} | {act.replace('_',' ')} | {threat.upper()} | {conf:.0%}"
                    (tw,th),_ = cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.46,1)
                    cv2.rectangle(annotated,(x1,y1-th-8),(x1+tw+4,y1),color,-1)
                    cv2.putText(annotated,lbl,(x1+2,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.46,(255,255,255),1)
                    if kp is not None: 
                        _draw_skeleton(annotated,kp,x1,y1,x2,y2,color)
                    
                    confirmed.append({
                        'label':    cls_name,
                        'category': ('person' if cls_name in PERSON_CLASSES else
                                     'vehicle' if cls_name in VEHICLE_CLASSES else 'animal'),
                        'activity': act,
                        'threat_level': threat,
                        'confidence': round(conf*100,1),
                        'bbox':     [x1,y1,x2,y2],
                        'bbox_rel': [
                            round(x1 / frame_w, 4),
                            round(y1 / frame_h, 4),
                            round(x2 / frame_w, 4),
                            round(y2 / frame_h, 4),
                        ],
                        'evidence': best['evidence'],
                        'risk_factors': best['risk_factors'],
                        'pose_conf': best['pose_conf'],
                    })
                
                _check_sensor_only_alert(sensors, annotated, now)
                
                if confirmed:
                    anomaly    = is_global_anomaly(now)
                    scene      = build_scene_description(confirmed, sensors, now)
                    ts_str     = now.strftime('%Y-%m-%d_%H-%M-%S')
                    max_threat = _highest_threat([d['threat_level'] for d in confirmed])
                    img_path   = ''
                    if max_threat in ('high', 'critical'):
                        img_file = SAVE_DIR / f"inc_{ts_str}.jpg"
                        cv2.imwrite(str(img_file), frame)
                        img_path = _to_media_url(img_file)
                    
                    rpt = build_incident_report(confirmed, scene, img_path, sensors, now, anomaly, camera_id=camera_id)
                    send_gsm_alert(rpt)
                    
                    alert_entry = {
                        'report_id':    rpt['report_id'],
                        'label':        confirmed[0]['label'],
                        'category':     confirmed[0]['category'],
                        'behaviour':    confirmed[0]['activity'],
                        'threat':       rpt['threat_level'],
                        'description':  scene,
                        'confidence':   confirmed[0]['confidence'],
                        'image':        img_path,
                        'time':         ts_str,
                        'ts':           now.timestamp(),
                        'location':     rpt['location'],
                        'is_anomaly':   anomaly,
                        'sensor_raw':   rpt['sensor_raw'],
                        'evidence':     rpt['evidence'],
                        'risk_factors': rpt['risk_factors'],
                        'actions':      rpt['recommended_actions'],
                        'recommended_actions': rpt['recommended_actions'],
                        'sensor_summary': rpt['sensor_summary'],
                        'person_count': rpt['person_count'],
                        'vehicle_count': rpt['vehicle_count'],
                        'activities':   rpt['activities'],
                        'detections':   rpt['detections'],
                        'camera_id':    camera_id,
                    }
                    with lock:
                        alerts.append(alert_entry)
                        reports.append(rpt)
                        camera_runtime[camera_id]['last_detection_ts'] = now.timestamp()
                        if len(alerts) > 200: alerts.pop(0); reports.pop(0)
                    
                    print(f"[CAM-{camera_id}] [{rpt['threat_level'].upper()}] {rpt['report_id']} — {scene[:90]}")
                
                _draw_sensor_hud(annotated, sensors)
                h,w = annotated.shape[:2]
                cv2.putText(annotated,"REG | Power Infrastructure Monitor",
                            (10,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,200),1)
                cv2.putText(annotated,f"CAM-{camera_id} | {now.strftime('%Y-%m-%d  %H:%M:%S')}",
                            (w-320,h-10),cv2.FONT_HERSHEY_SIMPLEX,0.42,(200,200,200),1)
                
            except Exception as e:
                print(f"  Camera {camera_id} detection error: {e}")
                cv2.putText(annotated, f"Error: {str(e)[:40]}", (10,30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
            
            _ev.cleanup()
            frame_count += 1
            if frame_count % 60 == 0:
                print(f" Camera {camera_id} processed {frame_count} frames")
            time.sleep(0.01)
    
    except Exception as e:
        print(f" Camera {camera_id} fatal error: {e}")
        with lock:
            camera_runtime.setdefault(camera_id, _camera_runtime_template(camera_id, source))
            camera_runtime[camera_id].update({
                'connected': False,
                'last_error': str(e),
            })
    finally:
        try:
            cap.release()
        except:
            pass
        with lock:
            camera_runtime.setdefault(camera_id, _camera_runtime_template(camera_id, source))
            camera_runtime[camera_id]['connected'] = False
        print(f" Camera {camera_id} stopped")

def detect_and_stream_multi():
    """Launch detection for all configured camera streams in parallel."""
    for camera_id in VIDEO_SOURCES_CONFIG.keys():
        t = threading.Thread(target=detect_stream_single, args=(camera_id,), daemon=True)
        t.start()
        time.sleep(0.5)  # Stagger thread start to avoid resource contention
    
    # Daemon threads continue running indefinitely
    print(" All camera streams launched in background")


def start_detector():
    global stream_frames
    
    # Initialize stream_frames with placeholders
    with lock:
        for camera_id, source in VIDEO_SOURCES_CONFIG.items():
            if PLACEHOLDER_JPEG:
                stream_frames[camera_id] = PLACEHOLDER_JPEG
            camera_runtime[camera_id] = _camera_runtime_template(camera_id, source)
    
    start_sensor_reader()
    # Start multi-stream detection (4 videos + 1 live)
    threading.Thread(target=detect_and_stream_multi, daemon=True).start()
    print(" REG Detector v3 started (multi-stream mode).")
