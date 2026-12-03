"""MediaPipe FaceLandmarker wrapper, landmark index groups, alignment and pose helpers.

Index conventions follow MediaPipe: "right"/"left" = the SUBJECT's right/left.
The subject's right eye therefore appears on the LEFT side of the image (small x).
"""
import os
import urllib.request

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "models", "face_landmarker.task")

# ----------------------------------------------------------------------------------
# Landmark index groups (478-point mesh: 468 face-mesh points + 10 iris points)
# ----------------------------------------------------------------------------------
GROUPS = {
    "right_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173],
    "left_eye": [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398],
    "right_iris": [468, 469, 470, 471, 472],
    "left_iris": [473, 474, 475, 476, 477],
    "right_brow": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "left_brow": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "nose_bridge": [168, 6, 197, 195, 5, 4, 1],
    # lower nose: tip / columella / nostril floor (centre part)
    "nose_base": [98, 97, 2, 326, 327],
    # alar (nose-wing / nostril side) points
    "right_ala": [129, 64, 98, 49, 48, 219],
    "left_ala": [358, 294, 327, 279, 278, 439],
    "lips_outer": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
    "lips_inner": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
    "face_oval": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
                  377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
    # jawline from right ear (234) over the chin (152) to left ear (454)
    "jawline": [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397,
                288, 361, 323, 454],
    "chin": [176, 148, 152, 377, 400],
    # top of the face oval (mesh stops near the lower forehead; hairline is extrapolated)
    "forehead_oval": [21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251],
    "cheek": [50, 280, 205, 425, 116, 345],
    # zygomatic / mid-cheek (subject's right = image left)
    "right_cheek": [50, 101, 205, 123, 116, 117, 118, 119, 187, 147],
    "left_cheek":  [280, 330, 425, 352, 345, 346, 347, 348, 411, 376],
    "upper_lip": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291],
    "lower_lip": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
    # tip and immediate alar rim (narrower than the full ala group)
    "nose_tip": [1, 4, 5, 51, 45, 281, 275],
    "philtrum": [2, 0],
}
IDX = dict(R_IRIS=468, L_IRIS=473, R_EYE_OUT=33, R_EYE_IN=133, L_EYE_OUT=263, L_EYE_IN=362,
           GLABELLA=9, FOREHEAD_TOP=10, CHIN=152, R_EAR=234, L_EAR=454, NOSE_TIP=1,
           MOUTH_R=61, MOUTH_L=291, LIP_UP=0, LIP_LOW=17, SUBNASALE=2,
           R_BROW_TAIL=46, L_BROW_TAIL=276)


def ensure_model(path=None):
    path = path or DEFAULT_MODEL
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[fdlib] downloading face_landmarker.task -> {path}")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class FaceMesh:
    """Thin wrapper around mediapipe.tasks FaceLandmarker (478 pts incl. iris)."""

    def __init__(self, model_path=None, num_faces=2, min_conf=0.5, max_side=1600, with_pose=False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.max_side = max_side
        self.with_pose = bool(with_pose)
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model(model_path)),
            running_mode=vision.RunningMode.IMAGE, num_faces=num_faces,
            min_face_detection_confidence=min_conf, min_face_presence_confidence=min_conf,
            output_face_blendshapes=False, output_facial_transformation_matrixes=self.with_pose)
        self.lm = vision.FaceLandmarker.create_from_options(opts)

    def close(self):
        """Call explicitly before interpreter exit (mediapipe prints harmless errors otherwise)."""
        if self.lm is not None:
            self.lm.close()
            self.lm = None

    def detect(self, bgr):
        """Return list of (478,2) float32 arrays in pixel coords of `bgr`."""
        h, w = bgr.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        img = bgr if s == 1.0 else cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        out = []
        for f in res.face_landmarks:
            a = np.array([[p.x, p.y] for p in f], np.float32)
            a[:, 0] *= img.shape[1] / s
            a[:, 1] *= img.shape[0] / s
            out.append(a)
        return out


    def detect3d(self, bgr):
        """Return list of dicts: pts (478,3) in pixel units of `bgr` (z: same scale as x,
        more negative = closer to camera) and pose (4x4 facial transformation matrix or None)."""
        h, w = bgr.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        img = bgr if s == 1.0 else cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        mats = list(getattr(res, "facial_transformation_matrixes", None) or [])
        out = []
        for j, f in enumerate(res.face_landmarks):
            a = np.array([[p.x, p.y, p.z] for p in f], np.float32)
            a[:, 0] *= img.shape[1] / s
            a[:, 1] *= img.shape[0] / s
            a[:, 2] *= img.shape[1] / s
            M = np.array(mats[j], np.float64).reshape(4, 4) if j < len(mats) else None
            out.append(dict(pts=a, pose=M))
        return out


def pose_angles(M):
    """(yaw, pitch, roll) in degrees from a MediaPipe facial transformation matrix.
    yaw > 0: subject turned toward image-left (their right)."""
    R = np.asarray(M, float)[:3, :3]
    R = R / np.linalg.norm(R, axis=0, keepdims=True)
    yaw = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return float(yaw), float(pitch), float(roll)


def yaw_ratio(lm):
    """0 for a frontal face; |value| grows with head yaw (nose-tip offset between ear points)."""
    n, a, b = lm[IDX["NOSE_TIP"], 0], lm[IDX["R_EAR"], 0], lm[IDX["L_EAR"], 0]
    d1, d2 = n - a, b - n
    return float((d1 - d2) / max(d1 + d2, 1e-6))


def alignment_matrix(lm, out_px, eye_dist=0.25, eye_y=0.40, yaw_deg=0.0):
    """Similarity transform (2x3, src->crop) putting the iris centres on a horizontal line,
    inter-iris distance = eye_dist*out_px, eye midpoint at (0.5, eye_y)*out_px.
    yaw_deg (update10): the projected inter-iris distance shrinks ~cos(yaw); divide it out so
    a turned head gets the same physical scale as a frontal one (no-op at yaw 0)."""
    p_r, p_l = lm[IDX["R_IRIS"], :2].astype(np.float64), lm[IDX["L_IRIS"], :2].astype(np.float64)
    v = p_l - p_r
    dist = np.linalg.norm(v) / max(np.cos(np.radians(min(abs(float(yaw_deg)), 60.0))), 0.5)
    ang = np.arctan2(v[1], v[0])
    s = eye_dist * out_px / dist
    c, si = np.cos(-ang) * s, np.sin(-ang) * s
    R = np.array([[c, -si], [si, c]])
    mid = (p_r + p_l) / 2
    t = np.array([0.5 * out_px, eye_y * out_px]) - R @ mid
    return np.hstack([R, t[:, None]]).astype(np.float64), float(s)


def forehead_points(lm, factor=0.5):
    """Extrapolate the hairline: shift the oval-top points upward by `factor` x (glabella->top
    of oval distance), less so at the temples. Returns (n,2)."""
    idx = GROUPS["forehead_oval"]
    P = lm[idx].astype(np.float64).copy()
    up = lm[IDX["FOREHEAD_TOP"], 1] - lm[IDX["GLABELLA"], 1]       # negative number (upwards)
    cx = (lm[IDX["R_EAR"], 0] + lm[IDX["L_EAR"], 0]) / 2
    hw = abs(lm[IDX["L_EAR"], 0] - lm[IDX["R_EAR"], 0]) / 2
    prof = 1.0 - 0.55 * np.clip(np.abs(P[:, 0] - cx) / hw, 0, 1) ** 2
    P[:, 1] += factor * up * prof
    return P
