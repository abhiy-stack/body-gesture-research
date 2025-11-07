import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)
frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

camera_matrix = np.array([[frame_w, 0, frame_w / 2],
                          [0, frame_w, frame_h / 2],
                          [0, 0, 1]], dtype="double")
dist_coeffs = np.zeros((4, 1))

# 3D model points for head pose
model_points = np.array([
    (0.0, 0.0, 0.0),           # Nose tip
    (0.0, -330.0, -65.0),      # Chin
    (-225.0, 170.0, -135.0),   # Left eye corner
    (225.0, 170.0, -135.0),    # Right eye corner
    (-150.0, -150.0, -125.0),  # Left mouth corner
    (150.0, -150.0, -125.0),   # Right mouth corner
    (-75.0, 120.0, -100.0),    # Left eyebrow
    (75.0, 120.0, -100.0),     # Right eyebrow
    (0.0, 100.0, -100.0),      # Forehead center
])

face_indices = [1, 152, 33, 263, 61, 291, 70, 300, 10]

def is_looking_down(landmarks, img_w, img_h):
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    def eyelid_distance(indices):
        try:
            upper = np.mean([landmarks[indices[1]].y, landmarks[indices[2]].y])
            lower = np.mean([landmarks[indices[4]].y, landmarks[indices[5]].y])
            return abs(upper - lower) * img_h
        except IndexError:
            return 10

    left_openness = eyelid_distance(LEFT_EYE_INDICES)
    right_openness = eyelid_distance(RIGHT_EYE_INDICES)
    return left_openness < 5 or right_openness < 5

def get_gaze_direction(landmarks):
    try:
        left_iris = landmarks[468]
        left_eye_corner = landmarks[33]
        dx = left_iris.x - left_eye_corner.x
        if dx > 0.02:
            return "Looking Right"
        elif dx < -0.02:
            return "Looking Left"
        else:
            return "Looking Center"
    except IndexError:
        return "Unknown"

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)
    h, w, _ = image.shape

    status_text = "Waiting..."
    color = (255, 255, 255)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            image_points = []
            try:
                for idx in face_indices:
                    pt = face_landmarks.landmark[idx]
                    cx, cy = int(pt.x * w), int(pt.y * h)
                    image_points.append([cx, cy])
                    cv2.circle(image, (cx, cy), 2, (0, 255, 0), -1)
            except IndexError:
                continue

            if len(image_points) != len(model_points):
                continue

            success, rotation_vector, translation_vector = cv2.solvePnP(
                model_points,
                np.array(image_points, dtype="double"),
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            euler_angles = cv2.RQDecomp3x3(rotation_matrix)[0]
            pitch, yaw, roll = euler_angles

            gaze = get_gaze_direction(face_landmarks.landmark)

            if pitch > 15 and is_looking_down(face_landmarks.landmark, w, h):
                status_text = "Thinking Pose"
                color = (0, 165, 255)
            elif pitch > 15:
                status_text = "Bad Pose"
                color = (0, 0, 255)
            elif is_looking_down(face_landmarks.landmark, w, h):
                status_text = "Bad Eye Contact"
                color = (0, 0, 255)
            else:
                status_text = "Good Eye Contact"
                color = (0, 255, 0)

            cv2.putText(image, status_text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(image, f"Pitch: {pitch:.1f}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(image, f"Yaw: {yaw:.1f}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(image, f"Gaze: {gaze}", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Enhanced Face Analyzer", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()