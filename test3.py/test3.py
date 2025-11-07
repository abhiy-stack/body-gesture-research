import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe FaceMesh with refined iris tracking
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,  # Critical for iris/gaze
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Start video capture
cap = cv2.VideoCapture(0)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Calibrated Camera Matrix (adjust based on your device if possible)
camera_matrix = np.array([[w, 0, w/2],
                          [0, w, h/2],
                          [0, 0, 1]], dtype="double")
dist_coeffs = np.zeros((4, 1))

# 3D reference model (approximate average face dimensions)
model_points = np.array([
    (0.0, 0.0, 0.0),         # Nose tip
    (0.0, -330.0, -65.0),    # Chin
    (-225.0, 170.0, -135.0), # Left eye corner
    (225.0, 170.0, -135.0),  # Right eye corner
    (-150.0, -150.0, -125.0),# Left Mouth corner
    (150.0, -150.0, -125.0)  # Right mouth corner
])

face_indices = [1, 152, 33, 263, 61, 291]  # Nose, chin, eyes, mouth corners

# Smoothing variable
smooth_pitch = None
smooth_yaw = None
alpha = 0.2  # Smoothing factor (0 = fully smoothed, 1 = no smoothing)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)
    h, w, _ = image.shape

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Get key facial landmarks for orientation estimation
            image_points = []
            for idx in face_indices:
                lm = face_landmarks.landmark[idx]
                cx, cy = int(lm.x * w), int(lm.y * h)
                image_points.append([cx, cy])
                cv2.circle(image, (cx, cy), 3, (0, 255, 0), -1)

            image_points = np.array(image_points, dtype="double")

            # Solve PnP to estimate head pose
            success, rvec, tvec = cv2.solvePnP(
                model_points, image_points, camera_matrix, dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                # Convert rotation vector to Euler angles
                rmat, _ = cv2.Rodrigues(rvec)
                euler = cv2.RQDecomp3x3(rmat)[0]
                pitch_raw, yaw_raw, roll_raw = euler[0], euler[1], euler[2]

                # Smooth out values with EMA filter
                if smooth_pitch is None:
                    smooth_pitch, smooth_yaw = pitch_raw, yaw_raw
                else:
                    smooth_pitch = alpha * pitch_raw + (1 - alpha) * smooth_pitch
                    smooth_yaw = alpha * yaw_raw + (1 - alpha) * smooth_yaw

                # Evaluate gaze using eye landmarks
                left_eye_center = face_landmarks.landmark[468]  # Left iris center
                right_eye_center = face_landmarks.landmark[473]  # Right iris center

                # Use vertical ratio between upper/lower eyelid and iris to infer gaze
                left_upper = face_landmarks.landmark[159]
                left_lower = face_landmarks.landmark[145]
                right_upper = face_landmarks.landmark[386]
                right_lower = face_landmarks.landmark[374]

                # Calculate eye openness (vertical distance between lid and pupil)
                left_openness = left_upper.y - left_lower.y
                right_openness = right_upper.y - right_lower.y

                # Compare pupil vertical position to detect downward gaze
                avg_pupil_y = (left_eye_center.y + right_eye_center.y) / 2
                avg_upper_y = (left_upper.y + right_upper.y) / 2
                avg_lower_y = (left_lower.y + right_lower.y) / 2

                look_down_ratio = (avg_pupil_y - avg_upper_y) / (avg_lower_y - avg_upper_y)

                # Decision logic
                if smooth_pitch > 10:  # Head tilted downward
                    status = "Bad Pose"
                    color = (0, 0, 255)
                elif look_down_ratio > 0.7:  # Eyes looking down
                    status = "Bad Eye Contact"
                    color = (0, 0, 255)
                else:
                    status = "Good Eye Contact"
                    color = (0, 255, 0)

                # Draw results
                cv2.putText(image, status, (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                cv2.putText(image, f"Pitch: {smooth_pitch:.2f}", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(image, f"LookRatio: {look_down_ratio:.2f}", (50, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("High Accuracy Eye & Head Tracker", image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()