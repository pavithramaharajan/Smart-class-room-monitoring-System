import cv2
import mediapipe as mp
import csv
from datetime import datetime
from scipy.spatial import distance as dist
import os
# -----------------------------
# MediaPipe Setup
# -----------------------------
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Attendance flag
attendance_marked = False
distracted_count_total = 0
sleep_count_total = 0
sleep_start_time = None
total_sleep_time = 0
previous_state = "Attentive"
# Sleep variables
closed_eyes_frames = 0
sleep_threshold = 15  # More frames = sleeping

# Eye landmark points
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# -----------------------------
# Attendance Function
# -----------------------------
def mark_attendance():
    global attendance_marked

    if not attendance_marked:
        with open("attendance.csv", mode="a", newline="") as file:
            writer = csv.writer(file)
            time_now = datetime.now().strftime("%H:%M:%S")
            writer.writerow(["Student1", time_now, "Present"])

        attendance_marked = True
        print("Attendance Marked!")
def save_student_stats():
    with open("student_stats.csv", mode="w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Student Name",
            "Attendance",
            "Distracted Count",
            "Sleep Count",
            "Total Sleep Seconds"
        ])

        writer.writerow([
            "Student1",
            "Present" if attendance_marked else "Absent",
            distracted_count_total,
            sleep_count_total,
            total_sleep_time
        ])

# -----------------------------
# Eye Aspect Ratio Function
# -----------------------------
def eye_aspect_ratio(eye_points, landmarks, w, h):
    points = []

    for p in eye_points:
        x = int(landmarks[p].x * w)
        y = int(landmarks[p].y * h)
        points.append((x, y))

    A = dist.euclidean(points[1], points[5])
    B = dist.euclidean(points[2], points[4])
    C = dist.euclidean(points[0], points[3])

    ear = (A + B) / (2.0 * C)
    return ear


# -----------------------------
# Camera
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam")
    exit()


with mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.5
) as face_detection, mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:
    
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        h, w = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Face detection
        face_results = face_detection.process(rgb_frame)

        face_count = 0
        sleep_count = sleep_count_total
        distracted_count = distracted_count_total
        if face_results.detections:
            for detection in face_results.detections:
                face_count += 1
                mp_drawing.draw_detection(frame, detection)

            mark_attendance()

        # Face mesh for eyes
        mesh_results = face_mesh.process(rgb_frame)

        student_state = "Attentive"

        if mesh_results.multi_face_landmarks:
            for face_landmarks in mesh_results.multi_face_landmarks:
                landmarks = face_landmarks.landmark

                # Eye EAR
                left_ear = eye_aspect_ratio(LEFT_EYE, landmarks, w, h)
                right_ear = eye_aspect_ratio(RIGHT_EYE, landmarks, w, h)

                avg_ear = (left_ear + right_ear) / 2.0

                # Nose landmark
                nose_x = landmarks[1].x
                nose_y = landmarks[1].y

                # Eye closed detection
                if avg_ear < 0.20:
                    closed_eyes_frames += 1
                else:
                    closed_eyes_frames = 0

                # Sleeping priority
                if closed_eyes_frames > sleep_threshold:
                    student_state = "Sleeping"

                    if previous_state != "Sleeping":
                        sleep_count_total += 1
                        sleep_start_time = datetime.now()

                elif nose_x < 0.25 or nose_x > 0.75 or nose_y > 0.75:
                    student_state = "Distracted"

                    if previous_state != "Distracted":
                        distracted_count_total += 1

                    # If waking from sleep
                    if previous_state == "Sleeping" and sleep_start_time:
                        total_sleep_time += int(
                            (datetime.now() - sleep_start_time).total_seconds()
                        )

                else:
                    student_state = "Attentive"

                    # If waking from sleep
                    if previous_state == "Sleeping" and sleep_start_time:
                        total_sleep_time += int(
                            (datetime.now() - sleep_start_time).total_seconds()
                        )

                previous_state = student_state

                # Save stats continuously
                save_student_stats()
        
        # Display
        cv2.putText(
            frame,
            f"Faces Detected: {face_count}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        attendance_status = "Present" if attendance_marked else "Absent"

        cv2.putText(
            frame,
            f"Attendance: {attendance_status}",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            f"State: {student_state}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255) if student_state == "Sleeping" else (0, 255, 255),
            2
        )
        cv2.putText(
            frame,
            f"Sleeping: {sleep_count}",
            (10, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Distracted: {distracted_count}",
            (10, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 165, 255),
            2
        )

        cv2.imshow("Smart Classroom Monitoring", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()