import cv2
from ultralytics import YOLO

# -------------------------------
# Load YOLOv8 model
# -------------------------------
model = YOLO("yolov8n.pt")  # small, fast model

# -------------------------------
# Video input
# -------------------------------
video_path = "Videos/23258-334228230_medium.mp4"
cap = cv2.VideoCapture(video_path)

# -------------------------------
# Obstacle classes
# -------------------------------
OBSTACLE_CLASSES = [0, 2, 3, 5, 7]  # person, car, motorcycle, bus, truck
APPROACH_THRESHOLD = 2000  # minimum area increase per frame to consider approaching

# Dictionary to track previous object areas
prev_areas = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 500))

    # -------------------------------
    # YOLO detection
    # -------------------------------
    results = model(frame, conf=0.4, classes=OBSTACLE_CLASSES, verbose=False)
    obstacle_detected = False

    current_areas = {}

    for r in results:
        for i, box in enumerate(r.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            area = (x2 - x1) * (y2 - y1)
            current_areas[i] = area

            # Draw bounding box and center
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

            # If the object is approaching
            if i in prev_areas and (area - prev_areas[i]) > APPROACH_THRESHOLD:
                obstacle_detected = True
                cv2.putText(frame, "OBSTACLE APPROACHING!",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    prev_areas = current_areas.copy()

    # -------------------------------
    # Status display
    # -------------------------------
    if obstacle_detected:
        status_text = "OBSTACLE DETECTED - STOP"
        color = (0, 0, 255)
    else:
        status_text = "CLEAR PATH - MOVE FORWARD"
        color = (0, 255, 0)

    cv2.putText(frame, status_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Robot Obstacle Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
