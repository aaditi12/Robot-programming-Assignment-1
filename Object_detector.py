import cv2
import numpy as np
from scipy.spatial import distance
import itertools
from ultralytics import YOLO

# -------------------------------
# Load YOLOv8 Model (car detection)
# -------------------------------
model = YOLO("yolov8n.pt")  # small, fast model

# -------------------------------
# Video input
# -------------------------------
video_path = "Videos/traffic1 (1080p).mp4"  # your uploaded video
cap = cv2.VideoCapture(video_path)

OBSTACLE_DISTANCE = 150  # pixels threshold for potential crash
APPROACH_RATE = 5        # pixels/frame for closing speed

prev_positions = {}
prev_distances = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 500))

    # -------------------------------
    # YOLO car detection
    # -------------------------------
    results = model(frame, conf=0.4, classes=[2,3,5,7], verbose=False)
    objects = {}

    for r in results:
        for i, box in enumerate(r.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1+x2)//2, (y1+y2)//2
            objects[i] = (cx, cy, (x1,y1,x2,y2))

    # -------------------------------
    # Crash Prediction
    # -------------------------------
    obstacle = False
    current_distances = {}

    for (id1, o1), (id2, o2) in itertools.combinations(objects.items(), 2):
        c1, c2 = o1[:2], o2[:2]
        dist = distance.euclidean(c1, c2)
        pair = tuple(sorted((id1, id2)))
        current_distances[pair] = dist

        if pair in prev_distances:
            prev_dist = prev_distances[pair]

            # If distance is small AND decreasing quickly → crash likely
            if dist < OBSTACLE_DISTANCE and prev_dist - dist > APPROACH_RATE:
                obstacle = True
                cv2.line(frame, c1, c2, (0,0,255), 3)
                cv2.putText(frame, "⚠ IMMINENT CRASH",
                            ((c1[0]+c2[0])//2, (c1[1]+c2[1])//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    prev_distances = current_distances.copy()

    # -------------------------------
    # Draw car bounding boxes
    # -------------------------------
    for obj_id, (cx, cy, (x1,y1,x2,y2)) in objects.items():
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.circle(frame, (cx,cy), 4, (255,0,0), -1)
        cv2.putText(frame, f"ID {obj_id}", (cx-10, cy-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    # -------------------------------
    # Display Status
    # -------------------------------
    if obstacle:
        cv2.putText(frame, "OBSTACLE DETECTED - STOP",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
    else:
        cv2.putText(frame, "CLEAR PATH",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)

    cv2.imshow("Crash Predictor", frame)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()




