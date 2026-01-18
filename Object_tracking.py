import cv2
import numpy as np
from scipy.spatial import distance
import itertools

# -------------------------------
# Centroid Tracker Class
# -------------------------------
class CentroidTracker:
    def __init__(self, max_disappeared=50):
        self.next_object_id = 0
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, centroids):
        if len(centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        if len(self.objects) == 0:
            for centroid in centroids:
                self.register(centroid)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = distance.cdist(np.array(object_centroids), np.array(centroids))

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = centroids[col]
                self.disappeared[object_id] = 0

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)

            if D.shape[0] >= D.shape[1]:
                for row in unused_rows:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
            else:
                for col in unused_cols:
                    self.register(centroids[col])

        return self.objects

# -------------------------------
# Video Processing
# -------------------------------
video_path = "Videos/traffic1 (1080p).mp4"   # 🔴 Change to your video
cap = cv2.VideoCapture(video_path)

fgbg = cv2.createBackgroundSubtractorMOG2()
tracker = CentroidTracker()

# Distance threshold for obstacle (robot safety distance)
OBSTACLE_DISTANCE = 80  # pixels (adjust based on camera)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 500))
    fgmask = fgbg.apply(frame)

    # Noise removal
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    fgmask = cv2.dilate(fgmask, None, iterations=2)

    contours, _ = cv2.findContours(
        fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    centroids = []

    for cnt in contours:
        if cv2.contourArea(cnt) < 500:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx = int(x + w / 2)
        cy = int(y + h / 2)
        centroids.append((cx, cy))

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    objects = tracker.update(centroids)

    # -------------------------------
    # OBSTACLE DETECTION LOGIC
    # -------------------------------
    obstacle_detected = False

    for (id1, c1), (id2, c2) in itertools.combinations(objects.items(), 2):
        dist = distance.euclidean(c1, c2)

        if dist < OBSTACLE_DISTANCE:
            obstacle_detected = True
            cv2.line(frame, c1, c2, (0, 0, 255), 2)
            cv2.putText(frame, f"WARNING {int(dist)}",
                        ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # -------------------------------
    # Draw Object IDs
    # -------------------------------
    for object_id, centroid in objects.items():
        cv2.putText(frame, f"ID {object_id}",
                    (centroid[0] - 10, centroid[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.circle(frame, centroid, 4, (255, 0, 0), -1)

    # -------------------------------
    # ROBOT STATUS DISPLAY
    # -------------------------------
    if obstacle_detected:
        status_text = "OBSTACLE DETECTED - STOP ROBOT"
        color = (0, 0, 255)
        # Here you can send STOP command to robot
    else:
        status_text = "CLEAR PATH - MOVE FORWARD"
        color = (0, 255, 0)
        # Here you can send MOVE command to robot

    cv2.putText(frame, status_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

    cv2.imshow("Robot Obstacle Tracker", frame)
    cv2.imshow("Foreground Mask", fgmask)

    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
