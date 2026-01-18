import cv2

# Read image
img = cv2.imread("image/ob11.jpg")

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# Apply thresholding
_, binary = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY_INV)

# Check if obstacle exists
if cv2.countNonZero(binary) > 0:
    print("Obstacle Detected")
    status = "OBSTACLE PRESENT"
else:
    print("No Obstacle")
    status = "PATH CLEAR"

# Display result
cv2.putText(img, status, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

cv2.imshow("Gray Image", gray)
cv2.imshow("Binary Image", binary)
cv2.imshow("Result", img)

cv2.waitKey(0)
cv2.destroyAllWindows()
