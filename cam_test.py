import cv2, time

cap = cv2.VideoCapture(0)
time.sleep(1)
print("Camera ready. Showing window for 5 seconds...")
t0 = time.time()
count = 0
while time.time() - t0 < 5:
    ret, frame = cap.read()
    if ret:
        cv2.imshow("cam_test", frame)
        count += 1
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
print(f"Showed {count} frames")
cap.release()
cv2.destroyAllWindows()
