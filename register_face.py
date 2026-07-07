import cv2
import os

# Load the face detection model
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Ask for the person's name
name = input("Enter your name: ").strip()

# Create folder for this person
folder = os.path.join("dataset", name)
os.makedirs(folder, exist_ok=True)

# Start webcam
camera = cv2.VideoCapture(0)

count = 0
max_images = 30

print("\nPress 'S' to start capturing faces.")
print("Press 'Q' anytime to quit.\n")

capturing = False

while True:
    success, frame = camera.read()

    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Draw rectangles around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Display instructions
    cv2.putText(
        frame,
        f"Captured: {count}/{max_images}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Face Registration", frame)

    key = cv2.waitKey(1) & 0xFF

    # Start capturing when S is pressed
    if key == ord("s"):
        capturing = True

    # Quit
    if key == ord("q"):
        break

    # Save faces automatically
    if capturing and len(faces) > 0 and count < max_images:
        x, y, w, h = faces[0]

        face = frame[y:y + h, x:x + w]

        count += 1

        filename = os.path.join(folder, f"img_{count}.jpg")
        cv2.imwrite(filename, face)

        print(f"Saved {filename}")

        cv2.waitKey(150)

    if count >= max_images:
        print("\nRegistration Completed!")
        break

camera.release()
cv2.destroyAllWindows()