import cv2
from tensorflow.keras.models import model_from_json
import numpy as np

# Load model JSON
with open(r"C:\Users\ASUS\Downloads\face_emotion_detection\facialemotionmodel.json", "r") as json_file:
    model_json = json_file.read()

model = model_from_json(model_json)
model.load_weights(r"C:\Users\ASUS\Downloads\face_emotion_detection\facialemotionmodel.h5")

# Load Haar Cascade
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)
if face_cascade.empty():
    print("Error: Haar cascade not loaded!")
    exit()

# Preprocessing function
def extract_features(image):
    image = np.array(image).reshape(1, 48, 48, 1)
    return image / 255.0

# Emotion labels
labels = {0: 'angry', 1: 'disgust', 2: 'fear', 
          3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

# Start webcam
webcam = cv2.VideoCapture(0)

while True:
    ret, frame = webcam.read()
    if not ret:
        break

    # Resize for faster processing
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48, 48))
        img = extract_features(roi)

        pred = model.predict(img, verbose=0)[0]
        label_index = np.argmax(pred)
        label = labels[label_index]
        confidence = pred[label_index]

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f"{label} ({confidence:.2f})", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show the frame
    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(10) & 0xFF == 27:  # ESC to exit
        break

webcam.release()
cv2.destroyAllWindows()
