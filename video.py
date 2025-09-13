import cv2
import os


video_path = r"C:\Users\barat\PycharmProjects\face detection\videos\4.mp4"


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


if not os.path.exists(video_path):
    print(f"[ERROR] File not found: {video_path}")
else:
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("[ERROR] Failed to open video. Check format or file corruption.")
    else:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of video or failed to read frame.")
                break


            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)


            )


            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)


            resized_frame = cv2.resize(frame, (500, 600))

            cv2.imshow("Face Detection", resized_frame)


            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

        cap.release()


        



