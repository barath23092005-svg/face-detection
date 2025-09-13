import cv2
import os


image_path = r"C:\Users\barat\PycharmProjects\face detection\images\barath.jpg"
trainedDataset=cv2.CascadeClassifier('haarcascade_frontalface_default.xml')


if not os.path.exists(image_path):
    print(f"[ERROR] File not found: {image_path}")
else:
    img = cv2.imread(image_path)

    if img is None:
        print("[ERROR] Failed to load the image. Check file format or corruption.")
    else:
        print(f"[INFO] Successfully loaded: {image_path}")

        gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        resized_gray = cv2.resize(gray, (500, 600))


        resized_img = cv2.resize(img, (500, 600))
        faces=trainedDataset.detectMultiScale(resized_gray)
        print(faces)
        for X,Y,Z,W in faces:
            cv2.rectangle(resized_img,(X,Y),(X+Z,Y+W),(255,0,0),2)

        cv2.imshow("barath - Resized", resized_img)
        #cv2.imshow('Gray',resized_gray)
        cv2.waitKey(0)









