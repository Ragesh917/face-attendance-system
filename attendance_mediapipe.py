import cv2
import mediapipe as mp
import numpy as np
import os

from db import init_db, mark_present
from utils.face_utils import get_cascade, preprocess_face, detect_largest_face

MODEL_PATH = "data/models/lbph_model.xml"
LABELS_PATH = "data/models/labels.txt"

THRESHOLD = 65

def load_labels():

    m = {}

    with open(LABELS_PATH,"r") as f:
        for line in f:
            k,v = line.strip().split(",")
            m[int(k)] = v

    return m


def main():

    init_db()

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    labels = load_labels()

    cascade = get_cascade()

    cam = cv2.VideoCapture(0)

    print("Face Attendance Running")

    while True:

        ret,frame = cam.read()

        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

        rect = detect_largest_face(gray,cascade)

        if rect:

            x,y,w,h = rect

            face = preprocess_face(gray,rect)

            label,conf = recognizer.predict(face)

            name = labels.get(label,"Unknown")

            if conf < THRESHOLD:

                marked = mark_present(name)

                if marked:
                    text = f"{name} Marked"
                else:
                    text = f"{name} Already"

            else:

                text = "Unknown"

            cv2.putText(frame,text,(x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow("Attendance",frame)

        if cv2.waitKey(1)==ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__=="__main__":
    main()