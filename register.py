import os
import cv2
import numpy as np
from utils.face_utils import ensure_dirs, get_cascade, detect_largest_face, preprocess_face

def main():
    ensure_dirs()
    cascade = get_cascade()

    user = input("Enter username (no spaces): ").strip()
    if not user:
        print("Username empty. Exit.")
        return

    user_dir = os.path.join("data", "faces", user)
    os.makedirs(user_dir, exist_ok=True)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Camera open aagala. Check camera permission.")
        return

    print("\nINSTRUCTIONS:")
    print("- Good lighting-la ukkaru")
    print("- Face straight-a camera pakkam")
    print("- SPACE press panna sample capture aagum")
    print("- Q press panna stop + train\n")

    samples = []
    count = 0
    target_samples = 20

    while True:
        ok, frame = cam.read()
        if not ok:
            print("Frame read fail.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rect = detect_largest_face(gray, cascade)

        display = frame.copy()
        if rect:
            x, y, w, h = rect
            cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(display, f"User: {user}  Samples: {count}/{target_samples}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.putText(display, "SPACE=capture  Q=quit+train",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.imshow("Register Face", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            if rect is None:
                print("No face detected. Try again.")
                continue

            face = preprocess_face(gray, rect)
            samples.append(face)
            count += 1

            cv2.imwrite(os.path.join(user_dir, f"{count:03d}.jpg"), face)
            print(f"Captured {count}/{target_samples}")

            if count >= target_samples:
                print("Enough samples captured.")
                break

        elif key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

    if len(samples) < 8:
        print("Too few samples. Register again with better lighting.")
        return

    # Train model using ALL saved faces (multi-user support)
    faces_root = os.path.join("data", "faces")
    all_faces = []
    all_labels = []
    label_map = {}
    label = 0

    for username in sorted(os.listdir(faces_root)):
        udir = os.path.join(faces_root, username)
        if not os.path.isdir(udir):
            continue
        label_map[label] = username

        for img_name in os.listdir(udir):
            if not img_name.lower().endswith(".jpg"):
                continue
            img_path = os.path.join(udir, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            all_faces.append(img)
            all_labels.append(label)

        label += 1

    all_labels = np.array(all_labels, dtype=np.int32)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(all_faces, all_labels)

    model_path = os.path.join("data", "models", "lbph_model.xml")
    recognizer.save(model_path)

    labels_path = os.path.join("data", "models", "labels.txt")
    with open(labels_path, "w", encoding="utf-8") as f:
        for k, v in label_map.items():
            f.write(f"{k},{v}\n")

    print("\n✅ Registration + Training done!")
    print("Model:", model_path)
    print("Labels:", labels_path)

if __name__ == "__main__":
    main()