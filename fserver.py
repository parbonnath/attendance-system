import threading
import time

import cv2
import numpy as np
import requests
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from flask import Flask, jsonify, request
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms

app = Flask(__name__)

running = False
attendance = {}
thread = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

mtcnn = MTCNN(keep_all=True, device=device)
model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ]
)


def get_embedding(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(img)
    return emb.cpu().numpy()[0]


def fetch_known_faces():
    ng_rok = "https://b354802f8e34.ngrok-free.app/"
    url = (
        "https://b354802f8e34.ngrok-free.app/api/auth/students"  # Node server endpoint
    )
    response = requests.get("https://b354802f8e34.ngrok-free.app/api/auth/students")
    faces_data = response.json()
    print(faces_data)
    known_faces = {}
    for face in faces_data["students"]:
        name = face["name"]
        college_id = face["collageid"]
        img_url = ng_rok + face["profilePic"]

        # If path has localhost, replace with ngrok/public domain if needed
        img_resp = requests.get(img_url)
        img_array = np.frombuffer(img_resp.content, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is not None:
            emb = get_embedding(img)
            if emb is not None:
                known_faces[(name, college_id)] = emb

    return known_faces


def recognition_loop():
    global running, attendance

    known_faces = fetch_known_faces()

    # Initialize attendance dictionary
    attendance = {
        (name, cid): {"total_time": 0, "last_seen": None}
        for (name, cid) in known_faces.keys()
    }

    cap = cv2.VideoCapture(0)
    last_check = 0

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()

        # Run detection every 5 seconds
        if now - last_check >= 5:
            last_check = now

            boxes, _ = mtcnn.detect(frame)

            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box)
                    face = frame[y1:y2, x1:x2]

                    if face.size == 0:
                        continue

                    emb = get_embedding(face)

                    best_match = None
                    best_score = -1
                    matched_id = None

                    for (name, college_id), known_emb in known_faces.items():
                        sim = cosine_similarity([emb], [known_emb])[0][0]
                        if sim > best_score:
                            best_score = sim
                            best_match = name
                            matched_id = college_id

                    if best_match is not None and best_score > 0.6:
                        key = (best_match, matched_id)
                        if attendance[key]["last_seen"] is not None:
                            attendance[key]["total_time"] += (
                                now - attendance[key]["last_seen"]
                            )

                        attendance[key]["last_seen"] = now

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{best_match} ({best_score:.2f})",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )
                    else:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(
                            frame,
                            "Unknown",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2,
                        )

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


@app.route("/start", methods=["POST"])
def start_system():
    global running, thread
    if not running:
        running = True
        thread = threading.Thread(target=recognition_loop)
        thread.start()
        return jsonify({"status": "started"})
    return jsonify({"status": "already running"})


@app.route("/stop", methods=["POST"])
def stop_system():
    global running, attendance
    running = False

    # Prepare attendance summary
    report = []
    for (name, cid), data in attendance.items():
        minutes = data["total_time"] / 60
        report.append(
            {"name": name, "collegeId": cid, "timePresentMinutes": round(minutes, 2)}
        )

    return jsonify({"status": "stopped", "attendance": report})


if __name__ == "__main__":
    app.run(port=6000)
