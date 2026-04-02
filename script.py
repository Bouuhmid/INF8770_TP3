import cv2
import numpy as np

# =========================
# 1. Ground Truth
# =========================
ground_truth = {
    "F1": [1,13,17,21,26,30,37,46,51,56,59,66,70,72,79,85],
    "GOT": [2,5,7,9,12,14,16,21,23,24,25,27,29,37,39,41,43,45],
    "StarWars": [9]
}

# =========================
# 2. Histogramme HSV
# =========================
def compute_hist(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1], None, [50,60], [0,180,0,256])
    cv2.normalize(hist, hist)
    return hist


# =========================
# 3. Détection des shots
# =========================
def detect_shots(video_path, threshold=0.5):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Erreur ouverture vidéo: {video_path}")
        return []

    prev_hist = None
    shots = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hist = compute_hist(frame)

        if prev_hist is not None:
            dist = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)

            if dist > threshold:
                shots.append(frame_id)

        prev_hist = hist
        frame_id += 1

    cap.release()
    return shots

# =========================
# 4. Évaluation
# =========================
def evaluate(detected, gt, tol=2):
    TP = 0
    FP = 0
    FN = 0

    matched = []

    for g in gt:
        found = False
        for d in detected:
            if abs(g - d) <= tol:
                TP += 1
                matched.append(d)
                found = True
                break
        if not found:
            FN += 1

    for d in detected:
        if d not in matched:
            FP += 1

    return TP, FP, FN

# =========================
# 5. Extraction images-clés
# =========================
def extract_keyframes(video_path, shots, output_prefix):
    cap = cv2.VideoCapture(video_path)
    keyframes = []

    if len(shots) == 0:
        return keyframes
    
    if len(shots) == 1:
        # Si une seule transition, extraire à cette frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, shots[0])
        ret, frame = cap.read()
        if ret:
            filename = f"{output_prefix}_keyframe_0.jpg"
            cv2.imwrite(filename, frame)
            keyframes.append(filename)
    else:
        # Si plusieurs transitions, extraire entre chaque paire
        for i in range(len(shots) - 1):
            mid = (shots[i] + shots[i+1]) // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid)

            ret, frame = cap.read()
            if ret:
                filename = f"{output_prefix}_keyframe_{i}.jpg"
                cv2.imwrite(filename, frame)
                keyframes.append(filename)

    cap.release()
    return keyframes

# =========================
# 6. Tes vidéos
# =========================
videos = {
    "F1": "F1.mp4",
    "GOT": "GOT.mp4",
    "StarWars": "StarWars.mp4"
}

# =========================
# 7. Execution principale
# =========================
if __name__ == "__main__":

    print("=== Détection des transitions ===\n")

    for name, path in videos.items():
        print(f"Traitement: {name}")

        threshold = 0.3 if name == "StarWars" else 0.5
        detected = detect_shots(path, threshold=threshold)

        TP, FP, FN = evaluate(detected, ground_truth[name])

        print("Transitions détectées :", detected)
        print("TP:", TP, "FP:", FP, "FN:", FN)

        # Extraction images-clés
        keyframes = extract_keyframes(path, detected, name)
        print("Images-clés sauvegardées :", keyframes)

        print("-----------------------------")
