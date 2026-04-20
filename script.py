import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
import os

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
    return hist.flatten()

# =========================
# 3. Détection des shots
# =========================
def detect_shots(video_path, threshold=0.5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erreur ouverture vidéo: {video_path}")
        return [], []

    prev_hist = None
    shots = []
    distances = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hist = compute_hist(frame)

        if prev_hist is not None:
            h1 = hist.reshape(50, 60)
            h2 = prev_hist.reshape(50, 60)
            cv2.normalize(h1, h1)
            cv2.normalize(h2, h2)
            dist = cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
            distances.append((frame_id, dist))
            if dist > threshold:
                shots.append(frame_id)

        prev_hist = hist
        frame_id += 1

    cap.release()
    return shots, distances

# =========================
# 4. Évaluation
# =========================
def evaluate(detected, gt, tol=2):
    TP, FP, FN = 0, 0, 0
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

def compute_metrics(TP, FP, FN):
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
    fscore    = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)
    return precision, recall, fscore

# =========================
# 5. Extraction frames d'un shot
# =========================
def get_shot_frames(video_path, shot_boundaries, max_frames_per_shot=30):
    """
    Pour chaque prise de vue (segment entre deux transitions), extrait jusqu'à
    max_frames_per_shot frames uniformément échantillonnées.
    Retourne: liste de (shot_index, frame_id, frame_img)
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Définir les segments
    boundaries = [0] + sorted(shot_boundaries) + [total_frames]
    segments = [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries)-1)]

    result = []
    cap = cv2.VideoCapture(video_path)

    for shot_idx, (start, end) in enumerate(segments):
        length = end - start
        if length <= 0:
            continue
        # Échantillonnage uniforme
        n = min(max_frames_per_shot, length)
        sample_ids = np.linspace(start, end-1, n, dtype=int)

        for fid in sample_ids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
            ret, frame = cap.read()
            if ret:
                result.append((shot_idx, int(fid), frame))

    cap.release()
    return result, segments

# =========================
# 6. K-Means clustering pour images-clés
# =========================
def extract_keyframes_kmeans(video_path, shots, n_keyframes_per_shot=1):
    """
    Pour chaque prise de vue, applique K-Means sur les histogrammes HSV des frames,
    et sélectionne la frame la plus proche du centroïde comme image-clé.
    """
    shot_frames, segments = get_shot_frames(video_path, shots, max_frames_per_shot=30)

    # Grouper par shot
    shots_dict = {}
    for shot_idx, fid, frame in shot_frames:
        if shot_idx not in shots_dict:
            shots_dict[shot_idx] = []
        shots_dict[shot_idx].append((fid, frame))

    keyframes = []  # liste de (shot_idx, frame_id, frame_img)

    for shot_idx in sorted(shots_dict.keys()):
        frames_list = shots_dict[shot_idx]
        if len(frames_list) == 0:
            continue

        # Calculer histogrammes
        hists = []
        for fid, frame in frames_list:
            h = compute_hist(frame)
            hists.append(h)
        hists = np.array(hists)

        k = min(n_keyframes_per_shot, len(frames_list))

        if k == 1 or len(frames_list) <= 2:
            # Prendre la frame du milieu
            mid = len(frames_list) // 2
            fid, frame = frames_list[mid]
            keyframes.append((shot_idx, fid, frame))
        else:
            # K-Means
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(hists)

            for c_idx in range(k):
                centroid = kmeans.cluster_centers_[c_idx]
                # Trouver la frame la plus proche du centroïde
                cluster_mask = kmeans.labels_ == c_idx
                cluster_indices = np.where(cluster_mask)[0]
                if len(cluster_indices) == 0:
                    continue
                dists = np.linalg.norm(hists[cluster_indices] - centroid, axis=1)
                best_local = cluster_indices[np.argmin(dists)]
                fid, frame = frames_list[best_local]
                keyframes.append((shot_idx, fid, frame))

    return keyframes, segments

# =========================
# 7. Génération des mosaïques
# =========================
def generate_mosaic(keyframes, video_name, output_path, max_cols=5):
    """
    Génère une mosaïque des images-clés extraites pour une vidéo.
    """
    if len(keyframes) == 0:
        print(f"Aucune image-clé pour {video_name}")
        return

    n = len(keyframes)
    cols = min(max_cols, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 2.5))
    fig.suptitle(f'Mosaïque des images-clés — {video_name}\n({n} images-clés extraites par K-Means)',
                 fontsize=13, fontweight='bold', y=1.01)

    # Uniformiser axes en liste plate
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    for idx, (shot_idx, fid, frame) in enumerate(keyframes):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Redimensionner pour uniformité
        rgb = cv2.resize(rgb, (320, 180))
        ax.imshow(rgb)
        ax.set_title(f'Shot {shot_idx+1} | Frame {fid}', fontsize=8)
        ax.axis('off')

    # Masquer les axes vides
    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Mosaïque sauvegardée : {output_path}")

# =========================
# 8. Graphique distances + seuil
# =========================
def plot_distances(distances, shots, gt, video_name, threshold, output_path):
    frames = [d[0] for d in distances]
    dists  = [d[1] for d in distances]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(frames, dists, color='steelblue', linewidth=0.8, label='Distance Bhattacharyya')
    ax.axhline(threshold, color='red', linestyle='--', linewidth=1.2,
               label=f'Seuil = {threshold}')

    for s in shots:
        ax.axvline(s, color='orange', linewidth=0.8, alpha=0.7)
    for g in gt:
        ax.axvline(g, color='green', linewidth=0.8, alpha=0.5, linestyle=':')

    orange_patch = mpatches.Patch(color='orange', label='Détecté')
    green_patch  = mpatches.Patch(color='green',  label='Vérité terrain')
    ax.legend(handles=[ax.lines[0], ax.lines[1], orange_patch, green_patch], fontsize=9)

    ax.set_xlabel('Numéro de frame', fontsize=10)
    ax.set_ylabel('Distance de Bhattacharyya', fontsize=10)
    ax.set_title(f'Distances inter-frames — {video_name}', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Graphique distances sauvegardé : {output_path}")

# =========================
# 9. Graphique seuil vs métriques
# =========================
def plot_threshold_sensitivity(video_path, gt, video_name, output_path):
    thresholds = np.arange(0.05, 1.0, 0.05)
    precisions, recalls, fscores = [], [], []

    for t in thresholds:
        shots, _ = detect_shots(video_path, threshold=t)
        TP, FP, FN = evaluate(shots, gt)
        p, r, f = compute_metrics(TP, FP, FN)
        precisions.append(p)
        recalls.append(r)
        fscores.append(f)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(thresholds, precisions, 'b-o', markersize=4, label='Précision')
    ax.plot(thresholds, recalls,   'g-s', markersize=4, label='Rappel')
    ax.plot(thresholds, fscores,   'r-^', markersize=4, label='F-Score')
    ax.set_xlabel('Seuil de détection', fontsize=10)
    ax.set_ylabel('Score', fontsize=10)
    ax.set_title(f'Sensibilité au seuil — {video_name}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Graphique sensibilité sauvegardé : {output_path}")

# =========================
# 10. Exécution principale
# =========================
videos = {
    "F1":       "F1.mp4",
    "GOT":      "GOT.mp4",
    "StarWars": "StarWars.mp4"
}

thresholds = {
    "F1":       0.5,
    "GOT":      0.5,
    "StarWars": 0.3
}

os.makedirs("output_figures", exist_ok=True)

if __name__ == "__main__":
    print("=== Détection des transitions avec K-Means ===\n")

    results_table = {}

    for name, path in videos.items():
        print(f"\n--- Traitement : {name} ---")
        threshold = thresholds[name]

        # Détection
        detected, distances = detect_shots(path, threshold=threshold)
        print(f"  Transitions détectées : {detected}")

        # Évaluation
        TP, FP, FN = evaluate(detected, ground_truth[name])
        P, R, F = compute_metrics(TP, FP, FN)
        print(f"  TP={TP}  FP={FP}  FN={FN}")
        print(f"  Précision={P:.2f}  Rappel={R:.2f}  F-Score={F:.2f}")
        results_table[name] = (TP, FP, FN, P, R, F, detected)

        # Extraction images-clés avec K-Means
        keyframes, segments = extract_keyframes_kmeans(path, detected, n_keyframes_per_shot=1)
        print(f"  Nombre d'images-clés extraites : {len(keyframes)}")

        # Mosaïque
        mosaic_path = f"output_figures/{name}_mosaic.png"
        generate_mosaic(keyframes, name, mosaic_path)

        # Graphique distances
        if distances:
            dist_path = f"output_figures/{name}_distances.png"
            plot_distances(distances, detected, ground_truth[name],
                           name, threshold, dist_path)

        # Sensibilité au seuil
        sens_path = f"output_figures/{name}_sensitivity.png"
        plot_threshold_sensitivity(path, ground_truth[name], name, sens_path)

    print("\n=== Résumé final ===")
    print(f"{'Vidéo':<12} {'TP':>4} {'FP':>4} {'FN':>4} {'P':>7} {'R':>7} {'F':>7}")
    print("-" * 50)
    for name, (TP, FP, FN, P, R, F, _) in results_table.items():
        print(f"{name:<12} {TP:>4} {FP:>4} {FN:>4} {P:>7.2f} {R:>7.2f} {F:>7.2f}")