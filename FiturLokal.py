import cv2
import os
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

DATASET_PATH = "dataset"

OBJECT_CLASSES = [
    "buku",
    "mug",
    "botol",
    "mainan",
    "remote"
]

def load_dataset(dataset_path):
    data = []

    for label in OBJECT_CLASSES:
        folder = os.path.join(dataset_path, label)

        if not os.path.exists(folder):
            continue

        for file in os.listdir(folder):

            if file.endswith((".jpg", ".png", ".jpeg")):

                image_path = os.path.join(folder, file)

                image = cv2.imread(image_path)

                if image is None:
                    continue

                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

                data.append({
                    "label": label,
                    "filename": file,
                    "image": image,
                    "gray": gray
                })

    return data

def create_detector(method="SIFT"):

    method = method.upper()

    if method == "SIFT":
        detector = cv2.SIFT_create()

    elif method == "SURF":

        try:
            detector = cv2.xfeatures2d.SURF_create()

        except:
            print("SURF tidak tersedia.")
            return None

    elif method == "ORB":
        detector = cv2.ORB_create(nfeatures=1000)

    else:
        raise ValueError("Metode tidak dikenali")

    return detector

def extract_features(image_gray, detector):

    start = time.time()

    keypoints, descriptors = detector.detectAndCompute(
        image_gray,
        None
    )

    end = time.time()

    extraction_time = end - start

    if descriptors is not None:
        descriptor_dim = descriptors.shape[1]
    else:
        descriptor_dim = 0

    return {
        "keypoints": keypoints,
        "descriptors": descriptors,
        "num_keypoints": len(keypoints),
        "descriptor_dim": descriptor_dim,
        "time": extraction_time
    }

def draw_keypoints(image, keypoints):

    result = cv2.drawKeypoints(
        image,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    return result


def show_image(title, image):

    plt.figure(figsize=(8,6))

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.imshow(image, cmap='gray')
    plt.title(title)
    plt.axis("off")
    plt.show()

def brute_force_matching(desc1, desc2, method="SIFT"):

    if desc1 is None or desc2 is None:
        return []

    method = method.upper()

    if method in ["SIFT", "SURF"]:
        norm = cv2.NORM_L2
    else:
        norm = cv2.NORM_HAMMING

    bf = cv2.BFMatcher(norm)

    matches = bf.knnMatch(desc1, desc2, k=2)

    good_matches = []

    # Lowe Ratio Test
    for m, n in matches:

        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    return good_matches

def flann_matching(desc1, desc2, method="SIFT"):

    if desc1 is None or desc2 is None:
        return []

    method = method.upper()

    if method in ["SIFT", "SURF"]:

        index_params = dict(
            algorithm=1,
            trees=5
        )

        search_params = dict(checks=50)

        flann = cv2.FlannBasedMatcher(
            index_params,
            search_params
        )

    else:
        # ORB membutuhkan uint8
        desc1 = np.uint8(desc1)
        desc2 = np.uint8(desc2)

        index_params = dict(
            algorithm=6,
            table_number=6,
            key_size=12,
            multi_probe_level=1
        )

        search_params = dict(checks=50)

        flann = cv2.FlannBasedMatcher(
            index_params,
            search_params
        )

    matches = flann.knnMatch(desc1, desc2, k=2)

    good_matches = []

    for m, n in matches:

        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    return good_matches

def compute_homography_ransac(
    kp1,
    kp2,
    matches
):

    if len(matches) < 4:
        return None, None

    src_pts = np.float32([
        kp1[m.queryIdx].pt for m in matches
    ]).reshape(-1,1,2)

    dst_pts = np.float32([
        kp2[m.trainIdx].pt for m in matches
    ]).reshape(-1,1,2)

    H, mask = cv2.findHomography(
        src_pts,
        dst_pts,
        cv2.RANSAC,
        5.0
    )

    return H, mask

def draw_matches(
    img1,
    kp1,
    img2,
    kp2,
    matches,
    mask=None
):

    if mask is not None:
        matches_mask = mask.ravel().tolist()
    else:
        matches_mask = None

    result = cv2.drawMatches(
        img1,
        kp1,
        img2,
        kp2,
        matches,
        None,
        matchColor=(0,255,0),
        singlePointColor=(255,0,0),
        matchesMask=matches_mask,
        flags=2
    )

    return result

def build_vocabulary(
    descriptor_list,
    k=50
):

    all_descriptors = np.vstack(descriptor_list)

    kmeans = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        batch_size=100
    )

    kmeans.fit(all_descriptors)

    return kmeans


def build_histogram(
    descriptors,
    kmeans
):

    histogram = np.zeros(
        len(kmeans.cluster_centers_)
    )

    if descriptors is None:
        return histogram

    clusters = kmeans.predict(descriptors)

    for c in clusters:
        histogram[c] += 1

    histogram = histogram / np.sum(histogram)

    return histogram

def apply_pca(
    descriptors,
    n_components=32
):

    pca = PCA(n_components=n_components)

    reduced = pca.fit_transform(descriptors)

    return reduced, pca

def train_classifier(
    X_train,
    y_train,
    method="svm"
):

    method = method.lower()

    if method == "svm":

        clf = SVC(
            kernel='linear',
            probability=True
        )

    else:

        clf = KNeighborsClassifier(
            n_neighbors=3
        )

    clf.fit(X_train, y_train)

    return clf

def evaluate_classifier(
    clf,
    X_test,
    y_test
):

    y_pred = clf.predict(X_test)

    acc = accuracy_score(
        y_test,
        y_pred
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred
    )

    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "report": report
    }

if __name__ == "__main__":

    dataset = load_dataset(DATASET_PATH)

    print("="*50)
    print("TOTAL DATA :", len(dataset))
    print("="*50)

    METHOD = "SIFT"
    detector = create_detector(METHOD)

    all_descriptors = []
    histograms = []
    labels = []

    feature_database = []

    for item in dataset:

        result = extract_features(
            item["gray"],
            detector
        )

        print(f"""
        FILE               : {item['filename']}
        LABEL              : {item['label']}
        JUMLAH KEYPOINTS   : {result['num_keypoints']}
        DIMENSI DESCRIPTOR : {result['descriptor_dim']}
        WAKTU EKSTRAKSI    : {result['time']:.4f} detik
        """)

        feature_database.append({
            "label": item["label"],
            "filename": item["filename"],
            "image": item["image"],
            "keypoints": result["keypoints"],
            "descriptors": result["descriptors"]
        })

        if result["descriptors"] is not None:
            all_descriptors.append(
                result["descriptors"]
            )
 
    VOCAB_SIZE = 50

    kmeans = build_vocabulary(
        all_descriptors,
        k=VOCAB_SIZE
    )

    print("\nVocabulary berhasil dibuat.")

    for item in feature_database:

        hist = build_histogram(
            item["descriptors"],
            kmeans
        )

        histograms.append(hist)
        labels.append(item["label"])

    X = np.array(histograms)
    y = np.array(labels)

    clf = train_classifier(
        X,
        y,
        method="svm"
    )

    result = evaluate_classifier(
        clf,
        X,
        y
    )

    print("="*50)
    print("AKURASI :", result["accuracy"])
    print("="*50)

    print(result["report"])

    print("CONFUSION MATRIX")
    print(result["confusion_matrix"])

img1 = feature_database[0]
img2 = feature_database[1]

matches = brute_force_matching(
    img1["descriptors"],
    img2["descriptors"],
    method=METHOD
)

print("Jumlah good matches :", len(matches))

H, mask = compute_homography_ransac(
    img1["keypoints"],
    img2["keypoints"],
    matches
)

matched_image = draw_matches(
    img1["image"],
    img1["keypoints"],
    img2["image"],
    img2["keypoints"],
    matches,
    mask
)

show_image(
    "Feature Matching dengan RANSAC",
    matched_image
)

PCA_COMPONENTS = [16, 32, 64, 128]

for comp in PCA_COMPONENTS:

    print("="*50)
    print(f"PCA COMPONENT : {comp}")
    print("="*50)

    try:

        sample_desc = np.vstack(all_descriptors)

        reduced_desc, pca_model = apply_pca(
            sample_desc,
            n_components=comp
        )

        print("Shape sebelum PCA :", sample_desc.shape)
        print("Shape sesudah PCA :", reduced_desc.shape)

    except Exception as e:
        print("Error :", e)