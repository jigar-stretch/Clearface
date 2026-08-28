import numpy as np
import cv2
from livepass.livepass_core.utils.face import embedding_facenet, cosine


def test_same_crop_similarity_higher_than_different():
    # Synthetic faces: two similar crops vs different color blocks
    face1 = np.full((160, 160, 3), 180, dtype=np.uint8)
    cv2.circle(face1, (80, 80), 40, (200, 200, 200), -1)

    face1b = face1.copy()

    face2 = np.full((160, 160, 3), 50, dtype=np.uint8)
    cv2.rectangle(face2, (40, 40), (120, 120), (70, 70, 70), -1)

    emb1 = embedding_facenet(face1)
    emb1b = embedding_facenet(face1b)
    emb2 = embedding_facenet(face2)

    sim_same = cosine(emb1, emb1b)
    sim_diff = cosine(emb1, emb2)

    assert sim_same > sim_diff
