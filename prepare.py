"""Cut face crops from FaceForensics++ videos, using the official train/val/test splits."""
import argparse, json
from pathlib import Path
import cv2

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def crop_face(frame, scale=1.3):
    faces = detector.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    side = int(max(w, h) * scale)
    x0, y0 = max(x + w // 2 - side // 2, 0), max(y + h // 2 - side // 2, 0)
    return frame[y0:y0 + side, x0:x0 + side]


def frames(video, count):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(0, total, max(total // count, 1))[:count]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok:
            yield i, frame
    cap.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="FaceForensics++ download folder")
    p.add_argument("--splits", default="splits", help="folder with train.json, val.json, test.json")
    p.add_argument("--method", default="FaceSwap")
    p.add_argument("--compression", default="c0")
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--out", default="faces")
    a = p.parse_args()
    root = Path(a.root)
    for split in ("train", "val", "test"):
        pairs = json.loads(Path(a.splits, f"{split}.json").read_text())
        groups = {
            "real": (root / f"original_sequences/youtube/{a.compression}/videos",
                     [v for pair in pairs for v in pair]),
            "fake": (root / f"manipulated_sequences/{a.method}/{a.compression}/videos",
                     [f"{x}_{y}" for i, j in pairs for x, y in ((i, j), (j, i))]),
        }
        for label, (folder, names) in groups.items():
            out = Path(a.out, split, label)
            out.mkdir(parents=True, exist_ok=True)
            saved = 0
            for name in names:
                for i, frame in frames(folder / f"{name}.mp4", a.frames):
                    face = crop_face(frame)
                    if face is not None:
                        cv2.imwrite(str(out / f"{name}_{i:04d}.png"), face)
                        saved += 1
            print(split, label, saved, "faces")
