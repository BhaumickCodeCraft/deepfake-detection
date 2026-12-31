"""Score one video: python predict.py video.mp4"""
import argparse
import cv2
import torch
from PIL import Image
from torchvision.transforms import functional as F
from model import SIZES, build
from prepare import crop_face, frames

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--model", choices=SIZES, default="xception")
a = p.parse_args()
model = build(a.model, pretrained=False)
model.load_state_dict(torch.load(f"best_{a.model}.pt", map_location="cpu"))
model.eval()
scores = []
for _, frame in frames(a.video, 30):
    face = crop_face(frame)
    if face is None:
        continue
    img = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB)).resize((SIZES[a.model],) * 2)
    x = F.normalize(F.to_tensor(img), [0.5] * 3, [0.5] * 3)
    with torch.no_grad():
        scores.append(model(x[None]).softmax(1)[0, 0].item())
if not scores:
    raise SystemExit("No face found")
mean = sum(scores) / len(scores)
print(f"{'FAKE' if mean > 0.5 else 'REAL'}  (fake probability {mean:.3f}, {len(scores)} frames)")
