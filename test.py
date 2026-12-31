import argparse
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from data import loader
from model import SIZES, build

p = argparse.ArgumentParser()
p.add_argument("--model", choices=SIZES, default="xception")
p.add_argument("--data", default="faces/test")
a = p.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = build(a.model, pretrained=False)
model.load_state_dict(torch.load(f"best_{a.model}.pt", map_location=device))
model.to(device).eval()
truth, score = [], []
with torch.no_grad():
    for x, y in loader(a.data, SIZES[a.model]):
        score += model(x.to(device)).softmax(1)[:, 0].cpu().tolist()  # P(fake)
        truth += (y == 0).int().tolist()
pred = [int(s > 0.5) for s in score]
print("accuracy", accuracy_score(truth, pred))
print("AUC", roc_auc_score(truth, score))
print(confusion_matrix(truth, pred))
