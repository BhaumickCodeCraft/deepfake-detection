# Deepfake Face Detection (XceptionNet and Meso-4)

Frame-level detection of manipulated faces, scored per video.

## Data
FaceForensics++ (FaceSwap vs. original YouTube videos, c0).
1. Request access at https://github.com/ondyari/FaceForensics and use their download script.
2. Place the official train/val/test split files (`dataset/splits/`) in `splits/`.

## Run
```
pip install -r requirements.txt
python prepare.py --root /path/to/FaceForensics
python train.py --model xception
python train.py --model meso4
python test.py --model xception
python predict.py video.mp4
```

## Settings
Input 299x299 (Xception) / 256x256 (Meso-4), mean and std 0.5, Adam (lr 0.001),
StepLR (step 5, gamma 0.5), batch 64, 20 epochs, dropout 0.5.

## Results
| Model | Test accuracy | AUC |
|---|---|---|
| Xception | Pending | Pending |
| Meso-4 | Pending | Pending |

## References
- Rössler et al., FaceForensics++, ICCV 2019
- Afchar et al., MesoNet, WIFS 2018
- Baseline hyperparameters adapted from HongguLiu/Deepfake-Detection
