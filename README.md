# Deepfake Face Detection using XceptionNet and MesoNet

## Abstract
Deepfakes are manipulated videos in which a face is replaced or altered using machine learning. This project builds a system that classifies face images from videos as real or fake, using two convolutional networks in PyTorch: XceptionNet and the compact Meso-4. A video is scored by averaging the fake probability over sampled frames. Training and evaluation results are pending.

## Objectives
- Extract face regions from real and manipulated videos.
- Implement and train XceptionNet and Meso-4 as binary classifiers.
- Compare the models using accuracy, AUC and the confusion matrix.
- Label a new video as real or fake.

## Dataset
FaceForensics++ (FaceSwap vs. original YouTube videos, c0 compression), with the official split of 720 training, 140 validation and 140 test videos. Request access at https://github.com/ondyari/FaceForensics, then place the split files (`dataset/splits/`) in `splits/`.

## Methodology
Videos → frame sampling → face cropping → resize and normalise → CNN → average over frames → Real or Fake

- **Preprocessing:** 30 frames per video; OpenCV Haar cascade finds the largest face, cropped with a 1.3× margin.
- **XceptionNet:** depthwise separable convolutions, ImageNet weights, two-class output.
- **Meso-4:** four convolution blocks and two fully connected layers.

## Training Configuration
| Setting | Value |
|---|---|
| Input size | 299×299 (Xception), 256×256 (Meso-4) |
| Normalisation | mean 0.5, std 0.5 |
| Loss | Cross-entropy |
| Optimiser | Adam, learning rate 0.001 |
| Scheduler | StepLR, step 5, gamma 0.5 |
| Batch size / epochs | 64 / 20 |
| Dropout | 0.5 |

## Project Structure
| File | Purpose |
|---|---|
| `prepare.py` | Builds face crops for each split |
| `model.py` | Defines Meso-4 and loads Xception |
| `data.py` | Data loading and transforms |
| `train.py` | Training and validation |
| `test.py` | Accuracy, AUC and confusion matrix |
| `predict.py` | Classifies a single video |

## How to Run
```
pip install -r requirements.txt
python prepare.py --root /path/to/FaceForensics
python train.py --model xception
python train.py --model meso4
python test.py --model xception
python test.py --model meso4
python predict.py video.mp4
```

## Results
| Model | Test accuracy | AUC |
|---|---|---|
| XceptionNet | Pending | Pending |
| Meso-4 | Pending | Pending |

## Limitations
- Trained on one manipulation method, so other kinds of deepfake may be missed.
- Frames are judged independently, ignoring changes over time.
- The face detector can miss side-facing or poorly lit faces.
- Performance may drop on compressed social media video.

## Future Work
Train on more manipulation methods and compression levels, add temporal modelling, test on Celeb-DF and build a web interface.

## References
- Rössler et al., FaceForensics++, ICCV 2019
- Afchar et al., MesoNet, WIFS 2018
- Chollet, Xception, CVPR 2017
- Baseline hyperparameters adapted from HongguLiu/Deepfake-Detection
