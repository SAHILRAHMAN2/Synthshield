# SYNTHSHIELD (3 models)

## Put your checkpoints here
```
models/image/best_xception.pth                    XceptionNet image model
models/video/efficientnet_b0_improved_best.pth    EfficientNet-B0 video model
models/video/efficientnet_b0_calibration.json     (optional, sets the video threshold)
models/audio/best_lcnn_lfcc.pth                   LCNN-LFCC audio model
```
Any missing model just shows "NOT LOADED" in its card; the rest still work.
Not sure what a .pth is?  `python inspect_checkpoints.py path\to\folder`

## Run
```
pip install -r requirements.txt
python app.py        # http://127.0.0.1:5000
```
Env overrides: IMAGE_MODEL_PATH, VIDEO_MODEL_PATH, AUDIO_MODEL_PATH, *_THRESHOLD, PORT.

## How scores are shown
Each model's score is rescaled so 0.5 = that model's own decision threshold (video uses real>=0.30, audio uses its saved best_threshold).
Headline gauge = simple average of the available model scores.
Image -> Face Swap card + heatmap | Video -> Generative Artifacts card | Audio -> Lip-Sync & Audio Clone card (voice only).
Audio-Video Desync, biological score, seam/noise/FFT maps are not model-based.
