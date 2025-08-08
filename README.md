# Cigarette Pack Detection Demo

This project is a simplified proof‑of‑concept for detecting and counting cigarette packs using a mobile device camera. It demonstrates how to fine‑tune a state‑of‑the‑art object‑detection model (Ultralytics YOLOv8) on a small custom dataset and run inference on new images.

> **Important:** This demo uses only two annotated images and trains for a single epoch. It is *not* suitable for production use and is provided solely as a starting point for further development. To achieve robust performance in real‑world conditions, you should collect hundreds or thousands of images under varied lighting and occlusion, annotate every pack precisely, and train the model for more epochs.

## Directory Structure

```
.
├── datasets/cigarette_pack
│   ├── images
│   │   ├── train
│   │   │   └── img1.jpg      # Original image of multiple packs
│   │   └── val
│   │       └── img2.jpg      # Rotated variant for validation
│   ├── labels
│   │   ├── train
│   │   │   └── img1.txt      # YOLO‑format annotations for img1
│   │   └── val
│   │       └── img2.txt      # YOLO‑format annotations for img2
│   └── data.yaml             # Dataset configuration
├── train.py                  # Script to fine‑tune YOLOv8
├── detect.py                 # Script to run inference on images
└── README.md                 # This documentation
```

## Getting Started

1. **Install dependencies.**  This demo relies on the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) library. You can install it with pip:

   ```bash
   pip install ultralytics
   ```

2. **Train the model.**  In the project root, run:

   ```bash
   python train.py
   ```

   This will download the `yolov8n.pt` weights, fine‑tune them on the custom dataset for one epoch, and save the resulting model under `runs/detect/cigarette_pack_demo/weights/best.pt`. You can increase the number of epochs in `train.py` for better accuracy.

3. **Run inference.**  To test the trained model on an image, use:

   ```bash
   python detect.py --image /path/to/your/test/image.jpg --weights runs/detect/cigarette_pack_demo/weights/best.pt --save
   ```

   The script prints how many cigarette packs were detected and, if you pass `--save`, writes an annotated copy of the image into the `runs/detect/predict` directory.

## Notes & Recommendations

- The provided annotations are approximate and cover seven cigarette packs of varying brands. For a real deployment, you should annotate every pack accurately and include diverse scenes (different lighting, backgrounds, orientations and occlusions).
- The training script is configured to run on CPU; if you have a CUDA‑enabled GPU available, set `device='0'` in `train.py` to speed up training and inference.
- You can use a different YOLO model size (e.g. `yolov8s.pt` or `yolov8m.pt`) by changing the filename in `train.py`. Larger models typically achieve higher accuracy at the cost of more compute.
- After training, the model can be converted to TensorFlow Lite, Core ML or ONNX for mobile deployment. The Ultralytics docs provide conversion examples: <https://docs.ultralytics.com/models/export/>.

## License

The included sample images come from [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Marlboro_cigarette_packs) and are distributed under their respective Creative Commons licenses.
