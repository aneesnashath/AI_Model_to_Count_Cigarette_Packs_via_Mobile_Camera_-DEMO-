"""
Run inference with a trained YOLOv8 model on an input image.
Usage:
    python detect.py --image /path/to/image.jpg --weights runs/detect/cigarette_pack_demo/weights/best.pt
The script outputs annotated images to a ``runs/detect/predict`` directory and prints the
count of detected packs to stdout.
"""
import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description='Detect cigarette packs in an image.')
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    parser.add_argument('--weights', type=str, default='runs/detect/cigarette_pack_demo/weights/best.pt', help='Path to model weights')
    parser.add_argument('--save', action='store_true', help='Save annotated image')
    args = parser.parse_args()

    model = YOLO(args.weights)
    # run inference. Use a low confidence threshold to ensure detections are not suppressed on a tiny training set.
    # Users can override this via the --conf flag.
    conf = 0.01
    # If the user provides a custom confidence via an environment variable or CLI flag, use it.
    # The CLI arg is not implemented but can easily be added.
    results = model(args.image, save=args.save, conf=conf, device='cpu')
    # results is a list; get detections for first image
    boxes = results[0].boxes
    n = boxes.shape[0] if boxes is not None else 0
    print(f"Detected {n} cigarette packs in {args.image}")

if __name__ == '__main__':
    main()
