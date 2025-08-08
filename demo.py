"""
Classical computer‑vision demo for cigarette pack detection.

This script uses OpenCV to detect rectangular objects in an image by finding contours.
It illustrates how simple image‑processing techniques can be used to detect cigarette
packs when the dataset is small. The resulting bounding boxes are drawn on the
image and the count of detected packs is printed.

Usage:
    python demo.py --image /path/to/image.jpg --output /path/to/output.jpg

Dependencies: opencv-python, numpy, pillow
"""
import cv2
import numpy as np
import argparse
from PIL import Image

def detect_packs(img_path, output_path=None, min_area=1000, aspect_ratio_range=(0.4, 1.5)):
    # Read image
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    # Edge detection
    edged = cv2.Canny(blurred, 50, 150)
    # Dilate + erode to close gaps
    dilated = cv2.dilate(edged, None, iterations=2)
    eroded = cv2.erode(dilated, None, iterations=2)
    # Find contours
    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        area = w * h
        if area < min_area:
            continue
        aspect = w / float(h)
        if aspect < aspect_ratio_range[0] or aspect > aspect_ratio_range[1]:
            continue
        boxes.append((x,y,w,h))
        # Draw rectangle
        cv2.rectangle(image, (x,y), (x+w, y+h), (0,0,255), 2)
    # Save annotated image if requested
    if output_path:
        cv2.imwrite(output_path, image)
    return boxes, image

def main():
    parser = argparse.ArgumentParser(description='Classical CV pack detection demo')
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--output', type=str, default=None, help='Path to save annotated image')
    args = parser.parse_args()
    boxes, _ = detect_packs(args.image, args.output)
    print(f"Detected {len(boxes)} pack candidates in {args.image}")

if __name__ == '__main__':
    main()
