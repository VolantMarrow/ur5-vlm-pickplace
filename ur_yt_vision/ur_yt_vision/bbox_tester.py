#!/usr/bin/env python3
"""
Standalone Gemini bounding box tester.

Loads a saved camera frame and runs detection across different models/temperatures,
saving annotated results and a side-by-side comparison grid.

Usage:
  python3 bbox_tester.py
  python3 bbox_tester.py --object "red ball" --models gemini-2.5-flash gemini-2.5-pro --temps 0.1 0.3 0.7
  python3 bbox_tester.py --image /tmp/my_frame.jpg --output /tmp/my_results
"""

import argparse
import json
import os
import cv2
import numpy as np
from google import genai
from google.genai import types

PROMPT_TEMPLATE = (
    'Top-down camera view of a robot workspace in Gazebo. '
    'There is a table with objects on it. '
    'Find the {object_name} and return a bounding box that fully encloses it. '
    'Never return masks or code fencing. '
    'Respond with a JSON array: '
    '[{{"box_2d": [ymin, xmin, ymax, xmax], "label": "{object_name}"}}] '
    'normalized to 0-1000 (0,0 = top-left, 1000,1000 = bottom-right). '
    'Integers only. JSON only, no other text.'
)


def run_detection(client, jpg_bytes, img_bgr, object_name, model, temperature):
    img_h, img_w = img_bgr.shape[:2]

    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=jpg_bytes, mime_type='image/jpeg'),
                PROMPT_TEMPLATE.format(object_name=object_name),
            ],
            config=types.GenerateContentConfig(temperature=temperature),
        )

        raw = (response.text.strip()
               .removeprefix('```json').removeprefix('```')
               .removesuffix('```').strip())
        bbox = json.loads(raw)[0]['box_2d']
        y1, x1, y2, x2 = bbox

        px1 = int(x1 / 1000.0 * img_w)
        py1 = int(y1 / 1000.0 * img_h)
        px2 = int(x2 / 1000.0 * img_w)
        py2 = int(y2 / 1000.0 * img_h)
        cx, cy = (px1 + px2) // 2, (py1 + py2) // 2

        out = img_bgr.copy()
        cv2.rectangle(out, (px1, py1), (px2, py2), (0, 255, 0), 2)
        cv2.circle(out, (cx, cy), 6, (0, 0, 255), -1)
        cv2.putText(out, f"{model}  t={temperature}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(out, f"bbox={bbox}", (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        print(f"  OK   [{model}  t={temperature}]  bbox={bbox}  centroid=({cx},{cy})")
        return out

    except Exception as e:
        out = img_bgr.copy()
        cv2.putText(out, f"{model}  t={temperature}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(out, f"FAILED: {e}", (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        print(f"  FAIL [{model}  t={temperature}]  {e}")
        return out


def main():
    parser = argparse.ArgumentParser(description='Test Gemini bounding box detection')
    parser.add_argument('--image',   default='/tmp/gemini_input.jpg')
    parser.add_argument('--object',  default='green cube')
    parser.add_argument('--models',  nargs='+', default=['gemini-2.5-flash'])
    parser.add_argument('--temps',   nargs='+', type=float, default=[0.1, 0.3, 0.7])
    parser.add_argument('--output',  default='/tmp/bbox_test')
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Cannot load image: {args.image}")
        print("Tip: run the vision server once so it saves a frame to /tmp/gemini_input.jpg")
        return

    _, buf = cv2.imencode('.jpg', img)
    jpg_bytes = buf.tobytes()

    api_key = os.environ.get('GEMINI_API_KEY', '')
    client = genai.Client(api_key=api_key)

    os.makedirs(args.output, exist_ok=True)
    print(f"Image : {args.image}  ({img.shape[1]}x{img.shape[0]})")
    print(f"Object: {args.object}")
    print(f"Models: {args.models}")
    print(f"Temps : {args.temps}\n")

    results = []
    for model in args.models:
        for temp in args.temps:
            result = run_detection(client, jpg_bytes, img, args.object, model, temp)
            safe = model.replace('.', '_').replace('-', '_')
            path = f"{args.output}/{safe}_t{temp}.jpg"
            cv2.imwrite(path, result)
            results.append(result)

    # Build comparison grid
    cols = min(3, len(results))
    rows = (len(results) + cols - 1) // cols
    h, w = results[0].shape[:2]
    grid = np.zeros((h * rows, w * cols, 3), dtype=np.uint8)
    for i, r in enumerate(results):
        row, col = i // cols, i % cols
        grid[row * h:(row + 1) * h, col * w:(col + 1) * w] = r

    grid_path = f"{args.output}/grid.jpg"
    cv2.imwrite(grid_path, grid)
    print(f"\nGrid saved: {grid_path}")
    print(f"Individual results in: {args.output}/")


if __name__ == '__main__':
    main()
