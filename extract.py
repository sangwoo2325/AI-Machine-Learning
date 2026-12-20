"""Extract world coordinates from a video, keeping original frame numbers."""
from pathlib import Path
import sys
import cv2
import mediapipe as mp
import numpy as np

def extract(path, rotate, dest):
    cap = cv2.VideoCapture(str(path))
    rows = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    idx = 0
    with mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if rotate:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                scale = min(1., 720 / max(frame.shape[:2]))
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if result.pose_world_landmarks:
                for j, lm in enumerate(result.pose_world_landmarks.landmark):
                    rows.append((idx, j, lm.x, -lm.y, lm.z, lm.visibility))
            idx += 1
    cap.release()
    print(path.name, len(rows)//33, idx, fps, flush=True)
    if len(rows) < 30*33:
        raise ValueError('Insufficient pose detections')
    np.savez_compressed(dest, data=np.asarray(rows), fps=fps, frames=idx)

if __name__ == '__main__':
    for filename in sys.argv[2:]:
        path = Path(filename)
        extract(path, sys.argv[1]=='cw', Path(__file__).parent/'poses'/path.with_suffix('.npz').name)
