from pathlib import Path
import cv2 as cv, numpy as np, mediapipe as mp, hashlib, csv, sys
from mediapipe.tasks.python import vision, BaseOptions


def extract(root, dest):
    dest = Path(dest)
    dest.mkdir(exist_ok=False)
    inputs = sorted(Path(root).glob("*.mp4"))
    with open("poses/sources.csv", encoding="utf-8-sig") as fp:
        sources = list(csv.DictReader(fp))
    files = {hashlib.sha256(f.read_bytes()).hexdigest(): f for f in inputs}
    if set(files) != {r["sha256"] for r in sources} or len(inputs) != len(sources):
        raise ValueError("Expected the eight originals listed in poses/sources.csv")
    with open(dest / "sources.csv", "w", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            ["id", "filename", "sha256", "fps", "frames", "observations", "detected"]
        )
        for source in sources:
            name, file = source["id"], files[source["sha256"]]
            cap = cv.VideoCapture(str(file))
            hz = cap.get(5)
            data = []
            j = 0
            with vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(
                        model_asset_path="pose_landmarker_lite.task"
                    ),
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=1,
                )
            ) as detector:
                while cap.grab():
                    if j % 2 == 0:
                        frame = cv.resize(
                            cap.retrieve()[1], (540, 960), interpolation=cv.INTER_AREA
                        )
                        out = detector.detect(
                            mp.Image(
                                image_format=mp.ImageFormat.SRGB,
                                data=cv.cvtColor(frame, cv.COLOR_BGR2RGB),
                            )
                        )
                        a = np.full((33, 7), np.nan)
                        if out.pose_world_landmarks:
                            for k, (v, u) in enumerate(
                                zip(out.pose_world_landmarks[0], out.pose_landmarks[0])
                            ):
                                a[k] = [v.x, v.y, v.z, v.visibility, u.x, u.y, u.z]
                        data.append(a)
                    j += 1
            cap.release()
            a = np.array(data, dtype=np.float32)
            np.savez_compressed(
                dest / (name + ".npz"), d=a, t=np.arange(len(a)) * 2 / hz
            )
            w.writerow(
                [
                    name,
                    file.name,
                    hashlib.sha256(file.read_bytes()).hexdigest(),
                    hz,
                    j,
                    len(a),
                    int(np.isfinite(a[:, 0, 0]).sum()),
                ]
            )
            f.flush()


if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2])
