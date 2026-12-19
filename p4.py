from PIL import Image, ImageDraw, ImageFont
import json, subprocess, os, sys, cv2 as cv, numpy as np, torch
from train import features, rows, labels, nn, num_classes

font = os.environ.get(
    "KOFONT",
    r"C:\Windows\Fonts\malgun.ttf"
    if os.name == "nt"
    else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)
import shutil, imageio_ffmpeg, argparse, hashlib, csv
parser = argparse.ArgumentParser()
parser.add_argument("folder", nargs="?", default="results")
parser.add_argument("--video")
args = parser.parse_args()
if args.video:
    with open("poses/sources.csv", encoding="utf-8-sig") as f:
        expected = next(r["sha256"] for r in csv.DictReader(f) if r["id"] == "K")
    if hashlib.sha256(open(args.video,"rb").read()).hexdigest() != expected:
        raise SystemExit("Expected Kya original")
ff = subprocess.Popen(
    [shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()] + "-y -loglevel error -f rawvideo -s 1280x720 -pix_fmt rgb24 -r 24 -i - -threads 4 -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart Motion_Demo_Kya.mp4".split(),
    stdin=-1,
)
names = ["양팔 벌리기", "다리 찢기", "점프하기"]
base = "#0e2137"
mint = "#67efce"
orange = "#ffa87f"
from evaluate import load_model
model = load_model(args.folder)
z = np.load("poses/K.npz")
cap = cv.VideoCapture(args.video) if args.video else None
ims = []
if cap:
    while cap.grab():
        ims.append(cv.resize(cap.retrieve()[1], (360, 640))[:, :, ::-1])
    assert len(ims) == 350


def skeleton(im, pts):
    for chain in [
        [15, 13, 11, 12, 14, 16],
        [11, 23, 24, 12],
        [23, 25, 27, 31],
        [24, 26, 28, 32],
    ]:
        for l, h in zip(chain, chain[1:]):
            cv.line(im, pts[l], pts[h], (18, 29, 35), 6, 16)
            cv.line(im, pts[l], pts[h], (82, 243, 223), 3, 16)
    for l in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
        cv.circle(im, pts[l], 5, (255, 186, 77), -1, 16)


for r in (row for row in rows if row["split"] == "test" and row["source"] == "K"):
    a, b = float(r["start"]), float(r["end"])
    x = features(r)[0][model.choice]
    p = model(torch.tensor(x[None], dtype=torch.float32)).softmax(1).detach().numpy()[0]
    gt = labels.index(r["label"])
    yp = int(p.argmax())
    col = mint if gt == yp else orange
    ids = np.where((z["t"] >= a) & (z["t"] < b))[0]
    for phase in range(3):
        bg = Image.new("RGB", (1280, 720), base)
        d = ImageDraw.Draw(bg)

        def txt(x, y, t, size=24, c="white"):
            d.text(
                (x, y),
                t,
                font=ImageFont.truetype(
                    font, size, index=1 if font.endswith("ttc") else 0
                ),
                anchor="lt",
                fill=c,
            )

        txt(
            34,
            20,
            "Kya    /    " + r["id"] + "     " + r["start"] + "–" + r["end"] + " s",
            23,
            mint,
        )
        txt(432, 20, ["정면 투영", "회전 투영", "측면 투영"][phase], 23, mint)
        txt(824, 38, "동작 분류     /     테스트", 24, "#a4c4e2")
        txt(824, 122, "정답    " + names[gt], 32)
        txt(824, 193, "예측    " + names[yp], 37, col)
        txt(824, 269, "일치" if gt == yp else "오분류", 25, col)
        for i, v in enumerate(p):
            y = 346 + i * 74
            txt(824, y, names[i])
            txt(1114, y, f"{v * 100:.1f}%")
            d.rectangle([824, y + 36, 1218, y + 43], fill="#344e68")
            d.rectangle(
                [824, y + 36, 824 + 394 * v, y + 43], fill=col if i == yp else "#7d9eba"
            )
        txt(824, 598, "전체 구간 예측   ·   느린 재생", 21)
        txt(824, 658, "Sharkcookie Photography", 20, "#a4c4e2")
        frame = np.asarray(bg).copy()
        for j in range(168):
            u = j / 167 * (len(ids) - 1)
            k = ids[int(u)]
            v = z["d"][k] * (1 - u % 1) + z["d"][min(k + 1, ids[-1])] * (u % 1)
            left = (
                ims[round((ids[0] + u) * 2)].copy()
                if ims
                else np.full((640, 360, 3), [27, 54, 80], np.uint8)
            )
            skeleton(left, np.int32(v[:, 4:6] * [360, 640]))
            right = np.full_like(left, [19, 43, 69])
            angle = [0, np.pi * j / 167, np.pi / 2][phase]
            X, Y, Z = v[:, :3].T
            pts = np.column_stack([X * np.cos(angle) + Z * np.sin(angle), Y])
            skeleton(right, np.int32(pts * 172 + [180, 320]))
            frame[62:702, 26:386] = left
            frame[62:702, 408:768] = right
            frame[700:704, 26:768] = (45, 75, 94)
            frame[700:704, 26 : 26 + int(742 * j / 167)] = (93, 230, 212)
            ff.stdin.write(frame.tobytes())
ff.stdin.close()
assert ff.wait() == 0
