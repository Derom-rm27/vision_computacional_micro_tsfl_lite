import os, glob, csv, argparse
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- Heurística de ROIs si no detectamos ojos ---
def default_eye_rois(w, h):
    top   = int(h * 0.20)
    bot   = int(h * 0.55)
    bandH = bot - top
    left  = (int(w * 0.12), top + int(bandH * 0.15), int(w * 0.28), int(bandH * 0.45))
    right = (int(w * 0.60), top + int(bandH * 0.15), int(w * 0.28), int(bandH * 0.45))
    return left, right

def resize_to_24x24(img_gray, roi):
    x,y,w,h = roi
    x = max(0,x); y=max(0,y); w=max(1,min(w, img_gray.shape[1]-x)); h=max(1,min(h, img_gray.shape[0]-y))
    crop = img_gray[y:y+h, x:x+w]
    return cv2.resize(crop, (24,24), interpolation=cv2.INTER_AREA)

def detect_eyes(img_gray):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

    faces = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=4, minSize=(60,60))
    if len(faces) == 0:
        return None, None, False

    # Elegir la cara más grande
    fx, fy, fw, fh = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)[0]
    face_roi = img_gray[fy:fy+fh, fx:fx+fw]
    eyes = eye_cascade.detectMultiScale(face_roi, scaleFactor=1.05, minNeighbors=3, minSize=(12,12))
    if len(eyes) >= 2:
        # Ordenar por x (izq, der)
        eyes = sorted(eyes, key=lambda e: e[0])[:2]
        rois = []
        for (ex,ey,ew,eh) in eyes:
            rois.append((fx+ex, fy+ey, ew, eh))
        left, right = rois[0], rois[1]
        return left, right, True
    else:
        return None, None, False

def make_montage(samples, title, out_path, cols=6):
    if len(samples)==0: 
        return
    rows = int(np.ceil(len(samples)/cols))
    fig = plt.figure(figsize=(cols*2.5, rows*2.5))
    for i,(orig, roiL, roiR, ok, name) in enumerate(samples, start=1):
        ax = fig.add_subplot(rows, cols, i)
        # Componer mini-vista: original arriba, 2 crops abajo
        h, w = orig.shape[:2]
        canvas = np.full((h + 26, w, 3), 20, np.uint8)
        g = orig if orig.ndim==2 else cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
        g3 = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        canvas[0:h, :w] = g3
        # Pegar crops 24x24
        if roiL is not None:
            l3 = cv2.cvtColor(roiL, cv2.COLOR_GRAY2BGR)
            r3 = cv2.cvtColor(roiR, cv2.COLOR_GRAY2BGR)
            canvas[h:h+24, 5:5+24] = l3
            canvas[h:h+24, 35:35+24] = r3
        ax.imshow(canvas[:,:,::-1])
        ax.set_title(("OK " if ok else "HEUR") + f" | {name}", fontsize=8)
        ax.axis('off')
    plt.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\DATASET SOMNOLENCIA\dataset", help="raíz del dataset")
    ap.add_argument("--per_class", type=int, default=24, help="muestras por clase en el montaje")
    ap.add_argument("--split", default="train,val", help="subcarpetas a visualizar coma-sep")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = root / "preview"
    crops_dir = out_dir / "crops_24x24"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    classes = ["open","closed"]
    splits = [s.strip() for s in args.split.split(",") if s.strip()]
    csv_path = out_dir / "eye_rois_index.csv"
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_f)
    writer.writerow(["split","label","path","detected","roiL_x","roiL_y","roiL_w","roiL_h","roiR_x","roiR_y","roiR_w","roiR_h","cropL","cropR"])

    for split in splits:
        for label in classes:
            folder = root / split / label
            files = sorted(glob.glob(str(folder / "*.*")))
            samples = []
            keep = files[:args.per_class] if len(files)>args.per_class else files
            for fp in tqdm(keep, desc=f"{split}/{label}"):
                img = cv2.imdecode(np.fromfile(fp, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                # detectar ojos → si falla, usar heurística
                L, R, ok = detect_eyes(img)
                if not ok:
                    L, R = default_eye_rois(img.shape[1], img.shape[0])

                cropL = resize_to_24x24(img, L)
                cropR = resize_to_24x24(img, R)

                # Guardar crops 24x24
                base = Path(fp).stem
                outL = crops_dir / f"{split}_{label}_{base}_L.png"
                outR = crops_dir / f"{split}_{label}_{base}_R.png"
                cv2.imwrite(str(outL), cropL)
                cv2.imwrite(str(outR), cropR)

                # Añadir a muestra para montaje
                orig_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                # dibujar rects
                cv2.rectangle(orig_rgb, (L[0],L[1]), (L[0]+L[2], L[1]+L[3]), (0,255,0) if ok else (0,128,255), 2)
                cv2.rectangle(orig_rgb, (R[0],R[1]), (R[0]+R[2], R[1]+R[3]), (0,255,0) if ok else (0,128,255), 2)

                samples.append((orig_rgb, cropL, cropR, ok, Path(fp).name))

                writer.writerow([
                    split, label, fp, int(ok),
                    L[0],L[1],L[2],L[3],
                    R[0],R[1],R[2],R[3],
                    str(outL), str(outR)
                ])

            title = f"{split.upper()} – {label} (verde=detectado, naranja=heurística)"
            out_img = out_dir / f"montage_{split}_{label}.jpg"
            make_montage(samples, title, str(out_img))

    csv_f.close()
    print("\n[OK] Previews en:", out_dir)
    print("[OK] Crops 24x24 en:", crops_dir)
    print("[OK] CSV:", csv_path)

if __name__ == "__main__":
    main()
