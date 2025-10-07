import os, glob, random
from PIL import Image, ImageOps, ImageEnhance, ImageFilter

# Carpeta de ojos abiertos de entrenamiento
OPEN_DIR = r"D:\DATASET SOMNOLENCIA\dataset\train\open"

# Número de copias nuevas por imagen
N_AUG = 3  

def augment(im):
    # 1) rotación leve
    if random.random() < 0.7:
        im = im.rotate(random.uniform(-10, 10), resample=Image.BILINEAR, fillcolor=0)
    # 2) espejo
    if random.random() < 0.5:
        im = ImageOps.mirror(im)
    # 3) brillo/contraste
    if random.random() < 0.7:
        enh = ImageEnhance.Brightness(im)
        im = enh.enhance(random.uniform(0.7, 1.3))
        enh = ImageEnhance.Contrast(im)
        im = enh.enhance(random.uniform(0.8, 1.4))
    # 4) blur leve
    if random.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(radius=0.8))
    return im

def main():
    files = glob.glob(os.path.join(OPEN_DIR, "*"))
    print("[INFO] Encontradas", len(files), "imágenes en", OPEN_DIR)

    count = 0
    for f in files:
        try:
            im = Image.open(f).convert("L").resize((24,24))
            base = os.path.splitext(os.path.basename(f))[0]
            for i in range(N_AUG):
                out = augment(im)
                out_name = f"{base}_aug{i}.jpg"
                out_path = os.path.join(OPEN_DIR, out_name)
                out.save(out_path)
                count += 1
        except:
            pass
    print(f"[OK] Generadas {count} imágenes aumentadas en {OPEN_DIR}")

if __name__ == "__main__":
    main()
