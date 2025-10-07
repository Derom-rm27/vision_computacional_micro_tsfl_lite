import os, glob, random, json
import numpy as np
from PIL import Image, ImageOps, ImageFilter

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter

# === CONFIG ===
DATASET_DIR = r"D:\DATASET SOMNOLENCIA\dataset"
IMG = 24
BATCH = 128
EPOCHS = 80
OUT_DIR = os.path.join(DATASET_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)

# === CARGA DE DATOS ===
def load_images(root):
    X, y = [], []
    classes = ["open", "closed"]
    for label, cls in enumerate(classes):
        folder = os.path.join(root, cls)
        for path in glob.glob(os.path.join(folder, "*")):
            try:
                im = Image.open(path).convert("L")   # gris
                im = im.resize((IMG, IMG), Image.BILINEAR)
                X.append(np.array(im, dtype=np.uint8))
                y.append(label)
            except:
                pass
    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    return X, y

print("[INFO] Cargando dataset...")
Xtr, ytr = load_images(os.path.join(DATASET_DIR, "train"))
Xva, yva = load_images(os.path.join(DATASET_DIR, "val"))
print(f"[INFO] train: {Xtr.shape}, val: {Xva.shape}")

# === AUGMENTATION ===
def augment(img):
    im = Image.fromarray(img)
    # rotación leve
    if random.random() < 0.5:
        angle = random.uniform(-7, 7)
        im = im.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
    # zoom leve
    if random.random() < 0.5:
        z = random.uniform(0.9, 1.05)
        w, h = im.size
        nw, nh = int(w/z), int(h/z)
        left = max(0, (w - nw)//2)
        top = max(0, (h - nh)//2)
        im = im.crop((left, top, left+nw, top+nh)).resize((w, h), Image.BILINEAR)
    # espejo / contraste / blur / brillo
    if random.random() < 0.5: im = ImageOps.mirror(im)
    if random.random() < 0.3: im = ImageOps.autocontrast(im, cutoff=2)
    if random.random() < 0.3: im = im.filter(ImageFilter.GaussianBlur(radius=0.6))
    if random.random() < 0.5:
        arr = np.array(im).astype(np.int16)
        alpha = 0.9 + 0.25*random.random()
        beta  = -18 + 36*random.random()
        arr = np.clip(arr*alpha + beta, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)
    return np.array(im, dtype=np.uint8)

class AugmentGen(keras.utils.Sequence):
    def __init__(self, X, y, batch=BATCH, shuffle=True):
        self.X, self.y, self.batch, self.shuffle = X, y, batch, shuffle
        self.idx = np.arange(len(X)); self.on_epoch_end()
    def __len__(self): return (len(self.X)+self.batch-1)//self.batch
    def on_epoch_end(self):
        if self.shuffle: np.random.shuffle(self.idx)
    def __getitem__(self, i):
        ids = self.idx[i*self.batch:(i+1)*self.batch]
        bx = np.stack([augment(self.X[j]) for j in ids]).astype(np.float32)
        bx = (bx - 128.0) / 128.0
        bx = np.expand_dims(bx, -1)
        by = self.y[ids]
        return bx, keras.utils.to_categorical(by, 2)

train_gen = AugmentGen(Xtr, ytr, batch=BATCH, shuffle=True)
Xv = ((Xva.astype(np.float32)-128.0)/128.0)[...,None]
Yv = keras.utils.to_categorical(yva, 2)

# === CLASS WEIGHTS ===
cnt = Counter(ytr.tolist())
w_open   = (len(ytr)) / (2.0 * cnt[0])
w_closed = (len(ytr)) / (2.0 * cnt[1])
class_weights = {0: w_open, 1: w_closed}
print("[INFO] class weights:", class_weights)

# === MODELO CNN TINY con BatchNorm y Dropout ===
def build_model():
    inp = layers.Input(shape=(IMG, IMG, 1))
    x = layers.Conv2D(8, 3, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(16, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(16, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(16, activation="relu")(x)
    out = layers.Dense(2, activation="softmax")(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(3e-3),
              loss="categorical_crossentropy",
              metrics=["accuracy"])
    return m

model = build_model()
cb = [
    keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5, min_lr=1e-5),
    keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
]

print("[INFO] Entrenando...")
model.fit(train_gen,
          validation_data=(Xv, Yv),
          epochs=EPOCHS,
          verbose=1,
          callbacks=cb,
          class_weight=class_weights)

print("[INFO] Evaluando en validación...")
pred = model.predict(Xv, verbose=0)
yp = np.argmax(pred, axis=1)
print(classification_report(yva, yp, target_names=["open","closed"]))
cm = confusion_matrix(yva, yp)
print("Confusion matrix:\n", cm)

# === GUARDAR MODELO ===
model.save(os.path.join(OUT_DIR, "eye_tiny.h5"))
# === EXTRA: exportar también .tflite FLOAT (para EloquentTinyML) ===
conv_f = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_f = conv_f.convert()
tflite_f_path = os.path.join(OUT_DIR, "eye_tiny_float.tflite")
open(tflite_f_path, "wb").write(tflite_f)
print("[OK] Exportado float:", tflite_f_path)

# === EXPORTAR A TFLITE INT8 ===
def rep_ds():
    for _ in range(200):
        i = np.random.randint(0, len(Xtr))
        bx = ((Xtr[i:i+1].astype(np.float32)-128.0)/128.0)[...,None]
        yield [bx]

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep_ds
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
tflite = conv.convert()

tflite_path = os.path.join(OUT_DIR, "eye_tiny_int8.tflite")
open(tflite_path, "wb").write(tflite)
print("[OK] Exportado:", tflite_path)

# === GENERAR C ARRAY ===
def to_c_array(bin_path, var_name="eye_tiny_int8_tflite"):
    data = open(bin_path, "rb").read()
    rows = []
    line = ""
    for i,b in enumerate(data):
        line += f"0x{b:02x},"
        if (i+1) % 12 == 0:
            rows.append(line)
            line = ""
    if line: rows.append(line)
    c = []
    c.append('#include <cstdint>')
    c.append(f'const unsigned char {var_name}[] = {{')
    for r in rows:
        c.append(r)
    c.append('};')
    c.append(f'const int {var_name}_len = {len(data)};')
    return "\n".join(c)

cc_text = to_c_array(tflite_path)
cc_out = os.path.join(OUT_DIR, "model_data.cc")
open(cc_out, "w", encoding="utf-8").write(cc_text)
print("[OK] Generado:", cc_out)
