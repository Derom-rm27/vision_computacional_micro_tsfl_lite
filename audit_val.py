import os, glob, numpy as np, shutil
from PIL import Image
import tensorflow as tf

# Rutas
BASE = r"D:\DATASET SOMNOLENCIA\dataset"
TFL = os.path.join(BASE, "models", "eye_tiny_int8.tflite")
OUT = os.path.join(BASE, "audit")

# Carpetas de salida para los errores
bad_open   = os.path.join(OUT, "FN_open_pred_closed")
bad_closed = os.path.join(OUT, "FP_closed_pred_open")
os.makedirs(bad_open, exist_ok=True)
os.makedirs(bad_closed, exist_ok=True)

# Cargar modelo TFLite
interp = tf.lite.Interpreter(model_path=TFL)
interp.allocate_tensors()
inp = interp.get_input_details()[0]['index']
out = interp.get_output_details()[0]['index']

def pred(path):
    im = Image.open(path).convert("L").resize((24,24))
    x = np.array(im, np.uint8)[None,...,None]
    interp.set_tensor(inp, x)
    interp.invoke()
    return interp.get_tensor(out)[0]  # [p_open, p_closed]

def run(cls):
    paths = glob.glob(os.path.join(BASE, "val", cls, "*"))
    ok=err=0
    for p in paths:
        y = pred(p)
        k = int(np.argmax(y))  # 0=open, 1=closed
        if (cls=="open" and k==0) or (cls=="closed" and k==1):
            ok+=1
        else:
            err+=1
            dst = bad_open if cls=="open" else bad_closed
            shutil.copy2(p, os.path.join(dst, os.path.basename(p)))
    print(cls, "OK:", ok, "ERR:", err)

print("Evaluando imágenes de validación...")
run("open")
run("closed")
print("Revisa la carpeta:", OUT)
