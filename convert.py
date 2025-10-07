import os

# Ruta a tu modelo .tflite (ajústala si es necesario)
tflite_f_path = r"D:\DATASET SOMNOLENCIA\dataset\models\eye_tiny_float.tflite"
OUT_DIR = r"D:\DATASET SOMNOLENCIA\dataset\models"

# 🔹 Función para convertir binario a arreglo C
def to_c_array(path, var_name="model"):
    with open(path, "rb") as f:
        data = f.read()
    hex_array = ", ".join(f"0x{b:02x}" for b in data)
    return f"const unsigned char {var_name}[] = {{ {hex_array} }};\n" \
           f"const int {var_name}_len = {len(data)};\n"

# 🔹 Convertimos el modelo
cc_text_f = to_c_array(tflite_f_path, var_name="eye_tiny_float_tflite")

# 🔹 Guardamos en un .cc
with open(os.path.join(OUT_DIR, "model_data_float.cc"), "w", encoding="utf-8") as f:
    f.write(cc_text_f)

print("[OK] Generado:", os.path.join(OUT_DIR, "model_data_float.cc"))
