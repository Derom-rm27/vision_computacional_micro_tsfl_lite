/*
  DrowsyCam – ESP32-CAM (AI Thinker) + TensorFlowLite_ESP32 (Chirale) + PERCLOS
  - Librería: TensorFlowLite_ESP32 (colócala en Documents\Arduino\libraries\TensorFlowLite_ESP32)
  - Modelo: FLOAT 24x24x1 en model_data_float.cc (array: eye_tiny_float_tflite[])
  - Monitor serie: 115200
*/

#include <Arduino.h>
#include "esp_camera.h"

// ===== Pines AI Thinker ESP32-CAM =====
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define FLASH_LED_PIN      4

// ===== TensorFlow Lite Micro (Chirale) =====
// Este header "despierta" la librería y arregla paths (incluye third_party/flatbuffers)
#include <TensorFlowLite_ESP32.h>

#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

// Tu modelo en C (junto al .ino)
#include "model_data_float.cc"   // unsigned char eye_tiny_float_tflite[];

// Dimensiones del modelo
static const int IMG = 24;
static const int INPUT_SIZE  = IMG * IMG; // 576
static const int OUTPUT_SIZE = 2;         // [open, closed]

// Arena (ajusta si falta RAM)
#define TENSOR_ARENA_SIZE (60 * 1024)
static uint8_t *tensor_arena = nullptr;

// Objetos TFLM
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input  = nullptr;
TfLiteTensor* output = nullptr;

// ===== Cámara =====
static const int CAM_W = 160;   // QQVGA grayscale 160x120
static const int CAM_H = 120;

struct ROI { int x, y, w, h; };
ROI leftEye, rightEye;

void defineROIs() {
  int top   = int(CAM_H * 0.20f);
  int bot   = int(CAM_H * 0.55f);
  int bandH = bot - top;

  leftEye.x = int(CAM_W * 0.12f);
  leftEye.w = int(CAM_W * 0.28f);
  leftEye.y = top + int(bandH * 0.15f);
  leftEye.h = int(bandH * 0.45f);

  rightEye.x = int(CAM_W * 0.60f);
  rightEye.w = int(CAM_W * 0.28f);
  rightEye.y = top + int(bandH * 0.15f);
  rightEye.h = int(bandH * 0.45f);
}

// Reescalar ROI 8-bit a 24×24 float [0..1]
static void resize_to_24x24_norm(const uint8_t* src, int sw, int sh,
                                 int sx, int sy, int rw, int rh,
                                 float* dst) {
  if (sx < 0) sx = 0;
  if (sy < 0) sy = 0;
  if (sx + rw > sw) rw = sw - sx;
  if (sy + rh > sh) rh = sh - sy;

  for (int y = 0; y < IMG; y++) {
    int syy = sy + (y * rh) / IMG;
    for (int x = 0; x < IMG; x++) {
      int sxx = sx + (x * rw) / IMG;
      dst[y * IMG + x] = src[syy * sw + sxx] / 255.0f;
    }
  }
}

inline float pClosedFromOut(const float* out) {
  // salida = [p_open, p_closed]
  return out[1];
}

// ===== PERCLOS =====
float perclos_acc = 0;
int   perclos_cnt = 0;
const int   window_frames = 150;   // ~15 s a ~10 fps
const float alarm_th      = 0.40f; // umbral

void flashAlert() {
  digitalWrite(FLASH_LED_PIN, HIGH); delay(180);
  digitalWrite(FLASH_LED_PIN, LOW);  delay(180);
  digitalWrite(FLASH_LED_PIN, HIGH); delay(180);
  digitalWrite(FLASH_LED_PIN, LOW);
}

void setupTFLM() {
  const tflite::Model* model = tflite::GetModel(eye_tiny_float_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[ERR] Schema %d != %d\n", model->version(), TFLITE_SCHEMA_VERSION);
    while (true) delay(1000);
  }

  static tflite::AllOpsResolver resolver;

  if (psramFound()) tensor_arena = (uint8_t*) ps_malloc(TENSOR_ARENA_SIZE);
  if (!tensor_arena) {
    static uint8_t arena_fallback[TENSOR_ARENA_SIZE];
    tensor_arena = arena_fallback;
  }

  static tflite::MicroInterpreter static_interpreter(
    model,
    resolver,
    tensor_arena,
    TENSOR_ARENA_SIZE,
    /*error_reporter*/ nullptr,
    /*resource_vars*/ nullptr,
    /*profiler*/ nullptr
);
interpreter = &static_interpreter;


  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ERR] AllocateTensors");
    while (true) delay(1000);
  }

  input  = interpreter->input(0);
  output = interpreter->output(0);

  if (input->type != kTfLiteFloat32) {
    Serial.println("[WARN] Input no es float32");
  }
}

void setupCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;  config.pin_d1 = Y3_GPIO_NUM;  config.pin_d2 = Y4_GPIO_NUM;  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;  config.pin_d5 = Y7_GPIO_NUM;  config.pin_d6 = Y8_GPIO_NUM;  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;  config.pin_pclk  = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM; config.pin_href  = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM; config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;    config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_GRAYSCALE;
  config.frame_size   = FRAMESIZE_QQVGA;   // 160x120
  config.jpeg_quality = 12;
  config.fb_count     = 1;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[ERR] cam init: 0x%x\n", err);
    while (true) delay(1000);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);
  delay(300);

  setupCamera();
  defineROIs();
  setupTFLM();

  Serial.println("[OK] ESP32-CAM + TFLM (Chirale) listo. Midiendo pClosed y PERCLOS...");
}

void loop() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { delay(10); return; }

  static float inL[INPUT_SIZE], inR[INPUT_SIZE];

  resize_to_24x24_norm(fb->buf, CAM_W, CAM_H,
                       leftEye.x, leftEye.y, leftEye.w, leftEye.h, inL);
  resize_to_24x24_norm(fb->buf, CAM_W, CAM_H,
                       rightEye.x, rightEye.y, rightEye.w, rightEye.h, inR);

  esp_camera_fb_return(fb);

  for (int i = 0; i < INPUT_SIZE; i++) input->data.f[i] = inL[i];
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("[ERR] Invoke L"); delay(10); return;
  }
  float pClosedL = pClosedFromOut(output->data.f);

  for (int i = 0; i < INPUT_SIZE; i++) input->data.f[i] = inR[i];
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("[ERR] Invoke R"); delay(10); return;
  }
  float pClosedR = pClosedFromOut(output->data.f);

  float pClosed = 0.5f * (pClosedL + pClosedR);

  perclos_acc += (pClosed > 0.5f) ? 1.0f : 0.0f;
  perclos_cnt++;

  if (perclos_cnt >= window_frames) {
    float perclos = perclos_acc / perclos_cnt;
    Serial.printf("pClosed=%.2f  PERCLOS=%.2f\n", pClosed, perclos);
    if (perclos > alarm_th) flashAlert();
    perclos_acc = 0;
    perclos_cnt = 0;
  }

  delay(10);
}
