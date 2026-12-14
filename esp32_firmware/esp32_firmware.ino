#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>
#include <math.h>
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"

// ================= Configuration =================
constexpr int kWindowSize      = 512;
constexpr int kNumFeatures     = 16;
constexpr int kNumClasses      = 4;
constexpr int kLedPin          = 2;       // Built-in blue LED on ESP32 DevKit
constexpr float kConfThresh    = 0.55f;   // Prevents 59% Normal frames from false-triggering
constexpr int kWarnStreak      = 3;       // 3 consecutive fault frames -> Early Warning (LED Slow Blink)
constexpr int kCritStreak      = 12;      // 12 consecutive fault frames -> Critical Alert (LED Rapid Flash)
constexpr int kTensorArenaSize = 16 * 1024;

const char* kClassNames[kNumClasses] = {
  "Normal", "Ball Fault", "Inner Race Fault", "Outer Race Fault"
};

// ================= TFLite Micro Globals =================
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
tflite::MicroErrorReporter micro_error_reporter;
const tflite::Model* tfl_model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;
size_t arena_used_bytes = 0;

// ================= Debounce & LED State =================
int faultStreak = 0;
int alertLevel  = 0;  // 0 = Healthy (OFF), 1 = Early Warning (Slow Blink), 2 = Critical (Rapid Flash)
unsigned long lastBlinkMs = 0;
bool ledState = false;

// ================= Signal & Serial Buffers =================
float raw_window[kWindowSize];
float fft_re[kWindowSize];
float fft_im[kWindowSize];
char line_buf[6144];
int line_pos = 0;

// ================= 512-Point Radix-2 FFT =================
void computeFFT512(float* re, float* im) {
  for (int i = 1, j = 0; i < kWindowSize; i++) {
    int bit = kWindowSize >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      float tr = re[i]; re[i] = re[j]; re[j] = tr;
      float ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (int len = 2; len <= kWindowSize; len <<= 1) {
    float ang = -2.0f * PI / (float)len;
    float wlen_re = cosf(ang);
    float wlen_im = sinf(ang);
    for (int i = 0; i < kWindowSize; i += len) {
      float w_re = 1.0f, w_im = 0.0f;
      int half = len >> 1;
      for (int j = 0; j < half; j++) {
        float u_re = re[i + j];
        float u_im = im[i + j];
        float v_re = re[i + j + half] * w_re - im[i + j + half] * w_im;
        float v_im = re[i + j + half] * w_im + im[i + j + half] * w_re;
        re[i + j] = u_re + v_re;
        im[i + j] = u_im + v_im;
        re[i + j + half] = u_re - v_re;
        im[i + j + half] = u_im - v_im;
        float next_w_re = w_re * wlen_re - w_im * wlen_im;
        w_im = w_re * wlen_im + w_im * wlen_re;
        w_re = next_w_re;
      }
    }
  }
}

// ================= 16-Feature Extractor =================
void extractFeatures(const float* w, float* feat) {
  const float eps = 1e-8f;
  float sum = 0.0f, sum_sq = 0.0f;
  float max_val = w[0], min_val = w[0], max_abs = fabsf(w[0]);

  for (int i = 0; i < kWindowSize; i++) {
    float v = w[i];
    sum += v;
    sum_sq += v * v;
    if (v > max_val) max_val = v;
    if (v < min_val) min_val = v;
    float av = fabsf(v);
    if (av > max_abs) max_abs = av;
  }

  float mu = sum / (float)kWindowSize;
  float rms = sqrtf(sum_sq / (float)kWindowSize);
  float p2p = max_val - min_val;

  float sum_wc2 = 0.0f, sum_wc4 = 0.0f;
  for (int i = 0; i < kWindowSize; i++) {
    float wc = w[i] - mu;
    float wc2 = wc * wc;
    sum_wc2 += wc2;
    sum_wc4 += wc2 * wc2;
    fft_re[i] = wc;
    fft_im[i] = 0.0f;
  }

  float std_val = sqrtf(sum_wc2 / (float)kWindowSize);
  float std4 = std_val * std_val * std_val * std_val;
  float kurtosis = (sum_wc4 / (float)kWindowSize) / (std4 + eps);
  float crest = max_abs / (rms + eps);

  int zc_count = 0;
  float sum_diff2 = 0.0f;
  for (int i = 0; i < kWindowSize - 1; i++) {
    if ((w[i] * w[i + 1]) < 0.0f) zc_count++;
    float d = w[i + 1] - w[i];
    sum_diff2 += d * d;
  }
  float zcr = (float)zc_count / (float)(kWindowSize - 1);
  float diff_rms = sqrtf(sum_diff2 / (float)(kWindowSize - 1));

  feat[0] = rms;
  feat[1] = std_val;
  feat[2] = max_abs;
  feat[3] = p2p;
  feat[4] = kurtosis;
  feat[5] = crest;
  feat[6] = zcr;
  feat[7] = diff_rms;

  computeFFT512(fft_re, fft_im);
  for (int b = 0; b < 8; b++) {
    float band_sum = 0.0f;
    for (int k = b * 32; k < (b + 1) * 32; k++) {
      float mag = sqrtf(fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k]) / (float)kWindowSize;
      band_sum += mag;
    }
    feat[8 + b] = band_sum / 32.0f;
  }
}

void sendReadyJson() {
  Serial.printf(
    "{\"status\":\"READY\",\"model_bytes\":%u,\"arena_bytes\":%u,\"arena_alloc\":%d}\n",
    bearingdoc_int8_tflite_len, (unsigned int)arena_used_bytes, kTensorArenaSize
  );
}

void setup() {
  pinMode(kLedPin, OUTPUT);
  digitalWrite(kLedPin, LOW);

  Serial.setRxBufferSize(8192);
  Serial.begin(115200);
  delay(500);

  tfl_model = tflite::GetModel(bearingdoc_int8_tflite);
  if (tfl_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("{\"error\":\"schema_mismatch\"}");
    while (1) delay(1000);
  }

  static tflite::MicroMutableOpResolver<4> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddQuantize();
  resolver.AddDequantize();

  static tflite::MicroInterpreter static_interpreter(
    tfl_model, resolver, tensor_arena, kTensorArenaSize, &micro_error_reporter
  );
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("{\"error\":\"allocate_tensors_failed\"}");
    while (1) delay(1000);
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  arena_used_bytes = interpreter->arena_used_bytes();

  // Boot confirmation: 2 quick blinks then OFF
  for (int i = 0; i < 2; i++) {
    digitalWrite(kLedPin, HIGH); delay(120);
    digitalWrite(kLedPin, LOW);  delay(120);
  }
  sendReadyJson();
}

void processLine(char* buf) {
  if (strcmp(buf, "PING") == 0) {
    sendReadyJson();
    return;
  }
  if (strcmp(buf, "RESET") == 0) {
    faultStreak = 0;
    alertLevel = 0;
    ledState = false;
    digitalWrite(kLedPin, LOW);
    Serial.println("{\"status\":\"RESET_OK\"}");
    return;
  }

  int count = 0;
  char* p = buf;
  while (*p && count < kWindowSize) {
    char* next = nullptr;
    float val = strtof(p, &next);
    if (next == p) break;
    raw_window[count++] = val;
    p = next;
    while (*p == ',' || *p == ' ' || *p == '\t') p++;
  }

  if (count != kWindowSize) {
    Serial.printf("{\"error\":\"expected_512_samples\",\"got\":%d}\n", count);
    return;
  }

  int64_t t_total_start = esp_timer_get_time();

  float feat[kNumFeatures];
  extractFeatures(raw_window, feat);

  float in_scale = input_tensor->params.scale;
  int32_t in_zp  = input_tensor->params.zero_point;
  for (int i = 0; i < kNumFeatures; i++) {
    float norm = (feat[i] - FEAT_MEAN[i]) / FEAT_STD[i];
    int32_t q = lroundf(norm / in_scale) + in_zp;
    if (q < -128) q = -128;
    if (q > 127)  q = 127;
    input_tensor->data.int8[i] = (int8_t)q;
  }

  int64_t t_inf_start = esp_timer_get_time();
  TfLiteStatus invoke_status = interpreter->Invoke();
  int64_t infer_us = esp_timer_get_time() - t_inf_start;
  int64_t total_us = esp_timer_get_time() - t_total_start;

  if (invoke_status != kTfLiteOk) {
    Serial.println("{\"error\":\"invoke_failed\"}");
    return;
  }

  float out_scale = output_tensor->params.scale;
  int32_t out_zp  = output_tensor->params.zero_point;
  float probs[kNumClasses];
  int best_cls = 0;
  float best_conf = -1.0f;

  for (int c = 0; c < kNumClasses; c++) {
    probs[c] = (output_tensor->data.int8[c] - out_zp) * out_scale;
    if (probs[c] > best_conf) {
      best_conf = probs[c];
      best_cls = c;
    }
  }

  bool uncertain = (best_conf < kConfThresh);

  // On-chip Temporal Debouncing with Hysteresis
  // Single noisy frames in Normal mode never reach kWarnStreak (3), so LED stays OFF.
  if (best_cls == 0 && !uncertain) {
    faultStreak = (faultStreak >= 2) ? (faultStreak - 2) : 0;
    if (faultStreak == 0) {
      alertLevel = 0;
      ledState = false;
      digitalWrite(kLedPin, LOW);
    }
  } else {
    faultStreak++;
    if (faultStreak >= kCritStreak) {
      alertLevel = 2;  // Critical breakdown imminent -> rapid LED flash
    } else if (faultStreak >= kWarnStreak && alertLevel < 1) {
      alertLevel = 1;  // Early fault confirmed -> slow LED blink
    }
  }

  Serial.printf(
    "{\"pred\":%d,\"label\":\"%s\",\"conf\":%.4f,\"uncertain\":%s,"
    "\"probs\":[%.4f,%.4f,%.4f,%.4f],\"latency_us\":%lld,\"total_us\":%lld,"
    "\"arena_bytes\":%u,\"rms\":%.4f,\"kurtosis\":%.2f,\"fault_streak\":%d,\"alert_level\":%d}\n",
    best_cls, kClassNames[best_cls], best_conf, uncertain ? "true" : "false",
    probs[0], probs[1], probs[2], probs[3],
    (long long)infer_us, (long long)total_us,
    (unsigned int)arena_used_bytes, feat[0], feat[4], faultStreak, alertLevel
  );
}

void loop() {
  // Non-blocking ESP32 Blue LED blinker synced to debounced alertLevel
  if (alertLevel > 0) {
    unsigned long interval = (alertLevel == 2) ? 100 : 400; // 400ms slow blink (Warn), 100ms fast flash (Crit)
    if (millis() - lastBlinkMs >= interval) {
      lastBlinkMs = millis();
      ledState = !ledState;
      digitalWrite(kLedPin, ledState ? HIGH : LOW);
    }
  }

  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (line_pos > 0) {
        line_buf[line_pos] = '\0';
        processLine(line_buf);
        line_pos = 0;
      }
    } else if (line_pos < (int)sizeof(line_buf) - 1) {
      line_buf[line_pos++] = c;
    }
  }
}