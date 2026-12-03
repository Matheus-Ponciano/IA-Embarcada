#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <math.h>
#include "esp_camera.h"
#include "img_converters.h"
#include "model_data_rgb.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// --- 1. ACCESS POINT & MODEL CONFIGURATION ---
static const char* kApSsid = "XIAO-SLR-AP";
static const char* kApPass = "12345678"; 

static const char* kClassNames[] = {
  "A", "B", "C", "D", "E", "F", "G", "H", "I", "K",
  "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
  "V", "W", "X", "Y"
};
static constexpr int kNumClasses = sizeof(kClassNames) / sizeof(kClassNames[0]);

// Minimum softmax probability required to accept a sign prediction (0.0f to 1.0f)
static constexpr float kConfidenceThreshold = 0.50f;
static const char* kUnknownLabel = "Unknown";

static constexpr int kImgWidth  = 64;
static constexpr int kImgHeight = 64;
static constexpr int kChannels  = 3;  // 3 for RGB, 1 for Grayscale

// Center crop box inside QVGA (320x240): 224x224 centered -> x=[48..272), y=[8..232)
static constexpr int kCropX0   = 80;
static constexpr int kCropY0   = 40;
static constexpr int kCropSize = 160;

// 5-frame temporal majority vote filter
static constexpr int kVoteWindowSize = 5;
static constexpr int kVoteMinMatches = 3;

// Match your notebook quantization parameters
static constexpr float   kInScale      = 0.0039215689f;
static constexpr int32_t kInZeroPoint  = -128;
static constexpr float   kOutScale     = 0.00390625f;
static constexpr int32_t kOutZeroPoint = -128;

static constexpr size_t kTensorArenaSize = 256 * 1024;

// --- 2. XIAO ESP32S3 SENSE CAMERA PINS ---
#define PWDN_GPIO_NUM     -1
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM     10
#define SIOD_GPIO_NUM     40
#define SIOC_GPIO_NUM     39
#define Y9_GPIO_NUM       48
#define Y8_GPIO_NUM       11
#define Y7_GPIO_NUM       12
#define Y6_GPIO_NUM       14
#define Y5_GPIO_NUM       16
#define Y4_GPIO_NUM       18
#define Y3_GPIO_NUM       17
#define Y2_GPIO_NUM       15
#define VSYNC_GPIO_NUM    38
#define HREF_GPIO_NUM     47
#define PCLK_GPIO_NUM     13

// --- 3. GLOBALS ---
WebServer server(80);

namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;
uint8_t* tensor_arena = nullptr;

portMUX_TYPE state_mux = portMUX_INITIALIZER_UNLOCKED;
char latest_sign[24] = "Unknown";
float latest_conf = 0.0f;
uint32_t latest_ms = 0;

int vote_history[kVoteWindowSize] = {-1, -1, -1, -1, -1};
int vote_write_idx = 0;
}  // namespace

static inline int8_t quantize_unit_float_to_int8(float norm_val) {
  float q = roundf(norm_val / kInScale) + static_cast<float>(kInZeroPoint);
  if (q < -128.0f) return -128;
  if (q >  127.0f) return  127;
  return static_cast<int8_t>(q);
}

static inline void rgb565_to_rgb888(uint8_t b0, uint8_t b1, uint8_t& r, uint8_t& g, uint8_t& b) {
  uint16_t pixel = (static_cast<uint16_t>(b0) << 8) | b1;
  r = ((pixel >> 11) & 0x1F) << 3;
  g = ((pixel >> 5)  & 0x3F) << 2;
  b = ( pixel        & 0x1F) << 3;
}

bool init_camera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.frame_size   = FRAMESIZE_QVGA;  // 320x240
  config.pixel_format = (kChannels == 3) ? PIXFORMAT_RGB565 : PIXFORMAT_GRAYSCALE;
  config.grab_mode    = CAMERA_GRAB_LATEST;
  config.fb_location  = CAMERA_FB_IN_PSRAM;
  config.fb_count     = 2;
  config.jpeg_quality = 14;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed: 0x%x\n", err);
    return false;
  }
  return true;
}

static void print_model_ops(const tflite::Model* m) {
  if (!m || !m->subgraphs() || m->subgraphs()->size() == 0) return;
  const auto* subgraph = m->subgraphs()->Get(0);
  const auto* op_codes = m->operator_codes();
  const auto* ops = subgraph->operators();
  if (!op_codes || !ops) return;

  Serial.printf("Model subgraph 0 has %u operators:\n", ops->size());
  for (flatbuffers::uoffset_t i = 0; i < ops->size(); ++i) {
    uint32_t code_idx = ops->Get(i)->opcode_index();
    if (code_idx < op_codes->size()) {
      const auto* code_obj = op_codes->Get(code_idx);
      tflite::BuiltinOperator builtin = code_obj->builtin_code();
      int32_t deprecated_builtin = code_obj->deprecated_builtin_code();
      int32_t effective_op = (builtin != tflite::BuiltinOperator_CUSTOM)
                                 ? static_cast<int32_t>(builtin)
                                 : deprecated_builtin;
      Serial.printf("  op[%u]: builtin_code=%d (version=%d)\n",
                    i, effective_op, code_obj->version());
    }
  }
}

bool init_tflite() {
  if (!psramFound()) {
    Serial.println("PSRAM not found! Enable OPI PSRAM.");
    return false;
  }

  model = tflite::GetModel(g_slr_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("TFLite schema %d != supported %d\n", model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  print_model_ops(model);

  // Use a generous template slot count (e.g., 12) so adding ops never overflows
  static tflite::MicroMutableOpResolver<12> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddShape();
  resolver.AddReshape();
  resolver.AddStridedSlice();
  resolver.AddPack();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddRelu();
  resolver.AddPad();
  resolver.AddQuantize();
  resolver.AddDequantize();

  static constexpr size_t kArenaSize = 512 * 1024;
  if (tensor_arena == nullptr) {
    tensor_arena = static_cast<uint8_t*>(ps_malloc(kArenaSize));
  }
  if (!tensor_arena) {
    Serial.println("ps_malloc failed for tensor_arena.");
    return false;
  }

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize);
  interpreter = &static_interpreter;

  TfLiteStatus alloc_status = interpreter->AllocateTensors();
  if (alloc_status != kTfLiteOk) {
    Serial.printf("AllocateTensors() failed with status %d\n", static_cast<int>(alloc_status));
    return false;
  }

  Serial.printf("AllocateTensors() succeeded! Arena used: %u / %u bytes\n",
                interpreter->arena_used_bytes(), kArenaSize);
  input_tensor  = interpreter->input(0);
  output_tensor = interpreter->output(0);
  return true;
}

// Crop square center region from QVGA frame and resize to (64x64) int8 tensor
void crop_and_resize_to_input(const camera_fb_t* fb) {
  int8_t* dst = input_tensor->data.int8;
  const int src_w = static_cast<int>(fb->width);
  const int src_h = static_cast<int>(fb->height);

  int crop_x0 = (kCropX0 >= 0 && kCropX0 + kCropSize <= src_w) ? kCropX0 : max(0, (src_w - kCropSize) / 2);
  int crop_y0 = (kCropY0 >= 0 && kCropY0 + kCropSize <= src_h) ? kCropY0 : max(0, (src_h - kCropSize) / 2);
  int crop_w  = min(kCropSize, src_w - crop_x0);
  int crop_h  = min(kCropSize, src_h - crop_y0);

  for (int y = 0; y < kImgHeight; ++y) {
    int sy = crop_y0 + (y * crop_h) / kImgHeight;
    if (sy >= src_h) sy = src_h - 1;

    for (int x = 0; x < kImgWidth; ++x) {
      int sx = crop_x0 + (x * crop_w) / kImgWidth;
      if (sx >= src_w) sx = src_w - 1;

      int dst_idx = (y * kImgWidth + x) * kChannels;

      if (kChannels == 3) {
        int px_offset = (sy * src_w + sx) * 2;
        uint8_t r, g, b;
        rgb565_to_rgb888(fb->buf[px_offset], fb->buf[px_offset + 1], r, g, b);
        dst[dst_idx + 0] = quantize_unit_float_to_int8(static_cast<float>(r) / 255.0f);
        dst[dst_idx + 1] = quantize_unit_float_to_int8(static_cast<float>(g) / 255.0f);
        dst[dst_idx + 2] = quantize_unit_float_to_int8(static_cast<float>(b) / 255.0f);
      } else {
        uint8_t gray = fb->buf[sy * src_w + sx];
        dst[dst_idx] = quantize_unit_float_to_int8(static_cast<float>(gray) / 255.0f);
      }
    }
  }
}

int update_majority_vote(int raw_class_idx) {
  vote_history[vote_write_idx] = raw_class_idx;
  vote_write_idx = (vote_write_idx + 1) % kVoteWindowSize;

  int best_candidate = -1;
  int best_count = 0;

  for (int i = 0; i < kVoteWindowSize; ++i) {
    int candidate = vote_history[i];
    if (candidate < 0) continue;  // Do not promote "Unknown" as a positive class

    int count = 0;
    for (int j = 0; j < kVoteWindowSize; ++j) {
      if (vote_history[j] == candidate) {
        count++;
      }
    }
    if (count > best_count) {
      best_count = count;
      best_candidate = candidate;
    }
  }

  return (best_count >= kVoteMinMatches) ? best_candidate : -1;
}

void run_inference_on_frame(const camera_fb_t* fb) {
  uint32_t t0 = millis();
  crop_and_resize_to_input(fb);

  if (interpreter->Invoke() != kTfLiteOk) {
    return;
  }

  uint32_t dt = millis() - t0;
  int best_idx = 0;
  float best_prob = -1.0f;

  for (int i = 0; i < kNumClasses; ++i) {
    float prob = 0.0f;
    if (output_tensor->type == kTfLiteInt8) {
      prob = (static_cast<float>(output_tensor->data.int8[i]) - static_cast<float>(kOutZeroPoint)) * kOutScale;
    } else if (output_tensor->type == kTfLiteUInt8) {
      prob = (static_cast<float>(output_tensor->data.uint8[i]) - static_cast<float>(kOutZeroPoint)) * kOutScale;
    } else {
      prob = output_tensor->data.f[i];
    }

    if (prob > best_prob) {
      best_prob = prob;
      best_idx = i;
    }
  }

  int raw_idx = (best_prob >= kConfidenceThreshold) ? best_idx : -1;
  int smoothed_idx = update_majority_vote(raw_idx);

  const char* resolved_label = (smoothed_idx >= 0 && smoothed_idx < kNumClasses)
                                 ? kClassNames[smoothed_idx]
                                 : kUnknownLabel;

  portENTER_CRITICAL(&state_mux);
  snprintf(latest_sign, sizeof(latest_sign), "%s", resolved_label);
  latest_conf = best_prob;
  latest_ms = dt;
  portEXIT_CRITICAL(&state_mux);
}

// auto_ctrl = true uses AEC/AGC/AWB; auto_ctrl = false locks manual exposure (0..1200) and gain (0..30)
void apply_camera_controls(bool auto_ctrl, int aec_value, int agc_gain) {
  sensor_t* s = esp_camera_sensor_get();
  if (!s) return;

  if (auto_ctrl) {
    s->set_exposure_ctrl(s, 1);  // Enable Auto Exposure (AEC)
    s->set_gain_ctrl(s, 1);      // Enable Auto Gain (AGC)
    s->set_whitebal(s, 1);       // Enable Auto White Balance (AWB)
    s->set_awb_gain(s, 1);
  } else {
    s->set_exposure_ctrl(s, 0);  // Disable AEC
    s->set_gain_ctrl(s, 0);      // Disable AGC
    s->set_whitebal(s, 0);       // Lock current white balance tint
    s->set_aec_value(s, constrain(aec_value, 0, 1200));
    s->set_agc_gain(s, constrain(agc_gain, 0, 30));
  }
}

void handle_root() {
  static const char kHtml[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>XIAO ESP32S3 SLR</title>
  <style>
    body { font-family: sans-serif; background: #121212; color: #eee; text-align: center; margin: 16px; }
    .wrap { position: relative; display: inline-block; }
    img { width: 320px; height: 240px; border-radius: 8px; background: #000; }
    .roi { position: absolute; left: 80px; top: 40px; width: 160px; height: 160px;
           border: 2px dashed #4ea1ff; box-sizing: border-box; pointer-events: none; }
    .hud { margin-top: 12px; font-size: 1.2rem; }
    .controls { margin: 14px auto; max-width: 320px; background: #1e1e1e; padding: 10px; border-radius: 8px; font-size: 0.9rem; }
    .row { display: flex; justify-content: space-between; align-items: center; margin: 6px 0; }
    .known { color: #5cb85c; }
    .unknown { color: #f0ad4e; }
  </style>
</head>
<body>
  <h2>Sign Language Recognition (AP)</h2>
  <div class="wrap">
    <img id="cam" src="/stream" alt="Camera Stream">
    <div class="roi"></div>
  </div>
  <div class="hud">
    Sign: <strong id="sign" class="unknown">Unknown</strong> |
    Conf: <strong id="conf">0%</strong> |
    Time: <strong id="ms">0</strong> ms
  </div>
  <div class="controls">
    <div class="row">
      <label><input type="checkbox" id="autoExp" checked onchange="sendCam()"> Auto Exposure/Gain</label>
    </div>
    <div class="row">
      <span>Exposure: <span id="aecVal">300</span></span>
      <input type="range" id="aec" min="20" max="1200" value="300" oninput="aecVal.textContent=this.value" onchange="sendCam()">
    </div>
    <div class="row">
      <span>Gain: <span id="gainVal">4</span></span>
      <input type="range" id="gain" min="0" max="30" value="4" oninput="gainVal.textContent=this.value" onchange="sendCam()">
    </div>
  </div>
  <script>
    async function sendCam() {
      const auto = document.getElementById('autoExp').checked ? 1 : 0;
      const aec = document.getElementById('aec').value;
      const gain = document.getElementById('gain').value;
      await fetch(`/camera?auto=${auto}&aec=${aec}&gain=${gain}`);
    }
    async function pollStatus() {
      try {
        const r = await fetch('/status');
        const d = await r.json();
        const signEl = document.getElementById('sign');
        signEl.textContent = d.sign;
        signEl.className = (d.sign === 'Unknown') ? 'unknown' : 'known';
        document.getElementById('conf').textContent = (d.confidence * 100).toFixed(1) + '%';
        document.getElementById('ms').textContent = d.ms;
      } catch (e) {}
    }
    setInterval(pollStatus, 250);
  </script>
</body>
</html>
)rawliteral";
  server.send(200, "text/html", kHtml);
}

void handle_status() {
  char sign_copy[24];
  float conf_copy;
  uint32_t ms_copy;

  portENTER_CRITICAL(&state_mux);
  snprintf(sign_copy, sizeof(sign_copy), "%s", latest_sign);
  conf_copy = latest_conf;
  ms_copy = latest_ms;
  portEXIT_CRITICAL(&state_mux);

  char json[160];
  snprintf(json, sizeof(json),
           "{\"sign\":\"%s\",\"confidence\":%.4f,\"threshold\":%.2f,\"ms\":%u}",
           sign_copy, conf_copy, kConfidenceThreshold, ms_copy);
  server.send(200, "application/json", json);
}

void handle_stream() {
  WiFiClient client = server.client();
  client.println("HTTP/1.1 200 OK");
  client.println("Content-Type: multipart/x-mixed-replace; boundary=frame");
  client.println("Cache-Control: no-cache");
  client.println();

  while (client.connected()) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
      delay(20);
      continue;
    }

    run_inference_on_frame(fb);

    uint8_t* jpg_buf = nullptr;
    size_t jpg_len = 0;
    bool ok = frame2jpg(fb, 80, &jpg_buf, &jpg_len);
    esp_camera_fb_return(fb);

    if (ok && jpg_buf && jpg_len > 0) {
      client.printf("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", jpg_len);
      client.write(jpg_buf, jpg_len);
      client.print("\r\n");
      free(jpg_buf);
    }

    server.handleClient();
    delay(10);
  }
}

void handle_camera_control() {
  bool auto_mode = server.hasArg("auto") ? (server.arg("auto").toInt() != 0) : true;
  int aec = server.hasArg("aec") ? server.arg("aec").toInt() : 300;
  int gain = server.hasArg("gain") ? server.arg("gain").toInt() : 4;

  apply_camera_controls(auto_mode, aec, gain);
  server.send(200, "application/json", "{\"ok\":true}");
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);
  WiFi.softAP(kApSsid, kApPass);
  Serial.printf("AP Started: %s | IP: %s\n", kApSsid, WiFi.softAPIP().toString().c_str());

  if (!init_camera() || !init_tflite()) {
    while (true) delay(1000);
  }

  server.on("/", handle_root);
  server.on("/status", handle_status);
  server.on("/stream", handle_stream);
  server.begin();
}

void loop() {
  server.handleClient();
}