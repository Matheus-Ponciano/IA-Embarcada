#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <string.h>
#include "esp_camera.h"
#include "img_converters.h"
#include "capture_page.h"

// --- 1. ACCESS POINT & CAPTURE CONFIG ---
static const char* kApSsid = "XIAO-SLR-AP";
static const char* kApPass = "12345678";

static const char* kClassNames[] = {
  "A", "B", "C", "D", "E", "F", "G", "H", "I", "K",
  "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
  "V", "W", "X", "Y"
};
static constexpr int kNumClasses = sizeof(kClassNames) / sizeof(kClassNames[0]);

// Center crop inside VGA (640x480): 320x320 -> x=[160..480), y=[80..400)
static constexpr int kCropX0   = 80;
static constexpr int kCropY0   = 40;
static constexpr int kCropSize = 160;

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

WebServer server(80);
static volatile uint32_t g_capture_count = 0;

static inline void rgb565_to_rgb888(uint8_t b0, uint8_t b1, uint8_t& r, uint8_t& g, uint8_t& b) {
  uint16_t pixel = (static_cast<uint16_t>(b0) << 8) | b1;
  r = ((pixel >> 11) & 0x1F) << 3;
  g = ((pixel >> 5)  & 0x3F) << 2;
  b = ( pixel        & 0x1F) << 3;
}

static void write_u16_le(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

static void write_u32_le(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

// Build a 24-bit uncompressed BMP of the cropped square region in PSRAM
bool build_crop_bmp(const camera_fb_t* fb, uint8_t** out_buf, size_t* out_len) {
  if (!fb || fb->format != PIXFORMAT_RGB565) return false;

  const int src_w = static_cast<int>(fb->width);
  const int src_h = static_cast<int>(fb->height);
  int x0 = constrain(kCropX0, 0, max(0, src_w - 1));
  int y0 = constrain(kCropY0, 0, max(0, src_h - 1));
  int w  = min(kCropSize, src_w - x0);
  int h  = min(kCropSize, src_h - y0);

  // BMP rows are padded to a multiple of 4 bytes; 3 bytes per RGB pixel
  int row_stride = ((w * 3) + 3) & ~3;
  size_t pixel_bytes = static_cast<size_t>(row_stride) * static_cast<size_t>(h);
  size_t header_bytes = 54;
  size_t total_len = header_bytes + pixel_bytes;

  uint8_t* bmp = static_cast<uint8_t*>(ps_malloc(total_len));
  if (!bmp) return false;

  memset(bmp, 0, total_len);
  bmp[0] = 'B';
  bmp[1] = 'M';
  write_u32_le(bmp + 2, static_cast<uint32_t>(total_len));
  write_u32_le(bmp + 10, static_cast<uint32_t>(header_bytes));
  write_u32_le(bmp + 14, 40);  // BITMAPINFOHEADER
  write_u32_le(bmp + 18, static_cast<uint32_t>(w));
  write_u32_le(bmp + 22, static_cast<uint32_t>(h));  // Bottom-up BMP rows
  write_u16_le(bmp + 26, 1);
  write_u16_le(bmp + 28, 24);
  write_u32_le(bmp + 34, static_cast<uint32_t>(pixel_bytes));

  // BMP stores rows bottom-to-top in B, G, R order
  for (int by = 0; by < h; ++by) {
    int sy = y0 + (h - 1 - by);
    uint8_t* dst_row = bmp + header_bytes + static_cast<size_t>(by) * row_stride;

    for (int bx = 0; bx < w; ++bx) {
      int sx = x0 + bx;
      int idx = (sy * src_w + sx) * 2;
      uint8_t r, g, b;
      rgb565_to_rgb888(fb->buf[idx], fb->buf[idx + 1], r, g, b);
      dst_row[bx * 3 + 0] = b;
      dst_row[bx * 3 + 1] = g;
      dst_row[bx * 3 + 2] = r;
    }
  }

  *out_buf = bmp;
  *out_len = total_len;
  return true;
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
  config.frame_size   = FRAMESIZE_QVGA;
  config.pixel_format = PIXFORMAT_RGB565;
  config.grab_mode    = CAMERA_GRAB_LATEST;
  config.fb_location  = CAMERA_FB_IN_PSRAM;
  config.fb_count     = 2;
  config.jpeg_quality = 14;

  return (esp_camera_init(&config) == ESP_OK);
}

String sanitize_label(const String& raw) {
  String clean = "";
  for (unsigned int i = 0; i < raw.length(); ++i) {
    char c = raw.charAt(i);
    if (isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
      clean += c;
    }
  }
  return clean.length() > 0 ? clean : String("UNLABELED");
}

void handle_root() {
  String opts;
  for (int i = 0; i < kNumClasses; ++i) {
    opts += "<option value=\"";
    opts += kClassNames[i];
    opts += "\">";
    opts += kClassNames[i];
    opts += "</option>";
  }

  String page = FPSTR(kCaptureHtmlTemplate);
  page.replace("__OPTIONS__", opts);
  server.send(200, "text/html", page);
}

void handle_snap() {
  String lbl = sanitize_label(server.arg("label"));
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    server.send(500, "text/plain", "Camera capture failed");
    return;
  }

  uint8_t* bmp_buf = nullptr;
  size_t bmp_len = 0;
  bool ok = build_crop_bmp(fb, &bmp_buf, &bmp_len);
  esp_camera_fb_return(fb);

  if (!ok || !bmp_buf) {
    server.send(500, "text/plain", "BMP build failed");
    return;
  }

  uint32_t idx = ++g_capture_count;
  String filename = lbl + "_" + String(idx) + ".bmp";
  server.sendHeader("Content-Disposition", "attachment; filename=\"" + filename + "\"");
  server.send_P(200, "image/bmp", reinterpret_cast<const char*>(bmp_buf), bmp_len);
  free(bmp_buf);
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

    uint8_t* jpg_buf = nullptr;
    size_t jpg_len = 0;
    bool ok = frame2jpg(fb, 85, &jpg_buf, &jpg_len);
    esp_camera_fb_return(fb);

    if (ok && jpg_buf && jpg_len > 0) {
      client.printf("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", jpg_len);
      client.write(jpg_buf, jpg_len);
      client.print("\r\n");
      free(jpg_buf);
    }

    server.handleClient();
    delay(15);
  }
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  if (!psramFound() || !init_camera()) {
    Serial.println("PSRAM or camera init failed.");
    while (true) delay(1000);
  }

  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);
  WiFi.softAP(kApSsid, kApPass);
  Serial.printf("Capture AP: %s | IP: %s\n", kApSsid, WiFi.softAPIP().toString().c_str());

  server.on("/", handle_root);
  server.on("/snap", handle_snap);
  server.on("/stream", handle_stream);
  server.begin();
}

void loop() {
  server.handleClient();
}