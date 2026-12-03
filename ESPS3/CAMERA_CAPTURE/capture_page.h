#ifndef CAPTURE_PAGE_H
#define CAPTURE_PAGE_H

#include <Arduino.h>

static const char kCaptureHtmlTemplate[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>XIAO ESP32S3 Dataset Capture</title>
  <style>
    body { font-family: sans-serif; background: #121212; color: #eee; text-align: center; margin: 16px; }
    .wrap { position: relative; display: inline-block; }
    img { width: 320px; height: 240px; border-radius: 8px; background: #000; }
    .roi { position: absolute; left: 80px; top: 40px; width: 160px; height: 160px;
           border: 2px dashed #4ea1ff; box-sizing: border-box; pointer-events: none; }
    .panel { margin: 14px auto; max-width: 340px; background: #1e1e1e; padding: 12px; border-radius: 8px; }
    select, button, input { padding: 8px; margin: 4px; border-radius: 6px; border: none; font-size: 0.95rem; }
    button { background: #2d7ff9; color: #fff; cursor: pointer; }
  </style>
</head>
<body>
  <h2>Labeled Sign Capture</h2>
  <div class="wrap">
    <img id="cam" src="/stream" alt="Camera Stream">
    <div class="roi"></div>
  </div>
  <div class="panel">
    <div>
      <label for="labelSel">Label:</label>
      <select id="labelSel">__OPTIONS__</select>
      <input id="customLabel" type="text" placeholder="Optional custom label" style="width: 130px;">
    </div>
    <div>
      <button type="button" onclick="takeOne()">Capture 1 (160x160 BMP)</button>
      <button type="button" onclick="toggleBurst()" id="burstBtn">Start Burst (250ms)</button>
    </div>
    <div id="status">Saved: 0</div>
  </div>
  <script>
    let savedCount = 0;
    let burstTimer = null;

    function activeLabel() {
      const custom = document.getElementById('customLabel').value.trim();
      return custom.length > 0 ? custom : document.getElementById('labelSel').value;
    }

    async function takeOne() {
      const lbl = encodeURIComponent(activeLabel());
      const res = await fetch(`/snap?label=${lbl}&t=${Date.now()}`);
      if (!res.ok) return;
      const blob = await res.blob();
      const disp = res.headers.get('Content-Disposition') || '';
      const match = disp.match(/filename="?([^"]+)"?/);
      const fname = match ? match[1] : `${activeLabel()}_${Date.now()}.bmp`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = fname;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      savedCount++;
      document.getElementById('status').textContent = `Saved: ${savedCount} (last: ${fname})`;
    }

    function toggleBurst() {
      const btn = document.getElementById('burstBtn');
      if (burstTimer) {
        clearInterval(burstTimer);
        burstTimer = null;
        btn.textContent = 'Start Burst (250ms)';
      } else {
        btn.textContent = 'Stop Burst';
        burstTimer = setInterval(takeOne, 250);
      }
    }
  </script>
</body>
</html>
)rawliteral";

#endif