# BearingDoc Web App Specification

## 1. Input Data (`test_samples.js`)
`test_samples.js` defines `window.CWRU_TEST_SAMPLES` with four keys:
- `normal`: array of 20 windows (each is 512 floats @ 12 kHz)
- `ball`: array of 20 windows (512 floats)
- `inner`: array of 20 windows (512 floats)
- `outer`: array of 20 windows (512 floats)

## 2. ESP32 USB Serial Protocol (Web Serial API @ 115200 baud, newline-delimited)
- **Handshake:** Send `"PING\n"` -> ESP32 replies:
  `{"status":"READY","model_bytes":6704,"arena_bytes":3840,"arena_alloc":16384}`
- **Inference Request:** Send 512 comma-separated floats ending with `"\n"` -> ESP32 runs on-chip int8 TFLite inference, toggles GPIO 2 LED (OFF for Normal, ON for Fault), and replies:
  `{"pred":2,"label":"Inner Race Fault","conf":0.9642,"uncertain":false,"probs":[0.0012,0.0210,0.9642,0.0136],"latency_us":185,"total_us":1420,"arena_bytes":3840,"rms":0.3124,"kurtosis":5.82}`