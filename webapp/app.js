(() => {
  'use strict';

  // ================= Constants =================
  const BAUD_RATE = 115200;
  const STREAM_INTERVAL_MS = 450;
  const GRADUAL_DELAY_MS = 4000;
  const WEAR_STEP = 0.08;
  const CONF_THRESHOLD = 0.55;
  const WARN_STREAK_THRESH = 3;
  const CRIT_STREAK_THRESH = 12;
  const NUM_BALLS = 8;

  const CLASS_LABELS = [
    'Normal',
    'Ball Fault',
    'Inner Race Fault',
    'Outer Race Fault',
  ];

  const MODE_DESCRIPTIONS = {
    normal: 'None (Healthy Baseline)',
    ball: 'Rolling Ball #0 (Spall Pit)',
    inner: 'Spinning Inner Race (Crack)',
    outer: 'Stationary Outer Race (Load Zone Crack)',
  };

  const MODE_TO_CLASS_INDEX = {
    normal: 0,
    ball: 1,
    inner: 2,
    outer: 3,
  };

  // ================= DOM Elements =================
  const connectBtn = document.getElementById('connect-btn');
  const connectBtnLabel = document.getElementById('connect-btn-label');
  const demoToggle = document.getElementById('demo-toggle');
  const connectionPill = document.getElementById('connection-pill');
  const connectionPillText = document.getElementById('connection-pill-text');
  const serialNotice = document.getElementById('serial-notice');
  const serialNoticeText = document.getElementById('serial-notice-text');
  const serialNoticeDismiss = document.getElementById('serial-notice-dismiss');

  const machineBanner = document.getElementById('machine-banner');
  const machineBannerIcon = document.getElementById('machine-banner-icon');
  const machineBannerTitle = document.getElementById('machine-banner-title');
  const machineBannerDetail = document.getElementById('machine-banner-detail');
  const lineStateValue = document.getElementById('line-state-value');
  const gpioLedValue = document.getElementById('gpio-led-value');
  const statusAnnouncer = document.getElementById('status-announcer');

  const modeButtons = Array.from(document.querySelectorAll('.mode-btn'));
  const wearPctValue = document.getElementById('wear-pct-value');
  const wearProgressRole = document.getElementById('wear-progress-role');
  const wearProgressFill = document.getElementById('wear-progress-fill');
  const breakdownTimerPill = document.getElementById('breakdown-timer-pill');
  const breakdownTimerText = document.getElementById('breakdown-timer-text');
  const pauseTwinBtn = document.getElementById('pause-twin-btn');

  const twinCanvas = document.getElementById('twin-canvas');
  const twinCtx = twinCanvas.getContext('2d');
  const scopeCanvas = document.getElementById('scope-canvas');
  const scopeCtx = scopeCanvas.getContext('2d');

  const twinFaultCaption = document.getElementById('twin-fault-caption');
  const twinBeltCaption = document.getElementById('twin-belt-caption');
  const packetCounterEl = document.getElementById('packet-counter');

  const scopeScaleEl = document.getElementById('scope-scale');
  const scopePeakEl = document.getElementById('scope-peak');
  const scopeSourceLabelEl = document.getElementById('scope-source-label');

  const uncertainBadge = document.getElementById('uncertain-badge');
  const telemetrySourcePill = document.getElementById('telemetry-source-pill');
  const cardPrediction = document.getElementById('card-prediction');
  const telPredState = document.getElementById('tel-pred-state');
  const telPredConf = document.getElementById('tel-pred-conf');
  const telLatency = document.getElementById('tel-latency');
  const telTotalUs = document.getElementById('tel-total-us');
  const telArena = document.getElementById('tel-arena');
  const telArenaSub = document.getElementById('tel-arena-sub');
  const telRms = document.getElementById('tel-rms');
  const telKurtosis = document.getElementById('tel-kurtosis');

  // ================= Application State =================
  const motionMediaQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  let prefersReducedMotion = motionMediaQuery.matches;
  motionMediaQuery.addEventListener('change', (e) => {
    prefersReducedMotion = e.matches;
  });

  const state = {
    controlMode: 'normal',       // 'normal' | 'ball' | 'inner' | 'outer' | 'gradual'
    effectiveMode: 'normal',     // 'normal' | 'ball' | 'inner' | 'outer'
    isSerialConnected: false,
    isSerialConnecting: false,
    isDemoMode: false,
    twinPaused: false,

    packetCount: 0,
    lastWindowIndex: { normal: -1, ball: -1, inner: -1, outer: -1 },
    currentSamples: null,

    // Inference & progressive wear state
    hasTelemetry: false,
    wearLevel: 0.0,              // 0.0 -> 1.0 progressive degradation
    alertLevel: 0,               // Driven strictly by data.alert_level (0, 1, 2)
    lastAnnouncedLevel: null,
    demoFaultStreak: 0,
    demoAlertLevel: 0,
    lastPredClass: 0,
    lastConfidence: 0,
    lastProbs: [0, 0, 0, 0],
    hardwareMeta: {
      modelBytes: 6704,
      arenaBytes: 3840,
      arenaAlloc: 16384,
    },

    // Gradual breakdown timer
    gradualIntervalId: null,
    gradualStartTime: 0,

    // Streaming timer
    streamIntervalId: null,
    awaitingSerialResponse: false,
    serialSendTimestamp: 0,
  };

  // Web Serial handles
  let serialPort = null;
  let serialReader = null;
  let serialWriter = null;
  let readLoopActive = false;
  let readyPromiseResolve = null;

  const textEncoder = new TextEncoder();

  // ================= Digital Twin Physics State =================
  const twin = {
    elapsed: 0,
    shaftAngle: 0,
    cageAngle: 0,
    ballSpinAngle: 0,
    beltOffset: 0,
    beltSpeed: 1.0,        // 0..1 smooth conveyor speed
    targetBeltSpeed: 1.0,  // 1 when running, 0 when halted
    shakeIntensity: 0,     // 0..1 decaying housing shake impulse
    impacts: [],           // expanding shockwave rings at crack contact
    lastFrameMs: 0,
  };

  // ================= Utilities =================
  function showNotice(message) {
    serialNoticeText.textContent = message;
    serialNotice.hidden = false;
  }

  function hideNotice() {
    serialNotice.hidden = true;
    serialNoticeText.textContent = '';
  }

  serialNoticeDismiss.addEventListener('click', hideNotice);

  function getNextWindow(mode) {
    const dataset = window.CWRU_TEST_SAMPLES;
    if (!dataset || !Array.isArray(dataset[mode]) || dataset[mode].length === 0) {
      return new Array(512).fill(0);
    }
    const windows = dataset[mode];
    const idx = (state.lastWindowIndex[mode] + 1) % windows.length;
    state.lastWindowIndex[mode] = idx;
    return windows[idx];
  }

  function peekNextWindow(mode) {
    const dataset = window.CWRU_TEST_SAMPLES;
    if (!dataset || !Array.isArray(dataset[mode]) || dataset[mode].length === 0) {
      return new Array(512).fill(0);
    }
    const windows = dataset[mode];
    const idx = (state.lastWindowIndex[mode] + 1) % windows.length;
    return windows[idx];
  }

  function computeWindowStats(samples) {
    const n = samples.length;
    let sum = 0;
    let sumSq = 0;
    let maxAbs = 0;

    for (let i = 0; i < n; i++) {
      const v = samples[i];
      sum += v;
      sumSq += v * v;
      const av = Math.abs(v);
      if (av > maxAbs) maxAbs = av;
    }

    const mu = sum / n;
    const rms = Math.sqrt(sumSq / n);
    let sumWc2 = 0;
    let sumWc4 = 0;
    for (let i = 0; i < n; i++) {
      const wc = samples[i] - mu;
      const wc2 = wc * wc;
      sumWc2 += wc2;
      sumWc4 += wc2 * wc2;
    }
    const std = Math.sqrt(sumWc2 / n);
    const std4 = std * std * std * std;
    const kurtosis = (sumWc4 / n) / (std4 + 1e-8);

    return { rms, kurtosis, maxAbs };
  }

  function sizeCanvasToDisplay(canvas, ctx) {
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(1, Math.floor(rect.width));
    const height = Math.max(1, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.floor(width * dpr);
    const targetH = Math.floor(height * dpr);

    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { width, height };
  }

  // ================= Connection UI Helpers =================
  function updateConnectionUI() {
    if (state.isSerialConnecting) {
      connectionPill.className = 'status-pill status-pill--connecting';
      connectionPillText.textContent = 'Connecting…';
      connectBtn.className = 'btn btn--ghost';
      connectBtnLabel.textContent = 'Connecting…';
      connectBtn.disabled = true;
    } else if (state.isSerialConnected) {
      connectionPill.className = 'status-pill status-pill--connected';
      connectionPillText.textContent = 'ESP32 Ready @ 115200';
      connectBtn.className = 'btn btn--danger';
      connectBtnLabel.textContent = 'Disconnect ESP32';
      connectBtn.disabled = false;
    } else if (state.isDemoMode) {
      connectionPill.className = 'status-pill status-pill--demo';
      connectionPillText.textContent = 'Demo Mode (Offline)';
      connectBtn.className = 'btn btn--primary';
      connectBtnLabel.textContent = 'Connect ESP32';
      connectBtn.disabled = false;
    } else {
      connectionPill.className = 'status-pill status-pill--disconnected';
      connectionPillText.textContent = 'Disconnected';
      connectBtn.className = 'btn btn--primary';
      connectBtnLabel.textContent = 'Connect ESP32';
      connectBtn.disabled = false;
    }
  }

  function resetToStandbyBanner() {
    state.hasTelemetry = false;
    state.alertLevel = 0;
    state.lastAnnouncedLevel = null;
    state.demoFaultStreak = 0;
    state.demoAlertLevel = 0;
    twin.targetBeltSpeed = 0;

    machineBanner.className = 'machine-banner machine-banner--standby';
    machineBannerTitle.textContent = 'STANDBY — CONNECT ESP32 OR ENABLE DEMO';
    machineBannerDetail.textContent =
      'Select a bearing operating mode and connect via USB Serial (115200 baud) or toggle Demo Without ESP32.';
    lineStateValue.textContent = 'IDLE';
    gpioLedValue.textContent = 'OFF';
    twinBeltCaption.textContent = 'Stopped (Standby)';

    telemetrySourcePill.className = 'badge badge--neutral';
    telemetrySourcePill.textContent = 'Awaiting Telemetry';
    uncertainBadge.hidden = true;
    cardPrediction.className = 'telemetry-card';

    machineBannerIcon.replaceChildren(createStandbyIcon());
  }

  function createHealthyIcon() {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '24');
    svg.setAttribute('height', '24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2.2');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'M12 3l7 3v5c0 5-3.5 8.8-7 10-3.5-1.2-7-5-7-10V6l7-3zm-2.5 9.2l2 2 4-4');
    svg.appendChild(path);
    return svg;
  }

  function createWarningIcon() {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '24');
    svg.setAttribute('height', '24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2.2');
    const poly = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    poly.setAttribute('d', 'M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0zM12 9v4m0 4h.01');
    svg.appendChild(poly);
    return svg;
  }

  function createFaultIcon() {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '24');
    svg.setAttribute('height', '24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2.2');
    const oct = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    oct.setAttribute('d', 'M7.86 2h8.28L22 7.86v8.28L16.14 22H7.86L2 16.14V7.86L7.86 2zM12 8v4m0 4h.01');
    svg.appendChild(oct);
    return svg;
  }

  function createStandbyIcon() {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '24');
    svg.setAttribute('height', '24');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2');
    const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    circle.setAttribute('cx', '12');
    circle.setAttribute('cy', '12');
    circle.setAttribute('r', '9');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', 'M12 8v4m0 4h.01');
    svg.append(circle, path);
    return svg;
  }

  // ================= Operating Mode & Wear Control =================
  function updateWearMeterUI() {
    const pct = Math.round(state.wearLevel * 100);
    wearPctValue.textContent = `${pct}%`;
    wearProgressFill.style.inlineSize = `${pct}%`;
    wearProgressRole.setAttribute('aria-valuenow', String(pct));
    wearProgressFill.classList.toggle('wear-meter__fill--warn', pct >= 25 && pct < 75);
    wearProgressFill.classList.toggle('wear-meter__fill--crit', pct >= 75);
  }

  function sendSerialReset() {
    if (state.isSerialConnected && serialWriter) {
      state.awaitingSerialResponse = false;
      serialWriter.write(textEncoder.encode('RESET\n')).catch(() => {});
    }
  }

  function clearGradualTimer() {
    if (state.gradualIntervalId !== null) {
      clearInterval(state.gradualIntervalId);
      state.gradualIntervalId = null;
    }
    breakdownTimerPill.hidden = true;
  }

  function updateModeButtonsUI(pressedMode) {
    for (const btn of modeButtons) {
      const isPressed = btn.dataset.mode === pressedMode;
      btn.setAttribute('aria-pressed', String(isPressed));
    }
  }

  function setEffectiveFaultMode(mode) {
    state.effectiveMode = mode;
    twinFaultCaption.textContent = MODE_DESCRIPTIONS[mode];
    scopeSourceLabelEl.textContent = mode === 'normal'
      ? 'CWRU_TEST_SAMPLES.normal'
      : `Blended (normal → ${mode})`;
  }

  function selectControlMode(mode) {
    clearGradualTimer();
    state.controlMode = mode;
    updateModeButtonsUI(mode);

    // Reset wear ramp and ESP32/Demo debounced state on mode transition
    state.wearLevel = 0.0;
    state.demoFaultStreak = 0;
    state.demoAlertLevel = 0;
    updateWearMeterUI();

    if (mode === 'normal') {
      setEffectiveFaultMode('normal');
      sendSerialReset();
    } else if (mode === 'gradual') {
      setEffectiveFaultMode('normal');
      sendSerialReset();
      state.gradualStartTime = performance.now();
      breakdownTimerPill.hidden = false;
      breakdownTimerText.textContent = 'Normal phase: 4.0s → Inner Race wear ramp';

      state.gradualIntervalId = setInterval(() => {
        const elapsed = performance.now() - state.gradualStartTime;
        const remaining = Math.max(0, (GRADUAL_DELAY_MS - elapsed) / 1000);
        if (remaining > 0) {
          breakdownTimerText.textContent = `Normal phase: ${remaining.toFixed(1)}s → Inner Race wear ramp`;
        } else {
          clearGradualTimer();
          state.controlMode = 'inner';
          state.wearLevel = 0.0;
          updateWearMeterUI();
          updateModeButtonsUI('inner');
          setEffectiveFaultMode('inner');
          breakdownTimerPill.hidden = false;
          breakdownTimerText.textContent = 'Gradual Breakdown: Inner Race Wear Ramp Active';
        }
      }, 100);
    } else {
      // Ball, Inner, or Outer fault: start progressive wear ramp from 0.0
      sendSerialReset();
      setEffectiveFaultMode(mode);
    }

    // Draw an immediate preview window from the newly selected mode
    if (!state.isSerialConnected && !state.isDemoMode) {
      const preview = peekNextWindow(state.effectiveMode);
      state.currentSamples = preview;
      drawOscilloscope(preview);
    }
  }

  for (const btn of modeButtons) {
    btn.addEventListener('click', () => {
      selectControlMode(btn.dataset.mode);
    });
  }

  pauseTwinBtn.addEventListener('click', () => {
    state.twinPaused = !state.twinPaused;
    pauseTwinBtn.textContent = state.twinPaused ? 'Resume Animation' : 'Pause Animation';
  });

  // ================= Telemetry Update =================
  function handleInferenceTelemetry(data, sourceLabel) {
    if (!data || typeof data !== 'object') return;

    if (data.status === 'READY') {
      state.hardwareMeta.modelBytes = data.model_bytes ?? state.hardwareMeta.modelBytes;
      state.hardwareMeta.arenaBytes = data.arena_bytes ?? state.hardwareMeta.arenaBytes;
      state.hardwareMeta.arenaAlloc = data.arena_alloc ?? state.hardwareMeta.arenaAlloc;
      telArena.firstChild.textContent = `${Number(state.hardwareMeta.arenaBytes).toLocaleString()} `;
      telArenaSub.textContent =
        `Alloc: ${Number(state.hardwareMeta.arenaAlloc).toLocaleString()} B • Model: ${Number(state.hardwareMeta.modelBytes).toLocaleString()} B`;
      if (readyPromiseResolve) {
        readyPromiseResolve(data);
        readyPromiseResolve = null;
      }
      return;
    }

    if (data.status === 'RESET_OK') {
      state.alertLevel = 0;
      return;
    }

    if (data.error) {
      showNotice(`ESP32 firmware reported error: ${data.error}`);
      return;
    }

    if (typeof data.pred !== 'number' || !Array.isArray(data.probs)) {
      return;
    }

    state.hasTelemetry = true;
    state.lastPredClass = data.pred;
    state.lastConfidence = Number(data.conf ?? 0);
    state.lastProbs = data.probs.slice(0, 4);

    // Drive entire UI strictly from ESP32's debounced alert_level (0, 1, 2)
    const alertLevel = Math.max(0, Math.min(2, Number(data.alert_level ?? 0)));
    const uncertain = Boolean(data.uncertain ?? (state.lastConfidence < CONF_THRESHOLD));
    const predLabel = data.label || CLASS_LABELS[data.pred] || 'Fault';
    const confPct = (state.lastConfidence * 100).toFixed(1);
    const wearPct = Math.round(state.wearLevel * 100);
    state.alertLevel = alertLevel;

    if (alertLevel === 2) {
      // Stage 2: Critical Breakdown Imminent -> Auto-Stop
      twin.targetBeltSpeed = 0.0;
      machineBanner.className = 'machine-banner machine-banner--fault';
      machineBannerTitle.textContent = 'CRITICAL BREAKDOWN IMMINENT — AUTO-STOP ACTIVATED';
      machineBannerDetail.textContent =
        `${predLabel} (${confPct}% confidence, ${wearPct}% wear) • Conveyor halted to prevent catastrophic motor damage`;
      lineStateValue.textContent = 'AUTO-STOP';
      gpioLedValue.textContent = 'RAPID FLASH';
      twinBeltCaption.textContent = 'Halted (Critical Auto-Stop)';
      cardPrediction.className = 'telemetry-card telemetry-card--fault';

      if (state.lastAnnouncedLevel !== 2) {
        machineBannerIcon.replaceChildren(createFaultIcon());
        statusAnnouncer.textContent = `Critical breakdown imminent: ${predLabel}. Auto-stop activated.`;
        state.lastAnnouncedLevel = 2;
      }
    } else if (alertLevel === 1) {
      // Stage 1: Early Fault Warning -> Machine keeps running at ~75% caution speed
      twin.targetBeltSpeed = 0.75;
      machineBanner.className = 'machine-banner machine-banner--warning';
      machineBannerTitle.textContent = `EARLY FAULT DETECTED: ${predLabel} — SCHEDULE MAINTENANCE`;
      machineBannerDetail.textContent =
        `Confirmed incipient fault (${confPct}% confidence, ${wearPct}% wear) • Conveyor slowed to 75% caution speed`;
      lineStateValue.textContent = 'CAUTION (75%)';
      gpioLedValue.textContent = 'SLOW BLINK';
      twinBeltCaption.textContent = 'Caution (75% Speed)';
      cardPrediction.className = 'telemetry-card telemetry-card--warning';

      if (state.lastAnnouncedLevel !== 1) {
        machineBannerIcon.replaceChildren(createWarningIcon());
        statusAnnouncer.textContent = `Warning: Early fault detected, ${predLabel}. Schedule maintenance.`;
        state.lastAnnouncedLevel = 1;
      }
    } else {
      // Stage 0: Healthy -> 100% Speed
      twin.targetBeltSpeed = 1.0;
      machineBanner.className = 'machine-banner machine-banner--healthy';
      machineBannerTitle.textContent = 'HEALTHY — LINE RUNNING';
      machineBannerDetail.textContent =
        `Nominal bearing signature (${confPct}% confidence) • Conveyor production line at 100% speed`;
      lineStateValue.textContent = 'RUNNING';
      gpioLedValue.textContent = 'OFF';
      twinBeltCaption.textContent = 'Running (100% Speed)';
      cardPrediction.className = 'telemetry-card telemetry-card--healthy';

      if (state.lastAnnouncedLevel !== 0) {
        machineBannerIcon.replaceChildren(createHealthyIcon());
        statusAnnouncer.textContent = 'Status healthy: Production line running at full speed.';
        state.lastAnnouncedLevel = 0;
      }
    }

    // Source badge
    telemetrySourcePill.className = 'badge badge--live';
    telemetrySourcePill.textContent = sourceLabel;
    uncertainBadge.hidden = !uncertain;

    // Update 4 horizontal probability bars
    const probItems = document.querySelectorAll('.prob-item');
    for (let i = 0; i < 4; i++) {
      const p = Math.max(0, Math.min(1, Number(state.lastProbs[i] ?? 0)));
      const pct = (p * 100).toFixed(1);
      const valEl = document.getElementById(`prob-val-${i}`);
      const fillEl = document.getElementById(`prob-fill-${i}`);
      const roleEl = document.getElementById(`prob-role-${i}`);

      if (valEl) valEl.textContent = `${pct}%`;
      if (fillEl) fillEl.style.inlineSize = `${pct}%`;
      if (roleEl) roleEl.setAttribute('aria-valuenow', pct);
      if (probItems[i]) {
        probItems[i].classList.toggle('is-winner', i === data.pred);
      }
    }

    // Update ESP32 Hardware Telemetry Cards
    telPredState.textContent = data.label || CLASS_LABELS[data.pred] || 'Unknown';
    telPredConf.textContent = `Confidence: ${(state.lastConfidence * 100).toFixed(2)}%${uncertain ? ' (Uncertain)' : ''}`;
    telLatency.firstChild.textContent = `${Math.round(Number(data.latency_us ?? 0)).toLocaleString()} `;
    telTotalUs.firstChild.textContent = `${Math.round(Number(data.total_us ?? 0)).toLocaleString()} `;

    const arenaBytes = Number(data.arena_bytes ?? state.hardwareMeta.arenaBytes);
    state.hardwareMeta.arenaBytes = arenaBytes;
    telArena.firstChild.textContent = `${arenaBytes.toLocaleString()} `;
    telArenaSub.textContent =
      `Alloc: ${Number(state.hardwareMeta.arenaAlloc).toLocaleString()} B • Model: ${Number(state.hardwareMeta.modelBytes).toLocaleString()} B`;

    telRms.textContent = `${Number(data.rms ?? 0).toFixed(4)} g`;
    telKurtosis.textContent = Number(data.kurtosis ?? 0).toFixed(2);
  }

  // ================= Offline Demo Inference Simulation =================
  function simulateEsp32Response(samples, mode) {
    const { rms, kurtosis } = computeWindowStats(samples);
    const targetIdx = MODE_TO_CLASS_INDEX[mode] ?? 0;

    // Match ESP32 TinyML output smoothly across wearLevel 0.0 -> 1.0
    let probs;
    let bestCls;
    if (mode === 'normal' || state.wearLevel < 0.16) {
      const normalConf = mode === 'normal'
        ? 0.92 + Math.random() * 0.065
        : Math.max(0.58, 0.88 - state.wearLevel * 1.6);
      const rem = 1.0 - normalConf;
      probs = [normalConf, rem * 0.25, rem * 0.4, rem * 0.35].map((v) => Number(v.toFixed(4)));
      bestCls = 0;
    } else {
      // Progressive fault confidence rises with wearLevel (0.16 -> 1.0)
      const faultConf = Math.min(0.985, 0.56 + (state.wearLevel - 0.16) * 0.5 + Math.random() * 0.03);
      const rem = 1.0 - faultConf;
      const noise = [0.45, 0.2, 0.2, 0.15];
      noise[targetIdx] = 0;
      const noiseSum = noise.reduce((a, b) => a + b, 0) || 1;
      probs = noise.map((v, idx) =>
        idx === targetIdx ? Number(faultConf.toFixed(4)) : Number(((v / noiseSum) * rem).toFixed(4))
      );
      bestCls = targetIdx;
    }

    const bestConf = probs[bestCls];
    const uncertain = bestConf < CONF_THRESHOLD;

    // Exact parity with ESP32 on-chip temporal debouncing + hysteresis
    if (bestCls === 0 && !uncertain) {
      state.demoFaultStreak = state.demoFaultStreak >= 2 ? state.demoFaultStreak - 2 : 0;
      if (state.demoFaultStreak === 0) {
        state.demoAlertLevel = 0;
      }
    } else {
      state.demoFaultStreak += 1;
      if (state.demoFaultStreak >= CRIT_STREAK_THRESH) {
        state.demoAlertLevel = 2;
      } else if (state.demoFaultStreak >= WARN_STREAK_THRESH && state.demoAlertLevel < 1) {
        state.demoAlertLevel = 1;
      }
    }

    const latencyUs = 174 + Math.floor(Math.random() * 24);
    const totalUs = 1350 + Math.floor(Math.random() * 145);

    return {
      pred: bestCls,
      label: CLASS_LABELS[bestCls],
      conf: bestConf,
      uncertain,
      probs,
      latency_us: latencyUs,
      total_us: totalUs,
      arena_bytes: state.hardwareMeta.arenaBytes,
      rms: Number(rms.toFixed(4)),
      kurtosis: Number(kurtosis.toFixed(2)),
      fault_streak: state.demoFaultStreak,
      alert_level: state.demoAlertLevel,
    };
  }

  // ================= Streaming Loop (450 ms) =================
  async function streamSingleWindow() {
    if (!state.isSerialConnected && !state.isDemoMode) return;

    // Prevent overlapping UART writes if ESP32 is still replying
    if (state.isSerialConnected && state.awaitingSerialResponse) {
      if (performance.now() - state.serialSendTimestamp < 1500) {
        return;
      }
      state.awaitingSerialResponse = false;
    }

    let samples;
    if (state.effectiveMode === 'normal') {
      samples = getNextWindow('normal');
      if (state.wearLevel !== 0) {
        state.wearLevel = 0.0;
        updateWearMeterUI();
      }
    } else {
      // Progressive wear blending: blended[i] = (1 - wearLevel) * normal[i] + wearLevel * fault[i]
      const normalWin = getNextWindow('normal');
      const faultWin = getNextWindow(state.effectiveMode);
      const w = state.wearLevel;
      samples = new Array(512);
      for (let i = 0; i < 512; i++) {
        samples[i] = Number(((1 - w) * normalWin[i] + w * faultWin[i]).toFixed(4));
      }
      updateWearMeterUI();
      state.wearLevel = Math.min(1.0, Number((state.wearLevel + WEAR_STEP).toFixed(2)));
    }
    state.currentSamples = samples;
    state.packetCount += 1;
    packetCounterEl.textContent = String(state.packetCount);

    // Plot the 512 vibration samples being sent
    drawOscilloscope(samples);

    if (state.isSerialConnected && serialWriter) {
      try {
        state.awaitingSerialResponse = true;
        state.serialSendTimestamp = performance.now();
        const payload = `${samples.join(',')}\n`;
        await serialWriter.write(textEncoder.encode(payload));
      } catch (err) {
        state.awaitingSerialResponse = false;
        showNotice(`Serial write failed: ${err.message}`);
        await disconnectSerial();
      }
    } else if (state.isDemoMode) {
      const simData = simulateEsp32Response(samples, state.effectiveMode);
      handleInferenceTelemetry(simData, 'Offline Demo Sim');
    }
  }

  function startStreaming() {
    stopStreaming();
    // Run immediately, then every 450 ms
    void streamSingleWindow();
    state.streamIntervalId = setInterval(() => {
      void streamSingleWindow();
    }, STREAM_INTERVAL_MS);
  }

  function stopStreaming() {
    if (state.streamIntervalId !== null) {
      clearInterval(state.streamIntervalId);
      state.streamIntervalId = null;
    }
    state.awaitingSerialResponse = false;
  }

  // ================= Web Serial Connection =================
  async function readSerialLoop() {
    const decoder = new TextDecoder('utf-8');
    let lineBuffer = '';
    readLoopActive = true;

    while (serialPort && serialPort.readable && readLoopActive) {
      serialReader = serialPort.readable.getReader();
      try {
        while (readLoopActive) {
          const { value, done } = await serialReader.read();
          if (done) break;
          if (!value) continue;

          lineBuffer += decoder.decode(value, { stream: true });
          const lines = lineBuffer.split('\n');
          lineBuffer = lines.pop() ?? '';

          for (const rawLine of lines) {
            const trimmed = rawLine.replace(/\r/g, '').trim();
            if (!trimmed.startsWith('{')) continue; // Skip ESP32 ROM boot chatter
            try {
              const parsed = JSON.parse(trimmed);
              if (typeof parsed.pred === 'number') {
                state.awaitingSerialResponse = false;
                handleInferenceTelemetry(parsed, 'ESP32 Hardware');
              } else {
                handleInferenceTelemetry(parsed, 'ESP32 Hardware');
              }
            } catch {
              // Ignore malformed partial JSON lines during boot
            }
          }
        }
      } catch (err) {
        if (readLoopActive) {
          showNotice(`Serial read interrupted: ${err.message}`);
        }
      } finally {
        try {
          serialReader.releaseLock();
        } catch {
          // Ignore already-released lock
        }
        serialReader = null;
      }
    }
  }

  async function waitForReadyHandshake() {
    if (!serialWriter) return;
    const readyPromise = new Promise((resolve) => {
      readyPromiseResolve = resolve;
    });

    await serialWriter.write(textEncoder.encode('PING\n'));

    // Re-ping once after 1.2s in case opening the port triggered an ESP32 DTR/RTS reset
    const retryTimer = setTimeout(() => {
      if (serialWriter && readyPromiseResolve) {
        serialWriter.write(textEncoder.encode('PING\n')).catch(() => {});
      }
    }, 1200);

    const timeoutPromise = new Promise((resolve) => {
      setTimeout(() => resolve(null), 2800);
    });

    await Promise.race([readyPromise, timeoutPromise]);
    clearTimeout(retryTimer);
    readyPromiseResolve = null;
  }

  async function connectSerial() {
    if (!('serial' in navigator)) {
      showNotice(
        'Web Serial API is not supported in this browser. Open in Chrome/Edge over HTTPS or localhost, or enable "Demo Without ESP32".'
      );
      return;
    }

    hideNotice();
    state.isSerialConnecting = true;
    updateConnectionUI();

    try {
      serialPort = await navigator.serial.requestPort();
      await serialPort.open({ baudRate: BAUD_RATE });

      // Turn off Demo Mode if user connects physical hardware
      if (state.isDemoMode) {
        state.isDemoMode = false;
        demoToggle.checked = false;
        stopStreaming();
      }

      serialWriter = serialPort.writable.getWriter();
      void readSerialLoop();

      await waitForReadyHandshake();

      state.isSerialConnecting = false;
      state.isSerialConnected = true;
      updateConnectionUI();
      startStreaming();
    } catch (err) {
      state.isSerialConnecting = false;
      if (err && err.name === 'NotFoundError') {
        // User cancelled serial port picker
        updateConnectionUI();
        return;
      }
      showNotice(`Could not connect to ESP32: ${err.message}`);
      await disconnectSerial();
    }
  }

  async function disconnectSerial() {
    stopStreaming();
    readLoopActive = false;

    if (serialReader) {
      try {
        await serialReader.cancel();
      } catch {
        // Ignore cancel errors
      }
    }
    if (serialWriter) {
      try {
        serialWriter.releaseLock();
      } catch {
        // Ignore release errors
      }
      serialWriter = null;
    }
    if (serialPort) {
      try {
        await serialPort.close();
      } catch {
        // Ignore close errors
      }
      serialPort = null;
    }

    state.isSerialConnected = false;
    state.isSerialConnecting = false;
    updateConnectionUI();

    if (!state.isDemoMode) {
      resetToStandbyBanner();
    }
  }

  connectBtn.addEventListener('click', () => {
    if (state.isSerialConnected) {
      void disconnectSerial();
    } else {
      void connectSerial();
    }
  });

  if ('serial' in navigator) {
    navigator.serial.addEventListener('disconnect', (event) => {
      if (event.target === serialPort) {
        showNotice('ESP32 USB Serial device was disconnected.');
        void disconnectSerial();
      }
    });
  }

  // Demo Without ESP32 toggle
  demoToggle.addEventListener('change', async () => {
    hideNotice();
    if (demoToggle.checked) {
      if (state.isSerialConnected) {
        await disconnectSerial();
      }
      state.isDemoMode = true;
      updateConnectionUI();
      startStreaming();
    } else {
      state.isDemoMode = false;
      stopStreaming();
      updateConnectionUI();
      if (!state.isSerialConnected) {
        resetToStandbyBanner();
      }
    }
  });

  // ================= Live Vibration Oscilloscope Canvas =================
  function drawOscilloscope(samples) {
    const { width: w, height: h } = sizeCanvasToDisplay(scopeCanvas, scopeCtx);
    const padL = 50;
    const padR = 14;
    const padT = 14;
    const padB = 26;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const midY = padT + plotH / 2;

    scopeCtx.clearRect(0, 0, w, h);
    scopeCtx.fillStyle = '#070b12';
    scopeCtx.fillRect(0, 0, w, h);

    // Determine clean Y-axis range from sample amplitude
    let maxAbs = 0.25;
    if (samples && samples.length > 0) {
      for (let i = 0; i < samples.length; i++) {
        const av = Math.abs(samples[i]);
        if (av > maxAbs) maxAbs = av;
      }
    }
    const yLimit =
      maxAbs <= 0.35 ? 0.4 :
      maxAbs <= 0.85 ? 1.0 :
      maxAbs <= 1.8 ? 2.0 :
      maxAbs <= 3.5 ? 4.0 : 5.5;

    scopeScaleEl.textContent = `±${yLimit.toFixed(2)} g`;
    scopePeakEl.textContent = `${(samples ? maxAbs : 0).toFixed(3)} g`;

    // Grid lines
    scopeCtx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    scopeCtx.lineWidth = 1;
    scopeCtx.beginPath();
    for (let gy = 0; gy <= 4; gy++) {
      const y = padT + (plotH * gy) / 4;
      scopeCtx.moveTo(padL, y);
      scopeCtx.lineTo(w - padR, y);
    }
    for (let gx = 0; gx <= 8; gx++) {
      const x = padL + (plotW * gx) / 8;
      scopeCtx.moveTo(x, padT);
      scopeCtx.lineTo(x, padT + plotH);
    }
    scopeCtx.stroke();

    // Zero baseline
    scopeCtx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    scopeCtx.setLineDash([4, 4]);
    scopeCtx.beginPath();
    scopeCtx.moveTo(padL, midY);
    scopeCtx.lineTo(w - padR, midY);
    scopeCtx.stroke();
    scopeCtx.setLineDash([]);

    // Axis labels
    scopeCtx.fillStyle = '#7c8ca3';
    scopeCtx.font = '11px "JetBrains Mono", ui-monospace, monospace';
    scopeCtx.textAlign = 'right';
    scopeCtx.textBaseline = 'middle';
    scopeCtx.fillText(`+${yLimit.toFixed(1)}`, padL - 8, padT + 4);
    scopeCtx.fillText('0.0', padL - 8, midY);
    scopeCtx.fillText(`-${yLimit.toFixed(1)}`, padL - 8, padT + plotH - 4);

    scopeCtx.textAlign = 'center';
    scopeCtx.textBaseline = 'top';
    for (let t = 0; t <= 4; t++) {
      const sampleIdx = Math.round((512 * t) / 4);
      const x = padL + (plotW * t) / 4;
      scopeCtx.fillText(String(sampleIdx), x, padT + plotH + 6);
    }

    if (!samples || samples.length === 0) return;

    // Trace color reflects ESP32 debounced alert_level (0=green, 1=amber, 2=red)
    const traceColor = state.hasTelemetry
      ? (state.alertLevel === 2 ? '#fb7185' : state.alertLevel === 1 ? '#fbbf24' : '#4ade80')
      : '#38bdf8';

    scopeCtx.save();
    scopeCtx.beginPath();
    for (let i = 0; i < samples.length; i++) {
      const x = padL + (i / (samples.length - 1)) * plotW;
      const clamped = Math.max(-yLimit, Math.min(yLimit, samples[i]));
      const y = midY - (clamped / yLimit) * (plotH * 0.46);
      if (i === 0) scopeCtx.moveTo(x, y);
      else scopeCtx.lineTo(x, y);
    }
    scopeCtx.strokeStyle = traceColor;
    scopeCtx.lineWidth = 1.7;
    scopeCtx.shadowColor = traceColor;
    scopeCtx.shadowBlur = 7;
    scopeCtx.stroke();
    scopeCtx.restore();
  }

  // ================= Digital Twin Canvas Rendering =================
  function triggerImpact(x, y) {
    const wearScale = 0.16 + 0.84 * state.wearLevel;
    twin.shakeIntensity = Math.max(twin.shakeIntensity, wearScale);
    twin.impacts.push({ x, y, radius: 4, alpha: 0.3 + 0.7 * state.wearLevel });
    if (twin.impacts.length > 8) {
      twin.impacts.shift();
    }
  }

  function countBoundaryCrossings(prevAngle, currAngle, period) {
    return Math.floor(currAngle / period) - Math.floor(prevAngle / period);
  }

  function drawCrackMark(ctx, cx, cy, angle, size, glowAlpha) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(angle);

    // Glowing red pit aura
    const aura = ctx.createRadialGradient(0, 0, 1, 0, 0, size * 2.4);
    aura.addColorStop(0, `rgba(255, 70, 70, ${0.95 * glowAlpha})`);
    aura.addColorStop(0.5, `rgba(239, 68, 68, ${0.42 * glowAlpha})`);
    aura.addColorStop(1, 'rgba(239, 68, 68, 0)');
    ctx.fillStyle = aura;
    ctx.beginPath();
    ctx.arc(0, 0, size * 2.4, 0, Math.PI * 2);
    ctx.fill();

    // Jagged pit & fissure lines
    ctx.fillStyle = '#450a0a';
    ctx.strokeStyle = '#ff3b3b';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-size, -size * 0.3);
    ctx.lineTo(-size * 0.35, size * 0.55);
    ctx.lineTo(0, -size * 0.15);
    ctx.lineTo(size * 0.4, size * 0.65);
    ctx.lineTo(size, -size * 0.25);
    ctx.lineTo(size * 0.2, -size * 0.7);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Micro crack branches
    ctx.beginPath();
    ctx.moveTo(-size * 0.2, size * 0.2);
    ctx.lineTo(-size * 0.9, size * 0.9);
    ctx.moveTo(size * 0.25, -size * 0.2);
    ctx.lineTo(size * 0.85, -size * 0.85);
    ctx.stroke();

    ctx.restore();
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
  }

  function drawStackLightBeacon(ctx, bx, floorY, motorX, motorMidY, alertLevel, elapsed) {
    // Mounting base & stainless pole right beside the motor
    ctx.fillStyle = '#334155';
    drawRoundedRect(ctx, bx - 10, floorY - 8, 20, 8, 2);
    ctx.fill();

    // Conduit arm linking stack-light to motor housing
    ctx.strokeStyle = '#64748b';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(bx, motorMidY + 12);
    ctx.lineTo(motorX + 2, motorMidY + 12);
    ctx.stroke();

    const poleTopY = motorMidY - 56;
    ctx.fillStyle = '#94a3b8';
    ctx.fillRect(bx - 2.5, poleTopY, 5, floorY - 8 - poleTopY);

    // 3-tier stack light housing (Red top, Amber middle, Green bottom)
    const tierW = 18;
    const tierH = 14;
    const redY = poleTopY - 46;
    const amberY = poleTopY - 30;
    const greenY = poleTopY - 14;

    // Top cap
    ctx.fillStyle = '#1e293b';
    drawRoundedRect(ctx, bx - tierW / 2 - 1, redY - 6, tierW + 2, 7, 3);
    ctx.fill();

    const tiers = [
      {
        y: redY,
        active: alertLevel === 2 && (Math.sin(elapsed * 18) > 0),
        onColor: '#ef4444',
        offColor: '#450a0a',
        glow: 'rgba(239, 68, 68, 0.9)',
      },
      {
        y: amberY,
        active: alertLevel === 1 && (Math.sin(elapsed * 7.5) > -0.15),
        onColor: '#f59e0b',
        offColor: '#451a03',
        glow: 'rgba(245, 158, 11, 0.85)',
      },
      {
        y: greenY,
        active: alertLevel === 0,
        onColor: '#22c55e',
        offColor: '#052e16',
        glow: 'rgba(34, 197, 94, 0.7)',
      },
    ];

    for (const tier of tiers) {
      ctx.save();
      ctx.fillStyle = tier.active ? tier.onColor : tier.offColor;
      if (tier.active) {
        ctx.shadowColor = tier.glow;
        ctx.shadowBlur = alertLevel === 2 ? 20 : alertLevel === 1 ? 15 : 10;
      }
      drawRoundedRect(ctx, bx - tierW / 2, tier.y, tierW, tierH, 3);
      ctx.fill();
      ctx.restore();

      // Metallic collar separator
      ctx.fillStyle = '#334155';
      ctx.fillRect(bx - tierW / 2 - 1, tier.y + tierH, tierW + 2, 2);
    }

    // Pulsing concentric warning rings + floating alert badge for Stage 1 & Stage 2
    if (alertLevel === 1 || alertLevel === 2) {
      const ringCenterY = alertLevel === 2 ? redY + tierH / 2 : amberY + tierH / 2;
      const ringSpeed = alertLevel === 2 ? 2.4 : 1.25;
      const ringRgb = alertLevel === 2 ? '239, 68, 68' : '245, 158, 11';

      for (let r = 0; r < 2; r++) {
        const phase = ((elapsed * ringSpeed + r * 0.5) % 1);
        const radius = 12 + phase * 26;
        const alpha = (1 - phase) * 0.75;
        ctx.strokeStyle = `rgba(${ringRgb}, ${alpha.toFixed(3)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(bx, ringCenterY, radius, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Floating badge near motor
      const badgeText = alertLevel === 2 ? '⛔ CRITICAL HALT' : '⚠ FAULT WARNING';
      const badgeX = motorX + 56;
      const badgeY = redY - 14;
      ctx.font = '700 11px "JetBrains Mono", ui-monospace, monospace';
      const textW = ctx.measureText(badgeText).width;
      const pillW = textW + 18;
      const pillH = 22;

      ctx.fillStyle = alertLevel === 2 ? 'rgba(127, 29, 29, 0.94)' : 'rgba(120, 53, 15, 0.92)';
      drawRoundedRect(ctx, badgeX - pillW / 2, badgeY - pillH / 2, pillW, pillH, 11);
      ctx.fill();
      ctx.strokeStyle = alertLevel === 2 ? '#f87171' : '#fbbf24';
      ctx.lineWidth = 1.4;
      ctx.stroke();

      ctx.fillStyle = alertLevel === 2 ? '#fee2e2' : '#fef3c7';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeText, badgeX, badgeY);
    }
  }

  function drawFactoryScene(ctx, areaW, areaH, shakeX, shakeY, bearingCenterX, bearingCenterY, bearingOuterR) {
    const floorY = areaH * 0.8;

    // Factory floor plate
    ctx.fillStyle = '#141c29';
    ctx.fillRect(14, floorY, areaW - 22, 14);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    ctx.strokeRect(14, floorY, areaW - 22, 14);

    // Conveyor assembly (starts right of motor)
    const convX = Math.max(214, areaW * 0.44);
    const convW = Math.max(165, areaW - convX - 24);
    const convY = floorY - 52;
    const rollerR = 16;

    // Conveyor support legs
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(convX + 20, convY + 28, 12, floorY - (convY + 28));
    ctx.fillRect(convX + convW - 32, convY + 28, 12, floorY - (convY + 28));

    // Conveyor belt loop
    ctx.fillStyle = '#0f172a';
    drawRoundedRect(ctx, convX, convY, convW, rollerR * 2, rollerR);
    ctx.fill();
    ctx.strokeStyle = state.alertLevel === 2
      ? 'rgba(239, 68, 68, 0.65)'
      : state.alertLevel === 1
        ? 'rgba(245, 158, 11, 0.65)'
        : 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Moving cleats along top & bottom of conveyor belt
    const cleatSpacing = 26;
    const cleatShift = ((twin.beltOffset % cleatSpacing) + cleatSpacing) % cleatSpacing;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let cx = convX + rollerR + cleatShift; cx < convX + convW - rollerR; cx += cleatSpacing) {
      ctx.moveTo(cx, convY + 1);
      ctx.lineTo(cx, convY + 6);
      ctx.moveTo(cx, convY + rollerR * 2 - 6);
      ctx.lineTo(cx, convY + rollerR * 2 - 1);
    }
    ctx.stroke();

    // Conveyor rollers (4 rollers)
    const numRollers = 4;
    for (let i = 0; i < numRollers; i++) {
      const rx = convX + rollerR + ((convW - rollerR * 2) * i) / (numRollers - 1);
      const ry = convY + rollerR;
      const rGrad = ctx.createRadialGradient(rx - 3, ry - 3, 2, rx, ry, rollerR - 3);
      rGrad.addColorStop(0, '#94a3b8');
      rGrad.addColorStop(1, '#334155');
      ctx.fillStyle = rGrad;
      ctx.beginPath();
      ctx.arc(rx, ry, rollerR - 3, 0, Math.PI * 2);
      ctx.fill();

      // Rotating spoke on roller
      const rAngle = twin.beltOffset * 0.08;
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(rx + Math.cos(rAngle) * 8, ry + Math.sin(rAngle) * 8);
      ctx.lineTo(rx - Math.cos(rAngle) * 8, ry - Math.sin(rAngle) * 8);
      ctx.stroke();
    }

    // Moving packages/crates on the conveyor belt
    const packageSpan = convW - 44;
    const numPackages = 3;
    const pkgW = 40;
    const pkgH = 30;
    ctx.save();
    ctx.beginPath();
    ctx.rect(convX + 6, convY - pkgH - 12, convW - 12, pkgH + 14);
    ctx.clip();

    for (let p = 0; p < numPackages; p++) {
      const rawPos = (twin.beltOffset + (p * (packageSpan + pkgW)) / numPackages) % (packageSpan + pkgW);
      const px = convX + 8 + rawPos - pkgW * 0.5;
      const py = convY - pkgH - 1;

      const boxGrad = ctx.createLinearGradient(px, py, px, py + pkgH);
      boxGrad.addColorStop(0, '#d97706');
      boxGrad.addColorStop(1, '#92400e');
      ctx.fillStyle = boxGrad;
      drawRoundedRect(ctx, px, py, pkgW, pkgH, 4);
      ctx.fill();
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Crate tape & label stripe
      ctx.fillStyle = 'rgba(254, 243, 199, 0.85)';
      ctx.fillRect(px + 6, py + 7, 14, 7);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.45)';
      ctx.fillRect(px + 6, py + 19, pkgW - 12, 3);
    }
    ctx.restore();

    // Conveyor status tag above belt
    ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    let beltLabel = 'STANDBY — LINE IDLE';
    let beltColor = '#94a3b8';
    if (state.hasTelemetry) {
      if (state.alertLevel === 2) {
        beltLabel = twin.beltSpeed < 0.08 ? 'CRITICAL AUTO-STOP — LINE HALTED' : 'EMERGENCY BRAKING…';
        beltColor = '#fca5a5';
      } else if (state.alertLevel === 1) {
        beltLabel = 'CAUTION MODE — 75% SPEED';
        beltColor = '#fde68a';
      } else {
        beltLabel = 'CONVEYOR RUNNING (100%)';
        beltColor = '#86efac';
      }
    }
    ctx.fillStyle = beltColor;
    ctx.fillText(beltLabel, convX + convW / 2, convY - 46);

    // Industrial Motor Housing (affected by housing shake!)
    const motorX = Math.max(54, convX - 158);
    const motorW = 112;
    const motorH = 82;
    const motorY = floorY - motorH - 12;

    // Stack-light warning beacon mounted beside the motor
    drawStackLightBeacon(
      ctx,
      motorX - 24,
      floorY,
      motorX,
      motorY + motorH / 2,
      state.alertLevel,
      twin.elapsed
    );

    ctx.save();
    ctx.translate(shakeX, shakeY);

    // Motor mounting feet
    ctx.fillStyle = '#334155';
    ctx.fillRect(motorX + 10, motorY + motorH, 22, 12);
    ctx.fillRect(motorX + motorW - 32, motorY + motorH, 22, 12);

    // Motor main stator body
    const bodyGrad = ctx.createLinearGradient(motorX, motorY, motorX, motorY + motorH);
    bodyGrad.addColorStop(0, '#64748b');
    bodyGrad.addColorStop(0.28, '#475569');
    bodyGrad.addColorStop(0.75, '#334155');
    bodyGrad.addColorStop(1, '#1e293b');
    ctx.fillStyle = bodyGrad;
    drawRoundedRect(ctx, motorX, motorY, motorW, motorH, 10);
    ctx.fill();
    ctx.strokeStyle = state.alertLevel === 2
      ? 'rgba(248, 113, 113, 0.85)'
      : state.alertLevel === 1
        ? 'rgba(251, 191, 36, 0.7)'
        : 'rgba(148, 163, 184, 0.4)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Cooling fins on motor body
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.65)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let fy = motorY + 14; fy < motorY + motorH - 12; fy += 9) {
      ctx.moveTo(motorX + 18, fy);
      ctx.lineTo(motorX + motorW - 22, fy);
    }
    ctx.stroke();

    // Terminal junction box on top of motor
    ctx.fillStyle = '#475569';
    drawRoundedRect(ctx, motorX + 26, motorY - 16, 36, 16, 4);
    ctx.fill();

    // Drive-end bearing housing cap (right side of motor)
    const deX = motorX + motorW - 2;
    const deY = motorY + motorH / 2;
    ctx.fillStyle = '#475569';
    drawRoundedRect(ctx, deX, deY - 18, 16, 36, 4);
    ctx.fill();
    ctx.strokeStyle = state.effectiveMode !== 'normal' ? '#f87171' : '#38bdf8';
    ctx.lineWidth = 1.8;
    ctx.stroke();

    // Rotating drive shaft + coupling to conveyor drive roller
    const shaftY = deY;
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(deX + 16, shaftY - 6, 22, 12);

    // Spinning shaft stripe
    const stripePhase = ((twin.shaftAngle % (Math.PI * 2)) / (Math.PI * 2)) * 12;
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(deX + 20, shaftY - 6 + stripePhase * 0.7, 14, 3);

    // Drive belt connecting motor shaft to conveyor input pulley
    const pulleyX = convX + rollerR;
    const pulleyY = convY + rollerR;
    ctx.strokeStyle = twin.beltSpeed < 0.15 ? 'rgba(239, 68, 68, 0.6)' : '#94a3b8';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(deX + 34, shaftY - 5);
    ctx.lineTo(pulleyX, pulleyY - 8);
    ctx.moveTo(deX + 34, shaftY + 5);
    ctx.lineTo(pulleyX, pulleyY + 8);
    ctx.stroke();

    // Motor label
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '700 11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('3-PH MOTOR', motorX + motorW / 2, motorY + motorH + 26);

    ctx.restore();

    // Callout dashed lines from motor drive-end bearing to zoomed-in bearing cross-section
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(deX + 8 + shakeX, deY - 18 + shakeY);
    ctx.lineTo(bearingCenterX - bearingOuterR * 0.45, bearingCenterY - bearingOuterR * 0.88);
    ctx.moveTo(deX + 8 + shakeX, deY + 18 + shakeY);
    ctx.lineTo(bearingCenterX - bearingOuterR * 0.45, bearingCenterY + bearingOuterR * 0.88);
    ctx.stroke();
    ctx.restore();
  }

  function drawBearingCrossSection(ctx, cx, cy, outerR) {
    const outerRaceInnerR = outerR * 0.79;
    const innerRaceOuterR = outerR * 0.45;
    const innerRaceInnerR = outerR * 0.25;
    const pitchR = (outerRaceInnerR + innerRaceOuterR) / 2;
    const ballR = (outerRaceInnerR - innerRaceOuterR) * 0.46;

    // Cutaway backdrop glow
    const bgGlow = ctx.createRadialGradient(cx, cy, innerRaceInnerR, cx, cy, outerR * 1.15);
    bgGlow.addColorStop(0, 'rgba(30, 41, 59, 0.45)');
    bgGlow.addColorStop(1, 'rgba(7, 11, 18, 0)');
    ctx.fillStyle = bgGlow;
    ctx.beginPath();
    ctx.arc(cx, cy, outerR * 1.15, 0, Math.PI * 2);
    ctx.fill();

    // 1. Stationary Outer Race
    const outerGrad = ctx.createRadialGradient(cx, cy, outerRaceInnerR, cx, cy, outerR);
    outerGrad.addColorStop(0, '#334155');
    outerGrad.addColorStop(0.5, '#64748b');
    outerGrad.addColorStop(1, '#1e293b');
    ctx.fillStyle = outerGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, outerR, 0, Math.PI * 2);
    ctx.arc(cx, cy, outerRaceInnerR, 0, Math.PI * 2, true);
    ctx.fill('evenodd');

    ctx.strokeStyle = 'rgba(203, 213, 225, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, outerR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, outerRaceInnerR, 0, Math.PI * 2);
    ctx.stroke();

    // Raceway cavity background
    ctx.fillStyle = '#070b12';
    ctx.beginPath();
    ctx.arc(cx, cy, outerRaceInnerR - 0.5, 0, Math.PI * 2);
    ctx.arc(cx, cy, innerRaceOuterR + 0.5, 0, Math.PI * 2, true);
    ctx.fill('evenodd');

    // Bronze retainer cage ring
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.45)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(cx, cy, pitchR, 0, Math.PI * 2);
    ctx.stroke();

    // 2. Spinning Inner Race & Shaft
    const innerGrad = ctx.createRadialGradient(cx, cy, innerRaceInnerR, cx, cy, innerRaceOuterR);
    innerGrad.addColorStop(0, '#475569');
    innerGrad.addColorStop(0.65, '#94a3b8');
    innerGrad.addColorStop(1, '#334155');
    ctx.fillStyle = innerGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, innerRaceOuterR, 0, Math.PI * 2);
    ctx.arc(cx, cy, innerRaceInnerR, 0, Math.PI * 2, true);
    ctx.fill('evenodd');

    ctx.strokeStyle = 'rgba(226, 232, 240, 0.45)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(cx, cy, innerRaceOuterR, 0, Math.PI * 2);
    ctx.stroke();

    // Central shaft with rotating keyway notch
    const shaftGrad = ctx.createRadialGradient(cx - 4, cy - 4, 2, cx, cy, innerRaceInnerR);
    shaftGrad.addColorStop(0, '#cbd5e1');
    shaftGrad.addColorStop(1, '#475569');
    ctx.fillStyle = shaftGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, innerRaceInnerR, 0, Math.PI * 2);
    ctx.fill();

    // Rotating rotor markers on inner race & shaft
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(twin.shaftAngle);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(innerRaceInnerR - 6, -3, 7, 6);
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.65)';
    ctx.lineWidth = 2;
    for (let m = 0; m < 4; m++) {
      const ma = (m * Math.PI) / 2;
      ctx.beginPath();
      ctx.moveTo(Math.cos(ma) * (innerRaceInnerR + 3), Math.sin(ma) * (innerRaceInnerR + 3));
      ctx.lineTo(Math.cos(ma) * (innerRaceOuterR - 4), Math.sin(ma) * (innerRaceOuterR - 4));
      ctx.stroke();
    }
    ctx.restore();

    // 3. 8 Rolling Steel Balls & Proportional Crack Growth
    const pulse = 0.78 + 0.22 * Math.sin(twin.elapsed * 9);
    const wearFactor = state.effectiveMode === 'normal' ? 0 : (0.18 + 0.82 * state.wearLevel);
    const crackGlow = wearFactor * pulse;

    for (let i = 0; i < NUM_BALLS; i++) {
      const orbitAngle = twin.cageAngle + (i * Math.PI * 2) / NUM_BALLS;
      const bx = cx + Math.cos(orbitAngle) * pitchR;
      const by = cy + Math.sin(orbitAngle) * pitchR;

      const ballGrad = ctx.createRadialGradient(
        bx - ballR * 0.35,
        by - ballR * 0.35,
        ballR * 0.12,
        bx,
        by,
        ballR
      );
      ballGrad.addColorStop(0, '#f8fafc');
      ballGrad.addColorStop(0.45, '#94a3b8');
      ballGrad.addColorStop(1, '#1e293b');

      ctx.fillStyle = ballGrad;
      ctx.beginPath();
      ctx.arc(bx, by, ballR, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = (state.effectiveMode === 'ball' && i === 0)
        ? `rgba(248, 113, 113, ${(0.35 + 0.55 * state.wearLevel).toFixed(2)})`
        : 'rgba(226, 232, 240, 0.35)';
      ctx.lineWidth = (state.effectiveMode === 'ball' && i === 0) ? 1.8 : 1;
      ctx.stroke();

      // Subtle rotation dot on each ball so spin is visually readable
      const spinA = twin.ballSpinAngle + i * 0.8;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.55)';
      ctx.beginPath();
      ctx.arc(bx + Math.cos(spinA) * (ballR * 0.48), by + Math.sin(spinA) * (ballR * 0.48), 2.1, 0, Math.PI * 2);
      ctx.fill();

      // Ball Fault crack on Ball #0 scaled smoothly by wearLevel
      if (state.effectiveMode === 'ball' && i === 0) {
        const crackX = bx + Math.cos(twin.ballSpinAngle) * (ballR * 0.68);
        const crackY = by + Math.sin(twin.ballSpinAngle) * (ballR * 0.68);
        drawCrackMark(ctx, crackX, crackY, twin.ballSpinAngle, 6.2 * wearFactor, crackGlow);
      }
    }

    // 4. Inner Race Crack or Outer Race Crack scaled smoothly by wearLevel
    if (state.effectiveMode === 'inner') {
      const ix = cx + Math.cos(twin.shaftAngle) * innerRaceOuterR;
      const iy = cy + Math.sin(twin.shaftAngle) * innerRaceOuterR;
      drawCrackMark(ctx, ix, iy, twin.shaftAngle, 8.2 * wearFactor, crackGlow);
    } else if (state.effectiveMode === 'outer') {
      const outerCrackAngle = Math.PI * 0.5;
      const ox = cx + Math.cos(outerCrackAngle) * outerRaceInnerR;
      const oy = cy + Math.sin(outerCrackAngle) * outerRaceInnerR;
      drawCrackMark(ctx, ox, oy, outerCrackAngle, 8.8 * wearFactor, crackGlow);
    }

    // 5. Impact Shockwaves
    for (const imp of twin.impacts) {
      ctx.strokeStyle = `rgba(255, 75, 75, ${imp.alpha})`;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(imp.x, imp.y, imp.radius, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Labels around bearing cutaway
    ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#94a3b8';
    ctx.fillText('BEARING CROSS-SECTION (8 BALLS)', cx, cy - outerR - 14);
    ctx.fillStyle = state.effectiveMode === 'outer' ? '#fca5a5' : '#7c8ca3';
    ctx.fillText('OUTER RACE (FIXED)', cx, cy + outerR + 18);
  }

  function renderTwinFrame(nowMs) {
    const dt = twin.lastFrameMs ? Math.min(0.05, (nowMs - twin.lastFrameMs) / 1000) : 0.016;
    twin.lastFrameMs = nowMs;

    const { width: w, height: h } = sizeCanvasToDisplay(twinCanvas, twinCtx);
    twinCtx.clearRect(0, 0, w, h);

    // Background engineering grid
    twinCtx.fillStyle = '#070b12';
    twinCtx.fillRect(0, 0, w, h);
    twinCtx.strokeStyle = 'rgba(148, 163, 184, 0.06)';
    twinCtx.lineWidth = 1;
    twinCtx.beginPath();
    for (let x = 0; x < w; x += 28) {
      twinCtx.moveTo(x, 0);
      twinCtx.lineTo(x, h);
    }
    for (let y = 0; y < h; y += 28) {
      twinCtx.moveTo(0, y);
      twinCtx.lineTo(w, y);
    }
    twinCtx.stroke();

    // Update kinematics if not paused
    const bearingCenterX = w * 0.78;
    const bearingCenterY = h * 0.52;
    const bearingOuterR = Math.min(h * 0.36, w * 0.18, 128);
    const outerRaceInnerR = bearingOuterR * 0.79;
    const innerRaceOuterR = bearingOuterR * 0.45;
    const pitchR = (outerRaceInnerR + innerRaceOuterR) / 2;

    if (!state.twinPaused) {
      const motionScale = prefersReducedMotion ? 0.45 : 1.0;
      const shaftSpeed = 3.2 * motionScale;
      const cageSpeed = 1.22 * motionScale;
      const ballSpinSpeed = 4.2 * motionScale;

      const prevShaft = twin.shaftAngle;
      const prevCage = twin.cageAngle;
      const prevSpin = twin.ballSpinAngle;

      twin.elapsed += dt;
      twin.shaftAngle += shaftSpeed * dt;
      twin.cageAngle += cageSpeed * dt;
      twin.ballSpinAngle += ballSpinSpeed * dt;

      // Smooth conveyor belt acceleration/deceleration
      twin.beltSpeed += (twin.targetBeltSpeed - twin.beltSpeed) * (1 - Math.exp(-dt * 4.5));
      if (twin.beltSpeed < 0.004 && twin.targetBeltSpeed === 0) {
        twin.beltSpeed = 0;
      }
      twin.beltOffset += twin.beltSpeed * 92 * dt * motionScale;

      // Check ball-crack pass events for motor housing shake
      const ballStep = (Math.PI * 2) / NUM_BALLS;
      if (state.effectiveMode === 'outer') {
        const outerCrackAngle = Math.PI * 0.5;
        const crossings = countBoundaryCrossings(
          prevCage - outerCrackAngle,
          twin.cageAngle - outerCrackAngle,
          ballStep
        );
        if (crossings > 0) {
          triggerImpact(
            bearingCenterX + Math.cos(outerCrackAngle) * outerRaceInnerR,
            bearingCenterY + Math.sin(outerCrackAngle) * outerRaceInnerR
          );
        }
      } else if (state.effectiveMode === 'inner') {
        const prevRel = prevShaft - prevCage;
        const currRel = twin.shaftAngle - twin.cageAngle;
        const crossings = countBoundaryCrossings(prevRel, currRel, ballStep);
        if (crossings > 0) {
          triggerImpact(
            bearingCenterX + Math.cos(twin.shaftAngle) * innerRaceOuterR,
            bearingCenterY + Math.sin(twin.shaftAngle) * innerRaceOuterR
          );
        }
      } else if (state.effectiveMode === 'ball') {
        // Ball #0 crack contacts outer race (diff=0) and inner race (diff=PI)
        const prevDiff = prevSpin - prevCage;
        const currDiff = twin.ballSpinAngle - twin.cageAngle;
        const crossings = countBoundaryCrossings(prevDiff, currDiff, Math.PI);
        if (crossings > 0) {
          const b0x = bearingCenterX + Math.cos(twin.cageAngle) * pitchR;
          const b0y = bearingCenterY + Math.sin(twin.cageAngle) * pitchR;
          triggerImpact(b0x, b0y);
        }
      }

      // Decay housing shake & expand shockwave rings
      twin.shakeIntensity *= Math.exp(-dt * 14);
      if (twin.shakeIntensity < 0.01) twin.shakeIntensity = 0;

      for (let i = twin.impacts.length - 1; i >= 0; i--) {
        const imp = twin.impacts[i];
        imp.radius += dt * 78;
        imp.alpha -= dt * 2.6;
        if (imp.alpha <= 0) {
          twin.impacts.splice(i, 1);
        }
      }
    }

    // Compute motor housing shake offset
    const shakeScale = prefersReducedMotion ? 1.5 : 8.0;
    const shakeX = twin.shakeIntensity > 0
      ? Math.sin(twin.elapsed * 94) * shakeScale * twin.shakeIntensity
      : 0;
    const shakeY = twin.shakeIntensity > 0
      ? Math.cos(twin.elapsed * 126) * (shakeScale * 0.65) * twin.shakeIntensity
      : 0;

    // Divider line between factory view and zoomed-in bearing cross-section
    const factoryAreaW = w * 0.58;
    twinCtx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    twinCtx.lineWidth = 1;
    twinCtx.beginPath();
    twinCtx.moveTo(factoryAreaW, 18);
    twinCtx.lineTo(factoryAreaW, h - 18);
    twinCtx.stroke();

    drawFactoryScene(
      twinCtx,
      factoryAreaW,
      h,
      shakeX,
      shakeY,
      bearingCenterX,
      bearingCenterY,
      bearingOuterR
    );
    drawBearingCrossSection(twinCtx, bearingCenterX, bearingCenterY, bearingOuterR);

    requestAnimationFrame(renderTwinFrame);
  }

  // ================= Initialization =================
  const resizeObserver = new ResizeObserver(() => {
    drawOscilloscope(state.currentSamples || peekNextWindow(state.effectiveMode));
  });
  resizeObserver.observe(scopeCanvas);

  // Initial standby setup
  updateConnectionUI();
  resetToStandbyBanner();
  selectControlMode('normal');
  requestAnimationFrame(renderTwinFrame);
})();
