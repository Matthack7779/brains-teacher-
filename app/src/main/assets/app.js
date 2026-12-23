/* ==========================================================================
   Pocket Trainer Studio — Complete On-Device TensorFlow.js Studio Engine
   Zero cloud servers, zero logins, zero API keys. Strict tf.tidy() safety.
   ========================================================================== */

(() => {
  'use strict';

  // ---------- Constants & Palette ----------
  const CLASS_COLORS = [
    '#10B981', '#38BDF8', '#F59E0B', '#A78BFA',
    '#F43F5E', '#2DD4BF', '#FB923C', '#60A5FA',
  ];

  const AUDIO_TARGET_SR = 44100;
  const AUDIO_FFT_SIZE = 2048;
  const AUDIO_NUM_FRAMES = 43;
  const AUDIO_FREQ_BINS = 232;
  const AUDIO_FALLBACK_DIM = 256;
  const MAX_VIDEO_FRAMES = 60;
  const MAX_AUDIO_FILE_CHUNKS = 60;

  const IDB_NAME = 'PocketTrainerStudioDB';
  const IDB_VERSION = 1;
  const IDB_STORE = 'models';

  // ---------- Application State ----------
  const state = {
    mode: 'image', // 'image' | 'audio'
    activeTab: 'tabCollect',
    trainingMethod: 'linear', // 'knn' | 'linear' | 'mlp' | 'augmented' | 'evolution'
    keepAwake: false,

    // Feature extractors
    tfReady: false,
    mobilenetModel: null,
    mobilenetLoading: false,
    speechRecognizer: null,
    audioFeatureExtractor: null,
    audioBackboneLoading: false,
    audioBackboneMode: 'pending', // 'speech_commands' | 'spectral_fft'

    // Per-mode datasets so switching modes preserves collected samples
    datasets: {
      image: [
        createClassObj('Class 1', 0),
        createClassObj('Class 2', 1),
      ],
      audio: [
        createClassObj('Background Noise', 0),
        createClassObj('Class 1', 1),
        createClassObj('Class 2', 2),
      ],
    },

    // Capture state
    captureClassId: null,
    collectFacingMode: 'environment',
    collectStream: null,
    burstTimer: null,
    burstCount: 0,

    // Audio capture state
    audioCtx: null,
    micStream: null,
    micSource: null,
    micAnalyser: null,
    micProcessor: null,
    micRingBuffer: new Float32Array(AUDIO_TARGET_SR * 2),
    micRingWritePos: 0,
    micSampleRate: AUDIO_TARGET_SR,
    micWaveRaf: null,
    isRecordingClip: false,
    holdAudioActive: false,

    // Video extraction modal state
    pendingVideoFile: null,
    pendingVideoClassId: null,
    pendingVideoUrl: null,
    pendingVideoDuration: 0,
    isExtractingVideo: false,

    // Standard training state
    isTraining: false,
    stopTrainRequested: false,
    epochHistory: [],

    // Evolution Mode state
    evo: {
      running: false,
      paused: false,
      stopRequested: false,
      generation: 0,
      championModel: null,
      championFitness: -Infinity,
      championDna: null,
      championMetrics: null,
      championParams: 0,
      championLabels: [],
      championMode: 'image',
      fitnessHistory: [], // { gen, challengerFitness, championFitness, promoted }
      logs: [],
    },

    // Active trained/loaded model per mode
    activeModels: {
      image: null, // { type: 'layers'|'knn', model, knn, labels, featureDim, method, metrics, dna, name, mode }
      audio: null,
    },

    // Live Test View state
    testFacingMode: 'environment',
    testRunning: false,
    testStream: null,
    testRaf: null,
    testAudioTimer: null,
    testInferring: false,
    lastTestFrameTs: 0,
  };

  let nextClassUid = 100;
  let nextSampleUid = 1000;
  let toastTimer = null;

  function createClassObj(name, colorIndex) {
    return {
      id: `cls_${nextClassUid++}`,
      name,
      color: CLASS_COLORS[colorIndex % CLASS_COLORS.length],
      samples: [],
      // Image sample: { id, thumbUrl, augSourceUrl, embedding: Float32Array }
      // Audio sample: { id, thumbUrl, spectrogram: Float32Array(43*232), embedding: Float32Array }
    };
  }

  // ---------- DOM Shortcuts ----------
  const $ = (id) => document.getElementById(id);

  const dom = {};
  function cacheDom() {
    const ids = [
      'backendBadge', 'tensorCountBadge', 'keepAwakeBtn', 'keepAwakeLabel',
      'modeImageBtn', 'modeAudioBtn', 'toastBanner',
      'backboneStatusCard', 'backboneSpinner', 'backboneStatusTitle', 'backboneStatusSub', 'retryBackboneBtn',
      'captureDock', 'captureDockTitle', 'closeCaptureDockBtn',
      'cameraCaptureArea', 'collectVideo', 'burstOverlay', 'burstCountLabel',
      'flipCollectCamBtn', 'singleSnapBtn', 'holdBurstBtn',
      'audioCaptureArea', 'collectWaveCanvas', 'collectVolumeFill', 'collectRecordTimer',
      'recordOneSecBtn', 'holdRecordAudioBtn',
      'datasetSummaryText', 'addClassBtn', 'classList', 'goToTrainBtn',
      'methodSelectorGrid', 'mlpOptionsCard', 'mlpUnitsSelect', 'mlpActivationSelect',
      'mlpDropoutInput', 'mlpDropoutVal', 'augStrengthField', 'augFactorSelect',
      'trainingParamsAccordion', 'paramsCompactSummary',
      'epochsRange', 'epochsVal', 'stepsPerEpochInput', 'batchSizeSelect',
      'learningRateSelect', 'optimizerSelect', 'valSplitRange', 'valSplitVal',
      'earlyStopToggle', 'earlyStopPatienceInput',
      'standardTrainControls', 'startTrainBtn', 'stopTrainBtn',
      'trainStatusText', 'trainMetricSummary', 'trainProgressBar',
      'evolutionDashboard', 'evoStateBadge', 'evoStartBtn', 'evoPauseBtn', 'evoStopBtn',
      'evoMaxGenInput', 'evoGenVal', 'evoChampFitnessVal', 'evoChampAccVal',
      'evoChallengerStatus', 'evoDnaChips', 'fitnessChartCanvas', 'clearEvoLogBtn', 'evoLogList',
      'lossAccChartCanvas', 'epochStatsStrip',
      'activeModelSubtitle', 'testPauseResumeBtn',
      'liveImageTestStage', 'testVideo', 'testPausedOverlay', 'flipTestCamBtn',
      'inferenceFpsBadge', 'testSingleImageBtn',
      'liveAudioTestStage', 'testWaveCanvas', 'testVolumeFill', 'audioInferenceBadge',
      'testSingleAudioBtn', 'predictionBarsContainer',
      'saveModelNameInput', 'saveCurrentModelBtn', 'exportJsonBtn', 'exportZipBtn',
      'importModelBtn', 'savedModelsList',
      'videoExtractModal', 'closeVideoModalBtn', 'videoFileInfo', 'videoFpsRange',
      'videoFpsVal', 'videoEstFramesText', 'videoProgressWrap', 'videoProgressLabel',
      'videoProgressPct', 'videoProgressFill', 'cancelVideoExtractBtn', 'confirmVideoExtractBtn',
      'hiddenVideoExtractor', 'hiddenImageInput', 'hiddenVideoInput', 'hiddenAudioInput',
      'hiddenTestImageInput', 'hiddenTestAudioInput', 'hiddenImportModelInput',
    ];
    ids.forEach((id) => { dom[id] = $(id); });
  }

  // ---------- Toast & Utility Helpers ----------
  function showToast(message, type = 'info', durationMs = 2800) {
    if (!dom.toastBanner) return;
    dom.toastBanner.textContent = message;
    dom.toastBanner.className = 'toast-banner';
    if (type === 'error') dom.toastBanner.classList.add('toast-error');
    if (type === 'warn') dom.toastBanner.classList.add('toast-warn');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      dom.toastBanner.classList.add('hidden');
    }, durationMs);
  }

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function updateTensorBadge() {
    if (!window.tf || !dom.tensorCountBadge) return;
    try {
      const mem = tf.memory();
      dom.tensorCountBadge.textContent = `${mem.numTensors} tensors`;
    } catch (_) {
      // Ignore if tf not yet ready
    }
  }

  // ---------- Android Bridge Integration ----------
  function setKeepScreenAwake(enabled, silent = false) {
    state.keepAwake = Boolean(enabled);
    if (window.PocketTrainerBridge && typeof window.PocketTrainerBridge.setKeepScreenOn === 'function') {
      try {
        window.PocketTrainerBridge.setKeepScreenOn(state.keepAwake);
      } catch (e) {
        console.warn('Bridge setKeepScreenOn error', e);
      }
    }
    dom.keepAwakeBtn.classList.toggle('active', state.keepAwake);
    dom.keepAwakeBtn.setAttribute('aria-pressed', String(state.keepAwake));
    dom.keepAwakeLabel.textContent = state.keepAwake ? 'Awake ON' : 'Awake';
    if (!silent) {
      showToast(state.keepAwake ? 'Screen will stay awake during training' : 'Screen sleep restored');
    }
  }

  window.__onAndroidPermissionUpdate = (cameraOk, audioOk) => {
    if (cameraOk || audioOk) {
      showToast(`Permissions updated — Camera: ${cameraOk ? 'ON' : 'OFF'}, Mic: ${audioOk ? 'ON' : 'OFF'}`);
    }
  };

  window.__onAndroidExportResult = (success, message) => {
    showToast(message || (success ? 'Exported!' : 'Export cancelled'), success ? 'info' : 'warn');
  };

  window.__handleAndroidBack = () => {
    if (!dom.videoExtractModal.classList.contains('hidden')) {
      closeVideoModal();
      return true;
    }
    if (state.captureClassId) {
      closeCaptureDock();
      return true;
    }
    if (state.activeTab !== 'tabCollect') {
      switchTab('tabCollect');
      return true;
    }
    return false;
  };

  // ---------- TensorFlow.js & Backbone Loaders ----------
  async function initTfEngine() {
    if (!window.tf) {
      dom.backendBadge.textContent = 'TF.js offline';
      dom.backendBadge.className = 'telemetry-pill pill-loading';
      setBackboneBanner('error', 'TensorFlow.js script unavailable', 'Ensure internet access once so WebView caches TF.js scripts.');
      return;
    }

    try {
      await tf.setBackend('webgl');
      await tf.ready();
    } catch (_) {
      await tf.setBackend('cpu');
      await tf.ready();
    }

    state.tfReady = true;
    const backend = (tf.getBackend() || 'cpu').toUpperCase();
    dom.backendBadge.textContent = `TF.js ${backend}`;
    dom.backendBadge.className = 'telemetry-pill pill-ready';
    updateTensorBadge();

    setInterval(updateTensorBadge, 1200);
    await ensureBackboneForCurrentMode();
  }

  function setBackboneBanner(status, title, subtitle) {
    dom.backboneStatusCard.classList.remove('ready', 'error');
    dom.backboneSpinner.classList.remove('done');
    dom.retryBackboneBtn.classList.add('hidden');

    if (status === 'ready') {
      dom.backboneStatusCard.classList.add('ready');
      dom.backboneSpinner.classList.add('done');
    } else if (status === 'error') {
      dom.backboneStatusCard.classList.add('error');
      dom.retryBackboneBtn.classList.remove('hidden');
    }

    dom.backboneStatusTitle.textContent = title;
    dom.backboneStatusSub.textContent = subtitle;
  }

  async function ensureBackboneForCurrentMode() {
    if (!state.tfReady) return;
    if (state.mode === 'image') {
      await loadMobileNetBackbone();
    } else {
      await loadAudioBackbone();
    }
  }

  async function loadMobileNetBackbone() {
    if (state.mobilenetModel) {
      setBackboneBanner('ready', 'MobileNetV2 Ready (On-Device)', 'Cached embeddings enabled — zero cloud uploads.');
      return true;
    }
    if (state.mobilenetLoading) return false;
    state.mobilenetLoading = true;
    setBackboneBanner('loading', 'Loading MobileNetV2 Feature Extractor…', 'Preparing WebGL vision embeddings (~14 MB first load, then cached).');

    try {
      if (!window.mobilenet) {
        throw new Error('MobileNet library not loaded');
      }
      state.mobilenetModel = await mobilenet.load({ version: 2, alpha: 1.0 });
      // Warm up WebGL shaders inside tf.tidy
      tf.tidy(() => {
        const dummy = tf.zeros([224, 224, 3]);
        state.mobilenetModel.infer(dummy, true);
      });
      setBackboneBanner('ready', 'MobileNetV2 Ready (On-Device)', 'Vision feature embeddings cached in memory for instant training.');
      updateTensorBadge();
      return true;
    } catch (err) {
      console.error('MobileNet load failed:', err);
      setBackboneBanner('error', 'MobileNetV2 Load Failed', 'Check connection on first launch and tap Retry.');
      return false;
    } finally {
      state.mobilenetLoading = false;
    }
  }

  async function loadAudioBackbone() {
    if (state.audioBackboneMode !== 'pending') {
      const label = state.audioBackboneMode === 'speech_commands'
        ? 'SpeechCommands BROWSER_FFT Ready'
        : 'On-Device Spectral FFT Ready';
      setBackboneBanner('ready', label, '1-second spectrogram tensors ready for all training & evolution modes.');
      return true;
    }
    if (state.audioBackboneLoading) return false;
    state.audioBackboneLoading = true;
    setBackboneBanner('loading', 'Loading SpeechCommands BROWSER_FFT…', 'Setting up spectrogram extractor & transfer backbone.');

    try {
      if (window.speechCommands) {
        const recognizer = speechCommands.create('BROWSER_FFT');
        await recognizer.ensureModelLoaded();
        state.speechRecognizer = recognizer;

        // Try to build reusable penultimate feature extractor from speech-commands base model
        if (recognizer.model && recognizer.model.layers && recognizer.model.layers.length >= 2) {
          const penult = recognizer.model.layers[recognizer.model.layers.length - 2];
          const extractor = tf.model({
            inputs: recognizer.model.inputs,
            outputs: penult.output,
          });
          // Verify shape cleanly
          const shapeOk = tf.tidy(() => {
            const testIn = tf.zeros([1, AUDIO_NUM_FRAMES, AUDIO_FREQ_BINS, 1]);
            const out = extractor.predict(testIn);
            return out && out.size > 0;
          });
          if (shapeOk) {
            state.audioFeatureExtractor = extractor;
            state.audioBackboneMode = 'speech_commands';
            setBackboneBanner('ready', 'SpeechCommands BROWSER_FFT Ready', 'Transfer conv backbone + custom tf.sequential() heads active.');
            updateTensorBadge();
            return true;
          }
        }
      }
      // Graceful offline fallback: pure Web Audio 43x232 spectrogram + pooled spectral vector
      state.audioBackboneMode = 'spectral_fft';
      setBackboneBanner('ready', 'On-Device Spectral FFT Ready', '43×232 spectrogram tensor pipeline active offline.');
      return true;
    } catch (err) {
      console.warn('SpeechCommands remote weights unavailable; using local 43x232 FFT pipeline:', err);
      state.audioBackboneMode = 'spectral_fft';
      setBackboneBanner('ready', 'On-Device Spectral FFT Ready', 'Offline 43×232 spectrogram tensor pipeline active.');
      return true;
    } finally {
      state.audioBackboneLoading = false;
    }
  }

  // ---------- Pure-JS Radix-2 FFT & 43x232 Spectrogram Pipeline ----------
  const HANN_WINDOW = (() => {
    const w = new Float32Array(AUDIO_FFT_SIZE);
    for (let i = 0; i < AUDIO_FFT_SIZE; i++) {
      w[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (AUDIO_FFT_SIZE - 1)));
    }
    return w;
  })();

  function fftRadix2(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        const tr = re[i]; re[i] = re[j]; re[j] = tr;
        const ti = im[i]; im[i] = im[j]; im[j] = ti;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len;
      const wlenRe = Math.cos(ang);
      const wlenIm = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let wRe = 1;
        let wIm = 0;
        const half = len >> 1;
        for (let j = 0; j < half; j++) {
          const uRe = re[i + j];
          const uIm = im[i + j];
          const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
          const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + half] = uRe - vRe;
          im[i + j + half] = uIm - vIm;
          const nextWRe = wRe * wlenRe - wIm * wlenIm;
          wIm = wRe * wlenIm + wIm * wlenRe;
          wRe = nextWRe;
        }
      }
    }
  }

  function resampleLinear(pcm, fromRate, toRate) {
    if (fromRate === toRate) return pcm;
    const ratio = fromRate / toRate;
    const outLen = Math.max(1, Math.round(pcm.length / ratio));
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = pcm[idx] || 0;
      const s1 = pcm[Math.min(idx + 1, pcm.length - 1)] || 0;
      out[i] = s0 + (s1 - s0) * frac;
    }
    return out;
  }

  function computeSpectrogramFromPcm(pcmRaw, sampleRate = AUDIO_TARGET_SR) {
    const resampled = resampleLinear(pcmRaw, sampleRate, AUDIO_TARGET_SR);
    const targetLen = AUDIO_TARGET_SR; // 1.0 second
    const clip = new Float32Array(targetLen);
    clip.set(resampled.subarray(0, Math.min(resampled.length, targetLen)));

    const spec = new Float32Array(AUDIO_NUM_FRAMES * AUDIO_FREQ_BINS);
    const hop = Math.floor((targetLen - AUDIO_FFT_SIZE) / (AUDIO_NUM_FRAMES - 1));
    const re = new Float32Array(AUDIO_FFT_SIZE);
    const im = new Float32Array(AUDIO_FFT_SIZE);

    let sum = 0;
    let sumSq = 0;
    const totalBins = AUDIO_NUM_FRAMES * AUDIO_FREQ_BINS;

    for (let f = 0; f < AUDIO_NUM_FRAMES; f++) {
      const offset = f * hop;
      for (let i = 0; i < AUDIO_FFT_SIZE; i++) {
        re[i] = (clip[offset + i] || 0) * HANN_WINDOW[i];
        im[i] = 0;
      }
      fftRadix2(re, im);

      const base = f * AUDIO_FREQ_BINS;
      for (let b = 0; b < AUDIO_FREQ_BINS; b++) {
        const mag = Math.sqrt(re[b] * re[b] + im[b] * im[b]) / AUDIO_FFT_SIZE;
        const db = 20 * Math.log10(mag + 1e-6);
        spec[base + b] = db;
        sum += db;
        sumSq += db * db;
      }
    }

    const mean = sum / totalBins;
    const variance = Math.max(0, sumSq / totalBins - mean * mean);
    const std = Math.sqrt(variance) + 1e-6;
    for (let i = 0; i < totalBins; i++) {
      spec[i] = (spec[i] - mean) / std;
    }
    return spec;
  }

  function poolSpectrogramToVector(spec43x232) {
    // 8 time bands x 32 frequency bands = 256 compact discriminative spectral features
    const tBands = 8;
    const fBands = 32;
    const out = new Float32Array(tBands * fBands);
    for (let tb = 0; tb < tBands; tb++) {
      const tStart = Math.floor((tb * AUDIO_NUM_FRAMES) / tBands);
      const tEnd = Math.max(tStart + 1, Math.floor(((tb + 1) * AUDIO_NUM_FRAMES) / tBands));
      for (let fb = 0; fb < fBands; fb++) {
        const fStart = Math.floor((fb * AUDIO_FREQ_BINS) / fBands);
        const fEnd = Math.max(fStart + 1, Math.floor(((fb + 1) * AUDIO_FREQ_BINS) / fBands));
        let acc = 0;
        let cnt = 0;
        for (let t = tStart; t < tEnd; t++) {
          const row = t * AUDIO_FREQ_BINS;
          for (let f = fStart; f < fEnd; f++) {
            acc += spec43x232[row + f];
            cnt++;
          }
        }
        out[tb * fBands + fb] = cnt > 0 ? acc / cnt : 0;
      }
    }
    return out;
  }

  function extractAudioEmbedding(spec43x232) {
    if (state.audioFeatureExtractor && state.audioBackboneMode === 'speech_commands') {
      return tf.tidy(() => {
        const input = tf.tensor4d(spec43x232, [1, AUDIO_NUM_FRAMES, AUDIO_FREQ_BINS, 1]);
        const feat = state.audioFeatureExtractor.predict(input);
        const flat = feat.reshape([feat.size]);
        return new Float32Array(flat.dataSync());
      });
    }
    return poolSpectrogramToVector(spec43x232);
  }

  function augmentSpectrogram(spec43x232, strength = 1.0) {
    const out = new Float32Array(spec43x232.length);
    const gain = 1 + (Math.random() * 0.32 - 0.16) * strength;
    const noiseStd = (0.06 + Math.random() * 0.12) * strength;
    const shiftFrames = Math.round((Math.random() * 4 - 2) * strength);

    for (let t = 0; t < AUDIO_NUM_FRAMES; t++) {
      const srcT = Math.min(AUDIO_NUM_FRAMES - 1, Math.max(0, t + shiftFrames));
      const dstRow = t * AUDIO_FREQ_BINS;
      const srcRow = srcT * AUDIO_FREQ_BINS;
      for (let f = 0; f < AUDIO_FREQ_BINS; f++) {
        // Box-Muller approximate Gaussian jitter
        const gNoise = (Math.random() + Math.random() + Math.random() - 1.5) * 1.15 * noiseStd;
        out[dstRow + f] = spec43x232[srcRow + f] * gain + gNoise;
      }
    }
    return out;
  }

  function renderSpectrogramThumb(spec43x232) {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(64, 64);
    for (let x = 0; x < 64; x++) {
      const t = Math.min(AUDIO_NUM_FRAMES - 1, Math.floor((x / 64) * AUDIO_NUM_FRAMES));
      for (let y = 0; y < 64; y++) {
        const f = Math.min(AUDIO_FREQ_BINS - 1, Math.floor(((63 - y) / 64) * AUDIO_FREQ_BINS));
        const val = spec43x232[t * AUDIO_FREQ_BINS + f];
        const norm = Math.max(0, Math.min(1, (val + 2.0) / 4.2));
        const idx = (y * 64 + x) * 4;
        img.data[idx] = Math.round(12 + norm * norm * 235);
        img.data[idx + 1] = Math.round(25 + norm * 200);
        img.data[idx + 2] = Math.round(45 + Math.sin(norm * Math.PI) * 210);
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    return canvas.toDataURL('image/png');
  }

  // ---------- Image Embedding & Augmentation Pipeline ----------
  const scratchCanvas224 = document.createElement('canvas');
  scratchCanvas224.width = 224;
  scratchCanvas224.height = 224;
  const scratchCtx224 = scratchCanvas224.getContext('2d', { willReadFrequently: true });

  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = 112;
  thumbCanvas.height = 112;
  const thumbCtx = thumbCanvas.getContext('2d');

  function drawCenterCrop(ctx, source, sw, sh, dw, dh, mirror = false) {
    const side = Math.min(sw, sh);
    const sx = (sw - side) / 2;
    const sy = (sh - side) / 2;
    ctx.save();
    ctx.clearRect(0, 0, dw, dh);
    if (mirror) {
      ctx.translate(dw, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(source, sx, sy, side, side, 0, 0, dw, dh);
    ctx.restore();
  }

  function extractImageEmbeddingFromSource(source, sw, sh, mirror = false) {
    if (!state.mobilenetModel) {
      throw new Error('MobileNetV2 is still loading');
    }
    drawCenterCrop(scratchCtx224, source, sw, sh, 224, 224, mirror);
    drawCenterCrop(thumbCtx, source, sw, sh, 112, 112, mirror);

    const embedding = tf.tidy(() => {
      const act = state.mobilenetModel.infer(scratchCanvas224, true);
      const flat = act.reshape([act.size]);
      return new Float32Array(flat.dataSync());
    });

    const thumbUrl = thumbCanvas.toDataURL('image/jpeg', 0.72);
    return { embedding, thumbUrl };
  }

  async function generateAugmentedImageEmbeddings(samples, variantsPerSample = 2) {
    if (!state.mobilenetModel) return [];
    const results = [];
    const imgEl = new Image();

    for (const sample of samples) {
      if (!sample.thumbUrl) continue;
      await new Promise((resolve) => {
        imgEl.onload = resolve;
        imgEl.onerror = resolve;
        imgEl.src = sample.thumbUrl;
      });
      if (!imgEl.naturalWidth) continue;

      for (let v = 0; v < variantsPerSample; v++) {
        const flipH = Math.random() < 0.5;
        const brightness = 0.84 + Math.random() * 0.32; // +/- 16%
        const contrast = 0.84 + Math.random() * 0.32;
        const zoom = 1.0 + Math.random() * 0.14;
        const dx = (Math.random() - 0.5) * 18;
        const dy = (Math.random() - 0.5) * 18;

        scratchCtx224.save();
        scratchCtx224.clearRect(0, 0, 224, 224);
        scratchCtx224.filter = `brightness(${brightness.toFixed(2)}) contrast(${contrast.toFixed(2)})`;
        scratchCtx224.translate(112 + dx, 112 + dy);
        scratchCtx224.scale(flipH ? -zoom : zoom, zoom);
        scratchCtx224.drawImage(imgEl, -112, -112, 224, 224);
        scratchCtx224.restore();
        scratchCtx224.filter = 'none';

        const augEmb = tf.tidy(() => {
          const act = state.mobilenetModel.infer(scratchCanvas224, true);
          return new Float32Array(act.reshape([act.size]).dataSync());
        });
        results.push({ embedding: augEmb, classIdx: sample.classIdx });
      }
      await tf.nextFrame();
    }
    return results;
  }

  // ---------- Dataset & Class UI Rendering ----------
  function getCurrentClasses() {
    return state.datasets[state.mode];
  }

  function renderClassList() {
    const classes = getCurrentClasses();
    const totalSamples = classes.reduce((acc, c) => acc + c.samples.length, 0);
    dom.datasetSummaryText.textContent = `${totalSamples} total sample${totalSamples === 1 ? '' : 's'} across ${classes.length} classes`;

    dom.classList.innerHTML = '';

    classes.forEach((cls) => {
      const card = document.createElement('div');
      card.className = 'class-card' + (state.captureClassId === cls.id ? ' capturing' : '');
      card.dataset.classId = cls.id;

      const isImageMode = state.mode === 'image';
      const captureBtnsHtml = isImageMode
        ? `
          <div class="class-capture-buttons">
            <button class="class-action-btn primary-capture" type="button" data-action="camera">📷 Camera</button>
            <button class="class-action-btn" type="button" data-action="upload-images">🖼 Photos</button>
            <button class="class-action-btn" type="button" data-action="upload-video">🎬 Video</button>
          </div>
        `
        : `
          <div class="class-capture-buttons two-col">
            <button class="class-action-btn primary-capture" type="button" data-action="mic">🎙 Record Mic</button>
            <button class="class-action-btn" type="button" data-action="upload-audio">🎵 Audio File</button>
          </div>
        `;

      const stripHtml = cls.samples.length === 0
        ? `<div class="sample-strip-empty">${isImageMode ? 'No photos or video frames yet — capture or upload above.' : 'No 1s audio clips yet — record or upload audio above.'}</div>`
        : `<div class="sample-strip">${cls.samples.map((s) => `
            <button class="sample-thumb" type="button" data-sample-id="${s.id}" title="Tap to remove sample">
              <img src="${s.thumbUrl}" alt="Sample thumbnail" loading="lazy" />
              <span class="sample-thumb-del">×</span>
            </button>
          `).join('')}</div>`;

      card.innerHTML = `
        <div class="class-card-top">
          <span class="class-color-bar" style="background:${cls.color}"></span>
          <input class="class-name-input" type="text" value="${escapeHtml(cls.name)}" maxlength="32" aria-label="Class name" />
          <span class="sample-count-badge">${cls.samples.length}</span>
          <button class="icon-btn" type="button" data-action="clear-class" title="Clear samples" aria-label="Clear class samples">⌫</button>
          <button class="icon-btn icon-btn-danger" type="button" data-action="delete-class" title="Delete class" aria-label="Delete class" ${classes.length <= 2 ? 'disabled' : ''}>🗑</button>
        </div>
        ${captureBtnsHtml}
        ${stripHtml}
      `;

      // Bind name editing
      const nameInput = card.querySelector('.class-name-input');
      nameInput.addEventListener('input', (e) => {
        cls.name = e.target.value.trim() || 'Untitled';
        if (state.captureClassId === cls.id) {
          dom.captureDockTitle.textContent = `Capturing for ${cls.name}`;
        }
      });

      // Bind card actions
      card.addEventListener('click', (e) => {
        const thumbBtn = e.target.closest('.sample-thumb');
        if (thumbBtn) {
          const sampleId = thumbBtn.dataset.sampleId;
          cls.samples = cls.samples.filter((s) => s.id !== sampleId);
          renderClassList();
          return;
        }

        const actionBtn = e.target.closest('[data-action]');
        if (!actionBtn) return;
        const action = actionBtn.dataset.action;

        if (action === 'camera') {
          openCameraCaptureDock(cls.id);
        } else if (action === 'mic') {
          openAudioCaptureDock(cls.id);
        } else if (action === 'upload-images') {
          triggerImageUpload(cls.id);
        } else if (action === 'upload-video') {
          triggerVideoUpload(cls.id);
        } else if (action === 'upload-audio') {
          triggerAudioUpload(cls.id);
        } else if (action === 'clear-class') {
          cls.samples = [];
          renderClassList();
          showToast(`Cleared samples in "${cls.name}"`);
        } else if (action === 'delete-class') {
          if (classes.length <= 2) return;
          if (state.captureClassId === cls.id) closeCaptureDock();
          state.datasets[state.mode] = classes.filter((c) => c.id !== cls.id);
          renderClassList();
        }
      });

      dom.classList.appendChild(card);
    });
  }

  // ---------- Camera Capture Dock (Image Mode) ----------
  async function openCameraCaptureDock(classId) {
    const cls = getCurrentClasses().find((c) => c.id === classId);
    if (!cls) return;
    const ready = await loadMobileNetBackbone();
    if (!ready) {
      showToast('MobileNetV2 must load before capturing image embeddings', 'error');
      return;
    }

    stopTestStreams();
    stopMicCapture();
    state.captureClassId = classId;
    dom.captureDockTitle.textContent = `Camera → ${cls.name}`;
    dom.captureDock.classList.remove('hidden');
    dom.cameraCaptureArea.classList.remove('hidden');
    dom.audioCaptureArea.classList.add('hidden');
    renderClassList();
    await startCollectCameraStream();
    dom.captureDock.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function startCollectCameraStream() {
    stopCollectCameraStream();
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Camera API unavailable');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: state.collectFacingMode },
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });
      state.collectStream = stream;
      dom.collectVideo.srcObject = stream;
      dom.collectVideo.classList.toggle('mirrored', state.collectFacingMode === 'user');
      await dom.collectVideo.play();
    } catch (err) {
      console.error('Camera start error:', err);
      showToast('Camera unavailable. Grant Camera permission or use Upload Photos/Video.', 'error', 3600);
      if (window.PocketTrainerBridge && window.PocketTrainerBridge.requestHardwarePermissions) {
        window.PocketTrainerBridge.requestHardwarePermissions();
      }
    }
  }

  function stopCollectCameraStream() {
    stopBurstCapture();
    if (state.collectStream) {
      state.collectStream.getTracks().forEach((t) => t.stop());
      state.collectStream = null;
    }
    if (dom.collectVideo) dom.collectVideo.srcObject = null;
  }

  function captureSingleCameraFrame() {
    if (!state.captureClassId || !state.mobilenetModel) return false;
    const video = dom.collectVideo;
    if (!video || video.readyState < 2 || !video.videoWidth) return false;
    const cls = getCurrentClasses().find((c) => c.id === state.captureClassId);
    if (!cls) return false;

    try {
      const mirror = state.collectFacingMode === 'user';
      const { embedding, thumbUrl } = extractImageEmbeddingFromSource(
        video, video.videoWidth, video.videoHeight, mirror
      );
      cls.samples.push({
        id: `smp_${nextSampleUid++}`,
        thumbUrl,
        embedding,
      });
      renderClassList();
      updateTensorBadge();
      return true;
    } catch (err) {
      console.error('Frame capture error:', err);
      return false;
    }
  }

  function startBurstCapture() {
    if (state.burstTimer) return;
    state.burstCount = 0;
    dom.holdBurstBtn.classList.add('holding');
    dom.burstOverlay.classList.remove('hidden');
    const take = () => {
      if (captureSingleCameraFrame()) {
        state.burstCount++;
        dom.burstCountLabel.textContent = String(state.burstCount);
      }
    };
    take();
    state.burstTimer = setInterval(take, 180);
  }

  function stopBurstCapture() {
    if (state.burstTimer) {
      clearInterval(state.burstTimer);
      state.burstTimer = null;
    }
    if (dom.holdBurstBtn) dom.holdBurstBtn.classList.remove('holding');
    if (dom.burstOverlay) dom.burstOverlay.classList.add('hidden');
  }

  // ---------- Audio Capture Dock (Audio Mode) ----------
  async function openAudioCaptureDock(classId) {
    const cls = getCurrentClasses().find((c) => c.id === classId);
    if (!cls) return;
    await loadAudioBackbone();

    stopTestStreams();
    stopCollectCameraStream();
    state.captureClassId = classId;
    dom.captureDockTitle.textContent = `Mic → ${cls.name}`;
    dom.captureDock.classList.remove('hidden');
    dom.audioCaptureArea.classList.remove('hidden');
    dom.cameraCaptureArea.classList.add('hidden');
    renderClassList();
    await startMicCapture(dom.collectWaveCanvas, dom.collectVolumeFill);
    dom.captureDock.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  async function startMicCapture(waveCanvas, volumeFillEl) {
    stopMicCapture();
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Microphone API unavailable');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      if (ctx.state === 'suspended') await ctx.resume();

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;

      const processor = ctx.createScriptProcessor(2048, 1, 1);
      state.micSampleRate = ctx.sampleRate || AUDIO_TARGET_SR;
      const ringLen = Math.max(AUDIO_TARGET_SR * 2, Math.ceil(state.micSampleRate * 2));
      state.micRingBuffer = new Float32Array(ringLen);
      state.micRingWritePos = 0;

      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        const buf = state.micRingBuffer;
        const len = buf.length;
        let wp = state.micRingWritePos;
        for (let i = 0; i < input.length; i++) {
          buf[wp] = input[i];
          wp = (wp + 1) % len;
        }
        state.micRingWritePos = wp;
      };

      // Connect processor to muted gain so ScriptProcessor runs without speaker feedback
      const muteGain = ctx.createGain();
      muteGain.gain.value = 0;

      source.connect(analyser);
      source.connect(processor);
      processor.connect(muteGain);
      muteGain.connect(ctx.destination);

      state.audioCtx = ctx;
      state.micStream = stream;
      state.micSource = source;
      state.micAnalyser = analyser;
      state.micProcessor = processor;

      startWaveVisualizer(waveCanvas, volumeFillEl);
      return true;
    } catch (err) {
      console.error('Mic capture error:', err);
      showToast('Microphone unavailable. Grant Mic permission or upload audio files.', 'error', 3600);
      if (window.PocketTrainerBridge && window.PocketTrainerBridge.requestHardwarePermissions) {
        window.PocketTrainerBridge.requestHardwarePermissions();
      }
      return false;
    }
  }

  function stopMicCapture() {
    state.holdAudioActive = false;
    state.isRecordingClip = false;
    if (dom.holdRecordAudioBtn) dom.holdRecordAudioBtn.classList.remove('holding');
    if (state.micWaveRaf) {
      cancelAnimationFrame(state.micWaveRaf);
      state.micWaveRaf = null;
    }
    try { state.micProcessor && state.micProcessor.disconnect(); } catch (_) {}
    try { state.micSource && state.micSource.disconnect(); } catch (_) {}
    try { state.micStream && state.micStream.getTracks().forEach((t) => t.stop()); } catch (_) {}
    try { state.audioCtx && state.audioCtx.close(); } catch (_) {}
    state.micProcessor = null;
    state.micSource = null;
    state.micAnalyser = null;
    state.micStream = null;
    state.audioCtx = null;
  }

  function getLatestOneSecondPcm() {
    const needed = Math.min(state.micRingBuffer.length, Math.round(state.micSampleRate));
    const out = new Float32Array(needed);
    const len = state.micRingBuffer.length;
    let start = (state.micRingWritePos - needed + len) % len;
    for (let i = 0; i < needed; i++) {
      out[i] = state.micRingBuffer[(start + i) % len];
    }
    return out;
  }

  function startWaveVisualizer(canvas, volumeFillEl) {
    if (!canvas || !state.micAnalyser) return;
    const analyser = state.micAnalyser;
    const timeData = new Uint8Array(analyser.fftSize);

    const draw = () => {
      if (!state.micAnalyser) return;
      state.micWaveRaf = requestAnimationFrame(draw);

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const w = Math.round(rect.width * dpr);
        const h = Math.round(rect.height * dpr);
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
      }

      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      analyser.getByteTimeDomainData(timeData);

      ctx.fillStyle = '#040710';
      ctx.fillRect(0, 0, w, h);

      // Center baseline
      ctx.strokeStyle = 'rgba(148,163,184,0.16)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();

      let sumSq = 0;
      ctx.strokeStyle = '#38BDF8';
      ctx.lineWidth = Math.max(1.5, w / 260);
      ctx.beginPath();
      for (let i = 0; i < timeData.length; i++) {
        const v = (timeData[i] - 128) / 128;
        sumSq += v * v;
        const x = (i / (timeData.length - 1)) * w;
        const y = (h / 2) + v * (h * 0.42);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      const rms = Math.sqrt(sumSq / timeData.length);
      const pct = Math.min(100, Math.round(rms * 320));
      if (volumeFillEl) volumeFillEl.style.width = `${pct}%`;
    };
    draw();
  }

  async function recordOneSecondAudioClip() {
    if (state.isRecordingClip || !state.micAnalyser || !state.captureClassId) return;
    const cls = getCurrentClasses().find((c) => c.id === state.captureClassId);
    if (!cls) return;

    state.isRecordingClip = true;
    const startTs = performance.now();
    while (performance.now() - startTs < 1000) {
      if (!state.micAnalyser) {
        state.isRecordingClip = false;
        return;
      }
      const elapsed = ((performance.now() - startTs) / 1000).toFixed(1);
      dom.collectRecordTimer.textContent = `${elapsed}s / 1.0s`;
      await sleep(80);
    }

    try {
      const pcm = getLatestOneSecondPcm();
      const spec = computeSpectrogramFromPcm(pcm, state.micSampleRate);
      const embedding = extractAudioEmbedding(spec);
      const thumbUrl = renderSpectrogramThumb(spec);
      cls.samples.push({
        id: `smp_${nextSampleUid++}`,
        thumbUrl,
        spectrogram: spec,
        embedding,
      });
      renderClassList();
      updateTensorBadge();
      dom.collectRecordTimer.textContent = 'Saved ✓';
    } catch (err) {
      console.error('Audio clip record error:', err);
      dom.collectRecordTimer.textContent = 'Error';
    } finally {
      state.isRecordingClip = false;
    }

    if (state.holdAudioActive && state.micAnalyser && state.captureClassId) {
      recordOneSecondAudioClip();
    }
  }

  function closeCaptureDock() {
    stopCollectCameraStream();
    stopMicCapture();
    state.captureClassId = null;
    dom.captureDock.classList.add('hidden');
    dom.cameraCaptureArea.classList.add('hidden');
    dom.audioCaptureArea.classList.add('hidden');
    renderClassList();
  }

  // ---------- File Upload Handlers (Photos, Video-to-Frames, Audio Files) ----------
  let activeUploadTargetClassId = null;

  function triggerImageUpload(classId) {
    activeUploadTargetClassId = classId;
    dom.hiddenImageInput.value = '';
    dom.hiddenImageInput.click();
  }

  function triggerVideoUpload(classId) {
    activeUploadTargetClassId = classId;
    dom.hiddenVideoInput.value = '';
    dom.hiddenVideoInput.click();
  }

  function triggerAudioUpload(classId) {
    activeUploadTargetClassId = classId;
    dom.hiddenAudioInput.value = '';
    dom.hiddenAudioInput.click();
  }

  async function handleImageFilesSelected(files) {
    if (!files || !files.length || !activeUploadTargetClassId) return;
    const ready = await loadMobileNetBackbone();
    if (!ready) {
      showToast('MobileNetV2 must load before importing photos', 'error');
      return;
    }
    const cls = getCurrentClasses().find((c) => c.id === activeUploadTargetClassId);
    if (!cls) return;

    let added = 0;
    for (const file of Array.from(files)) {
      const url = URL.createObjectURL(file);
      try {
        const img = await new Promise((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = reject;
          el.src = url;
        });
        const { embedding, thumbUrl } = extractImageEmbeddingFromSource(
          img, img.naturalWidth, img.naturalHeight, false
        );
        cls.samples.push({ id: `smp_${nextSampleUid++}`, thumbUrl, embedding });
        added++;
      } catch (err) {
        console.warn('Skipped unreadable image:', file.name, err);
      } finally {
        URL.revokeObjectURL(url);
      }
      await tf.nextFrame();
    }
    renderClassList();
    updateTensorBadge();
    showToast(`Added ${added} photo${added === 1 ? '' : 's'} to "${cls.name}"`);
  }

  async function handleVideoFileSelected(files) {
    if (!files || !files.length || !activeUploadTargetClassId) return;
    const ready = await loadMobileNetBackbone();
    if (!ready) {
      showToast('MobileNetV2 must load before extracting video frames', 'error');
      return;
    }
    const file = files[0];
    const url = URL.createObjectURL(file);
    const vid = dom.hiddenVideoExtractor;
    vid.src = url;

    try {
      await new Promise((resolve, reject) => {
        vid.onloadedmetadata = resolve;
        vid.onerror = reject;
      });
      state.pendingVideoFile = file;
      state.pendingVideoClassId = activeUploadTargetClassId;
      state.pendingVideoUrl = url;
      state.pendingVideoDuration = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 5;

      dom.videoFileInfo.textContent = `${file.name} • ${state.pendingVideoDuration.toFixed(1)}s`;
      dom.videoProgressWrap.classList.add('hidden');
      dom.confirmVideoExtractBtn.disabled = false;
      updateVideoFrameEstimate();
      dom.videoExtractModal.classList.remove('hidden');
    } catch (err) {
      URL.revokeObjectURL(url);
      showToast('Could not read video metadata', 'error');
    }
  }

  function updateVideoFrameEstimate() {
    const fps = parseFloat(dom.videoFpsRange.value);
    dom.videoFpsVal.textContent = `${fps} FPS`;
    const est = Math.max(1, Math.min(MAX_VIDEO_FRAMES, Math.floor(state.pendingVideoDuration * fps)));
    dom.videoEstFramesText.textContent = `Will extract ${est} frames (capped at ${MAX_VIDEO_FRAMES})`;
  }

  async function confirmExtractVideoFrames() {
    if (state.isExtractingVideo || !state.pendingVideoUrl || !state.pendingVideoClassId) return;
    const cls = getCurrentClasses().find((c) => c.id === state.pendingVideoClassId);
    if (!cls) return;

    state.isExtractingVideo = true;
    dom.confirmVideoExtractBtn.disabled = true;
    dom.videoProgressWrap.classList.remove('hidden');

    const vid = dom.hiddenVideoExtractor;
    const fps = parseFloat(dom.videoFpsRange.value);
    const duration = state.pendingVideoDuration;
    const totalFrames = Math.max(1, Math.min(MAX_VIDEO_FRAMES, Math.floor(duration * fps)));
    const step = totalFrames > 1 ? (duration * 0.96) / (totalFrames - 1) : 0;

    let extracted = 0;
    try {
      for (let i = 0; i < totalFrames; i++) {
        if (!state.isExtractingVideo) break;
        const targetTime = Math.min(duration - 0.05, Math.max(0, i * step));
        await new Promise((resolve) => {
          const onSeeked = () => {
            vid.removeEventListener('seeked', onSeeked);
            resolve();
          };
          vid.addEventListener('seeked', onSeeked, { once: true });
          vid.currentTime = targetTime;
        });

        if (vid.videoWidth > 0 && vid.videoHeight > 0) {
          const { embedding, thumbUrl } = extractImageEmbeddingFromSource(
            vid, vid.videoWidth, vid.videoHeight, false
          );
          cls.samples.push({ id: `smp_${nextSampleUid++}`, thumbUrl, embedding });
          extracted++;
        }

        const pct = Math.round(((i + 1) / totalFrames) * 100);
        dom.videoProgressLabel.textContent = `Extracting frame ${i + 1} / ${totalFrames}`;
        dom.videoProgressPct.textContent = `${pct}%`;
        dom.videoProgressFill.style.width = `${pct}%`;
        await tf.nextFrame();
      }
      renderClassList();
      updateTensorBadge();
      showToast(`Extracted ${extracted} frames into "${cls.name}"`);
    } catch (err) {
      console.error('Video extraction error:', err);
      showToast('Video frame extraction interrupted', 'error');
    } finally {
      state.isExtractingVideo = false;
      closeVideoModal();
    }
  }

  function closeVideoModal() {
    state.isExtractingVideo = false;
    dom.videoExtractModal.classList.add('hidden');
    if (state.pendingVideoUrl) {
      URL.revokeObjectURL(state.pendingVideoUrl);
      state.pendingVideoUrl = null;
    }
    dom.hiddenVideoExtractor.removeAttribute('src');
    dom.hiddenVideoExtractor.load();
    state.pendingVideoFile = null;
    state.pendingVideoClassId = null;
  }

  async function handleAudioFilesSelected(files) {
    if (!files || !files.length || !activeUploadTargetClassId) return;
    await loadAudioBackbone();
    const cls = getCurrentClasses().find((c) => c.id === activeUploadTargetClassId);
    if (!cls) return;

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const decodeCtx = new AudioCtx();
    let totalChunks = 0;

    try {
      for (const file of Array.from(files)) {
        try {
          const arrayBuf = await file.arrayBuffer();
          const audioBuf = await decodeCtx.decodeAudioData(arrayBuf.slice(0));
          const ch0 = audioBuf.getChannelData(0);
          const sr = audioBuf.sampleRate;
          const chunkLen = Math.round(sr); // 1 second chunks
          const numChunks = Math.max(1, Math.min(MAX_AUDIO_FILE_CHUNKS, Math.ceil(ch0.length / chunkLen)));

          for (let c = 0; c < numChunks; c++) {
            const start = c * chunkLen;
            const end = Math.min(ch0.length, start + chunkLen);
            const slice = new Float32Array(chunkLen);
            slice.set(ch0.subarray(start, end));

            const spec = computeSpectrogramFromPcm(slice, sr);
            const embedding = extractAudioEmbedding(spec);
            const thumbUrl = renderSpectrogramThumb(spec);
            cls.samples.push({
              id: `smp_${nextSampleUid++}`,
              thumbUrl,
              spectrogram: spec,
              embedding,
            });
            totalChunks++;
            if (c % 5 === 0) await tf.nextFrame();
          }
        } catch (err) {
          console.warn('Failed to decode audio file:', file.name, err);
          showToast(`Could not decode ${file.name}`, 'warn');
        }
      }
      renderClassList();
      updateTensorBadge();
      showToast(`Sliced ${totalChunks} 1s audio clip${totalChunks === 1 ? '' : 's'} into "${cls.name}"`);
    } finally {
      try { await decodeCtx.close(); } catch (_) {}
    }
  }

  // ---------- Training Parameters & Stratified Dataset Split ----------
  function getTrainingConfig() {
    return {
      epochs: parseInt(dom.epochsRange.value, 10) || 30,
      stepsPerEpoch: Math.max(0, parseInt(dom.stepsPerEpochInput.value, 10) || 0),
      batchSize: parseInt(dom.batchSizeSelect.value, 10) || 16,
      learningRate: parseFloat(dom.learningRateSelect.value) || 0.001,
      optimizer: dom.optimizerSelect.value || 'adam',
      valSplitPct: (parseInt(dom.valSplitRange.value, 10) || 20) / 100,
      earlyStopping: dom.earlyStopToggle.checked,
      patience: Math.max(2, parseInt(dom.earlyStopPatienceInput.value, 10) || 6),
      mlpUnits: parseInt(dom.mlpUnitsSelect.value, 10) || 128,
      mlpActivation: dom.mlpActivationSelect.value || 'relu',
      mlpDropout: parseFloat(dom.mlpDropoutInput.value) || 0.25,
      augFactor: parseInt(dom.augFactorSelect.value, 10) || 2,
    };
  }

  function updateParamsSummaryText() {
    const cfg = getTrainingConfig();
    dom.epochsVal.textContent = String(cfg.epochs);
    dom.valSplitVal.textContent = `${Math.round(cfg.valSplitPct * 100)}%`;
    dom.mlpDropoutVal.textContent = cfg.mlpDropout.toFixed(2);
    const optLabel = cfg.optimizer === 'adam' ? 'Adam' : cfg.optimizer === 'rmsprop' ? 'RMSprop' : 'SGD';
    dom.paramsCompactSummary.textContent =
      `${cfg.epochs} epochs • Batch ${cfg.batchSize} • LR ${cfg.learningRate} • ${optLabel} • ${Math.round(cfg.valSplitPct * 100)}% Val`;
  }

  function buildStratifiedSplit(valSplitRatio) {
    const activeClasses = getCurrentClasses().filter((c) => c.samples.length > 0);
    if (activeClasses.length < 2) {
      throw new Error('Collect samples in at least 2 classes before training.');
    }
    for (const c of activeClasses) {
      if (c.samples.length < 2) {
        throw new Error(`Class "${c.name}" needs at least 2 samples for stratified validation.`);
      }
    }

    const labels = activeClasses.map((c) => c.name);
    const featureDim = activeClasses[0].samples[0].embedding.length;
    const trainItems = [];
    const valItems = [];

    activeClasses.forEach((cls, classIdx) => {
      const shuffled = cls.samples.map((s) => ({ ...s, classIdx }));
      for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      const valCount = Math.max(1, Math.min(shuffled.length - 1, Math.round(shuffled.length * valSplitRatio)));
      for (let i = 0; i < shuffled.length; i++) {
        if (i < valCount) valItems.push(shuffled[i]);
        else trainItems.push(shuffled[i]);
      }
    });

    // Shuffle combined trainItems
    for (let i = trainItems.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [trainItems[i], trainItems[j]] = [trainItems[j], trainItems[i]];
    }

    return { labels, featureDim, numClasses: labels.length, trainItems, valItems };
  }

  function itemsToTensors(items, featureDim, numClasses, jitterStd = 0) {
    const n = items.length;
    const xsData = new Float32Array(n * featureDim);
    const ysIdx = new Int32Array(n);

    for (let i = 0; i < n; i++) {
      const emb = items[i].embedding;
      const offset = i * featureDim;
      if (jitterStd > 0) {
        for (let d = 0; d < featureDim; d++) {
          const noise = (Math.random() + Math.random() + Math.random() - 1.5) * 1.15 * jitterStd;
          xsData[offset + d] = emb[d] + noise;
        }
      } else {
        xsData.set(emb, offset);
      }
      ysIdx[i] = items[i].classIdx;
    }

    return tf.tidy(() => {
      const xs = tf.tensor2d(xsData, [n, featureDim]);
      const idxTensor = tf.tensor1d(ysIdx, 'int32');
      const ys = tf.oneHot(idxTensor, numClasses).toFloat();
      return { xs, ys };
    });
  }

  function createOptimizer(name, lr) {
    if (name === 'rmsprop') return tf.train.rmsprop(lr);
    if (name === 'sgd') return tf.train.sgd(lr);
    return tf.train.adam(lr);
  }

  function buildNeuralHead({ featureDim, numClasses, archType, hiddenLayers, hiddenUnits, activation, dropoutRate, l2Reg, learningRate, optimizer }) {
    const model = tf.sequential();
    const reg = l2Reg > 0 ? tf.regularizers.l2({ l2: l2Reg }) : undefined;

    if (archType === 'linear') {
      model.add(tf.layers.dense({
        inputShape: [featureDim],
        units: numClasses,
        activation: 'softmax',
        kernelRegularizer: reg,
      }));
    } else {
      const layersCount = Math.max(1, Math.min(3, hiddenLayers || 2));
      let currentUnits = hiddenUnits || 128;

      for (let l = 0; l < layersCount; l++) {
        const denseCfg = {
          units: Math.max(16, currentUnits),
          activation: activation || 'relu',
          kernelRegularizer: reg,
        };
        if (l === 0) denseCfg.inputShape = [featureDim];
        model.add(tf.layers.dense(denseCfg));

        if (l === 0) {
          model.add(tf.layers.batchNormalization());
        }
        if (dropoutRate > 0) {
          model.add(tf.layers.dropout({ rate: Math.min(0.6, dropoutRate * (l === 0 ? 1 : 0.75)) }));
        }
        currentUnits = Math.max(16, Math.round(currentUnits / 2));
      }

      model.add(tf.layers.dense({
        units: numClasses,
        activation: 'softmax',
      }));
    }

    model.compile({
      optimizer: createOptimizer(optimizer, learningRate),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });
    return model;
  }

  async function trainModelWithEarlyStopping(model, xTrain, yTrain, xVal, yVal, cfg, onEpochProgress, shouldStopFn) {
    const history = [];
    const nTrain = xTrain.shape[0];
    const effectiveBatch = Math.min(cfg.batchSize, Math.max(1, nTrain));
    let bestValLoss = Infinity;
    let waitEpochs = 0;
    let bestWeights = null;

    const saveBestWeights = () => {
      if (bestWeights) bestWeights.forEach((t) => t.dispose());
      bestWeights = model.getWeights().map((w) => w.clone());
    };

    try {
      for (let epoch = 0; epoch < cfg.epochs; epoch++) {
        if (shouldStopFn && shouldStopFn()) break;

        let trainLoss = 0;
        let trainAcc = 0;

        if (cfg.stepsPerEpoch > 0) {
          // Custom iterations / steps per epoch using trainOnBatch
          let stepLossSum = 0;
          let stepAccSum = 0;
          for (let step = 0; step < cfg.stepsPerEpoch; step++) {
            const batchIndices = new Int32Array(effectiveBatch);
            for (let b = 0; b < effectiveBatch; b++) {
              batchIndices[b] = Math.floor(Math.random() * nTrain);
            }
            const { bx, by } = tf.tidy(() => {
              const idxT = tf.tensor1d(batchIndices, 'int32');
              return {
                bx: tf.gather(xTrain, idxT),
                by: tf.gather(yTrain, idxT),
              };
            });
            const res = await model.trainOnBatch(bx, by);
            bx.dispose();
            by.dispose();
            stepLossSum += Array.isArray(res) ? res[0] : res;
            stepAccSum += Array.isArray(res) ? (res[1] || 0) : 0;
          }
          trainLoss = stepLossSum / cfg.stepsPerEpoch;
          trainAcc = stepAccSum / cfg.stepsPerEpoch;
        } else {
          const fitRes = await model.fit(xTrain, yTrain, {
            epochs: 1,
            batchSize: effectiveBatch,
            shuffle: true,
            verbose: 0,
          });
          trainLoss = fitRes.history.loss[0];
          trainAcc = fitRes.history.acc ? fitRes.history.acc[0] : (fitRes.history.accuracy ? fitRes.history.accuracy[0] : 0);
        }

        // Evaluate on held-out validation set inside tf.tidy
        const valEval = tf.tidy(() => {
          const evalTensors = model.evaluate(xVal, yVal, { batchSize: Math.min(64, xVal.shape[0]) });
          const vLoss = Array.isArray(evalTensors) ? evalTensors[0].dataSync()[0] : evalTensors.dataSync()[0];
          const vAcc = Array.isArray(evalTensors) ? evalTensors[1].dataSync()[0] : 0;
          return { valLoss: Number.isFinite(vLoss) ? vLoss : 5.0, valAcc: Number.isFinite(vAcc) ? vAcc : 0 };
        });

        const rec = {
          epoch: epoch + 1,
          loss: Number.isFinite(trainLoss) ? trainLoss : 5.0,
          acc: Number.isFinite(trainAcc) ? trainAcc : 0,
          valLoss: valEval.valLoss,
          valAcc: valEval.valAcc,
        };
        history.push(rec);

        if (rec.valLoss < bestValLoss - 1e-4) {
          bestValLoss = rec.valLoss;
          waitEpochs = 0;
          saveBestWeights();
        } else {
          waitEpochs++;
        }

        if (onEpochProgress) onEpochProgress(rec, epoch + 1, cfg.epochs);
        await tf.nextFrame();

        if (cfg.earlyStopping && waitEpochs >= cfg.patience && epoch >= 4) {
          break;
        }
      }

      // Restore best validation weights
      if (bestWeights) {
        model.setWeights(bestWeights);
      }
    } finally {
      if (bestWeights) {
        bestWeights.forEach((t) => t.dispose());
        bestWeights = null;
      }
    }

    return history;
  }

  // ---------- Standard Training Modes (KNN, Linear, Deep MLP, Robust Augmented) ----------
  async function startStandardTraining() {
    if (state.isTraining || state.evo.running) return;
    const cfg = getTrainingConfig();

    let split;
    try {
      split = buildStratifiedSplit(cfg.valSplitPct);
    } catch (err) {
      showToast(err.message, 'warn', 3200);
      return;
    }

    state.isTraining = true;
    state.stopTrainRequested = false;
    state.epochHistory = [];
    dom.startTrainBtn.disabled = true;
    dom.stopTrainBtn.classList.remove('hidden');
    dom.trainProgressBar.style.width = '5%';
    drawLossAccChart([]);

    try {
      if (state.trainingMethod === 'knn') {
        await runInstantKnnTraining(split);
      } else {
        await runNeuralStandardTraining(split, cfg);
      }
    } catch (err) {
      console.error('Training error:', err);
      dom.trainStatusText.textContent = `Error: ${err.message}`;
      showToast(`Training failed: ${err.message}`, 'error');
    } finally {
      state.isTraining = false;
      state.stopTrainRequested = false;
      dom.startTrainBtn.disabled = false;
      dom.stopTrainBtn.classList.add('hidden');
      updateTensorBadge();
    }
  }

  async function runInstantKnnTraining(split) {
    if (!window.knnClassifier) {
      throw new Error('KNN Classifier library not loaded');
    }
    dom.trainStatusText.textContent = 'Building Instant KNN index…';
    const knn = knnClassifier.create();

    for (const item of split.trainItems) {
      const embT = tf.tensor1d(item.embedding);
      knn.addExample(embT, item.classIdx);
      embT.dispose();
    }

    // Evaluate on stratified validation split
    let correct = 0;
    const k = Math.min(5, Math.max(1, split.trainItems.length));
    for (const item of split.valItems) {
      const embT = tf.tensor1d(item.embedding);
      const pred = await knn.predictClass(embT, k);
      embT.dispose();
      if (parseInt(pred.label, 10) === item.classIdx) correct++;
    }

    // Also add validation samples to final KNN after measuring validation accuracy
    for (const item of split.valItems) {
      const embT = tf.tensor1d(item.embedding);
      knn.addExample(embT, item.classIdx);
      embT.dispose();
    }

    const valAcc = split.valItems.length > 0 ? correct / split.valItems.length : 1;
    dom.trainProgressBar.style.width = '100%';
    dom.trainStatusText.textContent = `Instant KNN ready!`;
    dom.trainMetricSummary.textContent = `Val Acc ${(valAcc * 100).toFixed(1)}%`;
    dom.epochStatsStrip.textContent = `KNN indexed ${split.trainItems.length + split.valItems.length} embeddings across ${split.numClasses} classes • Val Acc ${(valAcc * 100).toFixed(1)}%`;

    setActiveModel(state.mode, {
      type: 'knn',
      model: null,
      knn,
      labels: split.labels,
      featureDim: split.featureDim,
      method: 'Instant KNN',
      metrics: { valAcc, valLoss: 0, fitness: valAcc * 100 },
      dna: { method: 'KNN', k },
      name: `${state.mode === 'image' ? 'Vision' : 'Audio'} KNN`,
      mode: state.mode,
    });
    showToast(`Instant KNN ready (${(valAcc * 100).toFixed(1)}% val accuracy)!`);
  }

  async function runNeuralStandardTraining(split, cfg) {
    let trainPool = [...split.trainItems];

    if (state.trainingMethod === 'augmented') {
      dom.trainStatusText.textContent = 'Generating augmented variations…';
      dom.trainProgressBar.style.width = '12%';
      if (state.mode === 'image') {
        const augItems = await generateAugmentedImageEmbeddings(split.trainItems, cfg.augFactor);
        trainPool = trainPool.concat(augItems);
      } else {
        for (const item of split.trainItems) {
          if (!item.spectrogram) continue;
          for (let v = 0; v < cfg.augFactor; v++) {
            const augSpec = augmentSpectrogram(item.spectrogram, 1.0);
            const augEmb = extractAudioEmbedding(augSpec);
            trainPool.push({ embedding: augEmb, classIdx: item.classIdx });
          }
          await tf.nextFrame();
        }
      }
      showToast(`Generated ${trainPool.length - split.trainItems.length} augmented training samples`);
    }

    const { xs: xTrain, ys: yTrain } = itemsToTensors(trainPool, split.featureDim, split.numClasses, 0);
    const { xs: xVal, ys: yVal } = itemsToTensors(split.valItems, split.featureDim, split.numClasses, 0);

    const model = buildNeuralHead({
      featureDim: split.featureDim,
      numClasses: split.numClasses,
      archType: state.trainingMethod === 'linear' ? 'linear' : 'mlp',
      hiddenLayers: state.trainingMethod === 'linear' ? 0 : 2,
      hiddenUnits: cfg.mlpUnits,
      activation: cfg.mlpActivation,
      dropoutRate: state.trainingMethod === 'linear' ? 0 : cfg.mlpDropout,
      l2Reg: state.trainingMethod === 'augmented' ? 0.001 : 0.0002,
      learningRate: cfg.learningRate,
      optimizer: cfg.optimizer,
    });

    try {
      const history = await trainModelWithEarlyStopping(
        model, xTrain, yTrain, xVal, yVal, cfg,
        (rec, curEpoch, maxEpochs) => {
          state.epochHistory.push(rec);
          const pct = Math.round((curEpoch / maxEpochs) * 100);
          dom.trainProgressBar.style.width = `${pct}%`;
          dom.trainStatusText.textContent = `Epoch ${curEpoch} / ${maxEpochs}`;
          dom.trainMetricSummary.textContent = `Val Acc ${(rec.valAcc * 100).toFixed(1)}% • Loss ${rec.valLoss.toFixed(3)}`;
          dom.epochStatsStrip.textContent =
            `Ep ${curEpoch}: Train Acc ${(rec.acc * 100).toFixed(1)}% | Val Acc ${(rec.valAcc * 100).toFixed(1)}% | Train Loss ${rec.loss.toFixed(3)} | Val Loss ${rec.valLoss.toFixed(3)}`;
          drawLossAccChart(state.epochHistory);
        },
        () => state.stopTrainRequested
      );

      const finalMetrics = evaluateDetailedMetrics(model, xVal, yVal, history, null);
      const methodLabel =
        state.trainingMethod === 'linear' ? 'Fast Linear Head'
          : state.trainingMethod === 'mlp' ? 'Deep Custom MLP'
            : 'Robust Augmented';

      dom.trainProgressBar.style.width = '100%';
      dom.trainStatusText.textContent = state.stopTrainRequested ? 'Training stopped (best weights kept)' : 'Training complete!';
      dom.trainMetricSummary.textContent = `Val Acc ${(finalMetrics.valAcc * 100).toFixed(1)}% • Loss ${finalMetrics.valLoss.toFixed(3)}`;

      setActiveModel(state.mode, {
        type: 'layers',
        model,
        knn: null,
        labels: split.labels,
        featureDim: split.featureDim,
        method: methodLabel,
        metrics: finalMetrics,
        dna: {
          arch: methodLabel,
          units: cfg.mlpUnits,
          act: cfg.mlpActivation,
          lr: cfg.learningRate,
          opt: cfg.optimizer,
          params: model.countParams(),
        },
        name: `${state.mode === 'image' ? 'Vision' : 'Audio'} ${methodLabel}`,
        mode: state.mode,
      });

      showToast(`${methodLabel} trained! Val Acc ${(finalMetrics.valAcc * 100).toFixed(1)}%`);
    } catch (err) {
      model.dispose();
      throw err;
    } finally {
      xTrain.dispose();
      yTrain.dispose();
      xVal.dispose();
      yVal.dispose();
    }
  }

  // ---------- Section 5: Self-Improving Evolution Mode Engine ----------
  const EVO_UNIT_CHOICES = [16, 32, 48, 64, 96, 128, 192, 256];
  const EVO_L2_CHOICES = [0, 0.0001, 0.0005, 0.001, 0.005, 0.01];
  const EVO_OPT_CHOICES = ['adam', 'rmsprop', 'sgd'];
  const EVO_ACT_CHOICES = ['relu', 'elu', 'swish'];
  const EVO_AUG_CHOICES = [0.0, 0.08, 0.18, 0.30];

  function createBaselineDna(cfg) {
    return {
      learningRate: cfg.learningRate,
      hiddenLayers: 2,
      hiddenUnits: cfg.mlpUnits || 64,
      dropoutRate: cfg.mlpDropout || 0.25,
      l2Reg: 0.0005,
      optimizer: cfg.optimizer || 'adam',
      activation: cfg.mlpActivation || 'relu',
      augStrength: 0.08,
      batchSize: cfg.batchSize || 16,
    };
  }

  function mutateDna(parent) {
    const child = { ...parent };
    const genes = [
      'learningRate', 'hiddenLayers', 'hiddenUnits',
      'dropoutRate', 'l2Reg', 'optimizer', 'activation', 'augStrength',
    ];
    // Mutate 1 to 3 random hyperparameters
    const numMutations = 1 + Math.floor(Math.random() * 3);
    for (let m = 0; m < numMutations; m++) {
      const gene = genes[Math.floor(Math.random() * genes.length)];
      switch (gene) {
        case 'learningRate': {
          const factor = Math.pow(10, (Math.random() - 0.5) * 0.7);
          child.learningRate = Math.min(0.01, Math.max(0.0001, Number((child.learningRate * factor).toPrecision(2))));
          break;
        }
        case 'hiddenLayers':
          child.hiddenLayers = 1 + Math.floor(Math.random() * 3);
          break;
        case 'hiddenUnits':
          child.hiddenUnits = EVO_UNIT_CHOICES[Math.floor(Math.random() * EVO_UNIT_CHOICES.length)];
          break;
        case 'dropoutRate':
          child.dropoutRate = Number(Math.min(0.55, Math.max(0, child.dropoutRate + (Math.random() - 0.5) * 0.24)).toFixed(2));
          break;
        case 'l2Reg':
          child.l2Reg = EVO_L2_CHOICES[Math.floor(Math.random() * EVO_L2_CHOICES.length)];
          break;
        case 'optimizer':
          child.optimizer = EVO_OPT_CHOICES[Math.floor(Math.random() * EVO_OPT_CHOICES.length)];
          break;
        case 'activation':
          child.activation = EVO_ACT_CHOICES[Math.floor(Math.random() * EVO_ACT_CHOICES.length)];
          break;
        case 'augStrength':
          child.augStrength = EVO_AUG_CHOICES[Math.floor(Math.random() * EVO_AUG_CHOICES.length)];
          break;
      }
    }
    return child;
  }

  function evaluateDetailedMetrics(model, xVal, yVal, history, championRef) {
    const paramCount = model.countParams();
    const numClasses = yVal.shape[1];

    const evalStats = tf.tidy(() => {
      const probs = model.predict(xVal);
      const lossT = tf.losses.softmaxCrossEntropy ? null : null;
      const evalOut = model.evaluate(xVal, yVal, { batchSize: Math.min(64, xVal.shape[0]) });
      const valLoss = Array.isArray(evalOut) ? evalOut[0].dataSync()[0] : evalOut.dataSync()[0];

      const probArr = probs.dataSync();
      const trueLabels = yVal.argMax(1).dataSync();
      const n = trueLabels.length;

      let correct = 0;
      let marginSum = 0;
      let highConfWrong = 0;
      const valPresentSet = new Set();
      const predictedSet = new Set();

      for (let i = 0; i < n; i++) {
        const trueCls = trueLabels[i];
        valPresentSet.add(trueCls);

        let top1Idx = 0;
        let top1Prob = -1;
        let top2Prob = -1;
        const base = i * numClasses;
        for (let c = 0; c < numClasses; c++) {
          const p = probArr[base + c];
          if (p > top1Prob) {
            top2Prob = top1Prob;
            top1Prob = p;
            top1Idx = c;
          } else if (p > top2Prob) {
            top2Prob = p;
          }
        }
        predictedSet.add(top1Idx);

        if (top1Idx === trueCls) {
          correct++;
          marginSum += Math.max(0, top1Prob - Math.max(0, top2Prob));
        } else if (top1Prob > 0.80) {
          highConfWrong++;
        }
      }

      const valAcc = n > 0 ? correct / n : 0;
      const avgCorrectMargin = correct > 0 ? marginSum / correct : 0;
      const highConfWrongRate = n > 0 ? highConfWrong / n : 0;
      const classCollapsed = predictedSet.size < valPresentSet.size;

      return {
        valAcc,
        valLoss: Number.isFinite(valLoss) ? valLoss : 5.0,
        avgCorrectMargin,
        highConfWrongRate,
        classCollapsed,
        predictedClasses: predictedSet.size,
        valPresentClasses: valPresentSet.size,
      };
    });

    const lastEpoch = history.length > 0 ? history[history.length - 1] : { acc: evalStats.valAcc };
    const trainAcc = lastEpoch.acc;

    // Exact Reward & Demerit Formula (Section 5)
    const accReward = 100 * evalStats.valAcc;
    const lossReward = 20 * (1 / (1 + Math.max(0, evalStats.valLoss)));
    const marginBonus = 10 * evalStats.avgCorrectMargin;
    const efficiencyBonus = (
      championRef &&
      championRef.metrics &&
      evalStats.valAcc >= championRef.metrics.valAcc - 1e-6 &&
      paramCount < championRef.params
    ) ? 5.0 : 0.0;

    const overfitGap = Math.max(0, trainAcc - evalStats.valAcc);
    const overfitDemerit = overfitGap > 0.10 ? -40 * overfitGap : 0;
    const highConfWrongDemerit = -25 * evalStats.highConfWrongRate;
    const classCollapseDemerit = evalStats.classCollapsed ? -50 : 0;

    // Stagnation Demerit: validation loss increases over the last 3 epochs
    let stagnationDemerit = 0;
    if (history.length >= 3) {
      const l1 = history[history.length - 3].valLoss;
      const l2 = history[history.length - 2].valLoss;
      const l3 = history[history.length - 1].valLoss;
      if (l3 > l1 + 0.002 && l3 >= l2 - 0.001) {
        stagnationDemerit = -10;
      }
    }

    const fitness =
      accReward +
      lossReward +
      marginBonus +
      efficiencyBonus +
      overfitDemerit +
      highConfWrongDemerit +
      classCollapseDemerit +
      stagnationDemerit;

    return {
      ...evalStats,
      trainAcc,
      paramCount,
      accReward,
      lossReward,
      marginBonus,
      efficiencyBonus,
      overfitGap,
      overfitDemerit,
      highConfWrongDemerit,
      classCollapseDemerit,
      stagnationDemerit,
      fitness,
    };
  }

  async function startEvolutionMode() {
    if (state.evo.running) {
      if (state.evo.paused) {
        state.evo.paused = false;
        updateEvoButtons();
        showToast('Evolution Mode resumed');
      }
      return;
    }
    if (state.isTraining) return;

    const cfg = getTrainingConfig();
    let split;
    try {
      split = buildStratifiedSplit(cfg.valSplitPct);
    } catch (err) {
      showToast(err.message, 'warn', 3200);
      return;
    }

    // Automatically keep screen awake for continuous evolution
    if (!state.keepAwake) {
      setKeepScreenAwake(true, true);
    }

    // Dispose any previous champion from an earlier evolution session if different from activeModel
    if (state.evo.championModel && state.evo.championModel !== state.activeModels[state.mode]?.model) {
      try { state.evo.championModel.dispose(); } catch (_) {}
    }

    state.evo.running = true;
    state.evo.paused = false;
    state.evo.stopRequested = false;
    state.evo.generation = 0;
    state.evo.championModel = null;
    state.evo.championFitness = -Infinity;
    state.evo.championDna = null;
    state.evo.championMetrics = null;
    state.evo.championParams = 0;
    state.evo.championLabels = split.labels;
    state.evo.championMode = state.mode;
    state.evo.fitnessHistory = [];
    state.evo.logs = [];
    dom.evoLogList.innerHTML = '';
    updateEvoButtons();
    renderEvoDashboard();

    // Prepare fixed unseen validation tensors + reusable cached augmented pool
    const { xs: xVal, ys: yVal } = itemsToTensors(split.valItems, split.featureDim, split.numClasses, 0);
    let cachedAugItems = [];

    try {
      dom.evoChallengerStatus.textContent = 'Caching aug pool…';
      if (state.mode === 'image') {
        cachedAugItems = await generateAugmentedImageEmbeddings(split.trainItems, 1);
      } else {
        for (const item of split.trainItems) {
          if (!item.spectrogram) continue;
          const augSpec = augmentSpectrogram(item.spectrogram, 0.85);
          cachedAugItems.push({ embedding: extractAudioEmbedding(augSpec), classIdx: item.classIdx });
        }
      }

      const maxGens = Math.max(0, parseInt(dom.evoMaxGenInput.value, 10) || 0);

      while (!state.evo.stopRequested) {
        if (maxGens > 0 && state.evo.generation >= maxGens) {
          showToast(`Reached target ${maxGens} generations!`);
          break;
        }

        while (state.evo.paused && !state.evo.stopRequested) {
          dom.evoChallengerStatus.textContent = 'Paused';
          await sleep(250);
        }
        if (state.evo.stopRequested) break;

        state.evo.generation++;
        const genNum = state.evo.generation;
        const dna = genNum === 1 ? createBaselineDna(cfg) : mutateDna(state.evo.championDna);

        dom.evoGenVal.textContent = String(genNum);
        dom.evoChallengerStatus.textContent = `Gen ${genNum}: ${dna.hiddenLayers}L×${dna.hiddenUnits} ${dna.activation}`;

        // Build generation train tensors (optionally including cached aug pool + feature jitter)
        const useItems = dna.augStrength > 0.05 && cachedAugItems.length > 0
          ? split.trainItems.concat(cachedAugItems)
          : split.trainItems;
        const { xs: xTrain, ys: yTrain } = itemsToTensors(
          useItems, split.featureDim, split.numClasses, dna.augStrength * 0.15
        );

        const challenger = buildNeuralHead({
          featureDim: split.featureDim,
          numClasses: split.numClasses,
          archType: 'mlp',
          hiddenLayers: dna.hiddenLayers,
          hiddenUnits: dna.hiddenUnits,
          activation: dna.activation,
          dropoutRate: dna.dropoutRate,
          l2Reg: dna.l2Reg,
          learningRate: dna.learningRate,
          optimizer: dna.optimizer,
        });

        let genHistory = [];
        let promoted = false;

        try {
          const genCfg = {
            ...cfg,
            batchSize: dna.batchSize || cfg.batchSize,
          };
          state.epochHistory = [];
          genHistory = await trainModelWithEarlyStopping(
            challenger, xTrain, yTrain, xVal, yVal, genCfg,
            (rec, curEp, maxEp) => {
              state.epochHistory.push(rec);
              dom.evoChallengerStatus.textContent = `Gen ${genNum} • Ep ${curEp}/${maxEp}`;
              dom.epochStatsStrip.textContent =
                `Gen ${genNum} Ep ${curEp}: Val Acc ${(rec.valAcc * 100).toFixed(1)}% | Val Loss ${rec.valLoss.toFixed(3)}`;
              drawLossAccChart(state.epochHistory);
            },
            () => state.evo.stopRequested
          );

          if (state.evo.stopRequested) {
            challenger.dispose();
            break;
          }

          const champRef = state.evo.championModel
            ? { metrics: state.evo.championMetrics, params: state.evo.championParams }
            : null;
          const metrics = evaluateDetailedMetrics(challenger, xVal, yVal, genHistory, champRef);

          if (metrics.fitness > state.evo.championFitness) {
            promoted = true;
            const prevChamp = state.evo.championModel;
            state.evo.championModel = challenger;
            state.evo.championFitness = metrics.fitness;
            state.evo.championDna = dna;
            state.evo.championMetrics = metrics;
            state.evo.championParams = metrics.paramCount;

            // Activate Champion immediately in Live Test View (this safely disposes old active model!)
            setActiveModel(state.mode, {
              type: 'layers',
              model: challenger,
              knn: null,
              labels: split.labels,
              featureDim: split.featureDim,
              method: `Evolution Champion (Gen ${genNum})`,
              metrics,
              dna: { ...dna, params: metrics.paramCount },
              name: `${state.mode === 'image' ? 'Vision' : 'Audio'} Evo Gen ${genNum}`,
              mode: state.mode,
            }, prevChamp);

            // Auto-save New Champion to IndexedDB
            await autoSaveChampionToIndexedDB(genNum);
          } else {
            // Immediately dispose losing Challenger tensors!
            challenger.dispose();
          }

          state.evo.fitnessHistory.push({
            gen: genNum,
            challengerFitness: metrics.fitness,
            championFitness: state.evo.championFitness,
            promoted,
          });

          appendEvoLogEntry(genNum, metrics, dna, promoted, state.evo.championFitness);
          renderEvoDashboard();
          drawFitnessChart(state.evo.fitnessHistory);
        } catch (genErr) {
          console.error(`Evolution Gen ${genNum} error:`, genErr);
          if (!promoted) {
            try { challenger.dispose(); } catch (_) {}
          }
        } finally {
          // Strict per-generation temporary tensor disposal
          xTrain.dispose();
          yTrain.dispose();
          updateTensorBadge();
        }

        await tf.nextFrame();
      }
    } finally {
      xVal.dispose();
      yVal.dispose();
      state.evo.running = false;
      state.evo.paused = false;
      state.evo.stopRequested = false;
      dom.evoChallengerStatus.textContent = state.evo.championModel ? 'Complete' : 'Stopped';
      updateEvoButtons();
      updateTensorBadge();
    }
  }

  function appendEvoLogEntry(gen, m, dna, promoted, champFitness) {
    const parts = [];
    parts.push(`+${m.accReward.toFixed(1)} Acc`);
    parts.push(`+${m.lossReward.toFixed(1)} Loss`);
    if (m.marginBonus > 0.5) parts.push(`+${m.marginBonus.toFixed(1)} Margin`);
    if (m.efficiencyBonus > 0) parts.push(`+${m.efficiencyBonus.toFixed(0)} Eff`);
    if (m.overfitDemerit < 0) parts.push(`${m.overfitDemerit.toFixed(1)} Overfit`);
    if (m.highConfWrongDemerit < 0) parts.push(`${m.highConfWrongDemerit.toFixed(1)} HiConfErr`);
    if (m.classCollapseDemerit < 0) parts.push(`${m.classCollapseDemerit} Collapse`);
    if (m.stagnationDemerit < 0) parts.push(`${m.stagnationDemerit} Stagnate`);

    const delta = m.fitness - champFitness;
    const verdict = promoted
      ? 'NEW CHAMPION!'
      : `Lost (${delta.toFixed(1)} vs Champ)`;

    const entry = document.createElement('div');
    entry.className = `evo-log-entry ${promoted ? 'champion' : 'rejected'}`;
    entry.innerHTML = `
      <div class="log-head">
        <span>Gen ${gen} • Fit ${m.fitness.toFixed(1)} (${(m.valAcc * 100).toFixed(1)}%)</span>
        <span class="${promoted ? 'log-tag-champ' : 'log-tag-lost'}">${verdict}</span>
      </div>
      <div class="log-breakdown">${parts.join(' | ')}</div>
      <div class="log-breakdown">DNA: ${dna.hiddenLayers}L×${dna.hiddenUnits} ${dna.activation} | LR ${dna.learningRate} | DO ${dna.dropoutRate} | ${dna.optimizer.toUpperCase()}</div>
    `;
    dom.evoLogList.prepend(entry);
    // Keep log list lean on mobile
    while (dom.evoLogList.children.length > 60) {
      dom.evoLogList.removeChild(dom.evoLogList.lastChild);
    }
  }

  function renderEvoDashboard() {
    dom.evoGenVal.textContent = String(state.evo.generation);
    dom.evoChampFitnessVal.textContent = Number.isFinite(state.evo.championFitness)
      ? state.evo.championFitness.toFixed(1)
      : '—';
    dom.evoChampAccVal.textContent = state.evo.championMetrics
      ? `${(state.evo.championMetrics.valAcc * 100).toFixed(1)}%`
      : '—';

    if (state.evo.championDna) {
      const d = state.evo.championDna;
      const chips = [
        `Layers: ${d.hiddenLayers}×${d.hiddenUnits}`,
        `Act: ${d.activation}`,
        `LR: ${d.learningRate}`,
        `Opt: ${d.optimizer.toUpperCase()}`,
        `Dropout: ${d.dropoutRate}`,
        `L2: ${d.l2Reg}`,
        `Aug: ${d.augStrength}`,
        `Params: ${state.evo.championParams.toLocaleString()}`,
      ];
      dom.evoDnaChips.innerHTML = chips.map((c) => `<span class="dna-chip">${c}</span>`).join('');
    } else {
      dom.evoDnaChips.innerHTML = '<span class="dna-chip">Not evolved yet</span>';
    }
  }

  function updateEvoButtons() {
    if (state.evo.running) {
      dom.evoStartBtn.classList.toggle('hidden', !state.evo.paused);
      dom.evoStartBtn.textContent = '▶ Resume';
      dom.evoPauseBtn.classList.toggle('hidden', state.evo.paused);
      dom.evoStopBtn.classList.remove('hidden');
      dom.evoStateBadge.textContent = state.evo.paused ? 'Paused' : 'Evolving…';
      dom.evoStateBadge.className = `telemetry-pill ${state.evo.paused ? 'pill-loading' : 'pill-running'}`;
    } else {
      dom.evoStartBtn.classList.remove('hidden');
      dom.evoStartBtn.textContent = '▶ Start Evolution';
      dom.evoPauseBtn.classList.add('hidden');
      dom.evoStopBtn.classList.add('hidden');
      dom.evoStateBadge.textContent = state.evo.championModel ? 'Champion Ready' : 'Standby';
      dom.evoStateBadge.className = `telemetry-pill ${state.evo.championModel ? 'pill-ready' : 'pill-neutral'}`;
    }
  }

  // ---------- HiDPI Canvas Charts (Loss/Accuracy & Fitness-over-Generations) ----------
  function prepareCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.round((rect.width || 320) * dpr));
    const h = Math.max(150, Math.round((rect.height || 170) * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#070B15';
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h, dpr };
  }

  function drawLossAccChart(history) {
    const { ctx, w, h, dpr } = prepareCanvas(dom.lossAccChartCanvas);
    const padL = 34 * dpr;
    const padR = 14 * dpr;
    const padT = 14 * dpr;
    const padB = 22 * dpr;
    const cw = w - padL - padR;
    const ch = h - padT - padB;

    // Gridlines
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 1;
    ctx.font = `${10 * dpr}px ui-monospace, monospace`;
    ctx.fillStyle = '#64748B';
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ch * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(`${100 - i * 25}%`, 4 * dpr, y + 3 * dpr);
    }

    if (!history || history.length === 0) {
      ctx.fillStyle = '#64748B';
      ctx.textAlign = 'center';
      ctx.fillText('Loss & Accuracy will plot live per epoch', w / 2, h / 2);
      ctx.textAlign = 'left';
      return;
    }

    const maxLoss = Math.max(1.2, ...history.map((r) => Math.max(r.loss, r.valLoss)));
    const xAt = (idx) => padL + (history.length === 1 ? cw / 2 : (idx / (history.length - 1)) * cw);

    const plotLine = (getVal, maxVal, color, dashed = false) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2 * dpr;
      if (dashed) ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.beginPath();
      history.forEach((r, idx) => {
        const v = Math.max(0, Math.min(maxVal, getVal(r)));
        const x = xAt(idx);
        const y = padT + ch - (v / maxVal) * ch;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    plotLine((r) => r.loss, maxLoss, '#F59E0B', true);
    plotLine((r) => r.valLoss, maxLoss, '#F43F5E', false);
    plotLine((r) => r.acc, 1, '#38BDF8', true);
    plotLine((r) => r.valAcc, 1, '#10B981', false);

    ctx.fillStyle = '#94A3B8';
    ctx.fillText(`Ep 1`, padL, h - 6 * dpr);
    ctx.textAlign = 'right';
    ctx.fillText(`Ep ${history.length}`, w - padR, h - 6 * dpr);
    ctx.textAlign = 'left';
  }

  function drawFitnessChart(points) {
    const { ctx, w, h, dpr } = prepareCanvas(dom.fitnessChartCanvas);
    const padL = 38 * dpr;
    const padR = 14 * dpr;
    const padT = 14 * dpr;
    const padB = 22 * dpr;
    const cw = w - padL - padR;
    const ch = h - padT - padB;

    if (!points || points.length === 0) {
      ctx.fillStyle = '#64748B';
      ctx.font = `${10 * dpr}px ui-monospace, monospace`;
      ctx.textAlign = 'center';
      ctx.fillText('Fitness-over-Generations curve appears here', w / 2, h / 2);
      ctx.textAlign = 'left';
      return;
    }

    const vals = points.flatMap((p) => [p.challengerFitness, p.championFitness]);
    const minY = Math.floor(Math.min(...vals, 0) / 10) * 10;
    const maxY = Math.max(minY + 20, Math.ceil(Math.max(...vals, 100) / 10) * 10);
    const yAt = (v) => padT + ch - ((v - minY) / (maxY - minY)) * ch;
    const xAt = (idx) => padL + (points.length === 1 ? cw / 2 : (idx / (points.length - 1)) * cw);

    // Gridlines
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 1;
    ctx.font = `${10 * dpr}px ui-monospace, monospace`;
    ctx.fillStyle = '#64748B';
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ch * i) / 4;
      const labelVal = maxY - ((maxY - minY) * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(labelVal.toFixed(0), 4 * dpr, y + 3 * dpr);
    }

    // Champion rising line
    ctx.strokeStyle = '#10B981';
    ctx.lineWidth = 2.4 * dpr;
    ctx.beginPath();
    points.forEach((p, idx) => {
      const x = xAt(idx);
      const y = yAt(p.championFitness);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Challenger dots
    points.forEach((p, idx) => {
      const x = xAt(idx);
      const y = yAt(p.challengerFitness);
      ctx.fillStyle = p.promoted ? '#10B981' : '#F59E0B';
      ctx.beginPath();
      ctx.arc(x, y, (p.promoted ? 4.2 : 2.8) * dpr, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = '#94A3B8';
    ctx.fillText('Gen 1', padL, h - 6 * dpr);
    ctx.textAlign = 'right';
    ctx.fillText(`Gen ${points[points.length - 1].gen}`, w - padR, h - 6 * dpr);
    ctx.textAlign = 'left';
  }

  // ---------- Active Model Management & Live Test View ----------
  function setActiveModel(mode, modelObj, explicitOldModelToDispose = null) {
    const prev = state.activeModels[mode];
    if (prev && prev.model && prev.model !== modelObj.model && prev.model !== state.evo.championModel) {
      try { prev.model.dispose(); } catch (_) {}
    }
    if (prev && prev.knn && prev.knn !== modelObj.knn) {
      try { prev.knn.dispose(); } catch (_) {}
    }
    if (explicitOldModelToDispose && explicitOldModelToDispose !== modelObj.model) {
      try { explicitOldModelToDispose.dispose(); } catch (_) {}
    }

    state.activeModels[mode] = modelObj;
    refreshTestViewControls();
  }

  function getActiveModel() {
    return state.activeModels[state.mode];
  }

  function refreshTestViewControls() {
    const active = getActiveModel();
    const hasModel = Boolean(active);

    dom.testPauseResumeBtn.disabled = !hasModel;
    dom.saveCurrentModelBtn.disabled = !hasModel;
    dom.exportJsonBtn.disabled = !hasModel;
    dom.exportZipBtn.disabled = !hasModel;
    dom.testSingleImageBtn.disabled = !hasModel;
    dom.testSingleAudioBtn.disabled = !hasModel;

    dom.liveImageTestStage.classList.toggle('hidden', state.mode !== 'image');
    dom.liveAudioTestStage.classList.toggle('hidden', state.mode !== 'audio');

    if (hasModel) {
      const accStr = active.metrics && typeof active.metrics.valAcc === 'number'
        ? ` • Val ${(active.metrics.valAcc * 100).toFixed(1)}%`
        : '';
      dom.activeModelSubtitle.textContent = `${active.method} (${active.labels.length} classes${accStr})`;
      if (!dom.saveModelNameInput.value.trim()) {
        dom.saveModelNameInput.value = active.name || `${state.mode === 'image' ? 'Vision' : 'Audio'} Model`;
      }
      renderPredictionBars(active.labels.map((label) => ({ label, prob: 0 })));
    } else {
      dom.activeModelSubtitle.textContent = `No ${state.mode === 'image' ? 'Image/Video' : 'Audio'} model trained or loaded yet`;
      dom.predictionBarsContainer.innerHTML =
        '<div class="empty-prediction-hint">Train a model or load one from the Offline Vault below.</div>';
    }

    dom.testPauseResumeBtn.textContent = state.testRunning ? 'Pause Live' : 'Start Live';
  }

  function renderPredictionBars(results) {
    // Sort descending 0%-100% with top class highlighted
    const sorted = [...results].sort((a, b) => b.prob - a.prob);
    dom.predictionBarsContainer.innerHTML = sorted.map((item, idx) => {
      const pct = Math.max(0, Math.min(100, item.prob * 100));
      const isTop = idx === 0 && pct >= 1;
      return `
        <div class="pred-row ${isTop ? 'top-class' : ''}">
          <div class="pred-row-head">
            <span class="pred-label">${isTop ? '★ ' : ''}${escapeHtml(item.label)}</span>
            <span class="mono-text">${pct.toFixed(1)}%</span>
          </div>
          <div class="pred-bar-track">
            <div class="pred-bar-fill" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    }).join('');
  }

  async function classifyEmbedding(active, embeddingFloat32) {
    if (active.type === 'knn' && active.knn) {
      const embT = tf.tensor1d(embeddingFloat32);
      try {
        const res = await active.knn.predictClass(embT, 5);
        return active.labels.map((label, idx) => ({
          label,
          prob: (res.confidences && typeof res.confidences[idx] === 'number')
            ? res.confidences[idx]
            : ((res.confidences && typeof res.confidences[String(idx)] === 'number') ? res.confidences[String(idx)] : 0),
        }));
      } finally {
        embT.dispose();
      }
    }

    if (active.type === 'layers' && active.model) {
      const probs = tf.tidy(() => {
        const x = tf.tensor2d(embeddingFloat32, [1, active.featureDim]);
        const out = active.model.predict(x);
        return Array.from(out.dataSync());
      });
      return active.labels.map((label, idx) => ({
        label,
        prob: probs[idx] || 0,
      }));
    }
    return [];
  }

  async function toggleLiveTest() {
    if (state.testRunning) {
      stopTestStreams();
      return;
    }
    const active = getActiveModel();
    if (!active) {
      showToast('Train or load a model first', 'warn');
      return;
    }

    closeCaptureDock();
    state.testRunning = true;
    dom.testPauseResumeBtn.textContent = 'Pause Live';

    if (state.mode === 'image') {
      await loadMobileNetBackbone();
      await startLiveImageTest();
    } else {
      await loadAudioBackbone();
      await startLiveAudioTest();
    }
  }

  async function startLiveImageTest() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: state.testFacingMode }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      state.testStream = stream;
      dom.testVideo.srcObject = stream;
      dom.testVideo.classList.toggle('mirrored', state.testFacingMode === 'user');
      dom.testPausedOverlay.classList.add('hidden');
      await dom.testVideo.play();

      const loop = async () => {
        if (!state.testRunning) return;
        state.testRaf = requestAnimationFrame(loop);

        const now = performance.now();
        if (state.testInferring || now - state.lastTestFrameTs < 110) return;
        const active = getActiveModel();
        if (!active || !state.mobilenetModel || dom.testVideo.readyState < 2 || !dom.testVideo.videoWidth) return;

        state.testInferring = true;
        const t0 = performance.now();
        try {
          const mirror = state.testFacingMode === 'user';
          const { embedding } = extractImageEmbeddingFromSource(
            dom.testVideo, dom.testVideo.videoWidth, dom.testVideo.videoHeight, mirror
          );
          if (embedding.length === active.featureDim) {
            const preds = await classifyEmbedding(active, embedding);
            renderPredictionBars(preds);
          }
          const ms = Math.max(1, Math.round(performance.now() - t0));
          dom.inferenceFpsBadge.textContent = `${ms}ms • ${(1000 / Math.max(110, ms)).toFixed(0)} fps`;
        } catch (err) {
          console.warn('Live inference error:', err);
        } finally {
          state.lastTestFrameTs = performance.now();
          state.testInferring = false;
        }
      };
      loop();
    } catch (err) {
      stopTestStreams();
      showToast('Camera unavailable for Live Test. Try "Test Single Photo".', 'error', 3500);
    }
  }

  async function startLiveAudioTest() {
    const ok = await startMicCapture(dom.testWaveCanvas, dom.testVolumeFill);
    if (!ok) {
      stopTestStreams();
      return;
    }
    dom.audioInferenceBadge.textContent = 'Listening…';

    state.testAudioTimer = setInterval(async () => {
      if (!state.testRunning || state.testInferring || !state.micAnalyser) return;
      const active = getActiveModel();
      if (!active) return;

      state.testInferring = true;
      try {
        const pcm = getLatestOneSecondPcm();
        const spec = computeSpectrogramFromPcm(pcm, state.micSampleRate);
        const embedding = extractAudioEmbedding(spec);
        if (embedding.length === active.featureDim) {
          const preds = await classifyEmbedding(active, embedding);
          renderPredictionBars(preds);
          dom.audioInferenceBadge.textContent = 'Live ✓';
        }
      } catch (err) {
        console.warn('Live audio inference error:', err);
      } finally {
        state.testInferring = false;
      }
    }, 320);
  }

  function stopTestStreams() {
    state.testRunning = false;
    state.testInferring = false;
    if (state.testRaf) {
      cancelAnimationFrame(state.testRaf);
      state.testRaf = null;
    }
    if (state.testAudioTimer) {
      clearInterval(state.testAudioTimer);
      state.testAudioTimer = null;
    }
    if (state.testStream) {
      state.testStream.getTracks().forEach((t) => t.stop());
      state.testStream = null;
    }
    if (dom.testVideo) dom.testVideo.srcObject = null;
    if (dom.testPausedOverlay) dom.testPausedOverlay.classList.remove('hidden');
    if (dom.inferenceFpsBadge) dom.inferenceFpsBadge.textContent = 'Paused';
    if (dom.audioInferenceBadge) dom.audioInferenceBadge.textContent = 'Paused';
    if (state.activeTab === 'tabTest') stopMicCapture();
    if (dom.testPauseResumeBtn) dom.testPauseResumeBtn.textContent = 'Start Live';
  }

  async function testSingleUploadedImage(files) {
    const active = getActiveModel();
    if (!files || !files.length || !active) return;
    await loadMobileNetBackbone();
    const url = URL.createObjectURL(files[0]);
    try {
      const img = await new Promise((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = reject;
        el.src = url;
      });
      const { embedding } = extractImageEmbeddingFromSource(img, img.naturalWidth, img.naturalHeight, false);
      const preds = await classifyEmbedding(active, embedding);
      renderPredictionBars(preds);
      showToast(`Tested photo "${files[0].name}"`);
    } catch (err) {
      showToast('Could not classify selected photo', 'error');
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function testSingleUploadedAudio(files) {
    const active = getActiveModel();
    if (!files || !files.length || !active) return;
    await loadAudioBackbone();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    try {
      const buf = await files[0].arrayBuffer();
      const decoded = await ctx.decodeAudioData(buf.slice(0));
      const pcm = decoded.getChannelData(0);
      const spec = computeSpectrogramFromPcm(pcm, decoded.sampleRate);
      const embedding = extractAudioEmbedding(spec);
      const preds = await classifyEmbedding(active, embedding);
      renderPredictionBars(preds);
      showToast(`Tested audio "${files[0].name}"`);
    } catch (err) {
      showToast('Could not decode or classify audio file', 'error');
    } finally {
      try { await ctx.close(); } catch (_) {}
    }
  }

  // ---------- IndexedDB Offline Vault + .JSON & .ZIP Serialization ----------
  function openStudioDb() {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(IDB_NAME, IDB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }

  function base64ToUint8Array(base64) {
    const bin = atob(base64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  async function serializeActiveModelRecord(active, customName, customId = null) {
    const record = {
      schemaVersion: 1,
      id: customId || `mdl_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
      name: (customName || active.name || 'Pocket Trainer Model').trim(),
      mode: active.mode,
      type: active.type,
      method: active.method,
      labels: [...active.labels],
      featureDim: active.featureDim,
      metrics: active.metrics || {},
      dna: active.dna || {},
      createdAt: new Date().toISOString(),
    };

    if (active.type === 'layers' && active.model) {
      let artifacts = null;
      await active.model.save(tf.io.withSaveHandler(async (a) => {
        artifacts = a;
        return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
      }));
      record.modelTopology = artifacts.modelTopology;
      record.weightSpecs = artifacts.weightSpecs;
      record.weightDataBase64 = arrayBufferToBase64(artifacts.weightData);
    } else if (active.type === 'knn' && active.knn) {
      const ds = active.knn.getClassifierDataset();
      const serializedDs = {};
      Object.keys(ds).forEach((key) => {
        const t = ds[key];
        serializedDs[key] = {
          shape: t.shape,
          data: Array.from(t.dataSync()),
        };
      });
      record.knnDataset = serializedDs;
    }
    return record;
  }

  async function deserializeModelRecord(record) {
    if (!record || !Array.isArray(record.labels) || !record.type) {
      throw new Error('Invalid Pocket Trainer model format');
    }

    if (record.type === 'layers') {
      const weightBytes = base64ToUint8Array(record.weightDataBase64);
      const model = await tf.loadLayersModel(tf.io.fromMemory({
        modelTopology: record.modelTopology,
        weightSpecs: record.weightSpecs,
        weightData: weightBytes.buffer,
      }));
      return {
        type: 'layers',
        model,
        knn: null,
        labels: record.labels,
        featureDim: record.featureDim,
        method: record.method || 'Loaded Neural Model',
        metrics: record.metrics || {},
        dna: record.dna || {},
        name: record.name,
        mode: record.mode || 'image',
      };
    }

    if (record.type === 'knn' && record.knnDataset) {
      if (!window.knnClassifier) throw new Error('KNN library unavailable');
      const knn = knnClassifier.create();
      const datasetObj = {};
      Object.keys(record.knnDataset).forEach((key) => {
        const entry = record.knnDataset[key];
        datasetObj[key] = tf.tensor(entry.data, entry.shape, 'float32');
      });
      knn.setClassifierDataset(datasetObj);
      return {
        type: 'knn',
        model: null,
        knn,
        labels: record.labels,
        featureDim: record.featureDim,
        method: record.method || 'Loaded KNN Model',
        metrics: record.metrics || {},
        dna: record.dna || {},
        name: record.name,
        mode: record.mode || 'image',
      };
    }
    throw new Error('Unsupported model payload');
  }

  async function putModelInIndexedDB(record) {
    const db = await openStudioDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(record);
      tx.oncomplete = () => { db.close(); resolve(); };
      tx.onerror = () => { db.close(); reject(tx.error); };
    });
  }

  async function getAllModelsFromIndexedDB() {
    const db = await openStudioDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).getAll();
      req.onsuccess = () => { db.close(); resolve(req.result || []); };
      req.onerror = () => { db.close(); reject(req.error); };
    });
  }

  async function deleteModelFromIndexedDB(id) {
    const db = await openStudioDb();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).delete(id);
      tx.oncomplete = () => { db.close(); resolve(); };
      tx.onerror = () => { db.close(); reject(tx.error); };
    });
  }

  async function autoSaveChampionToIndexedDB(genNum) {
    const active = state.activeModels[state.evo.championMode];
    if (!active) return;
    try {
      const id = `champion_auto_${state.evo.championMode}`;
      const record = await serializeActiveModelRecord(
        active,
        `Champion (${state.evo.championMode === 'image' ? 'Vision' : 'Audio'} Gen ${genNum})`,
        id
      );
      await putModelInIndexedDB(record);
      await renderSavedModelsList();
    } catch (err) {
      console.warn('Auto-save champion warning:', err);
    }
  }

  async function renderSavedModelsList() {
    try {
      const models = await getAllModelsFromIndexedDB();
      models.sort((a, b) => new Date(b.createdAt) - new Date(a.createdAt));

      if (models.length === 0) {
        dom.savedModelsList.innerHTML = '<div class="empty-prediction-hint">No models saved in IndexedDB yet.</div>';
        return;
      }

      dom.savedModelsList.innerHTML = '';
      models.forEach((m) => {
        const item = document.createElement('div');
        item.className = 'saved-model-item';
        const accPct = m.metrics && typeof m.metrics.valAcc === 'number'
          ? `${(m.metrics.valAcc * 100).toFixed(1)}%`
          : '—';
        const fitStr = m.metrics && typeof m.metrics.fitness === 'number'
          ? ` • Fit ${m.metrics.fitness.toFixed(1)}`
          : '';
        item.innerHTML = `
          <div class="saved-model-meta">
            <strong>${escapeHtml(m.name)}</strong>
            <span>${m.mode === 'audio' ? 'Audio' : 'Image/Video'} • ${m.labels.length} cls • Acc ${accPct}${fitStr}</span>
          </div>
          <div class="saved-model-actions">
            <button class="btn-chip btn-chip-primary" type="button" data-load-id="${m.id}">Load</button>
            <button class="icon-btn icon-btn-danger" type="button" data-del-id="${m.id}" aria-label="Delete saved model">🗑</button>
          </div>
        `;

        item.querySelector('[data-load-id]').addEventListener('click', async () => {
          try {
            const loaded = await deserializeModelRecord(m);
            if (loaded.mode !== state.mode) {
              await switchMode(loaded.mode);
            }
            setActiveModel(loaded.mode, loaded);
            showToast(`Loaded "${m.name}" (${loaded.labels.join(', ')})`);
          } catch (err) {
            showToast(`Failed to load model: ${err.message}`, 'error');
          }
        });

        item.querySelector('[data-del-id]').addEventListener('click', async () => {
          await deleteModelFromIndexedDB(m.id);
          await renderSavedModelsList();
          showToast(`Deleted "${m.name}"`);
        });

        dom.savedModelsList.appendChild(item);
      });
    } catch (err) {
      console.error('IndexedDB list error:', err);
    }
  }

  // ---------- Zero-Dependency Standard ZIP Builder & Parser (Store + CRC-32) ----------
  const CRC32_TABLE = (() => {
    const tbl = new Uint32Array(256);
    for (let i = 0; i < 256; i++) {
      let c = i;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
      tbl[i] = c >>> 0;
    }
    return tbl;
  })();

  function crc32(bytes) {
    let crc = 0xffffffff;
    for (let i = 0; i < bytes.length; i++) {
      crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
    }
    return (crc ^ 0xffffffff) >>> 0;
  }

  function buildZipBytes(filesMap) {
    const enc = new TextEncoder();
    const localParts = [];
    const centralParts = [];
    let offset = 0;

    for (const [filename, content] of Object.entries(filesMap)) {
      const nameBytes = enc.encode(filename);
      const dataBytes = content instanceof Uint8Array ? content : enc.encode(content);
      const crc = crc32(dataBytes);
      const size = dataBytes.length;

      // Local File Header (30 bytes + name)
      const localHdr = new Uint8Array(30 + nameBytes.length);
      const lv = new DataView(localHdr.buffer);
      lv.setUint32(0, 0x04034b50, true);
      lv.setUint16(4, 20, true);
      lv.setUint16(6, 0, true);
      lv.setUint16(8, 0, true); // Store (uncompressed)
      lv.setUint32(14, crc, true);
      lv.setUint32(18, size, true);
      lv.setUint32(22, size, true);
      lv.setUint16(26, nameBytes.length, true);
      localHdr.set(nameBytes, 30);

      localParts.push(localHdr, dataBytes);

      // Central Directory Header (46 bytes + name)
      const centralHdr = new Uint8Array(46 + nameBytes.length);
      const cv = new DataView(centralHdr.buffer);
      cv.setUint32(0, 0x02014b50, true);
      cv.setUint16(4, 20, true);
      cv.setUint16(6, 20, true);
      cv.setUint16(8, 0, true);
      cv.setUint16(10, 0, true);
      cv.setUint32(16, crc, true);
      cv.setUint32(20, size, true);
      cv.setUint32(24, size, true);
      cv.setUint16(28, nameBytes.length, true);
      cv.setUint32(42, offset, true);
      centralHdr.set(nameBytes, 46);
      centralParts.push(centralHdr);

      offset += localHdr.length + size;
    }

    const centralSize = centralParts.reduce((s, p) => s + p.length, 0);
    const eocd = new Uint8Array(22);
    const ev = new DataView(eocd.buffer);
    ev.setUint32(0, 0x06054b50, true);
    ev.setUint16(8, Object.keys(filesMap).length, true);
    ev.setUint16(10, Object.keys(filesMap).length, true);
    ev.setUint32(12, centralSize, true);
    ev.setUint32(16, offset, true);

    const totalLen = offset + centralSize + eocd.length;
    const zip = new Uint8Array(totalLen);
    let pos = 0;
    for (const part of localParts) { zip.set(part, pos); pos += part.length; }
    for (const part of centralParts) { zip.set(part, pos); pos += part.length; }
    zip.set(eocd, pos);
    return zip;
  }

  function parseUncompressedZip(buffer) {
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    const dec = new TextDecoder();
    const files = {};
    let pos = 0;

    while (pos + 30 <= bytes.length) {
      const sig = view.getUint32(pos, true);
      if (sig !== 0x04034b50) break;
      const compression = view.getUint16(pos + 8, true);
      const compSize = view.getUint32(pos + 18, true);
      const nameLen = view.getUint16(pos + 26, true);
      const extraLen = view.getUint16(pos + 28, true);
      const name = dec.decode(bytes.subarray(pos + 30, pos + 30 + nameLen));
      const dataStart = pos + 30 + nameLen + extraLen;
      const dataEnd = dataStart + compSize;
      if (compression !== 0) {
        throw new Error('Only uncompressed Pocket Trainer .zip archives are supported');
      }
      files[name] = bytes.slice(dataStart, dataEnd);
      pos = dataEnd;
    }
    return files;
  }

  function exportBytesToDevice(filename, mimeType, bytes) {
    if (window.PocketTrainerBridge && typeof window.PocketTrainerBridge.saveExportedFile === 'function') {
      const base64 = arrayBufferToBase64(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
      window.PocketTrainerBridge.saveExportedFile(filename, mimeType, base64);
      return;
    }
    // Browser fallback
    const blob = new Blob([bytes], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast(`Exported ${filename}`);
  }

  async function handleExportModel(format) {
    const active = getActiveModel();
    if (!active) return;

    const cleanSlug = (dom.saveModelNameInput.value.trim() || active.name || 'pocket-trainer-model')
      .toLowerCase().replace(/[^a-z0-9-_]+/g, '-');
    const record = await serializeActiveModelRecord(active, dom.saveModelNameInput.value.trim() || active.name);

    if (format === 'json') {
      const enc = new TextEncoder();
      const bytes = enc.encode(JSON.stringify(record, null, 2));
      exportBytesToDevice(`${cleanSlug}.json`, 'application/json', bytes);
    } else {
      const files = {
        'manifest.json': JSON.stringify({
          schemaVersion: record.schemaVersion,
          name: record.name,
          mode: record.mode,
          type: record.type,
          method: record.method,
          labels: record.labels,
          featureDim: record.featureDim,
          metrics: record.metrics,
          dna: record.dna,
          createdAt: record.createdAt,
        }, null, 2),
      };
      if (record.type === 'layers') {
        files['model.json'] = JSON.stringify({
          modelTopology: record.modelTopology,
          weightsManifest: [{ paths: ['weights.bin'], weights: record.weightSpecs }],
        }, null, 2);
        files['weights.bin'] = base64ToUint8Array(record.weightDataBase64);
      } else {
        files['knn-dataset.json'] = JSON.stringify(record.knnDataset);
      }
      const zipBytes = buildZipBytes(files);
      exportBytesToDevice(`${cleanSlug}.zip`, 'application/zip', zipBytes);
    }
  }

  async function handleImportModelFile(files) {
    if (!files || !files.length) return;
    const file = files[0];
    try {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let record;

      // Detect ZIP magic header 'PK\x03\x04'
      if (bytes.length >= 4 && bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 0x03 && bytes[3] === 0x04) {
        const entries = parseUncompressedZip(buf);
        const dec = new TextDecoder();
        if (!entries['manifest.json']) throw new Error('Missing manifest.json in zip');
        const manifest = JSON.parse(dec.decode(entries['manifest.json']));
        record = { ...manifest, id: `mdl_imp_${Date.now()}` };

        if (record.type === 'layers') {
          const modelJson = JSON.parse(dec.decode(entries['model.json']));
          record.modelTopology = modelJson.modelTopology;
          record.weightSpecs = modelJson.weightsManifest[0].weights;
          record.weightDataBase64 = arrayBufferToBase64(entries['weights.bin'].buffer);
        } else if (entries['knn-dataset.json']) {
          record.knnDataset = JSON.parse(dec.decode(entries['knn-dataset.json']));
        }
      } else {
        const text = new TextDecoder().decode(bytes);
        record = JSON.parse(text);
        record.id = `mdl_imp_${Date.now()}`;
      }

      const loaded = await deserializeModelRecord(record);
      await putModelInIndexedDB(record);
      if (loaded.mode !== state.mode) {
        await switchMode(loaded.mode);
      }
      setActiveModel(loaded.mode, loaded);
      await renderSavedModelsList();
      showToast(`Imported "${record.name}" (${loaded.labels.length} classes)!`);
    } catch (err) {
      console.error('Import error:', err);
      showToast(`Import failed: ${err.message}`, 'error', 3600);
    }
  }

  // ---------- Mode & Tab Switching ----------
  async function switchMode(newMode) {
    if (state.mode === newMode) return;
    if (state.isTraining || state.evo.running) {
      showToast('Stop active training or evolution before switching modes', 'warn');
      return;
    }
    closeCaptureDock();
    stopTestStreams();
    state.mode = newMode;

    dom.modeImageBtn.classList.toggle('active', newMode === 'image');
    dom.modeImageBtn.setAttribute('aria-selected', String(newMode === 'image'));
    dom.modeAudioBtn.classList.toggle('active', newMode === 'audio');
    dom.modeAudioBtn.setAttribute('aria-selected', String(newMode === 'audio'));

    renderClassList();
    refreshTestViewControls();
    await ensureBackboneForCurrentMode();
  }

  function switchTab(tabId) {
    if (state.activeTab === tabId) return;
    if (state.activeTab === 'tabCollect') closeCaptureDock();
    if (state.activeTab === 'tabTest') stopTestStreams();

    state.activeTab = tabId;
    document.querySelectorAll('.tab-panel').forEach((sec) => {
      sec.classList.toggle('active', sec.id === tabId);
    });
    document.querySelectorAll('.nav-tab').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.tab === tabId);
    });

    if (tabId === 'tabTrain') {
      setTimeout(() => {
        drawLossAccChart(state.epochHistory);
        drawFitnessChart(state.evo.fitnessHistory);
      }, 30);
    } else if (tabId === 'tabTest') {
      refreshTestViewControls();
      renderSavedModelsList();
    }
  }

  function selectTrainingMethod(method) {
    state.trainingMethod = method;
    dom.methodSelectorGrid.querySelectorAll('.method-card').forEach((card) => {
      card.classList.toggle('active', card.dataset.method === method);
    });

    const isEvo = method === 'evolution';
    const showMlpOptions = method === 'mlp' || method === 'augmented';
    dom.mlpOptionsCard.classList.toggle('hidden', !showMlpOptions);
    dom.augStrengthField.classList.toggle('hidden', method !== 'augmented');
    dom.standardTrainControls.classList.toggle('hidden', isEvo);
    dom.evolutionDashboard.classList.toggle('hidden', !isEvo);

    if (isEvo) {
      setTimeout(() => drawFitnessChart(state.evo.fitnessHistory), 30);
    }
  }

  // ---------- Event Wiring ----------
  function bindEvents() {
    dom.keepAwakeBtn.addEventListener('click', () => setKeepScreenAwake(!state.keepAwake));
    dom.modeImageBtn.addEventListener('click', () => switchMode('image'));
    dom.modeAudioBtn.addEventListener('click', () => switchMode('audio'));
    dom.retryBackboneBtn.addEventListener('click', () => ensureBackboneForCurrentMode());

    document.querySelectorAll('.nav-tab').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    });

    dom.goToTrainBtn.addEventListener('click', () => switchTab('tabTrain'));

    dom.addClassBtn.addEventListener('click', () => {
      const classes = getCurrentClasses();
      const idx = classes.length;
      classes.push(createClassObj(`Class ${idx + 1}`, idx));
      renderClassList();
    });

    // Capture Dock controls
    dom.closeCaptureDockBtn.addEventListener('click', closeCaptureDock);

    dom.flipCollectCamBtn.addEventListener('click', async () => {
      state.collectFacingMode = state.collectFacingMode === 'environment' ? 'user' : 'environment';
      await startCollectCameraStream();
    });

    dom.singleSnapBtn.addEventListener('click', () => {
      if (captureSingleCameraFrame()) {
        showToast('Photo captured!', 'info', 900);
      }
    });

    // Hold to Burst-Capture pointer handlers
    dom.holdBurstBtn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      startBurstCapture();
    });
    ['pointerup', 'pointerleave', 'pointercancel'].forEach((evt) => {
      dom.holdBurstBtn.addEventListener(evt, stopBurstCapture);
    });

    // Audio Capture Dock controls
    dom.recordOneSecBtn.addEventListener('click', () => {
      state.holdAudioActive = false;
      recordOneSecondAudioClip();
    });

    dom.holdRecordAudioBtn.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      state.holdAudioActive = true;
      dom.holdRecordAudioBtn.classList.add('holding');
      recordOneSecondAudioClip();
    });
    ['pointerup', 'pointerleave', 'pointercancel'].forEach((evt) => {
      dom.holdRecordAudioBtn.addEventListener(evt, () => {
        state.holdAudioActive = false;
        dom.holdRecordAudioBtn.classList.remove('holding');
      });
    });

    // Hidden file inputs
    dom.hiddenImageInput.addEventListener('change', (e) => handleImageFilesSelected(e.target.files));
    dom.hiddenVideoInput.addEventListener('change', (e) => handleVideoFileSelected(e.target.files));
    dom.hiddenAudioInput.addEventListener('change', (e) => handleAudioFilesSelected(e.target.files));
    dom.hiddenTestImageInput.addEventListener('change', (e) => testSingleUploadedImage(e.target.files));
    dom.hiddenTestAudioInput.addEventListener('change', (e) => testSingleUploadedAudio(e.target.files));
    dom.hiddenImportModelInput.addEventListener('change', (e) => handleImportModelFile(e.target.files));

    // Video Extraction Modal
    dom.videoFpsRange.addEventListener('input', updateVideoFrameEstimate);
    dom.closeVideoModalBtn.addEventListener('click', closeVideoModal);
    dom.cancelVideoExtractBtn.addEventListener('click', closeVideoModal);
    dom.confirmVideoExtractBtn.addEventListener('click', confirmExtractVideoFrames);

    // Training Method Selector
    dom.methodSelectorGrid.addEventListener('click', (e) => {
      const card = e.target.closest('.method-card');
      if (!card) return;
      if (state.isTraining || state.evo.running) {
        showToast('Stop current run before changing training method', 'warn');
        return;
      }
      selectTrainingMethod(card.dataset.method);
    });

    // Training Parameter live summary updates
    [
      dom.epochsRange, dom.stepsPerEpochInput, dom.batchSizeSelect,
      dom.learningRateSelect, dom.optimizerSelect, dom.valSplitRange,
      dom.mlpDropoutInput,
    ].forEach((el) => el.addEventListener('input', updateParamsSummaryText));

    // Standard Training Controls
    dom.startTrainBtn.addEventListener('click', startStandardTraining);
    dom.stopTrainBtn.addEventListener('click', () => {
      state.stopTrainRequested = true;
      dom.trainStatusText.textContent = 'Stopping after current epoch…';
    });

    // Evolution Mode Controls
    dom.evoStartBtn.addEventListener('click', startEvolutionMode);
    dom.evoPauseBtn.addEventListener('click', () => {
      if (state.evo.running) {
        state.evo.paused = true;
        updateEvoButtons();
        showToast('Evolution paused after current generation');
      }
    });
    dom.evoStopBtn.addEventListener('click', () => {
      state.evo.stopRequested = true;
      state.evo.paused = false;
      dom.evoChallengerStatus.textContent = 'Stopping…';
      showToast('Stopping Evolution Mode…');
    });
    dom.clearEvoLogBtn.addEventListener('click', () => {
      dom.evoLogList.innerHTML = '<div class="evo-log-empty">Log cleared.</div>';
    });

    // Live Test View controls
    dom.testPauseResumeBtn.addEventListener('click', toggleLiveTest);
    dom.flipTestCamBtn.addEventListener('click', async () => {
      state.testFacingMode = state.testFacingMode === 'environment' ? 'user' : 'environment';
      if (state.testRunning && state.mode === 'image') {
        stopTestStreams();
        await toggleLiveTest();
      }
    });
    dom.testSingleImageBtn.addEventListener('click', () => {
      dom.hiddenTestImageInput.value = '';
      dom.hiddenTestImageInput.click();
    });
    dom.testSingleAudioBtn.addEventListener('click', () => {
      dom.hiddenTestAudioInput.value = '';
      dom.hiddenTestAudioInput.click();
    });

    // Offline Vault controls
    dom.saveCurrentModelBtn.addEventListener('click', async () => {
      const active = getActiveModel();
      if (!active) return;
      try {
        const name = dom.saveModelNameInput.value.trim() || active.name || 'Saved Model';
        const record = await serializeActiveModelRecord(active, name);
        await putModelInIndexedDB(record);
        await renderSavedModelsList();
        showToast(`Saved "${name}" to IndexedDB!`);
      } catch (err) {
        showToast(`Save failed: ${err.message}`, 'error');
      }
    });

    dom.exportJsonBtn.addEventListener('click', () => handleExportModel('json'));
    dom.exportZipBtn.addEventListener('click', () => handleExportModel('zip'));
    dom.importModelBtn.addEventListener('click', () => {
      dom.hiddenImportModelInput.value = '';
      dom.hiddenImportModelInput.click();
    });

    window.addEventListener('resize', () => {
      if (state.activeTab === 'tabTrain') {
        drawLossAccChart(state.epochHistory);
        drawFitnessChart(state.evo.fitnessHistory);
      }
    });
  }

  // ---------- Bootstrap ----------
  async function bootstrap() {
    cacheDom();
    bindEvents();
    updateParamsSummaryText();
    renderClassList();
    selectTrainingMethod('linear');
    refreshTestViewControls();
    drawLossAccChart([]);
    drawFitnessChart([]);
    await renderSavedModelsList();
    await initTfEngine();
  }

  document.addEventListener('DOMContentLoaded', bootstrap);
})();
