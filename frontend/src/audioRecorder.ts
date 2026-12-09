import { Capacitor, registerPlugin } from "@capacitor/core";

interface MicPermissionPlugin {
  requestAudioPermission(): Promise<{ granted: boolean }>;
}

const NativeMicPermission = registerPlugin<MicPermissionPlugin>("NativeMicPermission");

export interface RecordedAudio {
  blob: Blob;
  filename: string;
  durationSeconds: number;
  mimeType: string;
}

export interface LiveVoiceTelemetry {
  bars: number[];
  pitchHz: number | null;
  level: number;
  voiced: boolean;
}

export interface RecorderSession {
  stop: () => Promise<RecordedAudio>;
  cancel: () => void;
}

function detectLivePitchHz(frame: Float32Array, sampleRate: number): number | null {
  const n = frame.length;
  let energy = 0;
  for (let i = 0; i < n; i++) {
    energy += frame[i] * frame[i];
  }
  const rms = Math.sqrt(energy / n);
  if (rms < 0.004) {
    return null;
  }

  const minLag = Math.max(20, Math.floor(sampleRate / 400));
  const maxLag = Math.min(Math.floor(n / 2), Math.ceil(sampleRate / 65));
  if (maxLag <= minLag) {
    return null;
  }

  let bestLag = -1;
  let bestCorr = 0;

  // Coarse search (step 2) over human vocal pitch range 65-400 Hz
  for (let lag = minLag; lag <= maxLag; lag += 2) {
    let cross = 0;
    let normA = 0;
    let normB = 0;
    const limit = n - lag;
    for (let i = 0; i < limit; i += 2) {
      const a = frame[i];
      const b = frame[i + lag];
      cross += a * b;
      normA += a * a;
      normB += b * b;
    }
    const denom = Math.sqrt(normA * normB);
    const corr = denom > 1e-9 ? cross / denom : 0;
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }

  if (bestLag < 0 || bestCorr < 0.32) {
    return null;
  }

  // Refine +/- 2 samples around bestLag
  let refinedLag = bestLag;
  let refinedCorr = bestCorr;
  for (let lag = Math.max(minLag, bestLag - 2); lag <= Math.min(maxLag, bestLag + 2); lag++) {
    let cross = 0;
    let normA = 0;
    let normB = 0;
    const limit = n - lag;
    for (let i = 0; i < limit; i++) {
      const a = frame[i];
      const b = frame[i + lag];
      cross += a * b;
      normA += a * a;
      normB += b * b;
    }
    const denom = Math.sqrt(normA * normB);
    const corr = denom > 1e-9 ? cross / denom : 0;
    if (corr > refinedCorr) {
      refinedCorr = corr;
      refinedLag = lag;
    }
  }

  if (refinedCorr < 0.35 || refinedLag <= 0) {
    return null;
  }

  const hz = sampleRate / refinedLag;
  return hz >= 65 && hz <= 400 ? Math.round(hz) : null;
}

function downsampleTo16k(samples: Float32Array, inputSampleRate: number): Float32Array {
  const targetRate = 16000;
  if (inputSampleRate === targetRate) {
    return samples;
  }
  const ratio = inputSampleRate / targetRate;
  const outputLength = Math.max(1, Math.floor(samples.length / ratio));
  const result = new Float32Array(outputLength);
  for (let i = 0; i < outputLength; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(samples.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += samples[j];
      count++;
    }
    result[i] = count > 0 ? sum / count : 0;
  }
  return result;
}

function encodeWav16kMono(samples: Float32Array): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  const writeString = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 16000 * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

export async function ensureMicrophonePermission(): Promise<void> {
  if (Capacitor.isNativePlatform()) {
    try {
      const res = await NativeMicPermission.requestAudioPermission();
      if (!res.granted) {
        throw new Error(
          "Microphone permission was denied. Please allow microphone access in Android Settings to record your voice."
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message.includes("denied")) {
        throw err;
      }
    }
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error(
      "Microphone recording is not supported on this device or browser context."
    );
  }
}

export async function startVoiceRecording(
  onTelemetry: (telemetry: LiveVoiceTelemetry) => void
): Promise<RecorderSession> {
  await ensureMicrophonePermission();

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (err) {
    const name = err instanceof DOMException ? err.name : "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      throw new Error(
        "Microphone permission was denied. Please enable microphone access and try again."
      );
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError") {
      throw new Error("No microphone was found on this device.");
    }
    throw new Error("Unable to access microphone. Please check device permissions.");
  }

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const audioContext = new AudioCtx();
  if (audioContext.state === "suspended") {
    await audioContext.resume();
  }

  const source = audioContext.createMediaStreamSource(stream);
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 2048;
  analyser.smoothingTimeConstant = 0.65;
  source.connect(analyser);

  const pcmChunks: Float32Array[] = [];
  const processor = audioContext.createScriptProcessor(2048, 1, 1);
  const muteGain = audioContext.createGain();
  muteGain.gain.value = 0;

  let liveRms = 0;
  let livePitchHz: number | null = null;
  let smoothedPitchHz = 140;
  let smoothedLevel = 0.08;
  let lastVoicedAt = 0;

  processor.onaudioprocess = (event) => {
    const channelData = event.inputBuffer.getChannelData(0);
    pcmChunks.push(new Float32Array(channelData));

    let sumSq = 0;
    for (let i = 0; i < channelData.length; i++) {
      sumSq += channelData[i] * channelData[i];
    }
    const rms = Math.sqrt(sumSq / channelData.length);
    // Logarithmic gain so normal speaking volume clearly moves the waveform
    const scaled = Math.min(1, Math.log10(1 + rms * 160) / Math.log10(1 + 160 * 0.12));
    liveRms = scaled;

    const detected = detectLivePitchHz(channelData, audioContext.sampleRate);
    if (detected !== null) {
      livePitchHz = detected;
      smoothedPitchHz = smoothedPitchHz * 0.65 + detected * 0.35;
      lastVoicedAt = performance.now();
    } else if (performance.now() - lastVoicedAt > 350) {
      livePitchHz = null;
    }
  };

  source.connect(processor);
  processor.connect(muteGain);
  muteGain.connect(audioContext.destination);

  const timeDomain = new Float32Array(analyser.fftSize);
  let rafId = 0;
  let stopped = false;
  let wavePhase = 0;
  const startTime = performance.now();
  const barCount = 28;

  const tickWaveform = () => {
    if (stopped) return;

    // Fallback RMS check from AnalyserNode in case ScriptProcessor lags on a frame
    analyser.getFloatTimeDomainData(timeDomain);
    let tdSum = 0;
    for (let i = 0; i < timeDomain.length; i += 4) {
      tdSum += timeDomain[i] * timeDomain[i];
    }
    const tdRms = Math.sqrt(tdSum / (timeDomain.length / 4));
    const tdScaled = Math.min(1, Math.log10(1 + tdRms * 160) / Math.log10(1 + 160 * 0.12));

    const targetLevel = Math.max(liveRms, tdScaled);
    smoothedLevel = smoothedLevel * 0.7 + targetLevel * 0.3;

    const activePitch = livePitchHz ?? (smoothedLevel > 0.16 ? Math.round(smoothedPitchHz) : null);
    const pitchNorm = Math.max(
      0,
      Math.min(1, ((activePitch ?? smoothedPitchHz) - 70) / 260)
    );

    // Higher pitch -> faster ripple & tighter wavelength; lower pitch -> deeper broad swell
    const speed = 0.08 + pitchNorm * 0.22 + smoothedLevel * 0.14;
    wavePhase += speed;

    const spatialFreq = 1.6 + pitchNorm * 4.2;
    const pitchCenter = 0.2 + pitchNorm * 0.6;
    const bars: number[] = [];

    for (let i = 0; i < barCount; i++) {
      const x = i / (barCount - 1); // 0..1
      // Bell focus shifts along the wave according to pitch (low=left/center, high=right)
      const distFromPitch = Math.abs(x - pitchCenter);
      const pitchFocus = Math.exp(-distFromPitch * distFromPitch * 4.5);
      const edgeWindow = Math.sin(Math.PI * x);

      const waveA = 0.5 + 0.5 * Math.sin(x * Math.PI * spatialFreq - wavePhase);
      const waveB = 0.5 + 0.5 * Math.cos(x * Math.PI * (spatialFreq * 1.6) + wavePhase * 1.3);

      const energy = Math.max(0.08, smoothedLevel);
      const height =
        0.1 +
        energy *
          edgeWindow *
          (0.32 + 0.68 * pitchFocus) *
          (0.55 * waveA + 0.45 * waveB) *
          0.95;
      bars.push(Math.max(0.09, Math.min(1, height)));
    }

    onTelemetry({
      bars,
      pitchHz: livePitchHz,
      level: smoothedLevel,
      voiced: livePitchHz !== null || smoothedLevel > 0.18,
    });

    rafId = requestAnimationFrame(tickWaveform);
  };
  rafId = requestAnimationFrame(tickWaveform);

  const cleanup = () => {
    stopped = true;
    if (rafId) cancelAnimationFrame(rafId);
    try {
      processor.disconnect();
      muteGain.disconnect();
      source.disconnect();
      analyser.disconnect();
    } catch {
      // ignore disconnect errors
    }
    stream.getTracks().forEach((track) => track.stop());
    void audioContext.close().catch(() => {});
  };

  return {
    stop: async () => {
      const elapsedSeconds = Math.max(0.1, (performance.now() - startTime) / 1000);
      const nativeSampleRate = audioContext.sampleRate;
      cleanup();

      let totalLen = 0;
      for (const chunk of pcmChunks) totalLen += chunk.length;
      const merged = new Float32Array(totalLen);
      let offset = 0;
      for (const chunk of pcmChunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }

      const resampled = downsampleTo16k(merged, nativeSampleRate);
      const wavBlob = encodeWav16kMono(resampled);

      return {
        blob: wavBlob,
        filename: "recording.wav",
        durationSeconds: Number(elapsedSeconds.toFixed(2)),
        mimeType: "audio/wav",
      };
    },
    cancel: () => {
      cleanup();
    },
  };
}
