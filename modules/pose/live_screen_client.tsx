import { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import * as Tone from "tone";

import tabsContentData from "../../../The noise lab/data/tabs-content.json";
import {
  EchoPresetFullscreenVisualizer,
  type EchoClassifierOutput,
  type PortablePreset,
  type PortableTabsContentPayload,
} from "./noise_portable.js";

type SoundscapeDefaults = {
  enabledParts?: Record<string, boolean>;
  controls?: Record<string, Record<string, number>>;
};

type SoundscapeDescriptor = {
  id?: string;
  name?: string;
  defaults?: SoundscapeDefaults;
};

type LiveSoundscapePayload = {
  emotion?: string;
  soundscape?: SoundscapeDescriptor | null;
};

type LiveStatePayload = {
  updatedAt?: string;
  timestampMs?: number | null;
  status?: string;
  calibrated?: boolean;
  classification?: EchoClassifierOutput | null;
  effort?: Partial<EchoClassifierOutput["point"]> | null;
  soundscape?: LiveSoundscapePayload | null;
};

type ShowcaseEmotionFrame = {
  emotion: string;
  phase: "emotion";
  presetCount: number;
  presetIndex: number;
  timeRemainingMs: number;
};

type ShowcasePromptFrame = {
  emotion: string;
  phase: "prompt";
  timeRemainingMs: number;
};

type ShowcaseFrame = ShowcaseEmotionFrame | ShowcasePromptFrame;

type DisposableNode = {
  dispose?: () => void;
};

type Rampable = {
  rampTo?: (next: number, duration: number) => unknown;
  value?: unknown;
};

type ReleasableVoice = {
  releaseAll?: Function;
  triggerRelease?: Function;
};

type SessionPart = {
  enabled: boolean;
  gate: Tone.Gain;
  id: string;
  onDisable: () => void;
  bindControl(controlId: string, apply: (value: number) => void): SessionPart;
  setControlValue(controlId: string, value: number): void;
};

type SessionHandle = {
  add<T extends DisposableNode>(node: T): T;
  addCleanup(task: () => void): void;
  createPart(id: string, destinationNode: Tone.ToneAudioNode): SessionPart;
  dispose(): void;
  fadeIn(): void;
  output: Tone.Gain;
  setPartControlValue(id: string, controlId: string, value: number): void;
  setPartEnabled(id: string, enabled: boolean): void;
  stop(): void;
};

const tabsContent = tabsContentData as PortableTabsContentPayload;
const LIVE_STATE_ENDPOINT = "/api/echo-screen-state";
const LIVE_POLL_INTERVAL_MS = 120;
const LIVE_INPUT_STALE_MS = 1000;
const DEFAULT_FALLBACK_EMOTION = "serenity";
const TRANSPORT_BPM = 76;
const START_DELAY = "+0.05";
const LIVE_TIME_INFLUENCE_RANGE = { min: 0, max: 1.5 };
const LIVE_INPUT_ACTIVE_STATUSES = new Set(["live", "waiting for pose"]);
const LIVE_SAFE_GLITCH_DEFAULTS = {
  amount: 0.18,
  channelSplit: 0.1,
  enabled: 1,
  flash: 0,
  sliceJitter: 0.18,
  speed: 0.12,
  stripeDensity: 0.16,
} as const;
const SHOWCASE_EMOTION_ORDER = [
  "sadness",
  "serenity",
  "happiness",
  "anger",
  "fear",
  "determination",
] as const;
const SHOWCASE_EMOTION_DURATION_MS = 10_000;
const SHOWCASE_PROMPT_DURATION_MS = 5_000;
const SHOWCASE_PROMPT_LABEL = "How do you feel now";
const SHOWCASE_POINTS: Record<string, EchoClassifierOutput["point"]> = {
  sadness: { weight: 0.18, ci: 0.78, time: 0.18, flow: 0.22 },
  serenity: { weight: 0.12, ci: 0.16, time: 0.08, flow: 0.84 },
  happiness: { weight: 0.46, ci: 0.22, time: 0.7, flow: 0.88 },
  anger: { weight: 0.94, ci: 0.9, time: 0.96, flow: 0.12 },
  fear: { weight: 0.66, ci: 0.86, time: 0.84, flow: 0.18 },
  determination: { weight: 0.78, ci: 0.52, time: 0.68, flow: 0.34 },
};
const PAGE_STYLE = `
  html, body, #root {
    margin: 0;
    width: 100%;
    height: 100%;
    background: #050505;
    overflow: hidden;
  }

  body {
    cursor: default;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    user-select: none;
    -webkit-user-select: none;
  }

  #root {
    position: relative;
    isolation: isolate;
  }
`;

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function mapUnitToRange(
  value: number,
  min: number,
  max: number,
) {
  return min + (max - min) * clamp(value, 0, 1);
}

function blendToward(
  base: number,
  target: number,
  amount: number,
) {
  return base + (target - base) * amount;
}

function coerceLivePoint(
  point: Partial<EchoClassifierOutput["point"]> | null | undefined,
): EchoClassifierOutput["point"] | undefined {
  if (!point) {
    return undefined;
  }

  const weight = Number(point.weight);
  const ci = Number(point.ci);
  const time = Number(point.time);
  const flow = Number(point.flow);

  if (![weight, ci, time].every(Number.isFinite)) {
    return undefined;
  }

  return {
    weight: clamp(weight, 0, 1),
    ci: clamp(ci, 0, 1),
    time: clamp(time, 0, 1),
    flow: Number.isFinite(flow) ? clamp(flow, 0, 1) : 0.5,
  };
}

function applyLivePointToPreset(
  preset: PortablePreset,
  classification: EchoClassifierOutput | null | undefined,
): PortablePreset {
  const point = coerceLivePoint(classification?.point);
  const sourceGlitchParams = preset.glitch?.params ?? {};
  const safeGlitch = {
    type: "tear",
    params: {
      enabled: LIVE_SAFE_GLITCH_DEFAULTS.enabled,
      amount: clamp(
        Number(sourceGlitchParams.amount) || LIVE_SAFE_GLITCH_DEFAULTS.amount,
        0.08,
        LIVE_SAFE_GLITCH_DEFAULTS.amount,
      ),
      stripeDensity: clamp(
        Number(sourceGlitchParams.stripeDensity) || LIVE_SAFE_GLITCH_DEFAULTS.stripeDensity,
        0.08,
        LIVE_SAFE_GLITCH_DEFAULTS.stripeDensity,
      ),
      sliceJitter: clamp(
        Number(sourceGlitchParams.sliceJitter) || LIVE_SAFE_GLITCH_DEFAULTS.sliceJitter,
        0.04,
        LIVE_SAFE_GLITCH_DEFAULTS.sliceJitter,
      ),
      channelSplit: clamp(
        Number(sourceGlitchParams.channelSplit) || LIVE_SAFE_GLITCH_DEFAULTS.channelSplit,
        0.02,
        LIVE_SAFE_GLITCH_DEFAULTS.channelSplit,
      ),
      // Keep luminance flashes disabled and cap temporal intensity to a subtle drift.
      flash: LIVE_SAFE_GLITCH_DEFAULTS.flash,
      speed: clamp(
        Number(sourceGlitchParams.speed) || LIVE_SAFE_GLITCH_DEFAULTS.speed,
        0.02,
        LIVE_SAFE_GLITCH_DEFAULTS.speed,
      ),
    },
  };
  const flashSafePreset: PortablePreset = {
    ...preset,
    glitch: safeGlitch,
  };

  if (!point) {
    return flashSafePreset;
  }

  const timeInfluenceTarget = mapUnitToRange(
    point.time,
    LIVE_TIME_INFLUENCE_RANGE.min,
    LIVE_TIME_INFLUENCE_RANGE.max,
  );

  return {
    ...flashSafePreset,
    noise: {
      ...flashSafePreset.noise,
      params: {
        ...flashSafePreset.noise.params,
        timeInfluence: clamp(
          blendToward(
            flashSafePreset.noise.params.timeInfluence,
            timeInfluenceTarget,
            0.75,
          ),
          LIVE_TIME_INFLUENCE_RANGE.min,
          LIVE_TIME_INFLUENCE_RANGE.max,
        ),
      },
    },
  };
}

function hasFreshLiveInput(
  liveState: LiveStatePayload | null | undefined,
) {
  if (!liveState) {
    return false;
  }

  const status = String(liveState.status ?? "").trim().toLowerCase();
  if (!LIVE_INPUT_ACTIVE_STATUSES.has(status)) {
    return false;
  }

  const updatedAtMs = Date.parse(String(liveState.updatedAt ?? ""));
  if (!Number.isFinite(updatedAtMs)) {
    return false;
  }

  return Date.now() - updatedAtMs <= LIVE_INPUT_STALE_MS;
}

function hasRenderableMotionInput(
  liveState: LiveStatePayload | null | undefined,
) {
  if (!hasFreshLiveInput(liveState)) {
    return false;
  }

  return Boolean(
    coerceLivePoint(liveState?.classification?.point ?? liveState?.effort),
  );
}

function buildFallbackClassification(
  emotion: string,
): EchoClassifierOutput {
  return {
    emotion,
    confidence: 0,
    scores: { [emotion]: 1 },
  };
}

function createDisconnectedLiveState(): LiveStatePayload {
  return {
    updatedAt: new Date().toISOString(),
    timestampMs: null,
    status: "stopped",
    calibrated: false,
    classification: null,
    effort: null,
    soundscape: null,
  };
}

function isDisconnectedLiveState(
  liveState: LiveStatePayload | null | undefined,
) {
  return (
    liveState?.status === "stopped"
    && !liveState.classification
    && !liveState.effort
    && !liveState.soundscape
  );
}

function parseShowcaseEnabled(searchParams: URLSearchParams) {
  const value = searchParams.get("showcase");
  if (!value) {
    return false;
  }

  const normalized = value.trim().toLowerCase();
  return !["0", "false", "off", "no"].includes(normalized);
}

function titleCaseEmotion(emotion: string) {
  if (!emotion) {
    return "";
  }

  return emotion.charAt(0).toUpperCase() + emotion.slice(1);
}

function getEmotionTab(
  sourceTabsContent: PortableTabsContentPayload,
  emotion: string,
) {
  const normalizedEmotion = emotion.trim().toLowerCase();
  return sourceTabsContent.tabs.find((tab) => (
    tab.name.trim().toLowerCase() === normalizedEmotion
  ));
}

function buildShowcaseTabsContent(
  sourceTabsContent: PortableTabsContentPayload,
  emotion: string,
  presetIndex: number,
): PortableTabsContentPayload {
  const tab = getEmotionTab(sourceTabsContent, emotion);
  if (!tab || tab.presets.length === 0) {
    return sourceTabsContent;
  }

  const clampedPresetIndex = clamp(presetIndex, 0, tab.presets.length - 1);

  return {
    ...sourceTabsContent,
    tabs: [
      {
        ...tab,
        presets: [tab.presets[clampedPresetIndex]],
      },
    ],
  };
}

function buildShowcaseClassification(
  emotion: string,
): EchoClassifierOutput {
  return {
    emotion,
    confidence: 1,
    scores: { [emotion]: 1 },
    point: SHOWCASE_POINTS[emotion],
  };
}

function buildShowcaseLiveState(
  frame: ShowcaseFrame,
  elapsedMs: number,
): LiveStatePayload {
  if (frame.phase === "prompt") {
    return {
      updatedAt: new Date().toISOString(),
      timestampMs: elapsedMs,
      status: "stopped",
      calibrated: true,
      classification: null,
      effort: null,
      soundscape: null,
    };
  }

  const classification = buildShowcaseClassification(frame.emotion);
  return {
    updatedAt: new Date().toISOString(),
    timestampMs: elapsedMs,
    status: "showcase",
    calibrated: true,
    classification,
    effort: classification.point,
    soundscape: {
      emotion: frame.emotion,
      soundscape: {
        id: frame.emotion,
        name: titleCaseEmotion(frame.emotion),
      },
    },
  };
}

function resolveShowcaseFrame(
  sourceTabsContent: PortableTabsContentPayload,
  elapsedMs: number,
): ShowcaseFrame {
  const blockDurationMs = SHOWCASE_EMOTION_DURATION_MS + SHOWCASE_PROMPT_DURATION_MS;
  const cycleDurationMs = SHOWCASE_EMOTION_ORDER.length * blockDurationMs;
  const cycleOffsetMs = ((elapsedMs % cycleDurationMs) + cycleDurationMs) % cycleDurationMs;
  const emotionIndex = Math.floor(cycleOffsetMs / blockDurationMs);
  const blockOffsetMs = cycleOffsetMs % blockDurationMs;
  const emotion = SHOWCASE_EMOTION_ORDER[emotionIndex];
  const presetCount = Math.max(1, getEmotionTab(sourceTabsContent, emotion)?.presets.length ?? 1);

  if (blockOffsetMs < SHOWCASE_EMOTION_DURATION_MS) {
    const presetDurationMs = SHOWCASE_EMOTION_DURATION_MS / presetCount;
    const presetIndex = Math.min(
      presetCount - 1,
      Math.floor(blockOffsetMs / presetDurationMs),
    );
    const nextPresetBoundaryMs = Math.min(
      SHOWCASE_EMOTION_DURATION_MS,
      Math.ceil((presetIndex + 1) * presetDurationMs),
    );
    return {
      emotion,
      phase: "emotion",
      presetCount,
      presetIndex,
      timeRemainingMs: Math.max(1, nextPresetBoundaryMs - blockOffsetMs),
    };
  }

  return {
    emotion,
    phase: "prompt",
    timeRemainingMs: Math.max(1, blockDurationMs - blockOffsetMs),
  };
}

function ramp(
  signal: Rampable | undefined | null,
  value: number,
  seconds = 0.2,
) {
  if (!signal) {
    return;
  }

  try {
    if (typeof (signal as { rampTo?: (next: number, duration: number) => void }).rampTo === "function") {
      (signal as { rampTo: (next: number, duration: number) => void }).rampTo(value, seconds);
      return;
    }
  } catch {}

  try {
    (signal as { value: number }).value = value;
  } catch {}
}

function safeDispose(node: { dispose?: () => void } | null | undefined) {
  try {
    node?.dispose?.();
  } catch {}
}

function safeStop(node: { stop?: (time?: number) => void } | null | undefined, time = 0) {
  try {
    node?.stop?.(time);
  } catch {}
}

function releaseVoice(
  voice: ReleasableVoice | null | undefined,
) {
  try {
    voice?.releaseAll?.();
  } catch {}

  try {
    voice?.triggerRelease?.();
  } catch {}
}

function randomItem<T>(values: T[]): T {
  return values[Math.floor(Math.random() * values.length)];
}

function setToneOptions(node: { set?: (options: object) => void } | null | undefined, options: object) {
  try {
    node?.set?.(options);
  } catch {}
}

function createSession(destination: Tone.ToneAudioNode): SessionHandle {
  const output = new Tone.Gain(0).connect(destination);
  const nodes: DisposableNode[] = [output];
  const parts = new Map<string, SessionPart>();
  const cleanup: Array<() => void> = [];
  let disposed = false;
  let disposeTimer = 0;

  function add<T extends DisposableNode>(node: T): T {
    nodes.push(node);
    return node;
  }

  function addCleanup(task: () => void) {
    cleanup.push(task);
  }

  function createPart(id: string, destinationNode: Tone.ToneAudioNode): SessionPart {
    const gate = add(new Tone.Gain(1).connect(destinationNode));
    const controls = new Map<string, (value: number) => void>();
    const part: SessionPart = {
      id,
      gate,
      enabled: true,
      onDisable: () => {},
      bindControl(controlId, apply) {
        controls.set(controlId, apply);
        return this;
      },
      setControlValue(controlId, value) {
        controls.get(controlId)?.(value);
      },
    };
    parts.set(id, part);
    return part;
  }

  return {
    output,
    add,
    addCleanup,
    createPart,
    fadeIn() {
      ramp(output.gain, 1, 0.45);
    },
    setPartEnabled(id, enabled) {
      const part = parts.get(id);
      if (!part) {
        return;
      }
      part.enabled = enabled;
      ramp(part.gate.gain, enabled ? 1 : 0, 0.12);
      if (!enabled) {
        part.onDisable();
      }
    },
    setPartControlValue(id, controlId, value) {
      parts.get(id)?.setControlValue(controlId, value);
    },
    stop() {
      if (disposed) {
        return;
      }
      cleanup.forEach((task) => {
        try {
          task();
        } catch {}
      });
      parts.forEach((part) => {
        part.onDisable();
      });
      ramp(output.gain, 0, 0.45);
      disposeTimer = window.setTimeout(() => {
        this.dispose();
      }, 900);
    },
    dispose() {
      if (disposed) {
        return;
      }
      disposed = true;
      window.clearTimeout(disposeTimer);
      [...nodes].reverse().forEach((node) => {
        safeDispose(node);
      });
    },
  };
}

function addStartedLoop(
  session: SessionHandle,
  interval: Tone.Unit.Time,
  callback: (time: number) => void,
) {
  const loop = session.add(new Tone.Loop(callback, interval));
  loop.start(START_DELAY);
  session.addCleanup(() => safeStop(loop));
  return loop;
}

function bindEnvelopeControl(
  part: SessionPart,
  controlId: string,
  node: { set?: (options: object) => void },
  parameter: string,
) {
  part.bindControl(controlId, (value) => {
    setToneOptions(node, { envelope: { [parameter]: value } });
  });
}

function bindFilterEnvelopeControl(
  part: SessionPart,
  controlId: string,
  node: { set?: (options: object) => void },
  parameter: string,
) {
  part.bindControl(controlId, (value) => {
    setToneOptions(node, { filterEnvelope: { [parameter]: value } });
  });
}

function bindVolumeControl(
  part: SessionPart,
  controlId: string,
  node: { volume?: Rampable | null },
  seconds = 0.12,
) {
  part.bindControl(controlId, (value) => {
    ramp(node?.volume, value, seconds);
  });
}

function bindSignalControl(
  part: SessionPart,
  controlId: string,
  signal: Rampable | undefined | null,
  seconds = 0.12,
) {
  part.bindControl(controlId, (value) => {
    ramp(signal, value, seconds);
  });
}

function buildHappiness(destination: Tone.ToneAudioNode): SessionHandle {
  const session = createSession(destination);
  const reverb = session.add(new Tone.Reverb({ decay: 3.8, wet: 0.42 }).connect(session.output));
  const chorus = session.add(new Tone.Chorus(3.5, 2.5, 0.32).connect(reverb));
  chorus.start();

  const leadPart = session.createPart("lead", chorus);
  const padPart = session.createPart("pad", reverb);

  const lead = session.add(
    new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: "triangle8" },
      envelope: { attack: 0.03, decay: 0.2, sustain: 0.4, release: 1.2 },
      volume: -12,
    }).connect(leadPart.gate),
  );

  const pad = session.add(
    new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: "sine" },
      envelope: { attack: 0.9, decay: 0.6, sustain: 0.65, release: 3.5 },
      volume: -17,
    }).connect(padPart.gate),
  );

  bindEnvelopeControl(leadPart, "attack", lead, "attack");
  bindEnvelopeControl(leadPart, "release", lead, "release");
  bindSignalControl(leadPart, "shimmer", chorus.wet);
  bindEnvelopeControl(padPart, "attack", pad, "attack");
  bindEnvelopeControl(padPart, "release", pad, "release");
  bindVolumeControl(padPart, "level", pad);

  const arpNotes = ["C5", "E5", "G5", "E5", "A4", "C5", "E5", "C5", "F4", "A4", "C5", "A4", "G4", "B4", "D5", "B4"];
  const padChords = [
    ["C3", "G3", "E4", "B4"],
    ["A2", "E3", "C4", "G4"],
    ["F2", "C3", "A3", "E4"],
    ["G2", "D3", "B3", "F4"],
  ];

  let arpStep = 0;
  let padStep = 0;

  addStartedLoop(session, "8n", (time) => {
    if (!leadPart.enabled) {
      return;
    }
    lead.triggerAttackRelease(arpNotes[arpStep % arpNotes.length], "8n", time, 0.9);
    arpStep += 1;
  });

  addStartedLoop(session, "1m", (time) => {
    if (!padPart.enabled) {
      return;
    }
    pad.triggerAttackRelease(padChords[padStep % padChords.length], "2m", time, 0.5);
    padStep += 1;
  });

  leadPart.onDisable = () => releaseVoice(lead);
  padPart.onDisable = () => releaseVoice(pad);

  session.fadeIn();
  return session;
}

function buildSerenity(destination: Tone.ToneAudioNode): SessionHandle {
  const session = createSession(destination);
  const reverb = session.add(new Tone.Reverb({ decay: 6.2, wet: 0.7 }).connect(session.output));
  const delay = session.add(new Tone.FeedbackDelay("4n", 0.28).connect(reverb));
  delay.wet.value = 0.25;

  const dronePart = session.createPart("drone", reverb);
  const motionPart = session.createPart("motion", delay);

  const drone = session.add(
    new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: "sine" },
      envelope: { attack: 2, decay: 1, sustain: 0.8, release: 4.5 },
      volume: -15,
    }).connect(dronePart.gate),
  );

  const motion = session.add(
    new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: "triangle" },
      envelope: { attack: 0.35, decay: 0.2, sustain: 0.3, release: 2.2 },
      volume: -18,
    }).connect(motionPart.gate),
  );

  bindEnvelopeControl(dronePart, "attack", drone, "attack");
  bindEnvelopeControl(dronePart, "release", drone, "release");
  bindVolumeControl(dronePart, "depth", drone);
  bindEnvelopeControl(motionPart, "attack", motion, "attack");
  bindSignalControl(motionPart, "echo", delay.feedback);
  bindSignalControl(motionPart, "trail", delay.wet);

  const droneChords = [
    ["C3", "G3", "D4"],
    ["A2", "E3", "B3"],
    ["F2", "C3", "G3"],
    ["G2", "D3", "A3"],
  ];
  const motionNotes = ["G4", "A4", "C5", "E5", "D5", "C5", "A4", "G4"];

  let droneStep = 0;
  let motionStep = 0;

  addStartedLoop(session, "2m", (time) => {
    if (!dronePart.enabled) {
      return;
    }
    drone.triggerAttackRelease(droneChords[droneStep % droneChords.length], "3m", time, 0.58);
    droneStep += 1;
  });

  addStartedLoop(session, "2n", (time) => {
    if (!motionPart.enabled) {
      return;
    }
    motion.triggerAttackRelease(motionNotes[motionStep % motionNotes.length], "1n", time, 0.46);
    motionStep += 1;
  });

  dronePart.onDisable = () => releaseVoice(drone);
  motionPart.onDisable = () => releaseVoice(motion);

  session.fadeIn();
  return session;
}

function buildSadness(destination: Tone.ToneAudioNode): SessionHandle {
  const session = createSession(destination);
  const reverb = session.add(new Tone.Reverb({ decay: 5, wet: 0.5 }).connect(session.output));
  const delay = session.add(new Tone.FeedbackDelay("8n", 0.34).connect(reverb));
  const vibrato = session.add(new Tone.Vibrato(4.5, 0.15).connect(delay));
  delay.wet.value = 0.38;

  const melodyPart = session.createPart("melody", vibrato);
  const padPart = session.createPart("pad", reverb);

  const melody = session.add(
    new Tone.Synth({
      oscillator: { type: "triangle" },
      envelope: { attack: 0.12, decay: 0.4, sustain: 0.3, release: 1.8 },
      volume: -16,
    }).connect(melodyPart.gate),
  );

  const pad = session.add(
    new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: "sine" },
      envelope: { attack: 1.2, decay: 0.5, sustain: 0.65, release: 4 },
      volume: -18,
    }).connect(padPart.gate),
  );

  bindEnvelopeControl(melodyPart, "attack", melody, "attack");
  bindSignalControl(melodyPart, "wobble", vibrato.depth);
  bindSignalControl(melodyPart, "echo", delay.feedback);
  bindEnvelopeControl(padPart, "attack", pad, "attack");
  bindEnvelopeControl(padPart, "release", pad, "release");
  bindVolumeControl(padPart, "warmth", pad);

  const melodyNotes = ["A4", "G4", "E4", "D4", "C4", "E4", "D4", "B3"];
  const padChords = [
    ["A3", "C4", "E4"],
    ["F3", "A3", "C4"],
    ["C3", "E3", "G3"],
    ["G3", "B3", "D4"],
  ];

  let melodyStep = 0;
  let padStep = 0;

  addStartedLoop(session, "2n", (time) => {
    if (!melodyPart.enabled) {
      return;
    }
    melody.triggerAttackRelease(melodyNotes[melodyStep % melodyNotes.length], "2n", time, 0.68);
    melodyStep += 1;
  });

  addStartedLoop(session, "1m", (time) => {
    if (!padPart.enabled) {
      return;
    }
    pad.triggerAttackRelease(padChords[padStep % padChords.length], "2m", time, 0.42);
    padStep += 1;
  });

  melodyPart.onDisable = () => releaseVoice(melody);
  padPart.onDisable = () => releaseVoice(pad);

  session.fadeIn();
  return session;
}

function buildDetermination(destination: Tone.ToneAudioNode): SessionHandle {
  const session = createSession(destination);
  const reverb = session.add(new Tone.Reverb({ decay: 2.2, wet: 0.22 }).connect(session.output));

  const bassPart = session.createPart("bass", session.output);
  const leadPart = session.createPart("lead", reverb);
  const percussionPart = session.createPart("percussion", session.output);

  const bass = session.add(
    new Tone.MonoSynth({
      oscillator: { type: "square" },
      filter: { Q: 2, type: "lowpass", rolloff: -24 },
      envelope: { attack: 0.01, decay: 0.18, sustain: 0.35, release: 0.45 },
      filterEnvelope: {
        attack: 0.01,
        decay: 0.2,
        sustain: 0.25,
        release: 0.5,
        baseFrequency: 80,
        octaves: 3,
      },
      volume: -13,
    }).connect(bassPart.gate),
  );

  const lead = session.add(
    new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: "sawtooth" },
      envelope: { attack: 0.02, decay: 0.14, sustain: 0.35, release: 0.7 },
      volume: -20,
    }).connect(leadPart.gate),
  );

  const kick = session.add(
    new Tone.MembraneSynth({
      volume: -16,
      octaves: 5,
      pitchDecay: 0.03,
      envelope: { attack: 0.001, decay: 0.3, sustain: 0, release: 0.08 },
    }).connect(percussionPart.gate),
  );

  const snare = session.add(
    new Tone.NoiseSynth({
      volume: -22,
      noise: { type: "white" },
      envelope: { attack: 0.001, decay: 0.12, sustain: 0 },
    }).connect(percussionPart.gate),
  );

  const hat = session.add(
    new Tone.MetalSynth({
      volume: -26,
      envelope: { attack: 0.001, decay: 0.05, release: 0.01 },
      harmonicity: 4.1,
      modulationIndex: 18,
      resonance: 2000,
      octaves: 1.5,
    }).connect(percussionPart.gate),
  );
  hat.frequency.value = 220;

  bindEnvelopeControl(bassPart, "attack", bass, "attack");
  bindFilterEnvelopeControl(bassPart, "punch", bass, "octaves");
  bindEnvelopeControl(bassPart, "release", bass, "release");
  bindEnvelopeControl(leadPart, "attack", lead, "attack");
  bindEnvelopeControl(leadPart, "sustain", lead, "sustain");
  bindEnvelopeControl(leadPart, "release", lead, "release");
  percussionPart.bindControl("kickDecay", (value) => {
    setToneOptions(kick, { envelope: { decay: value } });
  });
  percussionPart.bindControl("snareDecay", (value) => {
    setToneOptions(snare, { envelope: { decay: value } });
  });
  bindSignalControl(percussionPart, "hatTone", hat.frequency);

  const bassNotes = ["C2", "C2", "G1", "C2", "Eb2", "Eb2", "Bb1", "C2"];
  const leadChords = [
    ["G4", "D5"],
    ["G4", "D5"],
    ["Bb4", "F5"],
    ["C5", "G5"],
  ];

  let bassStep = 0;
  let leadStep = 0;
  let percussionStep = 0;

  addStartedLoop(session, "8n", (time) => {
    if (!bassPart.enabled) {
      return;
    }
    bass.triggerAttackRelease(bassNotes[bassStep % bassNotes.length], "8n", time, 0.86);
    bassStep += 1;
  });

  addStartedLoop(session, "4n", (time) => {
    if (!leadPart.enabled) {
      return;
    }
    lead.triggerAttackRelease(leadChords[leadStep % leadChords.length], "8n", time, 0.52);
    leadStep += 1;
  });

  addStartedLoop(session, "8n", (time) => {
    if (!percussionPart.enabled) {
      return;
    }
    const step = percussionStep % 8;
    if (step === 0 || step === 4) {
      kick.triggerAttackRelease("C1", "8n", time, 0.9);
    }
    if (step === 2 || step === 6) {
      snare.triggerAttackRelease("16n", time, 0.5);
    }
    hat.triggerAttackRelease("32n", time, step % 2 === 0 ? 0.32 : 0.2);
    percussionStep += 1;
  });

  bassPart.onDisable = () => releaseVoice(bass);
  leadPart.onDisable = () => releaseVoice(lead);

  session.fadeIn();
  return session;
}

function buildAnger(destination: Tone.ToneAudioNode): SessionHandle {
  const session = createSession(destination);
  const filter = session.add(new Tone.Filter(1600, "lowpass").connect(session.output));
  const distortion = session.add(new Tone.Distortion(0.55).connect(filter));
  const delay = session.add(new Tone.FeedbackDelay("8n", 0.18).connect(distortion));
  delay.wet.value = 0.18;

  const riffPart = session.createPart("riff", delay);
  const noisePart = session.createPart("noise", distortion);

  const riff = session.add(
    new Tone.MonoSynth({
      oscillator: { type: "sawtooth" },
      filter: { Q: 3, type: "lowpass", rolloff: -24 },
      envelope: { attack: 0.01, decay: 0.12, sustain: 0.25, release: 0.25 },
      filterEnvelope: {
        attack: 0.005,
        decay: 0.16,
        sustain: 0.1,
        release: 0.2,
        baseFrequency: 120,
        octaves: 4.5,
      },
      volume: -18,
    }).connect(riffPart.gate),
  );

  const noise = session.add(
    new Tone.NoiseSynth({
      volume: -22,
      noise: { type: "brown" },
      envelope: { attack: 0.001, decay: 0.18, sustain: 0 },
    }).connect(noisePart.gate),
  );

  bindEnvelopeControl(riffPart, "attack", riff, "attack");
  bindFilterEnvelopeControl(riffPart, "bite", riff, "octaves");
  bindEnvelopeControl(riffPart, "release", riff, "release");
  bindEnvelopeControl(noisePart, "attack", noise, "attack");
  bindEnvelopeControl(noisePart, "decay", noise, "decay");
  bindVolumeControl(noisePart, "level", noise);

  const riffNotes = ["C3", "Gb3", "C3", "Eb3", "Gb3", "C3", "Bb2", "Gb3"];
  let riffStep = 0;
  let noiseStep = 0;

  addStartedLoop(session, "8n", (time) => {
    if (!riffPart.enabled) {
      return;
    }
    riff.triggerAttackRelease(riffNotes[riffStep % riffNotes.length], "8n", time, 0.82);
    riffStep += 1;
  });

  addStartedLoop(session, "4n", (time) => {
    if (!noisePart.enabled) {
      return;
    }
    noise.triggerAttackRelease(noiseStep % 2 === 0 ? "8n" : "16n", time, 0.42);
    noiseStep += 1;
  });

  riffPart.onDisable = () => releaseVoice(riff);

  session.fadeIn();
  return session;
}

function buildFear(destination: Tone.ToneAudioNode): SessionHandle {
  const session = createSession(destination);
  const reverb = session.add(new Tone.Reverb({ decay: 7.2, wet: 0.78 }).connect(session.output));
  const tremolo = session.add(new Tone.Tremolo(4, 0.5).connect(reverb));
  tremolo.start();

  const clusterPart = session.createPart("cluster", tremolo);
  const subPart = session.createPart("sub", session.output);
  const stabsPart = session.createPart("stabs", reverb);

  const cluster = session.add(
    new Tone.PolySynth(Tone.Synth, {
      oscillator: { type: "sawtooth" },
      envelope: { attack: 0.3, decay: 0.3, sustain: 0.45, release: 3.4 },
      volume: -24,
    }).connect(clusterPart.gate),
  );

  const sub = session.add(
    new Tone.MonoSynth({
      oscillator: { type: "sine" },
      envelope: { attack: 0.05, decay: 0.25, sustain: 0.75, release: 1.6 },
      filterEnvelope: {
        attack: 0.01,
        decay: 0.2,
        sustain: 0.2,
        release: 0.8,
        baseFrequency: 50,
        octaves: 1.5,
      },
      volume: -16,
    }).connect(subPart.gate),
  );

  const stabs = session.add(
    new Tone.Synth({
      oscillator: { type: "triangle" },
      envelope: { attack: 0.01, decay: 0.2, sustain: 0.05, release: 1.1 },
      volume: -20,
    }).connect(stabsPart.gate),
  );

  let stabChance = 0.65;

  bindEnvelopeControl(clusterPart, "attack", cluster, "attack");
  bindEnvelopeControl(clusterPart, "release", cluster, "release");
  bindSignalControl(clusterPart, "tremolo", tremolo.depth);
  bindEnvelopeControl(subPart, "attack", sub, "attack");
  bindFilterEnvelopeControl(subPart, "sweep", sub, "octaves");
  bindEnvelopeControl(subPart, "release", sub, "release");
  bindEnvelopeControl(stabsPart, "attack", stabs, "attack");
  bindEnvelopeControl(stabsPart, "release", stabs, "release");
  stabsPart.bindControl("chance", (value) => {
    stabChance = value;
  });

  const clusterChords = [
    ["C4", "Db4", "Gb4"],
    ["B3", "C4", "F4"],
    ["A3", "Bb3", "E4"],
    ["C4", "F#4", "B4"],
  ];
  const subNotes = ["C2", "Bb1", "Ab1", "B1"];
  const stabNotes = ["C5", "Db5", "F#5", "A4", "B4"];

  let clusterStep = 0;
  let subStep = 0;

  addStartedLoop(session, "1m", (time) => {
    if (!clusterPart.enabled) {
      return;
    }
    cluster.triggerAttackRelease(clusterChords[clusterStep % clusterChords.length], "2m", time, 0.35);
    clusterStep += 1;
  });

  addStartedLoop(session, "1m", (time) => {
    if (!subPart.enabled) {
      return;
    }
    sub.triggerAttackRelease(subNotes[subStep % subNotes.length], "1m", time, 0.82);
    subStep += 1;
  });

  addStartedLoop(session, "2n", (time) => {
    if (!stabsPart.enabled || Math.random() > stabChance) {
      return;
    }
    stabs.triggerAttackRelease(randomItem(stabNotes), "8n", time, 0.52);
  });

  clusterPart.onDisable = () => releaseVoice(cluster);
  subPart.onDisable = () => releaseVoice(sub);
  stabsPart.onDisable = () => releaseVoice(stabs);

  session.fadeIn();
  return session;
}

const SOUND_BUILDERS: Record<string, (destination: Tone.ToneAudioNode) => SessionHandle> = {
  happiness: buildHappiness,
  serenity: buildSerenity,
  sadness: buildSadness,
  determination: buildDetermination,
  anger: buildAnger,
  fear: buildFear,
};

class LiveSoundController {
  private activeSession: SessionHandle | null = null;
  private activeSoundId: string | null = null;
  private lastPayload: LiveStatePayload | null = null;
  private masterLimiter: Tone.Limiter | null = null;
  private masterOutput: Tone.Gain | null = null;
  private transport: ReturnType<typeof Tone.getTransport> | null = null;
  private unlocked = false;

  async unlock() {
    if (this.unlocked) {
      return;
    }

    await Tone.start();
    this.ensureAudioGraph();
    if (this.transport && this.transport.state !== "started") {
      this.transport.start();
    }
    this.unlocked = true;

    if (this.lastPayload) {
      this.applyState(this.lastPayload);
    }

    const synth = new Tone.Synth({
      oscillator: { type: "sine" },
      envelope: { attack: 0.001, decay: 0.12, sustain: 0, release: 0.08 },
      volume: -10,
    }).toDestination();
    synth.triggerAttackRelease("C6", "16n", Tone.now(), 0.7);
    window.setTimeout(() => {
      safeDispose(synth);
    }, 400);
  }

  applyState(payload: LiveStatePayload | null) {
    this.lastPayload = payload;
    if (!this.unlocked) {
      return;
    }

    const soundId = this.resolveSoundId(payload);
    const classification = payload?.classification ?? null;

    if (!soundId || !classification?.emotion || payload?.status === "stopped") {
      this.stopActiveSession();
      return;
    }

    let resolvedSoundId = soundId;
    let builder = SOUND_BUILDERS[resolvedSoundId];
    if (!builder) {
      const fallbackSoundId = classification.emotion.trim().toLowerCase();
      builder = SOUND_BUILDERS[fallbackSoundId];
      resolvedSoundId = fallbackSoundId;
    }

    if (!builder) {
      this.stopActiveSession();
      return;
    }

    if (this.activeSoundId !== resolvedSoundId) {
      this.stopActiveSession();
      if (!this.masterOutput) {
        return;
      }
      this.activeSession = builder(this.masterOutput);
      this.activeSoundId = resolvedSoundId;
    }

    if (!this.activeSession) {
      return;
    }

    this.applySoundscapeState(this.activeSession, payload);
    const confidence = Math.max(0, Math.min(1, Number(classification.confidence ?? 0.6)));
    if (this.masterOutput) {
      ramp(this.masterOutput.gain, 0.76 + confidence * 0.18, 0.2);
    }
  }

  dispose() {
    this.stopActiveSession();
    if (this.transport && this.transport.state === "started") {
      this.transport.stop();
      this.transport.position = 0;
    }
    safeDispose(this.masterOutput);
    safeDispose(this.masterLimiter);
    this.masterOutput = null;
    this.masterLimiter = null;
    this.transport = null;
    this.unlocked = false;
  }

  isUnlocked() {
    return this.unlocked;
  }

  private applySoundscapeState(session: SessionHandle, payload: LiveStatePayload | null) {
    if (!payload) {
      return;
    }

    const defaults = payload.soundscape?.soundscape?.defaults;
    const enabledParts = defaults?.enabledParts ?? {};
    Object.entries(enabledParts).forEach(([partId, enabled]) => {
      session.setPartEnabled(partId, enabled !== false);
    });

    const controls = defaults?.controls ?? {};
    Object.entries(controls).forEach(([partId, controlValues]) => {
      Object.entries(controlValues).forEach(([controlId, value]) => {
        if (typeof value === "number") {
          session.setPartControlValue(partId, controlId, value);
        }
      });
    });
  }

  private ensureAudioGraph() {
    if (this.masterOutput) {
      return;
    }

    this.transport = Tone.getTransport();
    this.transport.bpm.value = TRANSPORT_BPM;
    this.masterLimiter = new Tone.Limiter(-2).toDestination();
    this.masterOutput = new Tone.Gain(0.86).connect(this.masterLimiter);
  }

  private stopActiveSession() {
    if (!this.activeSession) {
      return;
    }

    this.activeSession.stop();
    this.activeSession = null;
    this.activeSoundId = null;

    if (this.transport && this.transport.state === "started") {
      this.transport.position = 0;
    }
  }

  private resolveSoundId(payload: LiveStatePayload | null) {
    const directSoundId = payload?.soundscape?.soundscape?.id;
    if (directSoundId) {
      return directSoundId.trim().toLowerCase();
    }

    const fallbackEmotion = payload?.classification?.emotion;
    if (!fallbackEmotion) {
      return null;
    }

    return fallbackEmotion.trim().toLowerCase();
  }
}

function installBaseStyle() {
  const style = document.createElement("style");
  style.textContent = PAGE_STYLE;
  document.head.appendChild(style);
}

function LiveScreenApp() {
  const searchParams = useMemo(
    () => new URLSearchParams(window.location.search),
    [],
  );
  const fallbackEmotion = searchParams.get("fallback") ?? DEFAULT_FALLBACK_EMOTION;
  const pixelRatioCap = Number(searchParams.get("pixelRatioCap") ?? "2");
  const showcaseEnabled = parseShowcaseEnabled(searchParams);
  const soundControllerRef = useRef<LiveSoundController | null>(null);
  const showcaseStartedAtRef = useRef(Date.now());

  if (!soundControllerRef.current) {
    soundControllerRef.current = new LiveSoundController();
  }

  const [liveState, setLiveState] = useState<LiveStatePayload | null>(null);
  const [showcaseElapsedMs, setShowcaseElapsedMs] = useState(0);
  const [audioMessage, setAudioMessage] = useState("Tap once to unlock audio");
  const [audioVisible, setAudioVisible] = useState(true);

  useEffect(() => {
    if (!showcaseEnabled) {
      return;
    }

    showcaseStartedAtRef.current = Date.now();
    setShowcaseElapsedMs(0);
  }, [showcaseEnabled]);

  useEffect(() => {
    if (showcaseEnabled) {
      return;
    }

    let cancelled = false;
    let timer = 0;

    const poll = async () => {
      try {
        const response = await fetch(LIVE_STATE_ENDPOINT, {
          cache: "no-store",
          headers: {
            "ngrok-skip-browser-warning": "1",
          },
        });
        if (!response.ok) {
          throw new Error(`Live state request failed with ${response.status}.`);
        }

        const payload = (await response.json()) as LiveStatePayload;
        if (!cancelled) {
          setLiveState(payload);
        }
      } catch {
        if (!cancelled) {
          setLiveState((currentState) => (
            isDisconnectedLiveState(currentState)
              ? currentState
              : createDisconnectedLiveState()
          ));
        }
      } finally {
        if (!cancelled) {
          timer = window.setTimeout(poll, LIVE_POLL_INTERVAL_MS);
        }
      }
    };

    void poll();

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [showcaseEnabled]);

  useEffect(() => (
    () => {
      soundControllerRef.current?.dispose();
    }
  ), []);

  const showcaseFrame = useMemo(
    () => (
      showcaseEnabled
        ? resolveShowcaseFrame(tabsContent, showcaseElapsedMs)
        : null
    ),
    [showcaseElapsedMs, showcaseEnabled],
  );
  useEffect(() => {
    if (!showcaseEnabled || showcaseFrame == null) {
      return;
    }

    const timer = window.setTimeout(() => {
      setShowcaseElapsedMs(Date.now() - showcaseStartedAtRef.current);
    }, Math.max(40, showcaseFrame.timeRemainingMs + 16));

    return () => {
      window.clearTimeout(timer);
    };
  }, [showcaseEnabled, showcaseFrame]);

  const showcaseLiveState = useMemo(
    () => (
      showcaseFrame == null
        ? null
        : buildShowcaseLiveState(showcaseFrame, showcaseElapsedMs)
    ),
    [showcaseElapsedMs, showcaseFrame],
  );
  const hasMotionInput = useMemo(
    () => (
      showcaseEnabled
        ? showcaseFrame?.phase === "emotion"
        : hasRenderableMotionInput(liveState)
    ),
    [liveState, showcaseEnabled, showcaseFrame],
  );
  const fallbackClassification = useMemo(
    () => buildFallbackClassification(fallbackEmotion),
    [fallbackEmotion],
  );
  const effectiveClassification = useMemo<EchoClassifierOutput | null>(() => {
    if (showcaseEnabled) {
      return showcaseLiveState?.classification ?? null;
    }

    if (!hasMotionInput) {
      return fallbackClassification;
    }

    const point = coerceLivePoint(
      liveState?.classification?.point ?? liveState?.effort,
    );

    if (liveState?.classification?.emotion) {
      return point
        ? {
            ...liveState.classification,
            point,
          }
        : liveState.classification;
    }

    const emotion = liveState?.soundscape?.emotion ?? fallbackEmotion;
    if (!emotion) {
      return null;
    }

    return {
      emotion,
      confidence: 0,
      scores: { [emotion]: 1 },
      point,
    };
  }, [
    fallbackClassification,
    fallbackEmotion,
    hasMotionInput,
    liveState,
    showcaseEnabled,
    showcaseLiveState,
  ]);

  const unlockAudio = async () => {
    try {
      await soundControllerRef.current?.unlock();
      setAudioMessage("Audio ready");
      window.setTimeout(() => {
        setAudioVisible(false);
      }, 250);
    } catch (error) {
      setAudioVisible(true);
      setAudioMessage(
        error instanceof Error ? error.message : "Audio unlock failed",
      );
    }
  };

  const effectiveLiveState = useMemo<LiveStatePayload | null>(() => {
    if (showcaseEnabled) {
      return showcaseLiveState;
    }

    if (liveState == null) {
      return effectiveClassification
        ? {
            classification: effectiveClassification,
            soundscape: null,
          }
        : null;
    }

    return {
      ...liveState,
      classification: effectiveClassification,
      soundscape: hasMotionInput ? liveState.soundscape : null,
    };
  }, [
    effectiveClassification,
    hasMotionInput,
    liveState,
    showcaseEnabled,
    showcaseLiveState,
  ]);
  const showcasePromptVisible = showcaseFrame?.phase === "prompt";
  const showcaseVisualizerKey = showcaseFrame?.phase === "emotion"
    ? `showcase-${showcaseFrame.emotion}-${showcaseFrame.presetIndex}`
    : "live";
  const visualizerTabsContent = useMemo(
    () => {
      if (showcaseFrame?.phase !== "emotion") {
        return tabsContent;
      }

      return buildShowcaseTabsContent(
        tabsContent,
        showcaseFrame.emotion,
        showcaseFrame.presetIndex,
      );
    },
    [showcaseFrame],
  );
  const showNoInputOverlay = !showcaseEnabled && !hasMotionInput;

  useEffect(() => {
    soundControllerRef.current?.applyState(effectiveLiveState);
  }, [effectiveLiveState]);

  useEffect(() => {
    const onPointerDown = () => {
      void unlockAudio();
    };

    const onKeyDown = () => {
      void unlockAudio();
    };

    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [unlockAudio]);

  return (
    <div
      style={{
        width: "100vw",
        height: "100dvh",
        position: "relative",
        background: "#050505",
      }}
    >
      {!showcasePromptVisible ? (
        <EchoPresetFullscreenVisualizer
          key={showcaseVisualizerKey}
          avoidImmediateRepeat={!showcaseEnabled}
          classification={effectiveClassification}
          fallbackEmotion={fallbackEmotion}
          pixelRatioCap={Number.isFinite(pixelRatioCap) ? pixelRatioCap : 2}
          selectionStrategy={showcaseEnabled ? "first" : "random"}
          tabsContent={visualizerTabsContent}
          transformPreset={applyLivePointToPreset}
        />
      ) : null}
      {showcasePromptVisible ? (
        <div
          style={{
            position: "absolute",
            inset: 0,
            zIndex: 7,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            pointerEvents: "none",
            padding: 24,
            background: "#050505",
          }}
        >
          <div
            style={{
              color: "#f5f0ea",
              fontSize: "clamp(28px, 5vw, 64px)",
              fontWeight: 600,
              letterSpacing: "0.12em",
              textTransform: "uppercase",
              textAlign: "center",
              textShadow: "0 0 20px rgba(0, 0, 0, 0.32)",
            }}
          >
            {SHOWCASE_PROMPT_LABEL}
          </div>
        </div>
      ) : null}
      {showNoInputOverlay ? (
        <div
          style={{
            position: "absolute",
            inset: 0,
            zIndex: 8,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            pointerEvents: "none",
            padding: 24,
          }}
        >
          <div
            style={{
              padding: "24px 32px",
              borderRadius: 24,
              border: "1px solid rgba(255, 255, 255, 0.14)",
              background: "rgba(5, 5, 5, 0.18)",
              color: "#f5f0ea",
              fontSize: "clamp(24px, 4.8vw, 56px)",
              fontWeight: 700,
              letterSpacing: "0.16em",
              textTransform: "uppercase",
              textAlign: "center",
              lineHeight: 1.35,
              textShadow: "0 0 24px rgba(0, 0, 0, 0.4)",
              backdropFilter: "blur(12px)",
              WebkitBackdropFilter: "blur(12px)",
            }}
          >
            no input
            <br />
            we will continue shortly
          </div>
        </div>
      ) : null}
      {audioVisible ? (
        <button
          onClick={() => {
            void unlockAudio();
          }}
          style={{
            position: "fixed",
            left: 16,
            bottom: 16,
            zIndex: 10,
            color: "#f5f0ea",
            background: "rgba(5, 5, 5, 0.48)",
            border: "1px solid rgba(255, 255, 255, 0.14)",
            padding: "8px 10px",
            borderRadius: 999,
            fontSize: 11,
            letterSpacing: "0.08em",
            textTransform: "uppercase",
            cursor: "pointer",
            pointerEvents: "auto",
            backdropFilter: "blur(8px)",
            WebkitBackdropFilter: "blur(8px)",
            appearance: "none",
            WebkitAppearance: "none",
            boxShadow: "none",
            outline: "none",
          }}
        >
          {audioMessage}
        </button>
      ) : null}
    </div>
  );
}

installBaseStyle();

const rootElement = document.getElementById("root");
if (!rootElement) {
  throw new Error("Live screen root not found.");
}

createRoot(rootElement).render(<LiveScreenApp />);
