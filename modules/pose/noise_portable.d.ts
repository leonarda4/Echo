import type { CSSProperties, JSX } from "react";

export interface EchoClassifierOutput {
  emotion: string;
  confidence: number;
  scores?: Record<string, number>;
  point?: {
    weight: number;
    ci: number;
    time: number;
    flow: number;
  };
}

export interface NoiseConfig {
  type: string;
  params: Record<string, number>;
}

export interface GradientConfig {
  type: string;
  movement: string;
  params: Record<string, number>;
}

export interface ColorConfig {
  colorwayId: string;
  customStops: string[];
  editedStops: string[];
  blendMode: string;
  params: Record<string, number>;
}

export interface GlitchConfig {
  type: string;
  params: Record<string, number>;
}

export interface PortablePreset {
  id: string;
  name: string;
  createdAt: string;
  noise: NoiseConfig;
  gradient: GradientConfig;
  color: ColorConfig;
  glitch?: GlitchConfig;
  tabId?: string;
}

export interface PortablePresetTab {
  id: string;
  name: string;
  createdAt: string;
  presets: PortablePreset[];
}

export interface PortableTabsContentPayload {
  version: number;
  updatedAt: string;
  tabs: PortablePresetTab[];
}

export interface EchoPresetFullscreenVisualizerProps {
  classification: EchoClassifierOutput | null | undefined;
  tabsContent: PortableTabsContentPayload;
  paused?: boolean;
  className?: string;
  style?: CSSProperties;
  pixelRatioCap?: number;
  fallbackEmotion?: string;
  avoidImmediateRepeat?: boolean;
  selectionStrategy?: "random" | "first";
  onPresetChange?: (preset: PortablePreset | null) => void;
  transformPreset?: (
    preset: PortablePreset,
    classification: EchoClassifierOutput | null | undefined,
  ) => PortablePreset;
}

export declare function EchoPresetFullscreenVisualizer(
  props: EchoPresetFullscreenVisualizerProps,
): JSX.Element;
