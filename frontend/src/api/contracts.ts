export type DeviceType = 'cpu' | 'cuda'

export type OSDFlags = {
  bbox: boolean
  masks: boolean
  keypoints: boolean
  labels: boolean
}

export type Params = { conf: number; iou: number; classFilter: string[]; track: boolean }
export type Telemetry = { fps?: number; preprocessMs?: number; inferenceMs?: number; postprocessMs?: number; vramUtil?: number }
export type PredBBox = { cls: string; conf: number; x1: number; y1: number; x2: number; y2: number; label?: string; trackId?: number }
export type PredMask = { cls: string; trackId?: number; points: number[][] }
export type PredKeypoint = { x: number; y: number; conf?: number }
export type PredInstanceKeypoints = { cls: string; trackId?: number; points: PredKeypoint[] }
export type PredResponse = {
  source?: 'video'
  mediaTime?: number
  frameId?: string
  ts: number
  width: number
  height: number
  taskType: 'detect' | 'segment' | 'pose'
  bboxes: PredBBox[]
  masks?: PredMask[]
  keypoints?: PredInstanceKeypoints[]
  telemetry: Telemetry
}

export type GpuStat = { index: number; name: string; utilPct?: number; memUsedMb?: number; memTotalMb?: number; tempC?: number; powerW?: number }
export type LatencyStats = { count: number; p50Ms?: number; p95Ms?: number; p99Ms?: number; avgMs?: number; recentMs: number[] }
export type SystemStats = {
  ts: number
  cpuPct?: number
  cpuCount?: number
  memUsedMb?: number
  memTotalMb?: number
  memPct?: number
  gpus: GpuStat[]
  inferLatency: LatencyStats
}

export type RoiPointXY = { x: number; y: number }
export type CountingLine = { id: string; name?: string; pairIndex?: number; a: RoiPointXY; b: RoiPointXY; entryDirection?: 'positive_to_negative' | 'negative_to_positive' | null }
export type CountingZone = { id: string; name?: string; pairIndex?: number; polygon: RoiPointXY[] }
export type SignalRegion = {
  id: string; name?: string; pairIndex?: number; polygon: RoiPointXY[]
  minOnRatio?: number; minR?: number; minRG?: number; minRB?: number
  minOnSec?: number; minOffSec?: number; sampleFps?: number
}
export type IntegrityRegion = {
  id: string; name?: string; polygon: RoiPointXY[]
  sampleFps?: number; baselineFrames?: number; pixelThreshold?: number; changeRatio?: number
  confirmSec?: number; edgeWeight?: number; minBlobRatio?: number; alignTolerance?: number
  ignoreDetections?: boolean; vlmReview?: boolean
}
/** A manually outlined security guard; the server crops it into the exemplar image. */
export type GuardReference = {
  id: string; label?: string; videoId: string; timeSec: number; polygon: RoiPointXY[]
  imageUrl: string; width?: number; height?: number; createdAt?: number
}
export type EventsConfig = { lines: CountingLine[]; zones: CountingZone[]; cues?: SignalRegion[]; integrity?: IntegrityRegion[]; guardReferences?: GuardReference[]; classes?: string[] }
export type EventEntry = {
  source?: 'video'
  mediaTime?: number
  ts: number
  kind: 'line.cross' | 'zone.enter' | 'zone.leave'
  ref: string
  trackId?: number
  cls: string
  direction?: 'in' | 'out'
}
export type Counters = {
  byLine: Record<string, { in: number; out: number }>
  byZone: Record<string, { current: number; total: number }>
}
export type ModelInfo = { id: string; filename: string; taskType: 'detect' | 'segment' | 'pose'; names: Record<string, string> }
export type ConsoleBootstrap = { engine: { device: DeviceType; warming: boolean }; model: ModelInfo | null }
export type LogLevel = 'INFO' | 'WARN' | 'ERROR'
export type LogEntry = { ts: number; level: LogLevel; event: string; msg: string; fields: Record<string, unknown> }
export type RoiPoint = { x: number; y: number }
export type RoiMode = 'rect' | 'poly'
export type RoiState = { enabled: boolean; polygon: RoiPoint[]; closed: boolean; applyFilter: boolean; mode: RoiMode }
