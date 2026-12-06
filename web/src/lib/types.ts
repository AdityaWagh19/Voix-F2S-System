export type JobStatus = "queued" | "running" | "succeeded" | "failed";
export type Selection = "independent" | "diverse";

export interface QueueStats {
  queued: number;
  running: boolean;
  capacity: number;
  worker_alive: boolean;
}

export interface HealthChecks {
  artifacts: boolean;
  tts_backend: boolean;
  tts_cache: boolean;
  watermarker: boolean;
  watermark_cache: boolean;
}

export interface Health {
  status: "ready" | "degraded" | "not_ready";
  ready: boolean;
  device: string;
  version: string;
  checks: HealthChecks;
  warnings: string[];
  errors: string[];
  queue: QueueStats;
}

export interface Bounds {
  min: number;
  max: number;
  default: number;
}

export interface UploadLimits {
  max_mb: number;
  formats: string[];
  min_dimension: number;
  max_dimension: number;
}

export interface WatermarkCapability {
  available: boolean;
  cached: boolean;
  default: boolean;
  required: boolean;
}

export interface ModePreset {
  temperature: number;
  num_voices: number;
  selection: Selection;
}

export interface Capabilities {
  identity_path: string;
  candidate_count: Bounds;
  temperature: Bounds;
  selection: Selection[];
  watermark: WatermarkCapability;
  text: { max_chars: number };
  upload: UploadLimits;
  audio: { format: string; sample_rate: number };
  modes: Record<string, ModePreset>;
  consent: { required: boolean; version: string };
}

export interface JobCreated {
  job_id: string;
  status: JobStatus;
  created_at: string;
  poll_url: string;
}

export interface Progress {
  stage: string;
  message: string;
  current: number | null;
  total: number | null;
}

export interface RequestSummary {
  num_voices: number;
  temperature: number;
  selection: string;
  seed: number | null;
  watermark: boolean;
  text_length: number;
  consent_version: string;
}

export interface Candidate {
  index: number;
  duration_seconds: number;
  sample_rate: number;
  audio_url: string;
  download_url: string;
  is_watermarked: boolean;
  watermark_status: string;
  backend: string;
  f0_mean_hz: number;
  rms_energy: number;
  peak_amplitude: number;
}

export interface JobResult {
  latency_seconds: number;
  execution_device: string;
  fallback: string | null;
  warnings: string[];
  candidates: Candidate[];
}

export interface JobError {
  code: string;
  message: string;
}

export interface Job {
  job_id: string;
  status: JobStatus;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  progress: Progress;
  request: RequestSummary;
  result: JobResult | null;
  error: JobError | null;
}

export interface ApiErrorBody {
  error: {
    code: string;
    message: string;
    request_id?: string;
  };
}

export interface CreateJobInput {
  face: File;
  text: string;
  numVoices: number;
  temperature: number;
  selection: Selection;
  seed?: number | null;
  watermark: boolean;
  consentVersion: string;
}
