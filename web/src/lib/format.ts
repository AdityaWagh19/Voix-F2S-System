export function formatSeconds(value: number) {
  if (!Number.isFinite(value) || value < 0) return "0:00.0";
  const minutes = Math.floor(value / 60);
  const seconds = value - minutes * 60;
  return `${minutes}:${seconds.toFixed(1).padStart(4, "0")}`;
}

export function formatDuration(value: number) {
  return `${value.toFixed(2)} s`;
}

export function formatHz(value: number) {
  return `${Math.round(value)} Hz`;
}

export function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDecimal(value: number, digits = 2) {
  return value.toFixed(digits);
}

export function humanizeCode(code: string) {
  return code.replaceAll("_", " ");
}
