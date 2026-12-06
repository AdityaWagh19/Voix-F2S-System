import { humanizeCode } from "@/lib/format";

const healthWarnings: Record<string, string> = {
  low_vram: "Low GPU memory. A run may fall back to CPU.",
  cuda_unavailable: "CUDA is unavailable; runs will use the CPU.",
  tts_cache_incomplete: "The TTS cache is incomplete.",
  missing_artifact: "One or more model artifacts are missing.",
  watermarker_unavailable: "The watermarker is unavailable.",
};

export function healthWarning(code: string) {
  return healthWarnings[code] ?? humanizeCode(code);
}

export function queueErrorCopy(code: string, fallback: string) {
  switch (code) {
    case "queue_full":
      return "The synthesis queue is full. Generate reopens when a slot frees up.";
    case "rate_limited":
      return "The shared server key hit its recent-run limit. Generate reopens when the retry window ends.";
    case "service_not_ready":
      return "The service is online but not ready. Generate stays disabled until the readiness checks pass.";
    case "watermark_unavailable":
      return "This deployment cannot watermark audio, so the run was refused. Turn the watermark off or fix the AudioSeal setup.";
    case "watermark_required":
      return "This deployment requires a watermark, but the request did not include one.";
    case "consent_required":
      return "Consent is required for every run.";
    case "unsupported_media_type":
      return "The API rejected the image type. Use a JPEG, PNG, or WebP image.";
    case "payload_too_large":
      return "The image is larger than the API accepts. Use one under the size limit.";
    case "invalid_image":
      return "The server could not decode the image. Try a standard JPEG, PNG, or WebP file.";
    case "image_too_small":
      return "The image is smaller than the API accepts. Use a larger photo.";
    case "image_too_large":
      return "The image is larger than the API accepts. Use a smaller photo.";
    case "backend_unavailable":
      return "The speech backend is unavailable. Check the API logs, then try again.";
    case "api_unreachable":
      return "The synthesis API is not reachable. Check that it is running.";
    case "server_misconfigured":
      return "The frontend is missing its server-side API key. Set VOIX_API_KEY and restart this site.";
    default:
      return fallback;
  }
}

export function resultNote(code: string) {
  switch (code) {
    case "cuda_oom_cpu":
      return "GPU memory ran out; the run completed on CPU.";
    case "cpu_fallback":
      return "The run used the CPU.";
    case "formant_fallback":
      return "At least one candidate used the formant fallback. Those samples are labeled and are not neural StyleTTS2 output.";
    default:
      return humanizeCode(code);
  }
}

export function failureHint(code: string) {
  switch (code) {
    case "face_not_detected":
      return "Use a clear, front-facing photo with one visible face.";
    case "image_invalid":
    case "invalid_image":
      return "Try another JPEG, PNG, or WebP image.";
    case "image_too_small":
      return "Use a larger image with a clear, front-facing face.";
    case "image_too_large":
      return "Use a smaller image under the upload limit.";
    case "unsupported_media_type":
      return "Use a JPEG, PNG, or WebP image.";
    case "cuda_oom":
    case "out_of_memory":
      return "The GPU ran out of memory. Try one candidate, or retry to use the CPU fallback.";
    case "tts_failed":
    case "synthesis_failed":
      return "The speech backend failed. Check the API logs, then try again.";
    case "backend_unavailable":
      return "The speech backend is unavailable. Check the API logs and model artifacts.";
    case "service_not_ready":
      return "The service became unavailable during the run. Check the API health, then try again.";
    case "internal_error":
      return "The synthesis service hit an internal error. Check the API logs, then try again.";
    default:
      return null;
  }
}
