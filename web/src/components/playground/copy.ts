export function queueErrorCopy(code: string) {
  switch (code) {
    case "queue_full":
      return "The demo is busy right now. Try again in a moment.";
    case "rate_limited":
      return "You have made several runs in a short time. Try again when the countdown ends.";
    case "service_not_ready":
      return "The demo is not available right now. Try again in a moment.";
    case "watermark_unavailable":
      return "This demo cannot add the requested watermark. Turn it off and try again.";
    case "watermark_required":
      return "This demo requires a watermark, so the run cannot start without one.";
    case "consent_required":
      return "Please confirm the permission note before generating.";
    case "unsupported_media_type":
      return "That image type is not supported. Use a JPEG, PNG, or WebP file.";
    case "payload_too_large":
      return "That image is too large. Use a smaller file.";
    case "invalid_image":
      return "That image could not be read. Try a different photo.";
    case "image_too_small":
      return "That photo is too small. Use a larger image.";
    case "image_too_large":
      return "That photo is too large. Use a smaller image.";
    case "backend_unavailable":
      return "The demo could not create audio right now. Try again in a moment.";
    case "api_unreachable":
    case "network_error":
      return "The demo cannot reach the server right now. Check your connection and try again.";
    case "server_misconfigured":
      return "The demo is unavailable right now. Try again later.";
    default:
      return "The run could not start. Try again in a moment.";
  }
}

export function submitErrorTitle(code: string) {
  return code === "rate_limited" || code === "queue_full"
    ? "One moment."
    : "The run could not start.";
}

export function runErrorMessage(code: string | undefined) {
  switch (code) {
    case "face_not_detected":
      return "We could not find a clear face in that photo. Try a front-facing image with one person.";
    case "image_invalid":
    case "invalid_image":
      return "That image could not be read. Try a different JPEG, PNG, or WebP photo.";
    case "image_too_small":
      return "That photo is too small. Try a larger image with a clear face.";
    case "image_too_large":
      return "That photo is too large. Try a smaller image.";
    case "unsupported_media_type":
      return "That image type is not supported. Use a JPEG, PNG, or WebP photo.";
    case "cuda_oom":
    case "out_of_memory":
      return "The demo could not finish this run. Try again with fewer takes.";
    case "tts_failed":
    case "synthesis_failed":
    case "backend_unavailable":
    case "internal_error":
      return "Something went wrong while creating the audio. Try again in a moment.";
    case "service_not_ready":
      return "The demo restarted before it could finish. Try again in a moment.";
    default:
      return "Something interrupted the run. Try again in a moment.";
  }
}

const resultNoteCopy: Record<string, string> = {
  formant_fallback: "One or more takes may sound different from the rest.",
};

export function resultNotes(codes: string[]) {
  return Array.from(new Set(codes))
    .map((code) => resultNoteCopy[code])
    .filter((note): note is string => Boolean(note));
}
