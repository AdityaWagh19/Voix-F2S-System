"use client";

import {
  useEffect,
  useId,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { useDropzone, type FileRejection } from "react-dropzone";
import { Loader2, RefreshCw, Trash2 } from "lucide-react";
import { useReducedMotion } from "motion/react";

import { Button } from "@/components/ui/button";
import type { UploadLimits } from "@/lib/types";
import { formatBytes } from "@/lib/format";
import { cn } from "@/lib/utils";

export type FaceSelection = {
  file: File;
  width: number;
  height: number;
};

function imageSize(file: File) {
  return new Promise<{ width: number; height: number }>((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();

    image.onload = () => {
      const size = {
        width: image.naturalWidth,
        height: image.naturalHeight,
      };
      URL.revokeObjectURL(url);
      resolve(size);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("The image could not be decoded."));
    };
    image.src = url;
  });
}

function rejectionMessage(rejection: FileRejection, maxMb: number) {
  if (rejection.errors.some((error) => error.code === "file-too-large")) {
    return `That image is larger than ${maxMb} MB.`;
  }
  if (rejection.errors.some((error) => error.code === "file-invalid-type")) {
    return "Use a JPEG, PNG, or WebP image.";
  }
  if (rejection.errors.some((error) => error.code === "too-many-files")) {
    return "Choose one image at a time.";
  }
  return "That file could not be added.";
}

export function FaceDrop({
  value,
  limits,
  onChange,
  disabled = false,
}: {
  value: FaceSelection | null;
  limits: UploadLimits;
  onChange: (value: FaceSelection | null) => void;
  disabled?: boolean;
}) {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reading, setReading] = useState(false);
  const [tilt, setTilt] = useState({ x: 0, y: 0, active: false });
  const reduce = useReducedMotion();
  const dotPatternId = useId();
  const meshPatternId = useId();

  const maxMb = Number.isInteger(limits.max_mb)
    ? limits.max_mb.toFixed(0)
    : limits.max_mb.toFixed(1);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  async function accept(file: File) {
    setError(null);
    setReading(true);

    try {
      const { width, height } = await imageSize(file);
      const { min_dimension: min, max_dimension: max } = limits;

      if (width < min || height < min) {
        setError(`Use an image at least ${min} × ${min} px.`);
        return;
      }
      if (width > max || height > max) {
        setError(`Use an image no larger than ${max} × ${max} px.`);
        return;
      }

      onChange({ file, width, height });
      setPreviewUrl(URL.createObjectURL(file));
    } catch {
      setError("That file could not be read as an image.");
    } finally {
      setReading(false);
    }
  }

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    accept: {
      "image/jpeg": [".jpg", ".jpeg"],
      "image/png": [".png"],
      "image/webp": [".webp"],
    },
    maxSize: Math.round(limits.max_mb * 1024 * 1024),
    multiple: false,
    disabled: reading || disabled,
    onDropAccepted: (files) => {
      const file = files[0];
      if (file) void accept(file);
    },
    onDropRejected: (rejections) => {
      const rejection = rejections[0];
      if (rejection) setError(rejectionMessage(rejection, limits.max_mb));
    },
  });

  const rootProps = getRootProps({
    role: "button",
    "aria-label": "Upload a face image",
    "aria-describedby": "face-upload-note",
    "aria-disabled": disabled,
  });

  function remove() {
    setPreviewUrl(null);
    setError(null);
    onChange(null);
    setTilt({ x: 0, y: 0, active: false });
  }

  function tiltPreview(event: ReactPointerEvent<HTMLDivElement>) {
    if (reduce) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = (event.clientX - rect.left) / rect.width - 0.5;
    const y = (event.clientY - rect.top) / rect.height - 0.5;
    setTilt({ x: -y * 9, y: x * 12, active: true });
  }

  return (
    <div>
      <input {...getInputProps()} />

      {value && previewUrl ? (
        <div className="flex flex-col gap-5 sm:flex-row sm:items-start">
          <div
            className="relative w-full shrink-0 select-none [perspective:720px] sm:w-[176px]"
            onPointerMove={tiltPreview}
            onPointerLeave={() => setTilt({ x: 0, y: 0, active: false })}
          >
            <div
              className="relative overflow-hidden border border-hairline bg-linen transition-transform duration-200 ease-editorial will-change-transform [transform-style:preserve-3d]"
              style={{
                transform:
                  tilt.active && !reduce
                    ? `rotateX(${tilt.x}deg) rotateY(${tilt.y}deg)`
                    : "rotateX(0deg) rotateY(0deg)",
              }}
            >
              {/* A blob URL cannot go through the Next image optimizer. */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={previewUrl}
                alt="Selected face preview"
                draggable={false}
                className="aspect-square w-full object-cover"
              />
              <svg
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 size-full text-electric-violet opacity-[0.18]"
              >
                <defs>
                  <pattern
                    id={dotPatternId}
                    width="9"
                    height="9"
                    patternUnits="userSpaceOnUse"
                  >
                    <circle cx="1" cy="1" r="0.7" fill="currentColor" />
                  </pattern>
                </defs>
                <rect width="100%" height="100%" fill={`url(#${dotPatternId})`} />
              </svg>
              <span
                aria-hidden="true"
                className="scan-line pointer-events-none absolute inset-x-0 top-0 h-px bg-electric-violet/70"
              />
              <span
                className="absolute bottom-2 left-2 border border-hairline bg-white px-2 py-1 text-[10px] font-medium uppercase leading-none tracking-[0.06em] text-graphite"
                style={{ transform: "translateZ(16px)" }}
              >
                Preview
              </span>
              <span
                className="absolute right-2 top-2 border border-electric-violet/30 bg-white px-1.5 py-1 text-[9px] font-medium uppercase leading-none tracking-[0.06em] text-electric-violet"
                style={{ transform: "translateZ(12px)" }}
              >
                3D
              </span>
            </div>
          </div>

          <div className="min-w-0 flex-1">
            <p className="truncate text-body font-medium text-ink">
              {value.file.name}
            </p>
            <p className="mt-1 text-body-sm text-graphite">
              {value.width} × {value.height} px · {formatBytes(value.file.size)}
            </p>
            <p className="mt-3 text-[12px] leading-relaxed text-graphite">
              The server re-encodes the image, strips metadata, and deletes its
              copy after the synthesis attempt. This browser preview stays until
              you remove it.
            </p>
            <div className="mt-5 flex flex-wrap gap-2">
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={open}
                disabled={disabled}
              >
                <RefreshCw />
                Replace
              </Button>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                onClick={remove}
                disabled={disabled}
              >
                <Trash2 />
                Remove
              </Button>
            </div>
          </div>
        </div>
      ) : (
        <div
          {...rootProps}
          className={cn(
            "group flex min-h-[248px] cursor-pointer flex-col items-center justify-center border border-dashed border-stone bg-white px-5 py-10 text-center outline-none transition-colors hover:border-ink hover:bg-linen/40 focus-visible:border-electric-violet focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet",
            isDragActive && "border-electric-violet bg-linen",
            disabled &&
              "cursor-not-allowed border-hairline opacity-50 hover:border-hairline hover:bg-white",
          )}
        >
          <span
            aria-hidden="true"
            className="relative mb-5 block h-[84px] w-[132px] select-none [perspective:520px]"
          >
            <span className="absolute inset-0 translate-x-2 translate-y-2 border border-hairline bg-linen" />
            <span className="absolute inset-0 translate-x-1 translate-y-1 border border-electric-violet/30 bg-white" />
            <svg
              viewBox="0 0 132 84"
              className="relative size-full border border-hairline bg-white text-ink transition-transform duration-500 ease-editorial [transform-style:preserve-3d] group-hover:[transform:rotateX(13deg)_rotateY(-13deg)] group-focus-visible:[transform:rotateX(13deg)_rotateY(-13deg)]"
            >
              <defs>
                <pattern
                  id={meshPatternId}
                  width="8"
                  height="8"
                  patternUnits="userSpaceOnUse"
                >
                  <circle cx="1" cy="1" r="0.55" fill="currentColor" />
                </pattern>
              </defs>
              <rect
                width="132"
                height="84"
                fill={`url(#${meshPatternId})`}
                opacity="0.1"
              />
              <g fill="none" stroke="currentColor">
                <ellipse
                  cx="66"
                  cy="42"
                  rx="24"
                  ry="29"
                  strokeOpacity="0.32"
                  strokeWidth="0.8"
                />
                <ellipse
                  cx="66"
                  cy="42"
                  rx="17"
                  ry="29"
                  strokeOpacity="0.14"
                  strokeWidth="0.6"
                />
                <path
                  d="M42 42 H90 M66 13 V71"
                  strokeOpacity="0.1"
                  strokeWidth="0.6"
                  strokeDasharray="2 4"
                />
                <path
                  d="M46 58 C52 70 80 70 86 58"
                  strokeOpacity="0.18"
                  strokeWidth="0.7"
                />
              </g>
              <g fill="currentColor">
                <circle cx="56" cy="38" r="1.4" opacity="0.55" />
                <circle cx="76" cy="38" r="1.4" opacity="0.55" />
                <circle cx="66" cy="47" r="1" opacity="0.35" />
                <circle cx="66" cy="59" r="1.2" opacity="0.4" />
              </g>
              <g
                fill="none"
                stroke="currentColor"
                strokeOpacity="0.35"
                strokeWidth="0.7"
              >
                <path d="M8 14 V8 H14 M118 8 H124 V14 M8 70 V76 H14 M118 76 H124 V70" />
              </g>
              <g
                fill="currentColor"
                fontFamily="inherit"
                fontSize="4.5"
                fontWeight="500"
                letterSpacing="0.7"
                opacity="0.55"
              >
                <text x="10" y="11">FACE / MESH</text>
                <text x="112" y="11" textAnchor="end">3D</text>
              </g>
            </svg>
            <span className="scan-line pointer-events-none absolute inset-x-1 top-3 h-px bg-electric-violet/60" />
            {reading ? (
              <span className="absolute inset-0 flex items-center justify-center bg-white/70">
                <Loader2 className="size-4 animate-spin text-electric-violet" />
              </span>
            ) : null}
          </span>

          <p className="mt-5 text-subheading">
            {reading ? "Checking the image…" : "Drop a face image"}
          </p>
          <p className="mt-2 text-body-sm text-graphite">
            {reading ? "Decoding dimensions." : "or click to browse"}
          </p>
          <p
            id="face-upload-note"
            className="mt-6 text-[12px] leading-relaxed text-smoke"
          >
            JPEG, PNG, or WebP · up to {maxMb} MB ·{" "}
            {limits.min_dimension}–{limits.max_dimension} px
          </p>
        </div>
      )}

      {error ? (
        <p role="alert" className="mt-3 text-body-sm text-error">
          {error}
        </p>
      ) : null}
    </div>
  );
}
