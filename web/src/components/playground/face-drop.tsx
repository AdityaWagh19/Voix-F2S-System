"use client";

import { useEffect, useState } from "react";
import { useDropzone, type FileRejection } from "react-dropzone";
import { ImagePlus, Loader2, RefreshCw, Trash2 } from "lucide-react";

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
  }

  return (
    <div>
      <input {...getInputProps()} />

      {value && previewUrl ? (
        <div className="flex flex-col gap-5 sm:flex-row sm:items-start">
          <div className="relative w-full shrink-0 overflow-hidden border border-hairline bg-linen sm:w-[176px]">
            {/* A blob URL cannot go through the Next image optimizer. */}
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={previewUrl}
              alt="Selected face preview"
              className="aspect-square w-full object-cover"
            />
            <span className="absolute bottom-2 left-2 border border-hairline bg-white px-2 py-1 text-[10px] font-medium uppercase leading-none tracking-[0.06em] text-graphite">
              Preview
            </span>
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
            "flex min-h-[248px] cursor-pointer flex-col items-center justify-center border border-dashed border-stone bg-white px-5 py-10 text-center outline-none transition-colors hover:border-ink hover:bg-linen/40 focus-visible:border-electric-violet focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet",
            isDragActive && "border-electric-violet bg-linen",
            disabled &&
              "cursor-not-allowed border-hairline opacity-50 hover:border-hairline hover:bg-white",
          )}
        >
          <span className="flex size-12 items-center justify-center border border-hairline bg-linen text-ink">
            {reading ? (
              <Loader2 className="size-5 animate-spin" />
            ) : (
              <ImagePlus className="size-5" />
            )}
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
