"use client";

import { ArrowRight, Check, LockKeyhole, ScanFace } from "lucide-react";

import { FaceDrop, type FaceSelection } from "@/components/playground/face-drop";
import { StepFrame } from "@/components/playground/step-frame";
import { Button } from "@/components/ui/button";
import type { UploadLimits } from "@/lib/types";

const guidance = [
  "One person, facing the camera.",
  "A clear, well-lit photo without sunglasses.",
  "A face that takes up a reasonable part of the frame.",
];

export function FaceStep({
  face,
  limits,
  onChange,
  onContinue,
}: {
  face: FaceSelection | null;
  limits: UploadLimits;
  onChange: (value: FaceSelection | null) => void;
  onContinue: () => void;
}) {
  return (
    <StepFrame
      index="01"
      label="Face"
      title="Start with a face."
      description="Use a photo of someone who has given you permission. The demo reads the face to suggest a voice, then deletes its copy of the image after the run."
      aside={
        <>
          <ul className="mt-6 space-y-2.5">
            {guidance.map((item) => (
              <li
                key={item}
                className="flex gap-2.5 text-[12px] leading-relaxed text-graphite"
              >
                <Check
                  className="mt-0.5 size-3.5 shrink-0 text-electric-violet"
                  aria-hidden="true"
                />
                {item}
              </li>
            ))}
          </ul>
          <p className="mt-6 flex items-start gap-2 border-t border-hairline pt-4 text-[11px] leading-relaxed text-graphite">
            <LockKeyhole
              className="mt-0.5 size-3.5 shrink-0 text-electric-violet"
              aria-hidden="true"
            />
            The demo removes hidden file details and deletes its copy after the
            run. Your browser preview stays until you remove it.
          </p>
        </>
      }
      footer={
        <>
          <p className="text-[11px] leading-relaxed text-graphite">
            {face
              ? "The photo is ready. Continue when you are."
              : "JPEG, PNG, or WebP. Add one image to continue."}
          </p>
          <Button
            type="button"
            size="lg"
            onClick={onContinue}
            disabled={!face}
          >
            Continue to the line
            <ArrowRight />
          </Button>
        </>
      }
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
          The face
        </p>
        <p className="flex items-center gap-1.5 text-[11px] text-graphite">
          <ScanFace className="size-3.5" aria-hidden="true" />
          One visible face works best
        </p>
      </div>

      <div className="mt-4">
        <FaceDrop value={face} limits={limits} onChange={onChange} />
      </div>
    </StepFrame>
  );
}
