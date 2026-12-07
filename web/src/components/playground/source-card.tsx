import { LockKeyhole, ScanFace } from "lucide-react";

import { FaceDrop, type FaceSelection } from "@/components/playground/face-drop";
import { DeskCard } from "@/components/playground/session-card";
import type { UploadLimits } from "@/lib/types";

export function SourceCard({
  face,
  limits,
  disabled,
  onChange,
}: {
  face: FaceSelection | null;
  limits: UploadLimits;
  disabled: boolean;
  onChange: (value: FaceSelection | null) => void;
}) {
  return (
    <DeskCard
      id="stage-source"
      index="01"
      title="Source"
      note={face ? `${face.width} × ${face.height} px` : "one still image"}
      className="h-full"
      bodyClassName="flex flex-col"
    >
      <FaceDrop
        value={face}
        limits={limits}
        onChange={onChange}
        disabled={disabled}
      />

      <div className="mt-auto space-y-3 border-t border-hairline pt-5">
        <p className="flex items-start gap-2 text-[11px] leading-relaxed text-graphite">
          <ScanFace className="mt-0.5 size-3.5 shrink-0 text-electric-violet" />
          A clear, front-facing photo with one visible face gives the pipeline
          the cleanest read.
        </p>
        <p className="flex items-start gap-2 text-[11px] leading-relaxed text-graphite">
          <LockKeyhole className="mt-0.5 size-3.5 shrink-0" />
          The server strips metadata and deletes its copy after the attempt. The
          browser preview stays only until you remove it or leave the page.
        </p>
        {disabled ? (
          <p className="text-[11px] uppercase tracking-[0.06em] text-smoke">
            Source locked while the run is active
          </p>
        ) : null}
      </div>
    </DeskCard>
  );
}
