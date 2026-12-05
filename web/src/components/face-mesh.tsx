import { cn } from "@/lib/utils";
import {
  FACE_MESH_CONTOURS,
  FACE_MESH_OVAL,
  FACE_MESH_POINTS,
  FACE_MESH_TESSERATION,
} from "./face-mesh-data";

export function FaceMesh({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 200 200"
      fill="none"
      className={cn(
        "group/face text-ink transition-colors duration-300",
        className,
      )}
      aria-hidden="true"
    >
      <rect
        x="4"
        y="4"
        width="192"
        height="192"
        stroke="var(--color-hairline)"
      />
      <path
        d="M4 24V4h20M176 4h20v20M196 176v20h-20M24 196H4v-20"
        stroke="var(--color-ink)"
        strokeWidth="1"
      />
      <path
        d="M100 4v14M100 182v14M4 100h14M182 100h14"
        stroke="var(--color-hairline)"
      />

      <path
        d={FACE_MESH_TESSERATION}
        stroke="var(--color-smoke)"
        strokeWidth="0.3"
        opacity="0.42"
        className="transition-opacity duration-300 group-hover/face:opacity-65"
      />

      <g className="transition-opacity duration-300 group-hover/face:opacity-100">
        {FACE_MESH_POINTS.map(([x, y, depth], index) => {
          const front = 1 - depth / 100;
          return (
            <circle
              key={index}
              cx={x}
              cy={y}
              r={0.3 + front * 0.38}
              fill="var(--color-graphite)"
              opacity={0.2 + front * 0.58}
            />
          );
        })}
      </g>

      <path
        d={FACE_MESH_CONTOURS}
        stroke="var(--color-graphite)"
        strokeWidth="0.55"
        strokeLinecap="round"
        opacity="0.75"
      />
      <path
        d={FACE_MESH_OVAL}
        stroke="var(--color-ink)"
        strokeWidth="0.7"
        opacity="0.6"
      />

      <g fill="var(--color-electric-violet)">
        <circle cx="59.7" cy="70.7" r="1.5" />
        <circle cx="140.3" cy="70.7" r="1.5" />
        <circle cx="100" cy="113.8" r="1.5" />
        <circle cx="100" cy="143.4" r="1.5" />
        <circle cx="100" cy="180" r="1.5" />
      </g>

      <path
        d="M59.7 70.7h-8M148.3 70.7h-8M100 143.4v8"
        stroke="var(--color-electric-violet)"
        strokeWidth="0.6"
        opacity="0.55"
      />
    </svg>
  );
}
