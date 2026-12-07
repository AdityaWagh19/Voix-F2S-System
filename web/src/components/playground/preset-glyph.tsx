import type { Selection } from "@/lib/types";
import { cn } from "@/lib/utils";

const WIDTH = 88;
const HEIGHT = 54;

export function PresetGlyph({
  takes,
  temperature,
  selection,
  active = false,
  className,
}: {
  takes: number;
  temperature: number;
  selection: Selection;
  active?: boolean;
  className?: string;
}) {
  const count = Math.min(5, Math.max(1, Math.round(takes)));
  const spread = 0.3 + Math.min(1, Math.max(0, temperature / 3)) * 0.7;
  const radiusX = 15 + spread * 17;
  const radiusY = 7 + spread * 8;
  const centerX = WIDTH / 2;
  const centerY = HEIGHT / 2;

  return (
    <svg
      aria-hidden="true"
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      className={cn(
        "overflow-visible transition-transform duration-500 ease-editorial group-hover:scale-[1.06]",
        active && "preset-orbit",
        className,
      )}
      style={{ transformOrigin: "50% 50%" }}
    >
      <ellipse
        cx={centerX}
        cy={centerY}
        rx={radiusX}
        ry={radiusY}
        fill="none"
        stroke="currentColor"
        strokeOpacity={selection === "diverse" ? 0.3 : 0.16}
        strokeWidth="0.8"
        strokeDasharray={selection === "independent" ? "2 4" : undefined}
        transform={`rotate(-18 ${centerX} ${centerY})`}
      />

      {Array.from({ length: count }).map((_, index) => {
        const angle = (index / count) * Math.PI * 2 - Math.PI / 2;
        const independent = selection === "independent";
        const localRadius = independent
          ? 0.55 + (0.45 * (index % 3)) / 2
          : 1;
        const x =
          centerX +
          Math.cos(angle) * radiusX * localRadius +
          (independent ? ((index * 7) % 5) - 2 : 0);
        const y =
          centerY +
          Math.sin(angle) * radiusY * localRadius +
          (independent ? ((index * 5) % 4) - 1.5 : 0);

        return (
          <g key={index}>
            {selection === "diverse" ? (
              <line
                x1={centerX}
                y1={centerY}
                x2={x}
                y2={y}
                stroke="currentColor"
                strokeOpacity="0.16"
                strokeWidth="0.6"
              />
            ) : null}
            <circle
              cx={x}
              cy={y}
              r={index === 0 ? 2.1 : 1.6}
              fill="currentColor"
              fillOpacity={index === 0 ? 0.9 : 0.55}
            />
          </g>
        );
      })}

      <circle cx={centerX} cy={centerY} r="1.5" fill="currentColor" />
      <circle
        cx={centerX}
        cy={centerY}
        r="4"
        fill="none"
        stroke="currentColor"
        strokeOpacity="0.25"
        strokeWidth="0.7"
      />
    </svg>
  );
}
