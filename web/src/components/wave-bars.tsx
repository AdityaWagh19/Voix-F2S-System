import { cn } from "@/lib/utils";

export function WaveBars({
  seed = 1,
  className,
  barClassName,
}: {
  seed?: number;
  className?: string;
  barClassName?: string;
}) {
  const bars = Array.from({ length: 40 }, (_, index) => {
    const a = Math.sin((index + seed) * 1.7) * 0.5 + 0.5;
    const b = Math.sin((index + seed) * 0.63) * 0.25 + 0.5;
    return 0.16 + 0.84 * Math.abs(a * b);
  });

  return (
    <div
      className={cn(
        "flex h-10 w-full items-center justify-between gap-[2px]",
        className,
      )}
      aria-hidden="true"
    >
      {bars.map((value, index) => (
        <span
          key={index}
          className={cn(
            "w-[2px] shrink-0 bg-carbon/70",
            index === 21 ? "bg-electric-blue" : "",
            barClassName,
          )}
          style={{ height: `${Math.round(value * 100)}%` }}
        />
      ))}
    </div>
  );
}
