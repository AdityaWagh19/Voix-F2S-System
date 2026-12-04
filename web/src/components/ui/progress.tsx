import { cn } from "@/lib/utils";

function Progress({
  value,
  className,
  label,
}: {
  value: number;
  className?: string;
  label?: string;
}) {
  const clamped = Math.min(100, Math.max(0, value));

  return (
    <div
      data-slot="progress"
      role="progressbar"
      aria-label={label ?? "Progress"}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(clamped)}
      className={cn("h-[2px] w-full overflow-hidden bg-hairline", className)}
    >
      <div
        className="h-full bg-ink transition-[width] duration-500 ease-editorial"
        style={{ width: `${clamped}%` }}
      />
    </div>
  );
}

export { Progress };
