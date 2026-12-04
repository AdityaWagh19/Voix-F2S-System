import { cn } from "@/lib/utils";

export function FaceMesh({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 200 200"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.1"
      className={cn("text-ink", className)}
      aria-hidden="true"
    >
      <rect
        x="8"
        y="8"
        width="184"
        height="184"
        stroke="var(--color-hairline)"
      />
      <path d="M100 12v18M100 170v18M12 100h18M170 100h18" stroke="var(--color-hairline)" />
      <ellipse cx="100" cy="102" rx="42" ry="56" />
      <path d="M58 96c10-8 24-8 34 0M108 96c10-8 24-8 34 0" />
      <path d="M100 96v22l-8 6h16" />
      <path d="M82 142c10 7 26 7 36 0" />
      <path
        d="M70 76c18-12 42-12 60 0"
        strokeDasharray="2 4"
        stroke="var(--color-silver)"
      />
      <circle cx="100" cy="102" r="2" fill="currentColor" stroke="none" />
      <circle cx="75" cy="96" r="1.5" fill="currentColor" stroke="none" />
      <circle cx="125" cy="96" r="1.5" fill="currentColor" stroke="none" />
      <circle cx="100" cy="118" r="1.5" fill="currentColor" stroke="none" />
      <circle cx="82" cy="142" r="1.5" fill="currentColor" stroke="none" />
      <circle cx="118" cy="142" r="1.5" fill="currentColor" stroke="none" />
      <circle cx="100" cy="58" r="1.5" fill="currentColor" stroke="none" />
    </svg>
  );
}
