import Link from "next/link";

import { cn } from "@/lib/utils";

export function BrandMark({ className }: { className?: string }) {
  return (
    <Link
      href="/"
      aria-label="VOIX home"
      className={cn("group inline-flex items-center gap-2.5", className)}
    >
      <span className="flex h-6 items-end gap-[2px]" aria-hidden="true">
        <span className="h-2.5 w-[2px] bg-ink transition-colors group-hover:bg-electric-violet" />
        <span className="h-4 w-[2px] bg-ink transition-colors group-hover:bg-electric-violet" />
        <span className="h-3 w-[2px] bg-electric-violet" />
        <span className="h-5 w-[2px] bg-ink transition-colors group-hover:bg-electric-violet" />
        <span className="h-2 w-[2px] bg-ink transition-colors group-hover:bg-electric-violet" />
      </span>
      <span className="text-[20px] font-light leading-none tracking-[-0.05em] text-ink">
        VOIX
      </span>
    </Link>
  );
}
