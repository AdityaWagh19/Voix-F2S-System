import * as React from "react";

import { cn } from "@/lib/utils";

function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={cn(
        "flex h-11 w-full rounded-[4px] border border-input bg-white px-3 py-2 text-body text-ink outline-none transition-colors placeholder:text-smoke focus-visible:border-electric-violet focus-visible:ring-2 focus-visible:ring-electric-violet/15 disabled:cursor-not-allowed disabled:opacity-50",
        className,
      )}
      {...props}
    />
  );
}

export { Input };
