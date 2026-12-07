import * as React from "react";

import { cn } from "@/lib/utils";

function Input({ className, type, ...props }: React.ComponentProps<"input">) {
  return (
    <input
      type={type}
      data-slot="input"
      className={cn(
        "flex h-11 w-full rounded-[4px] border border-input bg-white px-3 py-2 text-body text-carbon outline-none transition-colors placeholder:text-fog focus-visible:border-electric-blue focus-visible:ring-2 focus-visible:ring-electric-blue/15 disabled:cursor-not-allowed disabled:opacity-50",
        className,
      )}
      {...props}
    />
  );
}

export { Input };
