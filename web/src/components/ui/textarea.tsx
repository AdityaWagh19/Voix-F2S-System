import * as React from "react";

import { cn } from "@/lib/utils";

function Textarea({ className, ...props }: React.ComponentProps<"textarea">) {
  return (
    <textarea
      data-slot="textarea"
      className={cn(
        "flex min-h-[132px] w-full resize-y rounded-[4px] border border-input bg-white px-3 py-3 text-body text-ink outline-none transition-colors placeholder:text-smoke focus-visible:border-electric-violet focus-visible:ring-2 focus-visible:ring-electric-violet/15 disabled:cursor-not-allowed disabled:opacity-50",
        className,
      )}
      {...props}
    />
  );
}

export { Textarea };
