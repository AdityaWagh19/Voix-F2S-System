import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex w-fit shrink-0 items-center gap-1.5 rounded-[4px] border px-2 py-1 text-[11px] font-medium uppercase leading-none tracking-[0.06em]",
  {
    variants: {
      variant: {
        default: "border-transparent bg-ink text-white",
        outline: "border-hairline bg-transparent text-graphite",
        accent: "border-transparent bg-electric-violet text-white",
        muted: "border-transparent bg-linen text-graphite",
        success: "border-success/25 bg-success/5 text-success",
        warning: "border-warning/25 bg-warning/5 text-warning",
        error: "border-error/25 bg-error/5 text-error",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

function Badge({
  className,
  variant,
  ...props
}: React.ComponentProps<"span"> & VariantProps<typeof badgeVariants>) {
  return (
    <span
      data-slot="badge"
      className={cn(badgeVariants({ variant }), className)}
      {...props}
    />
  );
}

export { Badge, badgeVariants };
