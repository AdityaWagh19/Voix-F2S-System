import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";

import { cn } from "@/lib/utils";

const alertVariants = cva(
  "relative w-full rounded-[4px] border px-4 py-3 text-body-sm",
  {
    variants: {
      variant: {
        default: "border-hairline bg-white text-iron",
        warning: "border-warning/25 bg-warning/5 text-warning",
        error: "border-error/25 bg-error/5 text-error",
        success: "border-success/25 bg-success/5 text-success",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

function Alert({
  className,
  variant,
  ...props
}: React.ComponentProps<"div"> & VariantProps<typeof alertVariants>) {
  return (
    <div
      data-slot="alert"
      role="alert"
      className={cn(alertVariants({ variant }), className)}
      {...props}
    />
  );
}

function AlertTitle({ className, ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="alert-title"
      className={cn("mb-1 font-medium leading-snug", className)}
      {...props}
    />
  );
}

function AlertDescription({
  className,
  ...props
}: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="alert-description"
      className={cn("text-body-sm leading-relaxed opacity-80", className)}
      {...props}
    />
  );
}

export { Alert, AlertTitle, AlertDescription };
