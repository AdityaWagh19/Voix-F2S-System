"use client";

import * as SliderPrimitive from "@radix-ui/react-slider";

import { cn } from "@/lib/utils";

function Slider({
  className,
  thumbLabel,
  ...props
}: React.ComponentProps<typeof SliderPrimitive.Root> & {
  thumbLabel?: string;
}) {
  return (
    <SliderPrimitive.Root
      data-slot="slider"
      className={cn(
        "relative flex w-full touch-none select-none items-center",
        className,
      )}
      {...props}
    >
      <SliderPrimitive.Track
        data-slot="slider-track"
        className="relative h-[2px] w-full grow overflow-hidden bg-mist"
      >
        <SliderPrimitive.Range
          data-slot="slider-range"
          className="absolute h-full bg-carbon"
        />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb
        data-slot="slider-thumb"
        aria-label={thumbLabel}
        className="block size-3 rounded-[4px] border border-carbon bg-white outline-none transition-colors hover:bg-ash focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-blue disabled:pointer-events-none disabled:opacity-40"
      />
    </SliderPrimitive.Root>
  );
}

export { Slider };
