import Image from "next/image";
import Link from "next/link";

import { cn } from "@/lib/utils";

const assets = {
  mark: { src: "/brand/voix-mark-blue.png", width: 876, height: 328 },
  lockup: { src: "/brand/voix-lockup-blue.png", width: 1836, height: 340 },
  stacked: { src: "/brand/voix-logo-blue.png", width: 948, height: 592 },
  wordmark: { src: "/brand/voix-wordmark.png", width: 934, height: 340 },
} as const;

export function BrandMark({
  className,
  variant = "lockup",
  priority = false,
}: {
  className?: string;
  variant?: keyof typeof assets;
  priority?: boolean;
}) {
  const asset = assets[variant];

  return (
    <Link
      href="/"
      aria-label="VOIX home"
      className={cn(
        "group inline-flex shrink-0 items-center rounded-[4px] focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-electric-blue",
        className,
      )}
    >
      <Image
        src={asset.src}
        alt=""
        width={asset.width}
        height={asset.height}
        priority={priority}
        className={cn(
          "w-auto transition-[opacity,transform] duration-300 ease-editorial group-hover:-translate-y-0.5 group-hover:opacity-75",
          variant === "mark" && "h-9 sm:h-10",
          variant === "lockup" && "h-6 sm:h-7",
          variant === "stacked" && "h-20 sm:h-24",
          variant === "wordmark" && "h-5",
        )}
      />
    </Link>
  );
}
