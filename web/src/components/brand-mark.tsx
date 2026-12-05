import Image from "next/image";
import Link from "next/link";

import { cn } from "@/lib/utils";

const assets = {
  lockup: { src: "/brand/voix-lockup.png", width: 1836, height: 340 },
  stacked: { src: "/brand/voix-logo.png", width: 948, height: 592 },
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
      className={cn("inline-flex shrink-0 items-center", className)}
    >
      <Image
        src={asset.src}
        alt=""
        width={asset.width}
        height={asset.height}
        priority={priority}
        className={cn(
          "w-auto transition-opacity duration-150 ease-editorial hover:opacity-70",
          variant === "lockup" && "h-6 sm:h-7",
          variant === "stacked" && "h-14",
          variant === "wordmark" && "h-5",
        )}
      />
    </Link>
  );
}
