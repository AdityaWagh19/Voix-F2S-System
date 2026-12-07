"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ArrowUpRight, Menu } from "lucide-react";

import { BrandMark } from "@/components/brand-mark";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetClose,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import { cn } from "@/lib/utils";

const links = [
  { href: "/", label: "Overview" },
  { href: "/playground", label: "Playground" },
  { href: "/licenses", label: "Licenses" },
];

function isActive(pathname: string, href: string) {
  if (href === "/") return pathname === "/";
  return pathname === href || pathname.startsWith(`${href}/`);
}

export function SiteHeader() {
  const pathname = usePathname();
  const onPlayground = isActive(pathname, "/playground");

  return (
    <>
      <div className="border-b border-mist bg-ash">
        <div className="container-page flex min-h-9 items-center justify-between gap-4 py-2">
          <p className="min-w-0 flex-1 truncate text-[12px] leading-none text-slate">
            Research demo · Synthetic voices, not impersonation
          </p>
          <Link
            href="/licenses"
            className="hidden shrink-0 text-[12px] font-medium leading-none text-carbon underline underline-offset-4 sm:inline"
          >
            Read the limits
          </Link>
        </div>
      </div>

      <header className="sticky top-0 z-40 border-b border-mist bg-white">
        <div className="container-page flex h-16 items-center justify-between gap-6">
          <BrandMark variant="mark" priority />

          <nav className="hidden items-center gap-8 md:flex" aria-label="Primary">
            {links.map((link) => {
              const active = isActive(pathname, link.href);
              return (
                <Link
                  key={link.href}
                  href={link.href}
                  className={cn(
                    "relative py-1 text-[14px] font-medium leading-none transition-colors after:absolute after:inset-x-0 after:-bottom-1.5 after:h-px after:origin-left after:bg-carbon after:transition-transform after:duration-300 after:ease-editorial",
                    active
                      ? "text-carbon after:scale-x-100"
                      : "text-slate after:scale-x-0 hover:text-carbon hover:after:scale-x-100",
                  )}
                >
                  {link.label}
                </Link>
              );
            })}
          </nav>

          <div className="hidden items-center gap-2 md:flex">
            <Button asChild variant="ghost" size="sm">
              <a
                href="https://github.com/AdityaWagh19/Voix-F2S-System"
                target="_blank"
                rel="noreferrer"
              >
                Source
                <ArrowUpRight />
              </a>
            </Button>
            {onPlayground ? null : (
              <Button asChild size="sm">
                <Link href="/playground">
                  Open Playground
                  <ArrowUpRight />
                </Link>
              </Button>
            )}
          </div>

          <Sheet>
            <SheetTrigger asChild>
              <Button
                variant="ghost"
                size="icon"
                className="md:hidden"
                aria-label="Open menu"
              >
                <Menu />
              </Button>
            </SheetTrigger>
            <SheetContent side="right">
              <SheetHeader>
                <SheetTitle>Menu</SheetTitle>
                <SheetDescription>
                  Face-conditioned voice research. Demo only.
                </SheetDescription>
              </SheetHeader>

              <nav className="flex flex-col" aria-label="Mobile">
                {links.map((link) => {
                  const active = isActive(pathname, link.href);
                  return (
                    <SheetClose asChild key={link.href}>
                      <Link
                        href={link.href}
                        className={cn(
                          "border-b border-mist py-4 text-heading-sm font-normal tracking-[-0.02em] transition-colors",
                          active
                            ? "text-carbon"
                            : "text-slate hover:text-carbon",
                        )}
                      >
                        {link.label}
                      </Link>
                    </SheetClose>
                  );
                })}
              </nav>

              <div className="mt-auto flex flex-col gap-3">
                {onPlayground ? null : (
                  <Button asChild size="lg" className="w-full">
                    <Link href="/playground">
                      Open Playground
                      <ArrowUpRight />
                    </Link>
                  </Button>
                )}
                <p className="text-[12px] leading-relaxed text-slate">
                  Synthetic voice. Not the person in the photo.
                </p>
              </div>
            </SheetContent>
          </Sheet>
        </div>
      </header>
    </>
  );
}
