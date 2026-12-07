import Link from "next/link";
import { ArrowUpRight } from "lucide-react";

import { BrandMark } from "@/components/brand-mark";
import { Reveal, Stagger, StaggerItem } from "@/components/motion/reveal";
import {
  GithubIcon,
  LinkedinIcon,
  XIcon,
} from "@/components/social-icons";

const pageLinks = [
  { href: "/", label: "Overview" },
  { href: "/playground", label: "Playground" },
  { href: "/licenses", label: "Licenses" },
];

const recordLinks = [
  {
    href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/SCOPE.md",
    label: "Scope of record",
  },
  {
    href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/API.md",
    label: "API contract",
  },
  {
    href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/results/RESEARCH_STATUS.md",
    label: "Research status",
  },
  {
    href: "https://github.com/AdityaWagh19/Voix-F2S-System",
    label: "Source repository",
  },
];

const socialLinks = [
  {
    href: "https://github.com/AdityaWagh19",
    label: "GitHub",
    icon: GithubIcon,
  },
  {
    href: "https://www.linkedin.com/in/adityawaghcse",
    label: "LinkedIn",
    icon: LinkedinIcon,
  },
  {
    href: "https://x.com/AdityaaWagh",
    label: "X",
    icon: XIcon,
  },
];

export function SiteFooter() {
  return (
    <footer className="border-t border-mist bg-white">
      <div className="container-page py-16 lg:py-20">
        <div className="grid gap-12 lg:grid-cols-[1.45fr_0.55fr]">
          <Reveal>
            <BrandMark variant="stacked" />
            <p className="mt-6 max-w-md text-body-sm leading-relaxed text-slate">
              Face-conditioned voice research. A face is a hint; the voice is
              generated. Not an identity match, not impersonation, and not a
              production system.
            </p>
          </Reveal>

          <Stagger className="grid grid-cols-2 gap-8" delay={0.08}>
            <StaggerItem>
              <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-fog">
                Pages
              </p>
              <ul className="mt-4 space-y-2">
                {pageLinks.map((link) => (
                  <li key={link.href}>
                    <Link
                      href={link.href}
                      className="text-body-sm text-slate underline-offset-4 transition-colors hover:text-carbon hover:underline"
                    >
                      {link.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </StaggerItem>

            <StaggerItem>
              <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-fog">
                Record
              </p>
              <ul className="mt-4 space-y-2">
                {recordLinks.map((link) => (
                  <li key={link.href}>
                    <a
                      href={link.href}
                      target="_blank"
                      rel="noreferrer"
                      className="group inline-flex items-center gap-1 text-body-sm text-slate underline-offset-4 transition-colors hover:text-carbon hover:underline"
                    >
                      {link.label}
                      <ArrowUpRight
                        className="size-3 opacity-0 transition-opacity group-hover:opacity-100"
                        aria-hidden="true"
                      />
                    </a>
                  </li>
                ))}
              </ul>
            </StaggerItem>
          </Stagger>
        </div>

        <Reveal className="mt-14 border-t border-mist pt-8" delay={0.05}>
          <div className="flex flex-col gap-8 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <p className="text-[10px] font-medium uppercase tracking-[0.09em] text-fog">
                Built by
              </p>
              <p className="mt-2 text-[22px] font-semibold tracking-[-0.03em] text-carbon">
                Aditya Wagh
              </p>
              <div className="mt-4 flex flex-wrap gap-2">
                {socialLinks.map((social) => {
                  const Icon = social.icon;
                  return (
                    <a
                      key={social.label}
                      href={social.href}
                      target="_blank"
                      rel="noreferrer"
                      className="group inline-flex items-center gap-2 rounded-[4px] border border-mist bg-ash px-3 py-2 text-[10px] font-medium uppercase tracking-[0.07em] text-slate transition-colors hover:border-electric-blue hover:bg-white hover:text-carbon focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-blue"
                    >
                      <Icon className="size-3.5 transition-[color,transform] duration-200 group-hover:-translate-y-0.5 group-hover:text-electric-blue" />
                      {social.label}
                    </a>
                  );
                })}
              </div>
            </div>

            <a
              href="https://github.com/AdityaWagh19/Voix-F2S-System"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 text-body-sm text-slate underline decoration-mist underline-offset-4 transition-colors hover:text-carbon hover:decoration-carbon"
            >
              View the source
              <ArrowUpRight className="size-3.5" aria-hidden="true" />
            </a>
          </div>
        </Reveal>

        <div className="mt-12 flex flex-col gap-3 border-t border-mist pt-6 text-[12px] text-fog sm:flex-row sm:items-center sm:justify-between">
          <p>MIT code license. Model weights remain research-only.</p>
          <p>Not a commercial product</p>
        </div>
      </div>
    </footer>
  );
}
