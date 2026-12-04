import Link from "next/link";

import { BrandMark } from "@/components/brand-mark";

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

export function SiteFooter() {
  return (
    <footer className="bg-linen">
      <div className="container-page py-16">
        <div className="grid gap-12 md:grid-cols-[1.5fr_1fr_1fr]">
          <div>
            <BrandMark />
            <p className="mt-5 max-w-sm text-body-sm leading-relaxed text-graphite">
              Face-conditioned voice research. One face maps to a distribution
              of synthetic candidates — not an identity match, not
              impersonation, and not a production system.
            </p>
          </div>

          <div>
            <p className="label-mono">Pages</p>
            <ul className="mt-4 space-y-2">
              {pageLinks.map((link) => (
                <li key={link.href}>
                  <Link
                    href={link.href}
                    className="text-body-sm text-iron underline-offset-4 hover:text-ink hover:underline"
                  >
                    {link.label}
                  </Link>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <p className="label-mono">Record</p>
            <ul className="mt-4 space-y-2">
              {recordLinks.map((link) => (
                <li key={link.href}>
                  <a
                    href={link.href}
                    target="_blank"
                    rel="noreferrer"
                    className="text-body-sm text-iron underline-offset-4 hover:text-ink hover:underline"
                  >
                    {link.label}
                  </a>
                </li>
              ))}
            </ul>
          </div>
        </div>

        <div className="mt-16 flex flex-col gap-3 border-t border-hairline pt-6 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-[12px] text-graphite">
            MIT code license. Model weights remain research-only.
          </p>
          <p className="font-mono text-[10px] uppercase tracking-[1.2px] text-graphite">
            Not a commercial product
          </p>
        </div>
      </div>
    </footer>
  );
}
