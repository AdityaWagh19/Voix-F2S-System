import { AudioLines, KeyRound, ShieldCheck, TimerReset } from "lucide-react";

import { SectionIntro } from "@/components/editorial";

const items = [
  {
    icon: KeyRound,
    title: "Server-held key",
    body: "The browser calls a same-origin BFF. The API key stays in the Next.js server environment and never enters client JavaScript.",
    tag: "Same-origin proxy",
  },
  {
    icon: ShieldCheck,
    title: "Consent is a gate",
    body: "Every job requires an explicit consent flag. Only the consent version is stored; the face image is not kept as history.",
    tag: "Required",
  },
  {
    icon: TimerReset,
    title: "Uploads are transient",
    body: "Faces are re-encoded, metadata-stripped, and deleted after the synthesis attempt. Jobs expire after one hour by default.",
    tag: "1 hour TTL",
  },
  {
    icon: AudioLines,
    title: "Fallbacks are labeled",
    body: "Formant fallback is never presented as a neural voice demo. Watermarking is optional, explicit, and reported per candidate.",
    tag: "Honest output",
  },
];

export function Safeguards() {
  return (
    <section className="container-page py-16 lg:py-24">
      <SectionIntro
        index="04"
        label="Boundaries"
        title="Built to be hard to misuse."
        description={
          <p className="serif-note text-iron">
            The demo is intentionally narrow: one face, one text prompt, a small
            candidate set. The safeguards are part of the product surface, not
            an afterthought.
          </p>
        }
      />

      <div className="mt-12 grid gap-px border border-hairline bg-hairline sm:grid-cols-2 lg:grid-cols-4">
        {items.map((item) => {
          const Icon = item.icon;
          return (
            <article key={item.title} className="bg-white p-6">
              <span className="flex size-10 items-center justify-center border border-hairline text-ink">
                <Icon className="size-4" strokeWidth={1.5} aria-hidden="true" />
              </span>
              <h3 className="mt-6 text-subheading font-light tracking-[-0.02em]">
                {item.title}
              </h3>
              <p className="mt-3 text-body-sm leading-relaxed text-graphite">
                {item.body}
              </p>
              <p className="mt-6 font-mono text-[10px] uppercase tracking-[1.1px] text-graphite">
                {item.tag}
              </p>
            </article>
          );
        })}
      </div>
    </section>
  );
}
