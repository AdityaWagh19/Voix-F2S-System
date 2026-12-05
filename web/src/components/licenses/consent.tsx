import {
  ArrowUpRight,
  KeyRound,
  ScanFace,
  ShieldCheck,
  TimerReset,
} from "lucide-react";

import { SectionLabel } from "@/components/editorial";

const facts = [
  {
    icon: ShieldCheck,
    title: "Consent is a gate",
    body: "Every job requires an explicit confirmation. Missing or stale consent is rejected before synthesis.",
  },
  {
    icon: KeyRound,
    title: "The key stays server-side",
    body: "The browser talks to a same-origin proxy. The API key never enters client JavaScript.",
  },
  {
    icon: ScanFace,
    title: "Uploads are transient",
    body: "Faces are re-encoded, stripped of metadata, and deleted after the synthesis attempt.",
  },
  {
    icon: TimerReset,
    title: "Jobs expire",
    body: "Jobs expire after one hour by default. Only the consent version is stored, not the face as history.",
  },
];

export function Consent() {
  return (
    <section className="container-page py-16 lg:py-24">
      <div className="grid gap-10 lg:grid-cols-[0.92fr_1.08fr] lg:gap-16">
        <div>
          <SectionLabel index="04">Consent</SectionLabel>
          <h2 className="display-md mt-5 max-w-[520px]">
            One face, one permission.
          </h2>
          <p className="lead mt-6 max-w-[500px] text-iron">
            Consent is a gate, not a banner. The demo is built so a face cannot
            be processed just because it was uploaded.
          </p>
          <p className="mt-5 max-w-[500px] text-body leading-relaxed text-graphite">
            Use an image only when you have permission from the person in it.
            Do not use a public figure, a scraped photo, or someone else&apos;s
            face to test the system.
          </p>

          <div className="mt-8 border-l-2 border-electric-violet pl-4">
            <p className="text-body-sm leading-relaxed text-ink">
              The generated audio is synthetic. It is not a recording of the
              person in the image, and it is not evidence of their identity.
            </p>
          </div>

          <a
            href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/SCOPE.md"
            target="_blank"
            rel="noreferrer"
            className="mt-6 inline-flex items-center gap-1.5 text-body-sm text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
          >
            Read the privacy and scope rules
            <ArrowUpRight className="size-3.5" aria-hidden="true" />
          </a>
        </div>

        <div className="grid gap-px border border-hairline bg-hairline sm:grid-cols-2">
          {facts.map((fact) => {
            const Icon = fact.icon;
            return (
              <article key={fact.title} className="bg-white p-6">
                <span className="flex size-9 items-center justify-center border border-hairline text-ink">
                  <Icon className="size-4" aria-hidden="true" />
                </span>
                <h3 className="mt-5 text-body font-medium">{fact.title}</h3>
                <p className="mt-2 text-body-sm leading-relaxed text-graphite">
                  {fact.body}
                </p>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}
