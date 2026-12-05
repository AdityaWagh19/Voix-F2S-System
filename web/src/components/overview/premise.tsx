export function Premise() {
  return (
    <section className="container-page py-16 lg:py-24">
      <div className="grid gap-10 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
        <div>
          <p className="eyebrow">01 / The idea</p>
          <h2 className="display-md mt-5 max-w-[520px]">
            A photo can hint at a voice. It cannot contain one.
          </h2>
        </div>

        <div className="max-w-[560px] lg:justify-self-end">
          <p className="lead text-iron">
            People often guess how someone sounds from how they look. VOIX tests
            whether a computer can learn a similar, limited pattern — and then
            generate voices that fit the pattern, not the person.
          </p>
          <p className="mt-5 text-body leading-relaxed text-graphite">
            Every result is a new synthetic voice. It is not a recording, not an
            identity match, and not an impersonation.
          </p>

          <div className="mt-8 grid gap-4 sm:grid-cols-2">
            <div className="border-t border-hairline pt-4">
              <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-graphite">
                What it does
              </p>
              <p className="mt-2 text-body-sm leading-relaxed text-iron">
                Learns a statistical link between faces and voices, then samples
                a small set of related candidates.
              </p>
            </div>
            <div className="border-t border-hairline pt-4">
              <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-graphite">
                What it does not do
              </p>
              <p className="mt-2 text-body-sm leading-relaxed text-iron">
                Identify a person, recover a real voice, or verify identity.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
