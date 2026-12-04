export function Premise() {
  return (
    <section className="container-page py-16 lg:py-24">
      <div className="grid gap-10 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
        <div>
          <p className="label-mono">01 / Premise</p>
          <h2 className="display-md mt-5 max-w-[520px]">
            A photograph is not a recording.
          </h2>
        </div>

        <div className="max-w-[560px] lg:justify-self-end">
          <p className="serif-note text-iron">
            VOIX asks a narrower question: can facial appearance predict a
            distribution of speaker characteristics? The canonical path is
            frozen, measurable, and deliberately small. It does not recover a
            voice from a face.
          </p>
          <p className="mt-5 text-body-sm leading-relaxed text-graphite">
            The face conditions a sampled speaker embedding. The embedding
            conditions a neural vocoder. What comes out is a synthetic
            candidate, not the person in the image.
          </p>
          <div className="mt-8 border-l-2 border-electric-violet pl-4">
            <p className="text-body-sm leading-relaxed text-iron">
              One face maps to a distribution. A distribution is not an
              identity match, and a candidate is not an impersonation.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
