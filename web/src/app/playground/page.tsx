import type { Metadata } from "next";

import { PageIntro } from "@/components/page-intro";
import { Availability } from "@/components/playground/availability";
import { FieldBackdrop } from "@/components/playground/field-backdrop";
import { Workbench } from "@/components/playground/workbench";

export const metadata: Metadata = {
  title: "Playground",
  description:
    "Use a face you have permission to use, choose a line, and listen to a few synthetic voices generated live by the VOIX demo.",
};

export default function PlaygroundPage() {
  return (
    <main className="relative isolate">
      <FieldBackdrop />

      <PageIntro
        label="Playground"
        title="Hear what a face suggests."
        description="Bring a photo you have permission to use, choose a line, and listen to a few synthetic voices built from it. Every run is generated live. The result is a new voice, not a recording of the person in the photo."
        aside={<Availability />}
      />

      <section className="container-page pb-24">
        <Workbench />
      </section>
    </main>
  );
}
