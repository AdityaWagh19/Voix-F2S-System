import Link from "next/link";
import { ArrowLeft } from "lucide-react";

import { Button } from "@/components/ui/button";

export function ComingNext({
  title,
  body,
  note,
}: {
  title: string;
  body: string;
  note: string;
}) {
  return (
    <section className="container-page pb-24">
      <div className="border border-hairline bg-white p-6 sm:p-8 lg:p-10">
        <p className="label-mono">Status / in progress</p>
        <h2 className="mt-5 text-heading font-light tracking-[-0.03em]">
          {title}
        </h2>
        <p className="mt-4 max-w-[620px] text-body leading-relaxed text-iron">
          {body}
        </p>
        <p className="mt-6 max-w-[620px] border-l-2 border-electric-violet pl-4 text-body-sm leading-relaxed text-graphite">
          {note}
        </p>
        <div className="mt-8">
          <Button asChild variant="outline">
            <Link href="/">
              <ArrowLeft />
              Back to Overview
            </Link>
          </Button>
        </div>
      </div>
    </section>
  );
}
