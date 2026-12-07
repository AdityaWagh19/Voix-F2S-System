import { cn } from "@/lib/utils";

export function DeskCard({
  id,
  index,
  title,
  note,
  action,
  children,
  className,
  bodyClassName,
}: {
  id?: string;
  index: string;
  title: string;
  note?: React.ReactNode;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <section
      id={id}
      className={cn(
        "flex min-w-0 scroll-mt-8 flex-col border border-hairline bg-white",
        className,
      )}
    >
      <header className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2 border-b border-hairline px-5 py-4 sm:px-6">
        <div className="flex items-baseline gap-3">
          <span className="tabular text-[11px] font-medium text-electric-violet">
            {index}
          </span>
          <h2 className="text-subheading">{title}</h2>
        </div>
        <div className="flex items-center gap-3">
          {note ? (
            <p className="text-[11px] uppercase tracking-[0.06em] text-graphite">
              {note}
            </p>
          ) : null}
          {action}
        </div>
      </header>
      <div className={cn("flex-1 p-5 sm:p-6", bodyClassName)}>{children}</div>
    </section>
  );
}

export function SessionStat({
  label,
  children,
  className,
}: {
  label: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("min-w-0", className)}>
      <dt className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
        {label}
      </dt>
      <dd className="tabular mt-1 text-body-sm text-ink">{children}</dd>
    </div>
  );
}
