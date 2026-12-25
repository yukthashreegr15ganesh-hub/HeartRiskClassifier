interface MetricCardProps {
  label: string;
  value: string | number;
  subtitle?: string;
  accent?: "teal" | "cyan" | "sky" | "slate";
}

const ACCENT_CLASSES = {
  teal: "border-t-teal-600 text-teal-800",
  cyan: "border-t-cyan-600 text-cyan-800",
  sky: "border-t-sky-600 text-sky-800",
  slate: "border-t-slate-500 text-slate-800",
};

export function MetricCard({ label, value, subtitle, accent = "teal" }: MetricCardProps) {
  return (
    <div className={`card-surface border-t-4 p-5 ${ACCENT_CLASSES[accent]}`}>
      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">{label}</p>
      <p className="mt-2 text-2xl font-bold text-slate-900">{value}</p>
      {subtitle && <p className="mt-1 text-xs text-slate-500">{subtitle}</p>}
    </div>
  );
}
