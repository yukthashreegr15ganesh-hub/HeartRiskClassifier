import { AlertTriangle } from "lucide-react";

export const OFFICIAL_EDUCATIONAL_NOTICE =
  "This application is an educational machine-learning demonstration trained on a small historical public dataset. It is not a medical device, diagnostic tool, or substitute for professional medical advice. Predictions must not be used to make healthcare decisions.";

interface DisclaimerBannerProps {
  compact?: boolean;
}

export function DisclaimerBanner({ compact = false }: DisclaimerBannerProps) {
  return (
    <div
      role="note"
      aria-label="Educational use disclaimer"
      className={`rounded-xl border border-amber-300 bg-amber-50/90 text-amber-950 ${
        compact ? "px-4 py-3 text-xs" : "p-4 text-sm"
      }`}
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" aria-hidden="true" />
        <div>
          <p className="font-semibold text-amber-900">Educational ML Demo Notice — Not for Medical Use</p>
          <p className="mt-1 leading-relaxed text-amber-900/90">{OFFICIAL_EDUCATIONAL_NOTICE}</p>
        </div>
      </div>
    </div>
  );
}
