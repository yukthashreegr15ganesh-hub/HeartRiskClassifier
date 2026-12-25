import type { ModelEvaluation } from "../types/api";

interface RocCurveSvgProps {
  models: ModelEvaluation[];
  selectedKey: string;
}

const COLORS: Record<string, string> = {
  logistic_regression: "#0284c7",
  random_forest: "#0f766e",
  gradient_boosting: "#6366f1",
};

export function RocCurveSvg({ models, selectedKey }: RocCurveSvgProps) {
  const width = 460;
  const height = 340;
  const pad = 48;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;

  const toX = (fpr: number) => pad + fpr * plotW;
  const toY = (tpr: number) => pad + (1 - tpr) * plotH;

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="mx-auto w-full max-w-lg"
        role="img"
        aria-label="ROC curve comparison across trained models"
      >
        {/* Grid */}
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
          <g key={tick}>
            <line
              x1={pad}
              y1={toY(tick)}
              x2={width - pad}
              y2={toY(tick)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <line
              x1={toX(tick)}
              y1={pad}
              x2={toX(tick)}
              y2={height - pad}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text x={pad - 8} y={toY(tick) + 4} textAnchor="end" fontSize="10" fill="#64748b">
              {tick.toFixed(2)}
            </text>
            <text x={toX(tick)} y={height - pad + 16} textAnchor="middle" fontSize="10" fill="#64748b">
              {tick.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Diagonal baseline */}
        <line
          x1={toX(0)}
          y1={toY(0)}
          x2={toX(1)}
          y2={toY(1)}
          stroke="#94a3b8"
          strokeDasharray="4 4"
          strokeWidth="1.5"
        />

        {/* ROC curves */}
        {models.map((m) => {
          const pts = m.roc_curve.fpr
            .map((fpr, idx) => `${toX(fpr).toFixed(1)},${toY(m.roc_curve.tpr[idx]).toFixed(1)}`)
            .join(" ");
          const color = COLORS[m.model_key] || "#0f766e";
          const isSelected = m.model_key === selectedKey;
          return (
            <polyline
              key={m.model_key}
              fill="none"
              stroke={color}
              strokeWidth={isSelected ? 3 : 2}
              strokeOpacity={isSelected ? 1 : 0.75}
              points={pts}
            />
          );
        })}

        {/* Axis labels */}
        <text x={width / 2} y={height - 8} textAnchor="middle" fontSize="11" fontWeight="600" fill="#334155">
          False Positive Rate
        </text>
        <text
          x={14}
          y={height / 2}
          textAnchor="middle"
          fontSize="11"
          fontWeight="600"
          fill="#334155"
          transform={`rotate(-90 14 ${height / 2})`}
        >
          True Positive Rate
        </text>
      </svg>

      <div className="mt-3 flex flex-wrap justify-center gap-4 text-xs">
        {models.map((m) => (
          <div key={m.model_key} className="flex items-center gap-2">
            <span
              className="inline-block h-2.5 w-5 rounded-full"
              style={{ backgroundColor: COLORS[m.model_key] || "#0f766e" }}
            />
            <span className={m.model_key === selectedKey ? "font-semibold text-slate-900" : "text-slate-600"}>
              {m.display_name} (AUC {m.test_metrics.roc_auc.toFixed(3)})
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
