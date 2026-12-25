import { useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import {
  Activity,
  BarChart3,
  HeartPulse,
  Info,
  LayoutDashboard,
  Menu,
  Sparkles,
  X,
} from "lucide-react";
import { DisclaimerBanner } from "./DisclaimerBanner";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/predict", label: "Prediction Demo", icon: Activity },
  { to: "/analytics", label: "Model Analytics", icon: BarChart3 },
  { to: "/explainability", label: "Explainability", icon: Sparkles },
  { to: "/about", label: "About & Responsible AI", icon: Info },
];

export function Layout({ children }: { children: ReactNode }) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="min-h-screen bg-[#f0f7ff] text-slate-800">
      <header className="sticky top-0 z-30 border-b border-sky-100 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
          <NavLink to="/" className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-teal-600 to-cyan-600 text-white shadow-sm">
              <HeartPulse className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <div className="text-base font-bold tracking-tight text-slate-900">
                Heart Risk Classification Demo
              </div>
              <div className="text-xs font-medium text-teal-700">
                HeartRiskClassifier · Educational UCI ML Portfolio #40
              </div>
            </div>
          </NavLink>

          <nav className="hidden items-center gap-1 md:flex" aria-label="Primary navigation">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                className={({ isActive }) =>
                  `inline-flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition ${
                    isActive
                      ? "bg-teal-50 text-teal-800 ring-1 ring-teal-200"
                      : "text-slate-600 hover:bg-sky-50 hover:text-slate-900"
                  }`
                }
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            className="inline-flex items-center justify-center rounded-lg border border-sky-200 bg-white p-2 text-slate-700 hover:bg-sky-50 md:hidden"
            aria-label="Toggle navigation menu"
            aria-expanded={mobileOpen}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>

        {mobileOpen && (
          <nav
            className="border-t border-sky-100 bg-white px-4 py-3 md:hidden"
            aria-label="Mobile navigation"
          >
            <div className="flex flex-col gap-1">
              {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === "/"}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `inline-flex items-center gap-2.5 rounded-lg px-3 py-2.5 text-sm font-medium ${
                      isActive
                        ? "bg-teal-50 text-teal-800 ring-1 ring-teal-200"
                        : "text-slate-600 hover:bg-sky-50 hover:text-slate-900"
                    }`
                  }
                >
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </div>
          </nav>
        )}
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6 lg:px-8">
        <DisclaimerBanner compact />
        {children}
      </main>

      <footer className="mt-12 border-t border-sky-100 bg-white/80 py-6">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-4 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <p>
            HeartRiskClassifier — Educational Machine Learning Demo using the UCI Heart Disease
            (Cleveland) dataset (CC BY 4.0).
          </p>
          <p className="font-medium text-slate-600">
            Not a medical device or diagnostic tool. No prediction inputs are stored.
          </p>
        </div>
      </footer>
    </div>
  );
}
