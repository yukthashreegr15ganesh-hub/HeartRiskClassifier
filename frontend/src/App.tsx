import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/DashboardPage";
import { PredictionDemoPage } from "./pages/PredictionDemoPage";
import { ModelAnalyticsPage } from "./pages/ModelAnalyticsPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { AboutResponsibleAiPage } from "./pages/AboutResponsibleAiPage";

export function AppRoutes() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<DashboardPage />} />
        <Route path="/predict" element={<PredictionDemoPage />} />
        <Route path="/analytics" element={<ModelAnalyticsPage />} />
        <Route path="/explainability" element={<ExplainabilityPage />} />
        <Route path="/about" element={<AboutResponsibleAiPage />} />
      </Routes>
    </Layout>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
