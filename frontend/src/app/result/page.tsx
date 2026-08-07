"use client";

import { useEffect, useState, Suspense } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import { motion, type Variants } from "framer-motion";
import { BACKEND_URL } from "@/config";
import {
  Activity, ShieldCheck, Download, Bookmark, RefreshCw,
  FileText, ShieldAlert, BookOpen, CheckSquare, Layers,
  Eye, ArrowLeft, CheckCircle2, BarChart3
} from "lucide-react";

interface ReportData {
  report_id: string;
  image_type: string;
  original_filename: string;
  original_url: string;
  heatmap_url: string;
  mask_url: string;
  enhanced_url: string;
  pdf_url: string;
  disease: string;
  confidence: number;
  severity: string;
  findings: { 
    summary: string; 
    details: string[];
    region?: number[];
  };
  evidence: { summary: string; evidence: Array<{ source: string; text: string }> };
  recommendations: string[];
  quality_status: {
    is_valid: boolean;
    blur_score: number;
    orientation: string;
    contrast_score: number;
    brightness_score: number;
    dimensions: string;
  };
}

type LayerMode = "original" | "heatmap" | "segmentation" | "enhanced";

const SEVERITY_STYLES: Record<string, { badge: string; glow: string; text: string }> = {
  Normal:   { badge: "badge-emerald", glow: "shadow-[0_0_20px_rgba(16,185,129,0.12)]", text: "text-emerald-400" },
  Mild:     { badge: "badge-cyan",    glow: "shadow-[0_0_20px_rgba(6,182,212,0.12)]",  text: "text-cyan-400"    },
  Moderate: { badge: "badge-amber",   glow: "shadow-[0_0_20px_rgba(245,158,11,0.12)]", text: "text-amber-400"   },
  Severe:   { badge: "badge-rose",    glow: "shadow-[0_0_20px_rgba(244,63,94,0.12)]",  text: "text-rose-400"    },
};

const LAYERS: { key: LayerMode; label: string }[] = [
  { key: "original",     label: "Original"  },
  { key: "enhanced",     label: "Enhanced"  },
  { key: "heatmap",      label: "GradCAM"   },
  { key: "segmentation", label: "SegMask"   },
];

const fadeUp: Variants = {
  hidden: { opacity: 0, y: 20 },
  show: (i: number) => ({ opacity: 1, y: 0, transition: { delay: i * 0.08, duration: 0.45, ease: [0.4, 0, 0.2, 1] } }),
};

function ResultWorkspace() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const reportId = searchParams.get("id");

  const [report, setReport] = useState<ReportData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [overlayMode, setOverlayMode] = useState<"heatmap" | "segmentation">("heatmap");
  const [overlayOpacity, setOverlayOpacity] = useState<number>(0.7);
  const [saveStatus, setSaveStatus] = useState<"unsaved" | "saving" | "saved">("saved");

  useEffect(() => {
    if (!reportId) {
      setError("No report ID provided.");
      setLoading(false);
      return;
    }
    const fetchReport = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/analysis/status/${reportId}`);
        if (!res.ok) throw new Error("Medical report session not found.");
        setReport(await res.json());
      } catch (err: any) {
        setError(err.message || "Failed to load clinical report.");
      } finally {
        setLoading(false);
      }
    };
    fetchReport();
  }, [reportId]);

  const triggerPdfDownload = () => {
    if (report) window.open(`${BACKEND_URL}${report.pdf_url}`, "_blank");
  };

  const handleSaveToggle = () => {
    setSaveStatus("saving");
    setTimeout(() => setSaveStatus("saved"), 800);
  };

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center">
        <div className="flex flex-col items-center gap-4">
          <div className="relative w-14 h-14">
            <Activity className="w-14 h-14 text-emerald-400 animate-spin" />
            <div className="absolute inset-0 rounded-full bg-emerald-500/8 animate-ping" />
          </div>
          <p className="text-slate-400 text-xs font-mono">Loading Clinical Report...</p>
        </div>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center p-6">
        <div className="w-full max-w-md glassmorphism p-10 rounded-3xl border border-rose-900/30 text-center flex flex-col items-center">
          <ShieldAlert className="w-12 h-12 text-rose-400 mb-4" />
          <h3 className="font-bold text-lg text-slate-100 mb-2">Report Error</h3>
          <p className="text-slate-400 text-xs mb-8">{error}</p>
          <button onClick={() => router.push("/upload")} className="btn-secondary">
            Return to Workstation
          </button>
        </div>
      </div>
    );
  }

  const sevStyle = SEVERITY_STYLES[report.severity] ?? SEVERITY_STYLES.Normal;
  const confidencePercent = Math.round(report.confidence * 100);
  const circumference = 2 * Math.PI * 30;
  const strokeOff = circumference - (circumference * report.confidence);

  return (
    <div className="relative min-h-screen py-24 px-6 overflow-hidden bg-slate-950">
      {/* Ambient glows */}
      <div className="absolute top-[10%] left-[5%] w-[400px] h-[400px] rounded-full bg-emerald-500/4 blur-[140px] pointer-events-none" />
      <div className="absolute bottom-[15%] right-[5%] w-[380px] h-[380px] rounded-full bg-cyan-500/4 blur-[140px] pointer-events-none" />

      <div className="max-w-7xl mx-auto relative z-10">

        {/* Top breadcrumb bar */}
        <motion.div
          initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }}
          className="flex items-center justify-between mb-8"
        >
          <button
            onClick={() => router.push("/upload")}
            className="flex items-center gap-2 text-xs text-slate-400 hover:text-slate-200 transition-colors group"
          >
            <ArrowLeft className="w-3.5 h-3.5 group-hover:-translate-x-0.5 transition-transform" />
            New Scan
          </button>
          <div className="flex items-center gap-2">
            <span className="badge badge-emerald">
              <CheckCircle2 className="w-2.5 h-2.5" /> Analysis Complete
            </span>
            <span className="text-[10px] text-slate-600 font-mono">{report.report_id}</span>
          </div>
        </motion.div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">

          {/* LEFT: Visual workspace */}
          <div className="lg:col-span-7 flex flex-col gap-5">

            <motion.div
              initial={{ opacity: 0, scale: 0.98 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.5 }}
              className="glassmorphism rounded-2xl border border-slate-800/60 overflow-hidden"
            >
              <div className="px-5 py-3.5 border-b border-slate-800/50 bg-slate-900/20 flex items-center justify-between flex-wrap gap-3">
                <div className="flex items-center gap-2.5">
                  <div className="w-7 h-7 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
                    <Layers className="w-3.5 h-3.5 text-emerald-400" />
                  </div>
                  <div>
                    <p className="text-[10px] font-bold text-slate-300 font-mono uppercase tracking-wider">Diagnostic Layer Workspace</p>
                    <p className="text-[9px] text-slate-600 font-mono truncate max-w-[180px]">{report.original_filename}</p>
                  </div>
                </div>

                <div className="flex bg-slate-950 p-0.5 rounded-lg border border-slate-800/80 gap-0.5">
                  <button
                    onClick={() => setOverlayMode("heatmap")}
                    className={`px-3 py-1.5 rounded-md text-[10px] font-semibold font-mono transition-all cursor-pointer ${
                      overlayMode === "heatmap" ? "bg-slate-800 text-slate-100 shadow-sm" : "text-slate-500 hover:text-slate-300"
                    }`}
                  >
                    GradCAM
                  </button>
                  <button
                    onClick={() => setOverlayMode("segmentation")}
                    className={`px-3 py-1.5 rounded-md text-[10px] font-semibold font-mono transition-all cursor-pointer ${
                      overlayMode === "segmentation" ? "bg-slate-800 text-slate-100 shadow-sm" : "text-slate-500 hover:text-slate-300"
                    }`}
                  >
                    SegMask
                  </button>
                </div>
              </div>

              <div className="w-full aspect-square bg-slate-950 relative flex items-center justify-center p-4">
                {/* Unified Relative Container for perfect pixel-precision alignment */}
                <div className="relative w-full h-full max-h-[500px] flex items-center justify-center">
                  {/* Base Image */}
                  <img
                    src={`${BACKEND_URL}${report.original_url}`}
                    alt="Base Scan"
                    className="w-full h-full object-contain"
                  />

                  {/* Overlaid Heatmap Layer */}
                  <img
                    src={`${BACKEND_URL}${report.heatmap_url}`}
                    alt="GradCAM Heatmap Overlay"
                    className="absolute w-full h-full object-contain mix-blend-screen pointer-events-none transition-opacity duration-150"
                    style={{ opacity: overlayMode === "heatmap" ? overlayOpacity : 0 }}
                  />

                  {/* Overlaid Segmentation Layer */}
                  <img
                    src={`${BACKEND_URL}${report.mask_url}`}
                    alt="Segmentation Mask Overlay"
                    className="absolute w-full h-full object-contain mix-blend-screen pointer-events-none transition-opacity duration-150"
                    style={{ opacity: overlayMode === "segmentation" ? overlayOpacity : 0 }}
                  />
                </div>

                {report.disease !== "Normal" && (
                  <div className="absolute top-4 left-4 px-2.5 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/25 flex items-center gap-1.5">
                    <Activity className="w-3 h-3 text-emerald-400 animate-pulse" />
                    <span className="text-[9px] font-mono text-emerald-400 tracking-wider">COORDINATE_LOCK: ACTIVATED</span>
                  </div>
                )}

                <div className="absolute bottom-4 right-4 px-2.5 py-1 rounded-lg bg-slate-950/80 border border-slate-800/80">
                  <span className="text-[9px] font-mono text-slate-400 uppercase tracking-widest">
                    {overlayMode === "heatmap" ? "GradCAM Explainability" : "Seg. Mask Overlay"}
                  </span>
                </div>
              </div>

              {/* Slider for overlay intensity */}
              <div className="px-5 py-3 border-t border-slate-800/40 bg-slate-900/10 flex items-center justify-between gap-4">
                <span className="text-[9px] font-mono text-slate-500 uppercase tracking-wider">Overlay Opacity: {Math.round(overlayOpacity * 100)}%</span>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={overlayOpacity}
                  onChange={(e) => setOverlayOpacity(parseFloat(e.target.value))}
                  className="flex-1 max-w-[200px] h-1 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-emerald-400"
                />
              </div>

              <div className="px-5 py-3 border-t border-slate-800/40 bg-slate-900/10 grid grid-cols-4 gap-2 text-center">
                {[
                  { label: "Resolution", value: report.quality_status.dimensions },
                  { label: "Sharpness",  value: report.quality_status.blur_score  },
                  { label: "Orientation",value: "Correct", green: true },
                  { label: "Contrast",   value: report.quality_status.contrast_score },
                ].map(({ label, value, green }) => (
                  <div key={label}>
                    <p className="text-[9px] text-slate-600 font-mono uppercase tracking-widest mb-0.5">{label}</p>
                    <p className={`text-[10px] font-mono font-semibold ${green ? "text-emerald-400" : "text-slate-300"}`}>{value}</p>
                  </div>
                ))}
              </div>
            </motion.div>

            <motion.div
              initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}
              className="flex gap-3 items-center"
            >
              <button onClick={triggerPdfDownload} className="btn-primary flex-1 py-3 text-sm shadow-[0_0_25px_rgba(16,185,129,0.25)]">
                <Download className="w-4 h-4" /> Download Clinical PDF
              </button>

              <button
                onClick={handleSaveToggle}
                className={`px-5 py-3 rounded-xl border font-semibold text-sm flex items-center gap-2 cursor-pointer transition-all ${
                  saveStatus === "saved" ? "glassmorphism-glow border-emerald-500/30 text-emerald-400" : "glassmorphism border-slate-800 text-slate-300 hover:border-slate-700"
                }`}
              >
                <Bookmark className={`w-4 h-4 ${saveStatus === "saved" ? "fill-emerald-400" : ""}`} />
                {saveStatus === "saved" ? "Archived" : "Archive"}
              </button>

              <button onClick={() => router.push("/upload")} className="btn-secondary px-4 py-3 rounded-xl" title="New Scan">
                <RefreshCw className="w-4 h-4" />
              </button>
            </motion.div>
          </div>

          {/* RIGHT: Clinical logs */}
          <div className="lg:col-span-5 flex flex-col gap-5">

            <motion.div
              custom={0} initial="hidden" animate="show" variants={fadeUp}
              className={`glassmorphism border border-slate-800/60 rounded-2xl p-6 flex items-center justify-between gap-4 ${sevStyle.glow}`}
            >
              <div className="space-y-2 flex-1 min-w-0">
                <p className="text-[10px] font-mono text-slate-500 uppercase tracking-widest">Primary Diagnostic Node</p>
                <h1 className="text-2xl font-extrabold text-slate-100 tracking-tight leading-none truncate">
                  {report.disease}
                </h1>
                <div className="flex flex-wrap gap-2 items-center mt-1">
                  <span className="badge badge-slate">{report.image_type}</span>
                  {report.disease !== "Normal" && (
                    <span className={`badge ${sevStyle.badge}`}>{report.severity}</span>
                  )}
                </div>
              </div>

              <div className="flex flex-col items-center gap-1 flex-shrink-0">
                <div className="relative w-20 h-20">
                  <svg className="w-full h-full -rotate-90" viewBox="0 0 80 80">
                    <circle cx="40" cy="40" r="30" stroke="#0f172a" strokeWidth="5" fill="transparent" />
                    <circle
                      cx="40" cy="40" r="30"
                      stroke="url(#cGrad)" strokeWidth="5" fill="transparent"
                      strokeLinecap="round"
                      strokeDasharray={circumference}
                      strokeDashoffset={strokeOff}
                      className="transition-all duration-1000"
                    />
                    <defs>
                      <linearGradient id="cGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" stopColor="#10b981" />
                        <stop offset="100%" stopColor="#06b6d4" />
                      </linearGradient>
                    </defs>
                  </svg>
                  <div className="absolute inset-0 flex flex-col items-center justify-center">
                    <span className="text-base font-bold font-mono text-slate-100">{confidencePercent}%</span>
                    <span className="text-[7px] text-slate-500 font-mono uppercase">Conf</span>
                  </div>
                </div>
              </div>
            </motion.div>

            {/* Caused Area Localization Graph */}
            <motion.div
              custom={1} initial="hidden" animate="show" variants={fadeUp}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-5 space-y-4"
            >
              <div className="flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-emerald-400" />
                <h3 className="text-[10px] font-bold text-slate-400 font-mono uppercase tracking-widest">Caused Area Localization Graph</h3>
              </div>
              
              <div className="grid grid-cols-1 sm:grid-cols-12 gap-4 items-center">
                {/* Left: Interactive Target Grid */}
                <div className="sm:col-span-5 flex justify-center">
                  <div className="relative w-36 h-36 bg-slate-950/60 border border-slate-800/80 rounded-xl overflow-hidden flex items-center justify-center">
                    {/* Background Crosshairs */}
                    <div className="absolute w-full h-[1px] bg-slate-800/40" />
                    <div className="absolute h-full w-[1px] bg-slate-800/40" />
                    <div className="absolute w-full h-[1px] bg-slate-700/10 top-1/4" />
                    <div className="absolute w-full h-[1px] bg-slate-700/10 top-3/4" />
                    <div className="absolute h-full w-[1px] bg-slate-700/10 left-1/4" />
                    <div className="absolute h-full w-[1px] bg-slate-700/10 left-3/4" />
                    
                    {/* Inner concentric rings */}
                    <div className="absolute w-24 h-24 rounded-full border border-slate-800/40" />
                    <div className="absolute w-12 h-12 rounded-full border border-slate-800/40" />
                    
                    {/* Plot the pulsing lesion coordinates */}
                    {report.findings.region && report.disease !== "Normal" ? (
                      (() => {
                        const [cx, cy, rx, ry] = report.findings.region;
                        return (
                          <div 
                            className="absolute flex items-center justify-center"
                            style={{ 
                              left: `${cx * 100}%`, 
                              top: `${cy * 100}%`,
                              transform: "translate(-50%, -50%)" 
                            }}
                          >
                            {/* Pulsing glow boundary */}
                            <div 
                              className="absolute rounded-full bg-rose-500/10 border border-rose-500/40 animate-pulse"
                              style={{ 
                                width: `${Math.max(20, rx * 144 * 2)}px`, 
                                height: `${Math.max(20, ry * 144 * 2)}px` 
                              }}
                            />
                            {/* Bounding Crosshair Target */}
                            <div className="w-1.5 h-1.5 rounded-full bg-rose-500 relative">
                              <div className="absolute inset-0 rounded-full bg-rose-400 animate-ping" />
                            </div>
                          </div>
                        );
                      })()
                    ) : (
                      /* Normal sweep line animation */
                      <div className="absolute inset-0 w-full h-full bg-gradient-to-b from-emerald-500/0 via-emerald-500/10 to-emerald-500/0 animate-pulse pointer-events-none" />
                    )}
                  </div>
                </div>

                {/* Right: Metrics readout */}
                <div className="sm:col-span-7 space-y-3 font-mono text-[10px]">
                  {report.findings.region && report.disease !== "Normal" ? (
                    (() => {
                      const [cx, cy, rx, ry] = report.findings.region;
                      const areaPercent = ((rx * 2) * (ry * 2) * 100).toFixed(1);
                      // Determine spatial quadrant
                      const vert = cy < 0.5 ? "Superior" : "Inferior";
                      const horiz = cx < 0.5 ? "Left Zone" : "Right Zone";
                      return (
                        <>
                          <div className="flex justify-between border-b border-slate-800/40 pb-1.5">
                            <span className="text-slate-500">LESION AXIS:</span>
                            <span className="text-slate-300 font-semibold">X: {Math.round(cx*100)}% | Y: {Math.round(cy*100)}%</span>
                          </div>
                          <div className="flex justify-between border-b border-slate-800/40 pb-1.5">
                            <span className="text-slate-500">BOUNDS SIZE:</span>
                            <span className="text-slate-300 font-semibold">{Math.round(rx*200)}% × {Math.round(ry*200)}%</span>
                          </div>
                          <div className="flex justify-between border-b border-slate-800/40 pb-1.5">
                            <span className="text-slate-500">AFFECTED ZONE:</span>
                            <span className="text-rose-400 font-bold uppercase">{vert} {horiz}</span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-500">SCAN AREA RATIO:</span>
                            <span className="text-rose-400 font-bold">{areaPercent}%</span>
                          </div>
                        </>
                      );
                    })()
                  ) : (
                    <>
                      <div className="flex justify-between border-b border-slate-800/40 pb-1.5">
                        <span className="text-slate-500">ANOMALY INDEX:</span>
                        <span className="text-emerald-400 font-semibold">0.0% Detected</span>
                      </div>
                      <div className="flex justify-between border-b border-slate-800/40 pb-1.5">
                        <span className="text-slate-500">DENSITY SIGNAL:</span>
                        <span className="text-emerald-400 font-semibold">Uniform / Standard</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-500">STATUS DIAGNOSIS:</span>
                        <span className="text-emerald-400 font-bold uppercase">Clear Scan</span>
                      </div>
                    </>
                  )}
                </div>
              </div>
            </motion.div>

            {/* Findings */}
            <motion.div
              custom={2} initial="hidden" animate="show" variants={fadeUp}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-6 space-y-4"
            >
              <h3 className="text-[10px] font-bold font-mono text-slate-400 uppercase tracking-widest flex items-center gap-2">
                <FileText className="w-3.5 h-3.5 text-emerald-400" /> Observations & Findings
              </h3>
              <p className="text-xs text-slate-300 leading-relaxed p-3 rounded-xl bg-slate-950/50 border border-slate-800/60">
                {report.findings.summary}
              </p>
              <div className="space-y-2">
                {report.findings.details.map((d, idx) => (
                  <div key={idx} className="flex gap-2.5 items-start text-xs text-slate-400">
                    <div className="w-1 h-1 rounded-full bg-emerald-500 mt-1.5 flex-shrink-0" />
                    <span className="leading-relaxed">{d}</span>
                  </div>
                ))}
              </div>
            </motion.div>

            {/* Citations */}
            <motion.div
              custom={3} initial="hidden" animate="show" variants={fadeUp}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-6 space-y-4"
            >
              <h3 className="text-[10px] font-bold font-mono text-slate-400 uppercase tracking-widest flex items-center gap-2">
                <BookOpen className="w-3.5 h-3.5 text-emerald-400" /> Evidence-Based Citations
              </h3>
              <blockquote className="text-xs text-slate-400 italic leading-relaxed border-l-2 border-emerald-500/60 pl-3 bg-emerald-500/3 rounded-r-lg py-2">
                {report.evidence.summary}
              </blockquote>
              <div className="space-y-3">
                {report.evidence.evidence.map((ev, idx) => (
                  <div key={idx} className="p-3 rounded-xl bg-slate-950/40 border border-slate-800/50">
                    <p className="text-[9px] font-bold font-mono text-emerald-400 uppercase tracking-widest mb-1">{ev.source}</p>
                    <p className="text-[11px] text-slate-400 leading-relaxed">"{ev.text}"</p>
                  </div>
                ))}
              </div>
            </motion.div>

            {/* Recommendations */}
            <motion.div
              custom={4} initial="hidden" animate="show" variants={fadeUp}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-6 space-y-4"
            >
              <h3 className="text-[10px] font-bold font-mono text-slate-400 uppercase tracking-widest flex items-center gap-2">
                <CheckSquare className="w-3.5 h-3.5 text-emerald-400" /> Action Recommendations
              </h3>
              <div className="space-y-2.5">
                {report.recommendations.map((rec, idx) => (
                  <div key={idx} className="flex gap-3 items-start p-3 rounded-xl bg-slate-950/30 border border-slate-800/40 hover:border-slate-700/60 transition-colors">
                    <span className="w-5 h-5 rounded-full bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-[9px] text-emerald-400 font-bold font-mono flex-shrink-0">
                      {idx + 1}
                    </span>
                    <span className="text-xs text-slate-300 leading-relaxed">{rec}</span>
                  </div>
                ))}
              </div>
            </motion.div>

          </div>
        </div>
      </div>
    </div>
  );
}

export default function ResultPage() {
  return (
    <Suspense fallback={
      <div className="min-h-screen bg-slate-950 flex items-center justify-center">
        <div className="flex flex-col items-center gap-3">
          <Activity className="w-10 h-10 text-emerald-400 animate-spin" />
          <p className="text-slate-400 text-xs font-mono">Loading Workspace...</p>
        </div>
      </div>
    }>
      <ResultWorkspace />
    </Suspense>
  );
}
