"use client";

import { useEffect, useState, useRef, Suspense } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { motion } from "framer-motion";
import { BACKEND_URL } from "@/config";
import { Activity, ShieldCheck, CheckCircle2, ShieldAlert, Cpu, Dna, FileText, Zap } from "lucide-react";

interface Step {
  id: number;
  label: string;
  duration: number;
  status: "pending" | "running" | "done";
}

function AnalysisWorkspace() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const reportId = searchParams.get("id");

  const [currentStepIdx, setCurrentStepIdx] = useState(0);
  const [overallProgress, setOverallProgress] = useState(0);
  const [confidence, setConfidence] = useState(0);
  const [targetConfidence, setTargetConfidence] = useState(85);
  const [pipelineData, setPipelineData] = useState<any>(null);
  const [error, setError] = useState("");

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [steps, setSteps] = useState<Step[]>([
    { id: 1, label: "Verifying Image Quality & Sharpness...", duration: 15, status: "running" },
    { id: 2, label: "Analyzing Scan Orientation & Geometry...", duration: 10, status: "pending" },
    { id: 3, label: "Enhancing Radiographic Contrast (CLAHE)...", duration: 15, status: "pending" },
    { id: 4, label: "Mapping Neural Network Latent Features...", duration: 20, status: "pending" },
    { id: 5, label: "Synthesizing GradCAM Explainability Maps...", duration: 15, status: "pending" },
    { id: 6, label: "Extracting Segmentation Contours...", duration: 15, status: "pending" },
    { id: 7, label: "Querying Medical Knowledge Base...", duration: 10, status: "pending" },
    { id: 8, label: "Assembling Clinical PDF Report...", duration: 10, status: "pending" },
  ]);

  useEffect(() => {
    if (!reportId) {
      setError("No active session ID provided. Redirecting...");
      setTimeout(() => router.push("/upload"), 2500);
      return;
    }

    const fetchStatus = async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/analysis/status/${reportId}`);
        if (!res.ok) throw new Error("Unable to locate diagnostic session.");
        const data = await res.json();
        setPipelineData(data);
        setTargetConfidence(Math.round(data.confidence * 100));
      } catch (err: any) {
        setError(err.message || "Failed to establish database connection.");
      }
    };
    fetchStatus();
  }, [reportId, router]);

  // Progress simulation loop
  useEffect(() => {
    if (error || !pipelineData) return;

    const progressTimer = setInterval(() => {
      setOverallProgress((prev) => {
        if (prev >= 100) {
          clearInterval(progressTimer);
          setTimeout(() => router.push(`/result?id=${reportId}`), 1000);
          return 100;
        }
        const nextProgress = prev + 1;
        const stepThreshold = Math.floor(100 / steps.length);
        const nextStepIdx = Math.min(Math.floor(nextProgress / stepThreshold), steps.length - 1);

        if (nextStepIdx !== currentStepIdx) {
          setCurrentStepIdx(nextStepIdx);
          setSteps((prevSteps) =>
            prevSteps.map((step, idx) => {
              if (idx < nextStepIdx) return { ...step, status: "done" };
              if (idx === nextStepIdx) return { ...step, status: "running" };
              return step;
            })
          );
        }

        if (nextProgress > 30) {
          setConfidence(Math.min(targetConfidence, Math.floor(((nextProgress - 30) / 70) * targetConfidence)));
        }
        return nextProgress;
      });
    }, 55);

    return () => clearInterval(progressTimer);
  }, [pipelineData, currentStepIdx, steps.length, targetConfidence, reportId, router, error]);

  // Neural network canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animId: number;
    const width = (canvas.width = canvas.parentElement?.clientWidth || 500);
    const height = (canvas.height = 130);

    const layerSizes = [4, 6, 6, 4];
    const columns = layerSizes.length;
    const nodeRadius = 5;
    const nodes: Array<Array<{ x: number; y: number }>> = [];
    const colSpacing = width / (columns + 1);

    for (let c = 0; c < columns; c++) {
      const colNodes = [];
      const count = layerSizes[c];
      const rowSpacing = height / (count + 1);
      for (let r = 0; r < count; r++) {
        colNodes.push({ x: (c + 1) * colSpacing, y: (r + 1) * rowSpacing });
      }
      nodes.push(colNodes);
    }

    let pulseProgress = 0;
    const animateNetwork = () => {
      ctx.clearRect(0, 0, width, height);

      for (let c = 0; c < columns - 1; c++) {
        nodes[c].forEach((s) => {
          nodes[c + 1].forEach((d) => {
            const signalPos = (s.x / width) * 1.5;
            const lineGlow = Math.abs(pulseProgress - signalPos) < 0.2;
            ctx.beginPath();
            ctx.moveTo(s.x, s.y);
            ctx.lineTo(d.x, d.y);
            ctx.strokeStyle = lineGlow ? "rgba(16,185,129,0.4)" : "rgba(51,65,85,0.12)";
            ctx.lineWidth = lineGlow ? 1.5 : 0.7;
            ctx.stroke();
          });
        });
      }

      nodes.forEach((col) => {
        col.forEach((n) => {
          const signalPos = (n.x / width) * 1.5;
          const nodeActive = Math.abs(pulseProgress - signalPos) < 0.15;
          ctx.beginPath();
          ctx.arc(n.x, n.y, nodeRadius, 0, Math.PI * 2);
          ctx.fillStyle = nodeActive ? "#10b981" : "#1e293b";
          ctx.strokeStyle = nodeActive ? "#34d399" : "#334155";
          ctx.lineWidth = 1;
          if (nodeActive) { ctx.shadowColor = "#10b981"; ctx.shadowBlur = 12; }
          ctx.fill(); ctx.stroke(); ctx.shadowBlur = 0;
        });
      });

      pulseProgress += 0.015;
      if (pulseProgress > 1.8) pulseProgress = 0;
      animId = requestAnimationFrame(animateNetwork);
    };
    animateNetwork();
    return () => cancelAnimationFrame(animId);
  }, []);

  // Confidence circle math
  const circumference = 2 * Math.PI * 46;
  const strokeOffset = circumference - (circumference * confidence) / 100;

  return (
    <div className="relative min-h-screen flex flex-col justify-center items-center py-24 px-6 bg-slate-950 overflow-hidden">
      {/* Ambient glows */}
      <div className="absolute top-1/4 left-1/6 w-[400px] h-[400px] rounded-full bg-emerald-500/4 blur-[140px] pointer-events-none" />
      <div className="absolute bottom-1/4 right-1/6 w-[350px] h-[350px] rounded-full bg-cyan-500/4 blur-[140px] pointer-events-none" />

      <div className="w-full max-w-2xl flex flex-col gap-5">

        {error ? (
          <div className="glassmorphism p-10 rounded-3xl border border-rose-900/30 bg-rose-950/5 text-center flex flex-col items-center">
            <ShieldAlert className="w-12 h-12 text-rose-400 mb-4 animate-bounce" />
            <h3 className="font-bold text-lg text-slate-100 mb-2">Session Error</h3>
            <p className="text-slate-400 text-xs">{error}</p>
          </div>
        ) : (
          <>
            {/* Header */}
            <motion.div
              initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
              className="text-center space-y-2"
            >
              <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full glassmorphism-glow border border-emerald-500/30">
                <Zap className="w-3 h-3 text-emerald-400 animate-pulse" />
                <span className="text-xs font-mono text-emerald-300 tracking-wide">DEEP LEARNING PIPELINE · ACTIVE</span>
              </div>
              <h1 className="text-2xl font-bold text-slate-100">Running Clinical Analysis</h1>
              <p className="text-slate-500 text-xs font-mono">Session: {reportId}</p>
            </motion.div>

            {/* Card 1: Progress + Confidence */}
            <motion.div
              initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-6 flex flex-col md:flex-row items-center gap-6"
            >
              <div className="flex-1 w-full space-y-4">
                <div className="flex items-center gap-2.5">
                  <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
                    <Activity className="w-4 h-4 text-emerald-400 animate-pulse" />
                  </div>
                  <div>
                    <p className="text-xs font-bold text-slate-100 font-mono uppercase tracking-widest">Neural Inference Running</p>
                    <p className="text-[10px] text-slate-600 font-mono mt-0.5">DenseNet-121 · ConvNeXt · EfficientNet</p>
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="flex justify-between text-xs font-mono text-slate-400">
                    <span>Overall Diagnostics Progress</span>
                    <span className="text-emerald-400 font-bold">{overallProgress}%</span>
                  </div>
                  <div className="progress-track h-[6px]">
                    <div className="progress-fill" style={{ width: `${overallProgress}%` }} />
                  </div>
                </div>

                {/* Active step label */}
                <div className="flex items-center gap-2 text-xs text-slate-500">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping flex-shrink-0" />
                  <span className="font-mono">{steps[currentStepIdx]?.label}</span>
                </div>
              </div>

              {/* Confidence ring */}
              <div className="flex flex-col items-center gap-1.5 flex-shrink-0">
                <div className="relative w-28 h-28">
                  <svg className="w-full h-full -rotate-90" viewBox="0 0 112 112">
                    <circle cx="56" cy="56" r="46" stroke="#0f172a" strokeWidth="7" fill="transparent" />
                    <circle
                      cx="56" cy="56" r="46"
                      stroke="url(#confGrad)" strokeWidth="7" fill="transparent"
                      strokeLinecap="round"
                      strokeDasharray={circumference}
                      strokeDashoffset={strokeOffset}
                      className="transition-all duration-300"
                    />
                    <defs>
                      <linearGradient id="confGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" stopColor="#10b981" />
                        <stop offset="100%" stopColor="#06b6d4" />
                      </linearGradient>
                    </defs>
                  </svg>
                  <div className="absolute inset-0 flex flex-col items-center justify-center">
                    <span className="text-xl font-bold font-mono text-slate-100">{confidence}%</span>
                    <span className="text-[8px] text-slate-500 font-mono uppercase tracking-wider">Confidence</span>
                  </div>
                </div>
              </div>
            </motion.div>

            {/* Card 2: Network canvas */}
            <motion.div
              initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-5"
            >
              <div className="flex items-center gap-2 mb-3">
                <Cpu className="w-3.5 h-3.5 text-emerald-400" />
                <span className="text-[10px] font-mono font-semibold text-slate-500 uppercase tracking-widest">
                  Synaptic Signal Flow · Medical Neural Network
                </span>
              </div>
              <div className="w-full bg-slate-950 border border-slate-900/60 rounded-xl py-1 overflow-hidden">
                <canvas ref={canvasRef} className="w-full block" />
              </div>
            </motion.div>

            {/* Card 3: Steps grid */}
            <motion.div
              initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 }}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-6 space-y-3"
            >
              <div className="flex items-center gap-2 mb-1">
                <FileText className="w-3.5 h-3.5 text-slate-400" />
                <h3 className="text-[10px] font-bold font-mono text-slate-400 uppercase tracking-widest">
                  AI Diagnostic Pipeline Status
                </h3>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                {steps.map((step) => (
                  <div
                    key={step.id}
                    className={`flex items-center justify-between px-3.5 py-2.5 rounded-xl border transition-all duration-300 ${
                      step.status === "running"
                        ? "bg-emerald-500/5 border-emerald-500/25 shadow-[0_0_12px_rgba(16,185,129,0.06)]"
                        : step.status === "done"
                        ? "bg-slate-900/20 border-slate-800/30"
                        : "bg-slate-950/30 border-transparent"
                    }`}
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <div className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
                        step.status === "running" ? "bg-emerald-400 animate-ping"
                        : step.status === "done" ? "bg-emerald-500"
                        : "bg-slate-700"
                      }`} />
                      <span className={`text-[11px] font-medium truncate ${
                        step.status === "running" ? "text-slate-100"
                        : step.status === "done" ? "text-slate-400"
                        : "text-slate-600"
                      }`}>
                        {step.label}
                      </span>
                    </div>
                    <div className="flex-shrink-0 ml-2">
                      {step.status === "done" ? (
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                      ) : step.status === "running" ? (
                        <Activity className="w-3.5 h-3.5 text-emerald-400 animate-pulse" />
                      ) : (
                        <div className="w-3 h-3 rounded-full border border-slate-800" />
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </motion.div>
          </>
        )}
      </div>
    </div>
  );
}

export default function AnalysisPage() {
  return (
    <Suspense fallback={
      <div className="min-h-screen bg-slate-950 flex items-center justify-center">
        <div className="flex flex-col items-center gap-3">
          <div className="relative w-12 h-12">
            <Activity className="w-12 h-12 text-emerald-400 animate-spin" />
            <div className="absolute inset-0 rounded-full bg-emerald-500/10 animate-ping" />
          </div>
          <p className="text-slate-400 text-xs font-mono">Initializing Neural Workstation...</p>
        </div>
      </div>
    }>
      <AnalysisWorkspace />
    </Suspense>
  );
}
