"use client";

import { useState, useRef, useEffect } from "react";
import { useRouter } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import { BACKEND_URL } from "@/config";
import {
  Upload, FileImage, Cpu, Activity, CircleAlert,
  Brain, Eye, Heart, Scan, Zap, CheckCircle2, X
} from "lucide-react";
import { auth } from "@/lib/firebase";

type Modality = "Chest X-ray" | "Brain MRI" | "Eye Fundus" | null;

const MODALITY_ICONS = {
  "Chest X-ray": Heart,
  "Brain MRI": Brain,
  "Eye Fundus": Eye,
};

export default function UploadPage() {
  const router = useRouter();

  const [dragActive, setDragActive] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const [status, setStatus] = useState<"idle" | "uploading" | "routing" | "error">("idle");
  const [errorMsg, setErrorMsg] = useState("");
  const [uploadProgress, setUploadProgress] = useState(0);

  const [detectedModality, setDetectedModality] = useState<Modality>(null);
  const [reportId, setReportId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Particle pulse canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || status !== "routing") return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    let frame: number;
    let t = 0;

    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const cx = canvas.width / 2, cy = canvas.height / 2;
      const rings = [40, 70, 105, 145];
      rings.forEach((r, i) => {
        ctx.beginPath();
        ctx.arc(cx, cy, r + Math.sin(t * 1.5 + i) * 4, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(16,185,129,${0.04 + i * 0.02})`;
        ctx.lineWidth = 1;
        ctx.stroke();
      });
      for (let i = 0; i < 20; i++) {
        const angle = (i / 20) * Math.PI * 2 + t * 0.4;
        const dist = 110 + Math.sin(t * 2 + i) * 20;
        const px = cx + Math.cos(angle) * dist;
        const py = cy + Math.sin(angle) * dist;
        ctx.beginPath();
        ctx.arc(px, py, 1.5, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(6,182,212,${0.3 + Math.sin(t + i) * 0.2})`;
        ctx.fill();
      }
      t += 0.025;
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [status]);

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault(); e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") setDragActive(true);
    else if (e.type === "dragleave") setDragActive(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault(); e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files?.[0]) processFile(e.dataTransfer.files[0]);
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    e.preventDefault();
    if (e.target.files?.[0]) processFile(e.target.files[0]);
  };

  const processFile = (selectedFile: File) => {
    if (!selectedFile.type.startsWith("image/")) {
      setErrorMsg("Invalid file type. Please upload a medical scan image (JPEG, PNG, DICOM-converted).");
      setStatus("error");
      return;
    }
    setFile(selectedFile);
    setPreviewUrl(URL.createObjectURL(selectedFile));
    setErrorMsg("");
    setStatus("idle");
  };

  const triggerFileInput = () => fileInputRef.current?.click();

  const handleUpload = async () => {
    if (!file) return;
    setStatus("uploading");
    setUploadProgress(0);

    const progressInterval = setInterval(() => {
      setUploadProgress((prev) => {
        if (prev >= 90) { clearInterval(progressInterval); return 90; }
        return prev + 10;
      });
    }, 100);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const token = auth.currentUser ? await auth.currentUser.getIdToken() : null;
      let url = `${BACKEND_URL}/api/analysis/upload`;
      if (token) url += `?token=${token}`;

      const response = await fetch(url, { method: "POST", body: formData });
      clearInterval(progressInterval);
      setUploadProgress(100);

      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Analysis failed.");

      setDetectedModality(data.image_type);
      setReportId(data.report_id);
      setStatus("routing");

      setTimeout(() => router.push(`/analysis?id=${data.report_id}`), 5500);
    } catch (err: any) {
      clearInterval(progressInterval);
      setErrorMsg(err.message || "Failed to connect to neural engine.");
      setStatus("error");
    }
  };

  const resetUpload = () => {
    setFile(null);
    setPreviewUrl(null);
    setStatus("idle");
    setDetectedModality(null);
    setReportId(null);
    setErrorMsg("");
  };

  const modalities = [
    { key: "Chest X-ray" as Modality, label: "Chest AI Worker", subtitle: "DenseNet121 · CheXpert", Icon: Heart },
    { key: "Brain MRI" as Modality, label: "Brain AI Worker", subtitle: "Swin UNETR · nnUNet", Icon: Brain },
    { key: "Eye Fundus" as Modality, label: "Eye AI Worker", subtitle: "EfficientNet B4 · UNet++", Icon: Eye },
  ];

  return (
    <div className="relative min-h-screen flex flex-col items-center justify-center py-24 px-6 overflow-hidden bg-slate-950">
      {/* Ambient glows */}
      <div className="absolute top-1/4 left-1/4 w-[400px] h-[400px] rounded-full bg-emerald-500/4 blur-[140px] pointer-events-none" />
      <div className="absolute bottom-1/4 right-1/4 w-[350px] h-[350px] rounded-full bg-cyan-500/4 blur-[140px] pointer-events-none" />

      <div className="w-full max-w-4xl">
        <AnimatePresence mode="wait">

          {/* ── IDLE WITH NO FILE ── */}
          {status === "idle" && !previewUrl && (
            <motion.div
              key="dropzone"
              initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -16 }}
              className="space-y-6"
            >
              {/* Header */}
              <div className="text-center space-y-3">
                <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full glassmorphism border border-slate-800/80 mb-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping" />
                  <span className="text-xs text-slate-300 font-mono">Neural Engine Online · ConvNeXt-Base Active</span>
                </div>
                <h1 className="text-4xl font-extrabold text-slate-100 tracking-tight">
                  Clinical Imaging <span className="text-gradient-emerald">Workstation</span>
                </h1>
                <p className="text-slate-400 text-sm max-w-lg mx-auto leading-relaxed">
                  Submit your Chest X-ray, Brain MRI, or Eye Fundus scan. The ConvNeXt classifier
                  auto-detects the modality and routes to specialized networks.
                </p>
              </div>

              {/* Drop zone */}
              <div
                onDragEnter={handleDrag} onDragOver={handleDrag}
                onDragLeave={handleDrag} onDrop={handleDrop}
                onClick={triggerFileInput}
                className={`w-full rounded-3xl border-2 border-dashed cursor-pointer transition-all duration-300 p-16 flex flex-col items-center justify-center text-center group ${
                  dragActive
                    ? "border-emerald-500 bg-emerald-500/5 shadow-[0_0_40px_rgba(16,185,129,0.12)]"
                    : "border-slate-800 bg-slate-900/20 hover:border-slate-700 hover:bg-slate-900/30"
                }`}
              >
                <input ref={fileInputRef} type="file" onChange={handleChange} accept="image/*" className="hidden" />

                <div className={`w-16 h-16 rounded-2xl flex items-center justify-center mb-6 transition-all duration-300 ${
                  dragActive ? "bg-emerald-500/15 border border-emerald-500/40" : "bg-slate-800/80 border border-slate-700 group-hover:border-slate-600"
                }`}>
                  <Upload className={`w-7 h-7 transition-colors ${dragActive ? "text-emerald-400 animate-bounce" : "text-slate-400 group-hover:text-slate-300"}`} />
                </div>

                <h3 className="text-base font-bold text-slate-200 mb-1.5">
                  {dragActive ? "Release to load scan" : "Drag & drop your medical scan here"}
                </h3>
                <p className="text-slate-500 text-xs max-w-xs leading-relaxed mb-6">
                  Supports JPEG, PNG up to 15 MB. Scans undergo quality and orientation preprocessing automatically.
                </p>

                <div className="px-5 py-2 rounded-xl bg-slate-800/80 border border-slate-700 hover:border-slate-600 hover:bg-slate-700/80 text-xs font-bold text-slate-200 transition-all">
                  Browse Files
                </div>

                {/* Modality indicators */}
                <div className="flex gap-3 mt-8">
                  {[{ icon: Heart, label: "Chest X-ray" }, { icon: Brain, label: "Brain MRI" }, { icon: Eye, label: "Eye Fundus" }].map(({ icon: Icon, label }) => (
                    <div key={label} className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-full bg-slate-900/80 border border-slate-800 text-[10px] text-slate-500">
                      <Icon className="w-3 h-3 text-emerald-400/60" /> {label}
                    </div>
                  ))}
                </div>
              </div>
            </motion.div>
          )}

          {/* ── IDLE WITH FILE PREVIEW ── */}
          {status === "idle" && previewUrl && (
            <motion.div
              key="preview"
              initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.95 }}
              className="space-y-6"
            >
              <div className="text-center space-y-2">
                <h1 className="text-3xl font-extrabold text-slate-100">Scan Ready</h1>
                <p className="text-slate-400 text-sm">Review your scan, then initialize the AI pipeline</p>
              </div>

              <div className="glassmorphism border border-slate-800/60 rounded-3xl p-6 max-w-lg mx-auto">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2">
                    <FileImage className="w-4 h-4 text-emerald-400" />
                    <span className="text-sm font-semibold text-slate-300">Scan Preview</span>
                  </div>
                  <button onClick={resetUpload} className="w-7 h-7 rounded-full bg-slate-800 border border-slate-700 hover:bg-rose-900/40 hover:border-rose-800 flex items-center justify-center transition-all cursor-pointer">
                    <X className="w-3.5 h-3.5 text-slate-400 hover:text-rose-400" />
                  </button>
                </div>

                {/* Image preview */}
                <div className="w-full aspect-square rounded-2xl bg-slate-950 border border-slate-800/80 overflow-hidden relative group">
                  <img src={previewUrl} alt="Upload Preview" className="w-full h-full object-contain" />
                  {/* Scanline overlay */}
                  <div className="absolute inset-0 overflow-hidden pointer-events-none opacity-30">
                    <div className="w-full h-[2px] bg-gradient-to-r from-transparent via-emerald-400 to-transparent absolute animate-scanline" />
                  </div>
                </div>

                {/* File meta */}
                <div className="mt-4 p-3 rounded-xl bg-slate-900/60 border border-slate-800/60 space-y-2">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-500 font-mono">Filename</span>
                    <span className="text-slate-200 font-semibold truncate max-w-[180px]">{file?.name}</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-500 font-mono">Size</span>
                    <span className="text-slate-200 font-semibold">{file ? (file.size / 1024).toFixed(0) : 0} KB</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-500 font-mono">Format</span>
                    <span className="text-slate-200 font-semibold">{file?.type.split("/")[1]?.toUpperCase()}</span>
                  </div>
                </div>

                <button
                  onClick={handleUpload}
                  className="btn-primary w-full mt-5 py-3 text-sm shadow-[0_0_25px_rgba(16,185,129,0.25)]"
                >
                  <Cpu className="w-4 h-4" /> Initialize AI Pipeline
                </button>
              </div>
            </motion.div>
          )}

          {/* ── UPLOADING ── */}
          {status === "uploading" && (
            <motion.div
              key="uploading"
              initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
              className="max-w-md mx-auto glassmorphism border border-slate-800/60 rounded-3xl p-10 flex flex-col items-center text-center"
            >
              <div className="w-20 h-20 rounded-full border border-emerald-500/20 flex items-center justify-center relative mb-6">
                <Activity className="w-9 h-9 text-emerald-400 animate-pulse z-10" />
                <div className="absolute inset-0 rounded-full bg-emerald-500/5 animate-ping" />
                <div className="absolute inset-[-6px] rounded-full border border-emerald-500/10 animate-spin" style={{ animationDuration: "3s" }} />
              </div>

              <h3 className="text-lg font-bold text-slate-100 mb-1">Uploading Scan</h3>
              <p className="text-slate-500 text-xs max-w-xs leading-relaxed mb-8">
                Sending image data to pre-processing nodes for quality, orientation, and noise filtering.
              </p>

              <div className="w-full space-y-2">
                <div className="flex justify-between text-xs font-mono text-slate-400">
                  <span>Upload Progress</span>
                  <span className="text-emerald-400">{uploadProgress}%</span>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${uploadProgress}%` }} />
                </div>
              </div>
            </motion.div>
          )}

          {/* ── ERROR ── */}
          {status === "error" && (
            <motion.div
              key="error"
              initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
              className="max-w-md mx-auto glassmorphism border border-rose-900/30 bg-rose-950/5 rounded-3xl p-10 flex flex-col items-center text-center"
            >
              <div className="w-14 h-14 rounded-full bg-rose-900/20 border border-rose-800/40 flex items-center justify-center mb-5">
                <CircleAlert className="w-7 h-7 text-rose-400" />
              </div>
              <h3 className="text-lg font-bold text-rose-300 mb-2">Pipeline Error</h3>
              <p className="text-slate-400 text-xs leading-relaxed mb-8 max-w-xs">{errorMsg}</p>
              <button onClick={resetUpload} className="btn-secondary">
                Re-upload Scan
              </button>
            </motion.div>
          )}

          {/* ── NEURAL ROUTING ANIMATION ── */}
          {status === "routing" && (
            <motion.div
              key="routing"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="w-full flex flex-col items-center space-y-10"
            >
              {/* Header */}
              <div className="text-center space-y-2">
                <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full glassmorphism-glow border border-emerald-500/30 mb-1">
                  <Zap className="w-3 h-3 text-emerald-400 animate-pulse" />
                  <span className="text-xs font-mono text-emerald-300 tracking-wide">MODALITY DETECTED · ROUTING</span>
                </div>
                <h2 className="text-2xl font-bold text-slate-100">
                  <span className="text-gradient-emerald">{detectedModality}</span> Scan Identified
                </h2>
                <p className="text-slate-400 text-xs">Routing to specialized neural network worker...</p>
              </div>

              {/* Routing visual grid */}
              <div className="w-full grid grid-cols-12 items-center gap-6 relative">

                {/* Left — scan preview */}
                <div className="col-span-12 md:col-span-5 flex flex-col items-center justify-center relative">
                  {/* Particle canvas behind */}
                  <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none opacity-70" />

                  {/* Scanner ring */}
                  <div className="relative w-48 h-48 z-10">
                    <div className="absolute inset-0 rounded-full border-2 border-dashed border-emerald-400/40 animate-spin" style={{ animationDuration: "20s" }} />
                    <div className="absolute inset-2 rounded-full border border-cyan-500/20" />
                    <div className="absolute inset-0 rounded-full overflow-hidden">
                      <div className="w-full h-[2px] bg-gradient-to-r from-transparent via-emerald-400 to-transparent shadow-[0_0_8px_#10b981] animate-scanline" />
                    </div>
                    <div className="w-full h-full rounded-full overflow-hidden bg-slate-950 border border-slate-800">
                      <img src={previewUrl || ""} alt="Scan" className="w-full h-full object-cover opacity-85" />
                    </div>
                  </div>

                  <div className="mt-4 px-3 py-1 rounded-full bg-slate-900 border border-slate-800 text-[10px] text-slate-400 font-mono tracking-wider">
                    SCAN_INPUT_STREAM
                  </div>
                </div>

                {/* Middle — SVG paths */}
                <div className="col-span-12 md:col-span-3 flex items-center justify-center">
                  <svg className="w-full h-44 hidden md:block" viewBox="0 0 200 160" fill="none">
                    {/* Chest path */}
                    <path d="M 10 80 Q 100 22 190 28" stroke={detectedModality === "Chest X-ray" ? "#10b981" : "rgba(51,65,85,0.35)"} strokeWidth={detectedModality === "Chest X-ray" ? "2" : "1"} />
                    {detectedModality === "Chest X-ray" && (
                      <circle r="5" fill="#06b6d4" style={{ filter: "drop-shadow(0 0 6px #06b6d4)" }}>
                        <animateMotion dur="2s" repeatCount="indefinite" path="M 10 80 Q 100 22 190 28" />
                      </circle>
                    )}

                    {/* Brain path */}
                    <path d="M 10 80 H 190" stroke={detectedModality === "Brain MRI" ? "#10b981" : "rgba(51,65,85,0.35)"} strokeWidth={detectedModality === "Brain MRI" ? "2" : "1"} />
                    {detectedModality === "Brain MRI" && (
                      <circle r="5" fill="#06b6d4" style={{ filter: "drop-shadow(0 0 6px #06b6d4)" }}>
                        <animateMotion dur="2s" repeatCount="indefinite" path="M 10 80 H 190" />
                      </circle>
                    )}

                    {/* Eye path */}
                    <path d="M 10 80 Q 100 138 190 132" stroke={detectedModality === "Eye Fundus" ? "#10b981" : "rgba(51,65,85,0.35)"} strokeWidth={detectedModality === "Eye Fundus" ? "2" : "1"} />
                    {detectedModality === "Eye Fundus" && (
                      <circle r="5" fill="#06b6d4" style={{ filter: "drop-shadow(0 0 6px #06b6d4)" }}>
                        <animateMotion dur="2s" repeatCount="indefinite" path="M 10 80 Q 100 138 190 132" />
                      </circle>
                    )}
                  </svg>
                </div>

                {/* Right — modality cards */}
                <div className="col-span-12 md:col-span-4 flex flex-col gap-4">
                  {modalities.map(({ key, label, subtitle, Icon }) => {
                    const active = detectedModality === key;
                    return (
                      <motion.div
                        key={key}
                        animate={active ? { scale: 1.04 } : { scale: 1, opacity: 0.25 }}
                        transition={{ duration: 0.5 }}
                        className={`p-4 rounded-2xl border transition-all duration-500 ${
                          active ? "glassmorphism-glow border-emerald-500/60" : "glassmorphism border-slate-800/60"
                        }`}
                      >
                        <div className="flex items-center gap-3">
                          <div className={`w-10 h-10 rounded-xl flex items-center justify-center border transition-all ${
                            active ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400" : "bg-slate-800 border-slate-700 text-slate-500"
                          }`}>
                            <Icon className="w-5 h-5" />
                          </div>
                          <div className="flex-1 min-w-0">
                            <h4 className="text-xs font-bold text-slate-100 uppercase tracking-wide">{label}</h4>
                            <p className="text-[10px] text-slate-500 font-mono mt-0.5">{subtitle}</p>
                          </div>
                          {active && <CheckCircle2 className="w-4 h-4 text-emerald-400 flex-shrink-0 animate-pulse" />}
                        </div>
                      </motion.div>
                    );
                  })}
                </div>
              </div>

              {/* Footer note */}
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Scan className="w-3.5 h-3.5 text-emerald-400/60" />
                Generating GradCAM heatmaps and clinical report — redirecting automatically...
              </div>
            </motion.div>
          )}

        </AnimatePresence>
      </div>
    </div>
  );
}
