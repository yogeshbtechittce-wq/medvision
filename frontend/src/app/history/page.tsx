"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { motion, AnimatePresence, type Variants } from "framer-motion";
import {
  History as HistoryIcon, Search, Eye, Download, Trash2,
  Calendar, FileText, Plus, AlertCircle, Inbox,
  Brain, Heart, ScanEye, ChevronRight, BarChart3
} from "lucide-react";
import { BACKEND_URL } from "@/config";
import { auth } from "@/lib/firebase";

interface ReportSummary {
  report_id: string;
  image_type: string;
  original_filename: string;
  original_url: string;
  heatmap_url: string;
  mask_url: string;
  pdf_url: string;
  disease: string;
  confidence: number;
  severity: string;
  created_at: string;
}

const SEVERITY_BADGE: Record<string, string> = {
  Normal:   "badge-emerald",
  Mild:     "badge-cyan",
  Moderate: "badge-amber",
  Severe:   "badge-rose",
};

const MODALITY_ICON: Record<string, React.ReactNode> = {
  "Chest X-ray": <Heart   className="w-3.5 h-3.5 text-emerald-400" />,
  "Brain MRI":   <Brain   className="w-3.5 h-3.5 text-cyan-400"    />,
  "Eye Fundus":  <ScanEye className="w-3.5 h-3.5 text-violet-400"  />,
};

const fadeUp: Variants = {
  hidden: { opacity: 0, y: 16 },
  show:   (i: number) => ({ opacity: 1, y: 0, transition: { delay: i * 0.05, duration: 0.4 } }),
};

export default function HistoryPage() {
  const [reports,   setReports  ] = useState<ReportSummary[]>([]);
  const [loading,   setLoading  ] = useState(true);
  const [error,     setError    ] = useState("");
  const [search,    setSearch   ] = useState("");
  const [imageType, setImageType] = useState("");
  const [severity,  setSeverity ] = useState("");
  const [sortBy,    setSortBy   ] = useState("date_desc");

  const fetchHistory = async () => {
    setLoading(true);
    setError("");
    try {
      const token = auth.currentUser ? await auth.currentUser.getIdToken() : null;
      const params = new URLSearchParams();
      if (search)    params.append("search",     search);
      if (imageType) params.append("image_type", imageType);
      if (severity)  params.append("severity",   severity);
      params.append("sort_by", sortBy);
      if (token)     params.append("token", token);

      const res = await fetch(`${BACKEND_URL}/api/reports/history?${params.toString()}`);
      if (!res.ok) throw new Error("Unable to retrieve history logs.");
      const data = await res.json();
      setReports(data.reports || []);
    } catch (err: any) {
      setError(err.message || "Failed to load diagnostic history.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchHistory(); }, [imageType, severity, sortBy]);

  const handleSearchSubmit = (e: React.FormEvent) => { e.preventDefault(); fetchHistory(); };

  const handleDelete = async (reportId: string) => {
    if (!confirm("Delete this report permanently?")) return;
    try {
      const token = auth.currentUser ? await auth.currentUser.getIdToken() : null;
      if (!token) return;
      const res = await fetch(`${BACKEND_URL}/api/reports/delete/${reportId}`, {
        method: "DELETE", headers: { Authorization: `Bearer ${token}` }
      });
      if (!res.ok) throw new Error("Deletion rejected.");
      fetchHistory();
    } catch (err: any) { alert(err.message || "Deletion failed."); }
  };

  const formatDate = (dateStr: string) => {
    const d = new Date(dateStr);
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric", hour: "2-digit", minute: "2-digit" });
  };

  // Summary stats
  const total   = reports.length;
  const abnormal = reports.filter(r => r.severity !== "Normal").length;
  const avgConf  = total ? Math.round(reports.reduce((s, r) => s + r.confidence, 0) / total * 100) : 0;

  return (
    <div className="relative min-h-screen py-24 px-6 overflow-hidden bg-slate-950">
      {/* Glows */}
      <div className="absolute top-1/4 left-1/6 w-[350px] h-[350px] rounded-full bg-emerald-500/4 blur-[140px] pointer-events-none" />
      <div className="absolute bottom-1/4 right-1/6 w-[300px] h-[300px] rounded-full bg-cyan-500/4 blur-[140px] pointer-events-none" />

      <div className="max-w-6xl mx-auto space-y-6 relative z-10">

        {/* ── Page header ── */}
        <motion.div initial={{ opacity: 0, y: -12 }} animate={{ opacity: 1, y: 0 }} className="flex items-center justify-between flex-wrap gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
              <HistoryIcon className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-xl font-extrabold text-slate-100">Workstation Archives</h1>
              <p className="text-xs text-slate-500 mt-0.5">Browse past diagnostic logs, heatmaps, and clinical reports.</p>
            </div>
          </div>
          <Link href="/upload" className="btn-primary text-sm px-5 py-2.5">
            <Plus className="w-4 h-4" /> New Scan
          </Link>
        </motion.div>

        {/* ── Stats strip ── */}
        {!loading && !error && total > 0 && (
          <motion.div
            initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }}
            className="grid grid-cols-3 gap-4"
          >
            {[
              { icon: FileText,  label: "Total Reports",   value: total,   color: "text-slate-100" },
              { icon: AlertCircle, label: "Abnormal Finds", value: abnormal, color: "text-amber-400"  },
              { icon: BarChart3, label: "Avg Confidence",  value: `${avgConf}%`, color: "text-emerald-400" },
            ].map(({ icon: Icon, label, value, color }) => (
              <div key={label} className="glassmorphism border border-slate-800/60 rounded-2xl p-4 flex items-center gap-3">
                <div className="w-9 h-9 rounded-lg bg-slate-800/60 border border-slate-700/60 flex items-center justify-center flex-shrink-0">
                  <Icon className="w-4 h-4 text-slate-400" />
                </div>
                <div>
                  <p className={`text-lg font-extrabold font-mono ${color}`}>{value}</p>
                  <p className="text-[10px] text-slate-500 uppercase tracking-wide">{label}</p>
                </div>
              </div>
            ))}
          </motion.div>
        )}

        {/* ── Filter toolbar ── */}
        <motion.form
          onSubmit={handleSearchSubmit}
          initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.15 }}
          className="glassmorphism border border-slate-800/60 rounded-2xl p-4 grid grid-cols-1 md:grid-cols-12 gap-3 items-center"
        >
          {/* Search input */}
          <div className="md:col-span-5 relative">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-slate-500 pointer-events-none" />
            <input
              type="text" value={search} onChange={(e) => setSearch(e.target.value)}
              className="input-field pl-9 text-[11px] font-mono"
              placeholder="Search by disease, filename, report ID..."
            />
          </div>

          {/* Modality */}
          <div className="md:col-span-2">
            <select value={imageType} onChange={(e) => setImageType(e.target.value)} className="input-field text-[11px] font-mono cursor-pointer">
              <option value="">All Modalities</option>
              <option value="Chest X-ray">Chest X-ray</option>
              <option value="Brain MRI">Brain MRI</option>
              <option value="Eye Fundus">Eye Fundus</option>
            </select>
          </div>

          {/* Severity */}
          <div className="md:col-span-2">
            <select value={severity} onChange={(e) => setSeverity(e.target.value)} className="input-field text-[11px] font-mono cursor-pointer">
              <option value="">All Severities</option>
              <option value="Normal">Normal</option>
              <option value="Mild">Mild</option>
              <option value="Moderate">Moderate</option>
              <option value="Severe">Severe</option>
            </select>
          </div>

          {/* Sort */}
          <div className="md:col-span-2">
            <select value={sortBy} onChange={(e) => setSortBy(e.target.value)} className="input-field text-[11px] font-mono cursor-pointer">
              <option value="date_desc">Latest First</option>
              <option value="date_asc">Oldest First</option>
              <option value="confidence_desc">High Confidence</option>
              <option value="confidence_asc">Low Confidence</option>
            </select>
          </div>

          {/* Submit */}
          <div className="md:col-span-1">
            <button type="submit" className="btn-primary w-full py-2.5 text-xs">Go</button>
          </div>
        </motion.form>

        {/* ── Content area ── */}
        <AnimatePresence mode="wait">
          {loading ? (
            <motion.div key="loading" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="w-full py-20 flex flex-col items-center gap-3 glassmorphism border border-slate-800/40 rounded-2xl"
            >
              <div className="relative w-10 h-10">
                <HistoryIcon className="w-10 h-10 text-emerald-400 animate-spin" />
                <div className="absolute inset-0 rounded-full bg-emerald-500/8 animate-ping" />
              </div>
              <span className="text-xs text-slate-500 font-mono">Retrieving archives...</span>
            </motion.div>

          ) : error ? (
            <motion.div key="error" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="w-full p-8 text-center glassmorphism border border-rose-900/30 bg-rose-950/5 rounded-2xl"
            >
              <AlertCircle className="w-8 h-8 text-rose-400 mx-auto mb-3" />
              <p className="text-xs text-rose-300">{error}</p>
            </motion.div>

          ) : reports.length === 0 ? (
            <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="w-full py-20 flex flex-col items-center gap-4 glassmorphism border border-slate-800/40 rounded-2xl"
            >
              <div className="w-16 h-16 rounded-2xl bg-slate-800/50 border border-slate-700/50 flex items-center justify-center">
                <Inbox className="w-8 h-8 text-slate-600" />
              </div>
              <div className="text-center">
                <p className="text-slate-400 text-sm font-semibold">No reports found</p>
                <p className="text-slate-600 text-xs mt-1">Start a diagnostic scan to populate your archives.</p>
              </div>
              <Link href="/upload" className="btn-primary text-xs px-5 py-2.5 mt-2">
                Launch Workstation
              </Link>
            </motion.div>

          ) : (
            <motion.div key="table" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="glassmorphism border border-slate-800/60 rounded-2xl overflow-hidden"
            >
              {/* Table header */}
              <div className="grid grid-cols-12 px-5 py-3 border-b border-slate-800/60 bg-slate-900/30">
                {["Report ID", "Modality", "Diagnosis", "Confidence", "Severity", "Date"].map((h, i) => (
                  <div key={h} className={`text-[9px] font-bold font-mono tracking-widest text-slate-500 uppercase ${
                    i === 0 ? "col-span-3" : i === 1 ? "col-span-2" : i === 2 ? "col-span-2" : i === 3 ? "col-span-1" : i === 4 ? "col-span-1" : "col-span-2"
                  }`}>{h}</div>
                ))}
                <div className="col-span-1 text-[9px] font-bold font-mono tracking-widest text-slate-500 uppercase text-right">Actions</div>
              </div>

              {/* Rows */}
              <div className="divide-y divide-slate-800/30">
                {reports.map((report, i) => (
                  <motion.div
                    key={report.report_id}
                    custom={i} initial="hidden" animate="show" variants={fadeUp}
                    className="grid grid-cols-12 px-5 py-4 items-center hover:bg-slate-900/20 transition-colors group"
                  >
                    {/* Report ID */}
                    <div className="col-span-3 font-mono text-[11px] text-emerald-400 font-semibold truncate pr-2">
                      {report.report_id}
                    </div>

                    {/* Modality */}
                    <div className="col-span-2 flex items-center gap-1.5">
                      {MODALITY_ICON[report.image_type] ?? null}
                      <span className="text-[11px] text-slate-300 hidden sm:block truncate">{report.image_type.replace(" X-ray", "").replace(" MRI", " MRI")}</span>
                    </div>

                    {/* Diagnosis */}
                    <div className="col-span-2 text-xs font-bold text-slate-100 truncate pr-2">
                      {report.disease}
                    </div>

                    {/* Confidence */}
                    <div className="col-span-1">
                      <div className="flex flex-col gap-1">
                        <span className="text-[11px] font-mono text-slate-300 font-semibold">
                          {Math.round(report.confidence * 100)}%
                        </span>
                        <div className="progress-track h-[3px]">
                          <div className="progress-fill" style={{ width: `${Math.round(report.confidence * 100)}%` }} />
                        </div>
                      </div>
                    </div>

                    {/* Severity badge */}
                    <div className="col-span-1 text-[11px] font-mono text-slate-500">
                      {report.disease !== "Normal" ? (
                        <span className={`badge ${SEVERITY_BADGE[report.severity] ?? "badge-slate"}`}>
                          {report.severity}
                        </span>
                      ) : (
                        <span className="text-slate-600 pl-2">—</span>
                      )}
                    </div>

                    {/* Date */}
                    <div className="col-span-2 flex items-center gap-1.5 text-[10px] text-slate-500 font-mono">
                      <Calendar className="w-3 h-3 flex-shrink-0" />
                      <span className="truncate">{formatDate(report.created_at)}</span>
                    </div>

                    {/* Actions */}
                    <div className="col-span-1 flex justify-end gap-1.5">
                      <Link
                        href={`/result?id=${report.report_id}`}
                        className="w-7 h-7 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 hover:border-slate-700 flex items-center justify-center text-slate-400 hover:text-slate-100 transition-all"
                        title="View Report"
                      >
                        <Eye className="w-3.5 h-3.5" />
                      </Link>
                      <button
                        onClick={() => window.open(`${BACKEND_URL}${report.pdf_url}`, "_blank")}
                        className="w-7 h-7 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 hover:border-emerald-700 flex items-center justify-center text-slate-400 hover:text-emerald-400 transition-all cursor-pointer"
                        title="Download PDF"
                      >
                        <Download className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => handleDelete(report.report_id)}
                        className="w-7 h-7 rounded-lg bg-slate-900 hover:bg-rose-950/40 border border-slate-800 hover:border-rose-800/60 flex items-center justify-center text-slate-600 hover:text-rose-400 transition-all cursor-pointer opacity-0 group-hover:opacity-100"
                        title="Delete"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </motion.div>
                ))}
              </div>

              {/* Footer */}
              <div className="px-5 py-3 border-t border-slate-800/40 bg-slate-900/20 flex items-center justify-between">
                <span className="text-[10px] text-slate-600 font-mono">{total} record{total !== 1 ? "s" : ""} found</span>
                <Link href="/upload" className="text-[10px] text-emerald-400 hover:text-emerald-300 transition-colors flex items-center gap-1">
                  New Scan <ChevronRight className="w-3 h-3" />
                </Link>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

      </div>
    </div>
  );
}
