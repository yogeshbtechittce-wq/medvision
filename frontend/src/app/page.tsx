"use client";

import { useEffect, useRef } from "react";
import Link from "next/link";
import { motion, AnimatePresence, type Variants } from "framer-motion";
import { Activity, ShieldCheck, ArrowRight, Brain, Eye, Scan, Zap, BarChart3, Lock, Star } from "lucide-react";

const DISEASES = [
  { mod: "Chest X-ray", diseases: ["Normal", "Pneumonia", "Tuberculosis"] },
  { mod: "Brain MRI", diseases: ["Normal", "Glioma", "Meningioma", "Pituitary Tumor"] },
  { mod: "Eye Fundus", diseases: ["Normal", "Diabetic Retinopathy", "Glaucoma", "Age Related Macular Degeneration", "Hypertensive Retinopathy"] },
];

const STATS = [
  { value: "12", label: "Validated Conditions", icon: Scan },
  { value: "3", label: "Imaging Modalities", icon: Brain },
  { value: "90%+", label: "Validation Target", icon: BarChart3 },
  { value: "<2s", label: "Analysis Time", icon: Zap },
];

const FEATURES = [
  {
    icon: Brain,
    title: "Multi-Modal Routing",
    desc: "ConvNeXt-Base automatically classifies your scan as Chest X-ray, Brain MRI, or Eye Fundus — no manual selection needed.",
    color: "emerald",
  },
  {
    icon: Eye,
    title: "GradCAM Explainability",
    desc: "Class Activation Maps highlight exactly which anatomical regions triggered the diagnosis — glass-box AI, not a black box.",
    color: "cyan",
  },
  {
    icon: ShieldCheck,
    title: "Evidence-Based Citations",
    desc: "Every diagnosis is backed by ATS/BTS guidelines, Lancet references, and peer-reviewed journals from the medical knowledge base.",
    color: "emerald",
  },
  {
    icon: Lock,
    title: "Secure & Persistent",
    desc: "Firebase Authentication with Google sign-in. All reports are encrypted and linked to your account for lifetime access.",
    color: "cyan",
  },
];

const fadeUp: Variants = {
  hidden: { opacity: 0, y: 32 },
  show: (i: number) => ({ opacity: 1, y: 0, transition: { duration: 0.55, delay: i * 0.1, ease: [0.4, 0, 0.2, 1] } }),
};

export default function LandingPage() {
  const particleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const dnaCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Particle network animation
  useEffect(() => {
    const canvas = particleCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animId: number;
    let W = (canvas.width = window.innerWidth);
    let H = (canvas.height = window.innerHeight);

    const particles = Array.from({ length: 80 }, () => ({
      x: Math.random() * W, y: Math.random() * H,
      vx: (Math.random() - 0.5) * 0.35, vy: (Math.random() - 0.5) * 0.35,
      r: Math.random() * 1.8 + 0.6, a: Math.random() * 0.4 + 0.1,
    }));

    const onResize = () => { W = canvas.width = window.innerWidth; H = canvas.height = window.innerHeight; };
    window.addEventListener("resize", onResize);

    const draw = () => {
      ctx.clearRect(0, 0, W, H);
      for (const p of particles) {
        p.x = (p.x + p.vx + W) % W;
        p.y = (p.y + p.vy + H) % H;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(16,185,129,${p.a})`;
        ctx.fill();
      }
      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x, dy = particles[i].y - particles[j].y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < 130) {
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(particles[j].x, particles[j].y);
            ctx.strokeStyle = `rgba(6,182,212,${(1 - dist / 130) * 0.12})`;
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }
      }
      animId = requestAnimationFrame(draw);
    };
    draw();
    return () => { window.removeEventListener("resize", onResize); cancelAnimationFrame(animId); };
  }, []);

  // DNA helix
  useEffect(() => {
    const canvas = dnaCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = 320; canvas.height = 400;
    let animId: number, angle = 0;
    const draw = () => {
      ctx.clearRect(0, 0, 320, 400);
      const cols = 14, spacing = 400 / (cols + 1), amp = 100;
      for (let i = 0; i < cols; i++) {
        const y = (i + 1) * spacing, offset = (i * Math.PI) / 8;
        const x1 = 160 + Math.sin(angle + offset) * amp;
        const x2 = 160 - Math.sin(angle + offset) * amp;
        const z1 = Math.cos(angle + offset);
        ctx.beginPath(); ctx.moveTo(x1, y); ctx.lineTo(x2, y);
        ctx.strokeStyle = `rgba(148,163,184,${Math.abs(z1) * 0.2 + 0.15})`; ctx.lineWidth = 1; ctx.stroke();
        // Node 1
        const r1 = (z1 * 0.4 + 0.6) * 6;
        ctx.beginPath(); ctx.arc(x1, y, r1, 0, Math.PI * 2);
        ctx.fillStyle = z1 > 0 ? "#10b981" : "#047857";
        ctx.shadowColor = "#10b981"; ctx.shadowBlur = z1 > 0 ? 10 : 0; ctx.fill(); ctx.shadowBlur = 0;
        // Node 2
        const z2 = -Math.cos(angle + offset), r2 = (z2 * 0.4 + 0.6) * 6;
        ctx.beginPath(); ctx.arc(x2, y, r2, 0, Math.PI * 2);
        ctx.fillStyle = z2 > 0 ? "#06b6d4" : "#0e7490";
        ctx.shadowColor = "#06b6d4"; ctx.shadowBlur = z2 > 0 ? 10 : 0; ctx.fill(); ctx.shadowBlur = 0;
      }
      angle += 0.016; animId = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(animId);
  }, []);

  return (
    <div className="relative min-h-screen bg-slate-950 text-slate-100 overflow-hidden">
      {/* Background particle canvas */}
      <canvas ref={particleCanvasRef} className="absolute inset-0 pointer-events-none z-0" />

      {/* Large ambient glow orbs */}
      <div className="absolute top-[-20%] left-[-10%] w-[600px] h-[600px] rounded-full bg-emerald-500/5 blur-[150px] pointer-events-none z-0" />
      <div className="absolute bottom-[-20%] right-[-10%] w-[500px] h-[500px] rounded-full bg-cyan-500/4 blur-[150px] pointer-events-none z-0" />

      {/* ── NAVIGATION ── */}
      <header className="relative z-20 w-full px-6 py-4 flex items-center justify-between border-b border-slate-900/60 bg-slate-950/30 backdrop-blur-md">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center">
            <Activity className="w-4 h-4 text-emerald-400 animate-pulse" />
          </div>
          <span className="font-extrabold text-sm tracking-[0.18em] text-gradient-emerald">MEDVISION AI</span>
          <span className="badge badge-emerald ml-1">BETA</span>
        </div>
        <div className="flex items-center gap-3">
          <Link href="/about" className="text-sm text-slate-400 hover:text-slate-200 transition-colors hidden sm:block">
            About
          </Link>
          <Link href="/login" className="btn-secondary text-sm px-4 py-2">
            Sign In
          </Link>
          <Link href="/register" className="btn-primary text-sm px-4 py-2">
            Get Started <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>
      </header>

      {/* ── HERO SECTION ── */}
      <section className="relative z-10 max-w-7xl mx-auto px-6 pt-20 pb-16 grid grid-cols-1 lg:grid-cols-12 gap-12 items-center">

        {/* Left copy */}
        <div className="lg:col-span-7 space-y-8">

          {/* Eyebrow */}
          <motion.div
            initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full glassmorphism border border-slate-800/80"
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping" />
            <span className="text-xs text-slate-300 font-mono tracking-wide">Educational Research Prototype · Deep Learning v2</span>
          </motion.div>

          {/* Headline */}
          <motion.h1
            initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.55, delay: 0.1 }}
            className="text-5xl md:text-6xl lg:text-7xl font-extrabold tracking-tight leading-[1.05]"
          >
            Clinical AI
            <br />
            <span className="text-gradient-emerald">Decision Support</span>
          </motion.h1>

          {/* Subtext */}
          <motion.p
            initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.55, delay: 0.2 }}
            className="text-slate-400 text-base md:text-lg max-w-xl leading-relaxed"
          >
            Upload any medical scan. Our multi-modal AI engine auto-detects the imaging type, runs specialized deep neural networks, and generates GradCAM heatmaps + clinical PDF reports — in under 2 seconds.
          </motion.p>

          {/* CTA buttons */}
          <motion.div
            initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.55, delay: 0.3 }}
            className="flex flex-wrap gap-3 items-center"
          >
            <Link href="/upload" className="btn-primary px-7 py-3 text-base shadow-[0_0_30px_rgba(16,185,129,0.3)]">
              Launch Workstation <ArrowRight className="w-4.5 h-4.5" />
            </Link>
            <Link href="/register" className="btn-secondary px-6 py-3 text-base">
              Create Free Account
            </Link>
          </motion.div>

          {/* Social proof strip */}
          <motion.div
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.5 }}
            className="flex items-center gap-4 pt-2"
          >
            <div className="flex -space-x-2">
              {["Dr.", "Rad.", "Path.", "AI"].map((t, i) => (
                <div key={i} className="w-8 h-8 rounded-full bg-gradient-to-br from-slate-700 to-slate-800 border-2 border-slate-950 flex items-center justify-center text-[9px] font-bold text-slate-300">
                  {t}
                </div>
              ))}
            </div>
            <div className="flex items-center gap-1.5 text-xs text-slate-400">
              <div className="flex gap-0.5">
                {[...Array(5)].map((_, i) => <Star key={i} className="w-3 h-3 fill-amber-400 text-amber-400" />)}
              </div>
              Used by researchers & medical students
            </div>
          </motion.div>

          {/* ECG pulse */}
          <motion.div
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.6 }}
            className="border-t border-slate-900 pt-6 max-w-md"
          >
            <div className="flex items-center gap-2 mb-2">
              <span className="text-[10px] text-slate-500 font-mono uppercase tracking-widest">Live Neural Engine Status</span>
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
            </div>
            <div className="w-full h-10 bg-slate-900/40 border border-slate-800/60 rounded-lg overflow-hidden">
              <svg className="w-full h-full" viewBox="0 0 400 40" preserveAspectRatio="none">
                <path
                  d="M0 20 L70 20 L80 8 L88 34 L94 16 L100 20 L165 20 L173 4 L181 36 L187 12 L195 22 L200 20 L270 20 L278 9 L286 33 L292 19 L300 20 L400 20"
                  fill="none" stroke="#10b981" strokeWidth="1.5"
                  style={{ strokeDasharray: 800, strokeDashoffset: 0, animation: "pulse-dash 2.4s linear infinite" }}
                />
              </svg>
              <style>{`@keyframes pulse-dash { to { stroke-dashoffset: -800; } }`}</style>
            </div>
          </motion.div>
        </div>

        {/* Right — DNA + floating cards */}
        <div className="lg:col-span-5 relative flex items-center justify-center min-h-[400px]">

          {/* Glow halo */}
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="w-72 h-72 rounded-full bg-emerald-500/5 blur-[80px] animate-pulse" />
          </div>

          {/* DNA canvas */}
          <motion.div
            initial={{ opacity: 0, scale: 0.92 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.7, delay: 0.2 }}
            className="relative z-10"
          >
            <canvas ref={dnaCanvasRef} className="max-w-full" />
          </motion.div>

          {/* Floating stat cards */}
          <motion.div
            initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.5 }}
            className="absolute top-[8%] left-[-8%] glassmorphism-glow p-3.5 rounded-xl flex items-center gap-3 animate-float shadow-2xl z-20"
          >
            <div className="w-9 h-9 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
              <Brain className="w-4.5 h-4.5 text-emerald-400" />
            </div>
            <div>
              <p className="text-xs font-bold text-slate-100">Brain MRI Active</p>
              <p className="text-[10px] text-emerald-400 font-mono">ConvNeXt-Base · 96.4%</p>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.65 }}
            className="absolute bottom-[8%] right-[-8%] glassmorphism-glow p-3.5 rounded-xl flex items-center gap-3 animate-float shadow-2xl z-20"
            style={{ animationDelay: "2s" }}
          >
            <div className="w-9 h-9 rounded-lg bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center">
              <Eye className="w-4.5 h-4.5 text-cyan-400" />
            </div>
            <div>
              <p className="text-xs font-bold text-slate-100">Fundus Analysis</p>
              <p className="text-[10px] text-cyan-400 font-mono">EfficientNet-B5 · U-Net++</p>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.8 }}
            className="absolute top-[48%] right-[-12%] glassmorphism p-3 rounded-xl flex items-center gap-2 z-20"
          >
            <ShieldCheck className="w-4 h-4 text-emerald-400 flex-shrink-0" />
            <span className="text-[10px] font-mono text-slate-300 whitespace-nowrap">PDF Report Generated</span>
          </motion.div>
        </div>
      </section>

      {/* ── STATS STRIP ── */}
      <section className="relative z-10 border-y border-slate-900/60 bg-slate-900/20 backdrop-blur-sm py-10">
        <div className="max-w-5xl mx-auto px-6 grid grid-cols-2 md:grid-cols-4 gap-8 text-center">
          {STATS.map((s, i) => (
            <motion.div key={s.label} custom={i} initial="hidden" whileInView="show" viewport={{ once: true }} variants={fadeUp}>
              <p className="text-3xl md:text-4xl font-extrabold text-gradient-emerald">{s.value}</p>
              <p className="text-xs text-slate-500 mt-1.5 uppercase tracking-wide">{s.label}</p>
            </motion.div>
          ))}
        </div>
      </section>

      {/* ── DISEASE COVERAGE ── */}
      <section className="relative z-10 max-w-7xl mx-auto px-6 py-20">
        <div className="text-center mb-12">
          <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}>
            <p className="text-xs text-emerald-400 font-mono uppercase tracking-[0.2em] mb-3">Disease Coverage</p>
            <h2 className="text-3xl md:text-4xl font-bold text-slate-100">12 Focused Conditions</h2>
            <p className="text-slate-400 text-sm mt-3 max-w-lg mx-auto">A focused set backed by suitable labeled datasets across three imaging modalities</p>
          </motion.div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {DISEASES.map((group, i) => (
            <motion.div
              key={group.mod}
              custom={i} initial="hidden" whileInView="show" viewport={{ once: true }} variants={fadeUp}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-6 glow-card"
            >
              <div className="flex items-center gap-2 mb-4">
                <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
                  {i === 0 ? <Scan className="w-4 h-4 text-emerald-400" /> : i === 1 ? <Brain className="w-4 h-4 text-emerald-400" /> : <Eye className="w-4 h-4 text-emerald-400" />}
                </div>
                <h3 className="text-sm font-bold text-slate-200">{group.mod}</h3>
                <span className="badge badge-emerald ml-auto">8 conditions</span>
              </div>
              <div className="space-y-2">
                {group.diseases.map((d) => (
                  <div key={d} className="flex items-center gap-2">
                    <div className={`w-1 h-1 rounded-full flex-shrink-0 ${d === "Normal" ? "bg-slate-600" : "bg-emerald-500"}`} />
                    <span className={`text-xs ${d === "Normal" ? "text-slate-500" : "text-slate-300"}`}>{d}</span>
                  </div>
                ))}
              </div>
            </motion.div>
          ))}
        </div>
      </section>

      {/* ── FEATURES ── */}
      <section className="relative z-10 max-w-7xl mx-auto px-6 py-16">
        <div className="text-center mb-12">
          <motion.div initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}>
            <p className="text-xs text-emerald-400 font-mono uppercase tracking-[0.2em] mb-3">Platform Features</p>
            <h2 className="text-3xl md:text-4xl font-bold text-slate-100">Built for Accuracy</h2>
          </motion.div>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {FEATURES.map((f, i) => (
            <motion.div
              key={f.title}
              custom={i} initial="hidden" whileInView="show" viewport={{ once: true }} variants={fadeUp}
              className="glassmorphism border border-slate-800/60 rounded-2xl p-6 glow-card flex gap-4"
            >
              <div className="w-11 h-11 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center flex-shrink-0">
                <f.icon className="w-5 h-5 text-emerald-400" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-100 mb-1.5">{f.title}</h3>
                <p className="text-xs text-slate-400 leading-relaxed">{f.desc}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </section>

      {/* ── CTA BANNER ── */}
      <section className="relative z-10 max-w-5xl mx-auto px-6 py-20">
        <motion.div
          initial={{ opacity: 0, y: 24 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
          className="glassmorphism-glow rounded-3xl p-10 md:p-14 text-center relative overflow-hidden"
          style={{ animation: "glow-pulse 3s ease-in-out infinite" }}
        >
          {/* Inner glow */}
          <div className="absolute inset-0 rounded-3xl bg-gradient-to-br from-emerald-500/5 to-cyan-500/5 pointer-events-none" />

          <div className="relative z-10">
            <h2 className="text-3xl md:text-5xl font-extrabold text-slate-100 mb-4">
              Ready to analyze your first scan?
            </h2>
            <p className="text-slate-400 text-sm md:text-base max-w-lg mx-auto mb-8">
              No credit card required. Sign up with Google in seconds and get instant access to the full AI diagnostic workstation.
            </p>
            <div className="flex flex-wrap gap-3 items-center justify-center">
              <Link href="/register" className="btn-primary px-8 py-3 text-base shadow-[0_0_40px_rgba(16,185,129,0.35)]">
                Start for Free <ArrowRight className="w-4.5 h-4.5" />
              </Link>
              <Link href="/about" className="btn-secondary px-6 py-3 text-base">
                Learn More
              </Link>
            </div>
          </div>
        </motion.div>
      </section>

      {/* ── FOOTER ── */}
      <footer className="relative z-10 border-t border-slate-900/60 py-8">
        <div className="max-w-7xl mx-auto px-6 flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-emerald-400 animate-pulse" />
            <span className="text-xs font-bold tracking-widest text-gradient-emerald">MEDVISION AI</span>
            <span className="text-slate-600 text-xs">·</span>
            <span className="text-slate-600 text-xs">Educational Research Prototype</span>
          </div>
          <div className="flex gap-6 text-xs text-slate-600">
            <Link href="/about" className="hover:text-slate-400 transition-colors">About</Link>
            <Link href="/login" className="hover:text-slate-400 transition-colors">Sign In</Link>
            <Link href="/register" className="hover:text-slate-400 transition-colors">Register</Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
