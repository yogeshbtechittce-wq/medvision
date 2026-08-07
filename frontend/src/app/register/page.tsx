"use client";

import { useState, useEffect, useMemo } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useAuth } from "@/contexts/AuthContext";
import { motion, AnimatePresence } from "framer-motion";
import { Activity, ShieldAlert, ShieldCheck, ArrowRight, Lock, Mail, User, Eye, EyeOff } from "lucide-react";

// Google SVG Icon
const GoogleIcon = () => (
  <svg className="w-5 h-5" viewBox="0 0 24 24">
    <path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.1z" fill="#4285F4"/>
    <path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/>
    <path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" fill="#FBBC05"/>
    <path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/>
  </svg>
);

// Password strength calculator
function getPasswordStrength(password: string): { score: number; label: string; color: string } {
  let score = 0;
  if (password.length >= 6) score++;
  if (password.length >= 10) score++;
  if (/[A-Z]/.test(password)) score++;
  if (/[0-9]/.test(password)) score++;
  if (/[^A-Za-z0-9]/.test(password)) score++;

  if (score <= 1) return { score, label: "Weak", color: "#ef4444" };
  if (score <= 2) return { score, label: "Fair", color: "#f59e0b" };
  if (score <= 3) return { score, label: "Good", color: "#eab308" };
  if (score <= 4) return { score, label: "Strong", color: "#22c55e" };
  return { score, label: "Very Strong", color: "#10b981" };
}

export default function RegisterPage() {
  const router = useRouter();
  const { user, register, loginWithGoogle, loading: authLoading } = useAuth();
  const [displayName, setDisplayName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [shakeError, setShakeError] = useState(false);

  const passwordStrength = useMemo(() => getPasswordStrength(password), [password]);

  // Redirect if already logged in
  useEffect(() => {
    if (!authLoading && user) {
      router.push("/upload");
    }
  }, [user, authLoading, router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");

    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      setShakeError(true);
      setTimeout(() => setShakeError(false), 600);
      return;
    }

    if (password.length < 6) {
      setError("Password must be at least 6 characters.");
      setShakeError(true);
      setTimeout(() => setShakeError(false), 600);
      return;
    }

    setLoading(true);
    try {
      await register(email, password, displayName || undefined);
      router.push("/upload");
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : "Registration failed. Please try again.";
      setError(errorMessage);
      setShakeError(true);
      setTimeout(() => setShakeError(false), 600);
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleSignIn = async () => {
    setError("");
    try {
      await loginWithGoogle();
      router.push("/upload");
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : "Google sign-in failed.";
      setError(errorMessage);
    }
  };

  if (authLoading) return null;

  return (
    <div className="relative min-h-screen bg-slate-950 text-slate-100 flex">

      {/* Left Panel — Animated DNA/Neural Visualization (hidden on mobile) */}
      <div className="hidden lg:flex w-1/2 relative overflow-hidden items-center justify-center bg-gradient-to-br from-slate-950 via-slate-900 to-cyan-950/20">
        {/* Animated neural network nodes */}
        <div className="absolute inset-0">
          <svg className="w-full h-full opacity-15" viewBox="0 0 800 600">
            <defs>
              <radialGradient id="nodeGlow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#10b981" stopOpacity="0.8" />
                <stop offset="100%" stopColor="#10b981" stopOpacity="0" />
              </radialGradient>
            </defs>
            {/* Neural network connections */}
            {[[200,100,400,200],[400,200,600,100],[200,300,400,200],[400,200,600,300],
              [200,100,400,400],[400,400,600,500],[200,500,400,400],[400,400,600,300],
              [100,300,200,100],[100,300,200,500],[600,100,700,300],[600,500,700,300]].map(([x1,y1,x2,y2], i) => (
              <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#10b981" strokeWidth="1" opacity="0.3">
                <animate attributeName="opacity" values="0.1;0.5;0.1" dur={`${2 + i * 0.3}s`} repeatCount="indefinite" />
              </line>
            ))}
            {/* Nodes */}
            {[[200,100],[200,300],[200,500],[400,200],[400,400],[600,100],[600,300],[600,500],[100,300],[700,300]].map(([cx,cy], i) => (
              <g key={i}>
                <circle cx={cx} cy={cy} r="20" fill="url(#nodeGlow)">
                  <animate attributeName="r" values="15;22;15" dur={`${2 + i * 0.2}s`} repeatCount="indefinite" />
                </circle>
                <circle cx={cx} cy={cy} r="4" fill="#10b981" />
              </g>
            ))}
          </svg>
        </div>

        {/* Floating glow orbs */}
        <div className="absolute top-[30%] left-[15%] w-48 h-48 rounded-full bg-cyan-500/8 blur-[80px] animate-pulse" />
        <div className="absolute bottom-[20%] right-[25%] w-56 h-56 rounded-full bg-emerald-500/6 blur-[90px] animate-pulse" style={{ animationDelay: "1.5s" }} />

        {/* Center content */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.3 }}
          className="relative z-10 text-center px-12"
        >
          <div className="w-20 h-20 mx-auto rounded-2xl bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center mb-8">
            <ShieldCheck className="w-10 h-10 text-emerald-400" />
          </div>
          <h2 className="text-3xl font-bold text-slate-100 mb-4">Join MedVision</h2>
          <p className="text-slate-400 text-sm leading-relaxed max-w-sm mx-auto">
            Create your account to access AI-powered diagnostics, save analysis history, and generate clinical PDF reports.
          </p>

          {/* Feature list */}
          <div className="mt-10 space-y-3 text-left max-w-xs mx-auto">
            {[
              "24-disease multi-modal analysis",
              "GradCAM heatmap visualizations",
              "Clinical PDF report generation",
              "Persistent analysis history",
            ].map((feature, i) => (
              <motion.div
                key={feature}
                initial={{ opacity: 0, x: -20 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.6 + i * 0.1 }}
                className="flex items-center gap-3"
              >
                <div className="w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0" />
                <span className="text-xs text-slate-400">{feature}</span>
              </motion.div>
            ))}
          </div>
        </motion.div>
      </div>

      {/* Right Panel — Register Form */}
      <div className="flex-1 flex flex-col items-center justify-center p-6 lg:p-12 relative">

        {/* Background glows (mobile) */}
        <div className="absolute top-[-10%] left-[-10%] w-[40%] h-[40%] rounded-full bg-emerald-500/5 blur-[120px] pointer-events-none lg:hidden" />
        <div className="absolute bottom-[-10%] right-[-10%] w-[40%] h-[40%] rounded-full bg-cyan-500/5 blur-[120px] pointer-events-none lg:hidden" />

        {/* Brand */}
        <Link href="/" className="flex items-center gap-2 mb-6 group z-10">
          <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center">
            <Activity className="w-4.5 h-4.5 text-emerald-400 animate-pulse" />
          </div>
          <span className="font-bold text-base tracking-widest text-gradient-emerald">MEDVISION AI</span>
        </Link>

        {/* Register Card */}
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="w-full max-w-md relative z-10"
        >
          <div className="backdrop-blur-xl bg-slate-900/40 p-8 rounded-2xl border border-slate-800/80 shadow-[0_0_30px_rgba(16,185,129,0.08)]">

            <h2 className="text-2xl font-bold text-slate-100 text-center">Create Account</h2>
            <p className="text-slate-400 text-xs text-center mt-1.5">
              Sign up to save reports and access clinical tools
            </p>

            {/* Google Sign-In */}
            <button
              onClick={handleGoogleSignIn}
              className="w-full mt-6 py-2.5 px-4 rounded-lg bg-slate-800/60 hover:bg-slate-700/60 border border-slate-700/50 hover:border-slate-600/50 text-sm font-medium text-slate-200 flex items-center justify-center gap-3 transition-all cursor-pointer hover:shadow-lg"
            >
              <GoogleIcon />
              Continue with Google
            </button>

            {/* Divider */}
            <div className="flex items-center gap-3 my-5">
              <div className="flex-1 h-px bg-slate-800" />
              <span className="text-xs text-slate-500 uppercase tracking-wider">or</span>
              <div className="flex-1 h-px bg-slate-800" />
            </div>

            {/* Error */}
            <AnimatePresence>
              {error && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto", x: shakeError ? [0, -8, 8, -8, 8, 0] : 0 }}
                  exit={{ opacity: 0, height: 0 }}
                  className="mb-4 p-3 rounded-lg bg-rose-950/20 border border-rose-900/40 text-rose-400 text-xs flex gap-2 items-start overflow-hidden"
                >
                  <ShieldAlert className="w-4 h-4 flex-shrink-0 mt-0.5" />
                  <span>{error}</span>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Register Form */}
            <form onSubmit={handleSubmit} className="space-y-3.5">

              {/* Full Name */}
              <div>
                <label className="block text-xs font-semibold text-slate-400 uppercase tracking-widest mb-1.5">
                  Full Name
                </label>
                <div className="relative flex items-center">
                  <User className="absolute left-3 w-4 h-4 text-slate-500" />
                  <input
                    type="text"
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                    className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-slate-900/60 border border-slate-800/80 text-sm focus:border-emerald-500 focus:outline-none text-slate-200 transition-all"
                    placeholder="Dr. John Smith"
                  />
                </div>
              </div>

              {/* Email */}
              <div>
                <label className="block text-xs font-semibold text-slate-400 uppercase tracking-widest mb-1.5">
                  Email Address
                </label>
                <div className="relative flex items-center">
                  <Mail className="absolute left-3 w-4 h-4 text-slate-500" />
                  <input
                    type="email"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    required
                    className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-slate-900/60 border border-slate-800/80 text-sm focus:border-emerald-500 focus:outline-none text-slate-200 transition-all"
                    placeholder="doctor@hospital.com"
                  />
                </div>
              </div>

              {/* Password */}
              <div>
                <label className="block text-xs font-semibold text-slate-400 uppercase tracking-widest mb-1.5">
                  Password
                </label>
                <div className="relative flex items-center">
                  <Lock className="absolute left-3 w-4 h-4 text-slate-500" />
                  <input
                    type={showPassword ? "text" : "password"}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    required
                    className="w-full pl-10 pr-10 py-2.5 rounded-lg bg-slate-900/60 border border-slate-800/80 text-sm focus:border-emerald-500 focus:outline-none text-slate-200 transition-all"
                    placeholder="••••••••"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword(!showPassword)}
                    className="absolute right-3 text-slate-500 hover:text-slate-300 cursor-pointer transition-colors"
                    aria-label="Toggle password visibility"
                  >
                    {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                  </button>
                </div>
                {/* Password Strength Indicator */}
                {password.length > 0 && (
                  <div className="mt-2">
                    <div className="flex items-center gap-2">
                      <div className="flex-1 h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <motion.div
                          className="h-full rounded-full"
                          initial={{ width: 0 }}
                          animate={{ width: `${(passwordStrength.score / 5) * 100}%` }}
                          style={{ backgroundColor: passwordStrength.color }}
                          transition={{ duration: 0.3 }}
                        />
                      </div>
                      <span className="text-[10px] font-medium" style={{ color: passwordStrength.color }}>
                        {passwordStrength.label}
                      </span>
                    </div>
                  </div>
                )}
              </div>

              {/* Confirm Password */}
              <div>
                <label className="block text-xs font-semibold text-slate-400 uppercase tracking-widest mb-1.5">
                  Confirm Password
                </label>
                <div className="relative flex items-center">
                  <Lock className="absolute left-3 w-4 h-4 text-slate-500" />
                  <input
                    type="password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    required
                    className={`w-full pl-10 pr-4 py-2.5 rounded-lg bg-slate-900/60 border text-sm focus:outline-none text-slate-200 transition-all ${
                      confirmPassword && confirmPassword !== password
                        ? "border-rose-500/60 focus:border-rose-500"
                        : confirmPassword && confirmPassword === password
                        ? "border-emerald-500/60 focus:border-emerald-500"
                        : "border-slate-800/80 focus:border-emerald-500"
                    }`}
                    placeholder="••••••••"
                  />
                </div>
                {confirmPassword && confirmPassword !== password && (
                  <p className="text-[10px] text-rose-400 mt-1">Passwords do not match</p>
                )}
              </div>

              <button
                type="submit"
                disabled={loading}
                className="w-full py-2.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold transition-all flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed mt-1 shadow-[0_0_20px_rgba(16,185,129,0.2)] hover:shadow-[0_0_30px_rgba(16,185,129,0.35)]"
              >
                {loading ? (
                  <div className="w-5 h-5 border-2 border-slate-950/30 border-t-slate-950 rounded-full animate-spin" />
                ) : (
                  <>
                    Create Account
                    <ArrowRight className="w-4 h-4" />
                  </>
                )}
              </button>
            </form>

            <div className="mt-5 text-center text-xs text-slate-500">
              Already have an account?{" "}
              <Link href="/login" className="text-emerald-400 hover:text-emerald-300 hover:underline transition-colors">
                Sign in
              </Link>
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
}
