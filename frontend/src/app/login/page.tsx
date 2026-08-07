"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useAuth } from "@/contexts/AuthContext";
import { motion, AnimatePresence } from "framer-motion";
import { Activity, ShieldAlert, ArrowRight, Lock, Mail, Eye, EyeOff } from "lucide-react";

// Google SVG Icon
const GoogleIcon = () => (
  <svg className="w-5 h-5" viewBox="0 0 24 24">
    <path d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92a5.06 5.06 0 0 1-2.2 3.32v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.1z" fill="#4285F4"/>
    <path d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" fill="#34A853"/>
    <path d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" fill="#FBBC05"/>
    <path d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" fill="#EA4335"/>
  </svg>
);

export default function LoginPage() {
  const router = useRouter();
  const { user, login, loginWithGoogle, resetPassword, loading: authLoading } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [showResetForm, setShowResetForm] = useState(false);
  const [resetEmail, setResetEmail] = useState("");
  const [resetSent, setResetSent] = useState(false);
  const [shakeError, setShakeError] = useState(false);

  // Redirect if already logged in
  useEffect(() => {
    if (!authLoading && user) {
      router.push("/upload");
    }
  }, [user, authLoading, router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);

    try {
      await login(email, password);
      router.push("/upload");
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : "Authentication failed. Please try again.";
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

  const handlePasswordReset = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await resetPassword(resetEmail);
      setResetSent(true);
    } catch (err: unknown) {
      const errorMessage = err instanceof Error ? err.message : "Failed to send reset email.";
      setError(errorMessage);
    }
  };

  if (authLoading) return null;

  return (
    <div className="relative min-h-screen bg-slate-950 text-slate-100 flex">

      {/* Left Panel — Animated Medical Visualization (hidden on mobile) */}
      <div className="hidden lg:flex w-1/2 relative overflow-hidden items-center justify-center bg-gradient-to-br from-slate-950 via-slate-900 to-emerald-950/30">
        {/* Animated pulse lines */}
        <div className="absolute inset-0">
          <svg className="w-full h-full opacity-20" viewBox="0 0 800 600" preserveAspectRatio="none">
            <defs>
              <linearGradient id="pulseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#10b981" stopOpacity="0" />
                <stop offset="50%" stopColor="#10b981" stopOpacity="1" />
                <stop offset="100%" stopColor="#10b981" stopOpacity="0" />
              </linearGradient>
            </defs>
            {[150, 250, 350, 450].map((y, i) => (
              <g key={i}>
                <path
                  d={`M 0 ${y} Q 100 ${y} 150 ${y - 40} T 300 ${y} Q 400 ${y} 450 ${y + 30} T 600 ${y} L 800 ${y}`}
                  fill="none" stroke="url(#pulseGrad)" strokeWidth="2"
                >
                  <animate attributeName="stroke-dashoffset" from="1600" to="0" dur={`${3 + i * 0.5}s`} repeatCount="indefinite" />
                  <animate attributeName="stroke-dasharray" values="0,1600;800,800;0,1600" dur={`${3 + i * 0.5}s`} repeatCount="indefinite" />
                </path>
              </g>
            ))}
          </svg>
        </div>

        {/* Floating glow orbs */}
        <div className="absolute top-[20%] left-[20%] w-64 h-64 rounded-full bg-emerald-500/8 blur-[100px] animate-pulse" />
        <div className="absolute bottom-[20%] right-[20%] w-48 h-48 rounded-full bg-cyan-500/8 blur-[80px] animate-pulse" style={{ animationDelay: "1s" }} />

        {/* Center content */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.3 }}
          className="relative z-10 text-center px-12"
        >
          <div className="w-20 h-20 mx-auto rounded-2xl bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center mb-8">
            <Activity className="w-10 h-10 text-emerald-400 animate-pulse" />
          </div>
          <h2 className="text-3xl font-bold text-slate-100 mb-4">Clinical AI Platform</h2>
          <p className="text-slate-400 text-sm leading-relaxed max-w-sm mx-auto">
            Focused deep learning screening across 12 supported conditions.
            Powered by DenseNet-121, ConvNeXt-Base, and EfficientNet-B5.
          </p>

          {/* Animated stats */}
          <div className="mt-10 grid grid-cols-3 gap-6">
            {[
              { label: "Conditions", value: "12" },
              { label: "Modalities", value: "3" },
              { label: "Target", value: "90%+" },
            ].map((stat, i) => (
              <motion.div
                key={stat.label}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.6 + i * 0.15 }}
                className="text-center"
              >
                <p className="text-2xl font-bold text-emerald-400">{stat.value}</p>
                <p className="text-xs text-slate-500 mt-1">{stat.label}</p>
              </motion.div>
            ))}
          </div>
        </motion.div>
      </div>

      {/* Right Panel — Login Form */}
      <div className="flex-1 flex flex-col items-center justify-center p-6 lg:p-12 relative">

        {/* Background glows (mobile) */}
        <div className="absolute top-[-10%] left-[-10%] w-[40%] h-[40%] rounded-full bg-emerald-500/5 blur-[120px] pointer-events-none lg:hidden" />
        <div className="absolute bottom-[-10%] right-[-10%] w-[40%] h-[40%] rounded-full bg-cyan-500/5 blur-[120px] pointer-events-none lg:hidden" />

        {/* Brand */}
        <Link href="/" className="flex items-center gap-2 mb-8 group z-10">
          <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center">
            <Activity className="w-4.5 h-4.5 text-emerald-400 animate-pulse" />
          </div>
          <span className="font-bold text-base tracking-widest text-gradient-emerald">MEDVISION AI</span>
        </Link>

        {/* Login Card */}
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="w-full max-w-md relative z-10"
        >
          <div className="backdrop-blur-xl bg-slate-900/40 p-8 rounded-2xl border border-slate-800/80 shadow-[0_0_30px_rgba(16,185,129,0.08)]">

            <h2 className="text-2xl font-bold text-slate-100 text-center">Welcome Back</h2>
            <p className="text-slate-400 text-xs text-center mt-1.5">
              Access the deep learning imaging workstation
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
            <div className="flex items-center gap-3 my-6">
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

            {/* Password Reset Form */}
            <AnimatePresence>
              {showResetForm && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  className="mb-4 overflow-hidden"
                >
                  <div className="p-4 rounded-lg bg-slate-800/40 border border-slate-700/50">
                    {resetSent ? (
                      <div className="text-center">
                        <p className="text-emerald-400 text-sm font-medium">Reset email sent!</p>
                        <p className="text-slate-400 text-xs mt-1">Check your inbox for the reset link.</p>
                        <button onClick={() => { setShowResetForm(false); setResetSent(false); }} className="mt-3 text-xs text-emerald-400 hover:underline cursor-pointer">
                          Back to login
                        </button>
                      </div>
                    ) : (
                      <form onSubmit={handlePasswordReset}>
                        <p className="text-sm font-medium text-slate-300 mb-2">Reset Password</p>
                        <input
                          type="email"
                          value={resetEmail}
                          onChange={(e) => setResetEmail(e.target.value)}
                          required
                          className="w-full px-3 py-2 rounded-lg bg-slate-900/60 border border-slate-700/80 text-sm focus:border-emerald-500 focus:outline-none text-slate-200 transition-all"
                          placeholder="Enter your email"
                        />
                        <div className="flex gap-2 mt-3">
                          <button type="submit" className="flex-1 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-bold transition-all cursor-pointer">
                            Send Reset Link
                          </button>
                          <button type="button" onClick={() => setShowResetForm(false)} className="px-3 py-2 rounded-lg text-xs text-slate-400 hover:text-slate-200 transition-all cursor-pointer">
                            Cancel
                          </button>
                        </div>
                      </form>
                    )}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {/* Login Form */}
            {!showResetForm && (
              <form onSubmit={handleSubmit} className="space-y-4">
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

                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <label className="block text-xs font-semibold text-slate-400 uppercase tracking-widest">
                      Password
                    </label>
                    <button
                      type="button"
                      onClick={() => { setShowResetForm(true); setResetEmail(email); }}
                      className="text-[10px] text-emerald-400 hover:text-emerald-300 cursor-pointer transition-colors"
                    >
                      Forgot Password?
                    </button>
                  </div>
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
                </div>

                <button
                  type="submit"
                  disabled={loading}
                  className="w-full py-2.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold transition-all flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed mt-2 shadow-[0_0_20px_rgba(16,185,129,0.2)] hover:shadow-[0_0_30px_rgba(16,185,129,0.35)]"
                >
                  {loading ? (
                    <div className="w-5 h-5 border-2 border-slate-950/30 border-t-slate-950 rounded-full animate-spin" />
                  ) : (
                    <>
                      Sign In
                      <ArrowRight className="w-4 h-4" />
                    </>
                  )}
                </button>
              </form>
            )}

            <div className="mt-6 text-center text-xs text-slate-500">
              Don&apos;t have an account?{" "}
              <Link href="/register" className="text-emerald-400 hover:text-emerald-300 hover:underline transition-colors">
                Create one free
              </Link>
            </div>
          </div>
        </motion.div>
      </div>
    </div>
  );
}
