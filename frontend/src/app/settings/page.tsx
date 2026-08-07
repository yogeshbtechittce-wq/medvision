"use client";

import { useEffect, useState } from "react";
import { Settings as SettingsIcon, Sliders, ToggleLeft, ToggleRight, Server, ShieldCheck, Database, RefreshCw } from "lucide-react";
import { BACKEND_URL } from "@/config";

export default function SettingsPage() {
  // Config state
  const [blurCheck, setBlurCheck] = useState(true);
  const [orientationCheck, setOrientationCheck] = useState(true);
  const [threshold, setThreshold] = useState(75);
  const [apiEndpoint, setApiEndpoint] = useState(`${BACKEND_URL}/api`);
  const [simulationDelay, setSimulationDelay] = useState(2.0);
  const [saveSuccess, setSaveSuccess] = useState(false);

  useEffect(() => {
    // Load local config if exists
    const localBlur = localStorage.getItem("setting_blur_check");
    const localThresh = localStorage.getItem("setting_threshold");
    
    if (localBlur !== null) setBlurCheck(localBlur === "true");
    if (localThresh !== null) setThreshold(Number(localThresh));
  }, []);

  const handleSave = () => {
    localStorage.setItem("setting_blur_check", String(blurCheck));
    localStorage.setItem("setting_threshold", String(threshold));
    
    setSaveSuccess(true);
    setTimeout(() => setSaveSuccess(false), 2000);
  };

  const handleFactoryReset = () => {
    if (!confirm("Restore all settings to original clinical prototype defaults?")) return;
    setBlurCheck(true);
    setOrientationCheck(true);
    setThreshold(75);
    setApiEndpoint(`${BACKEND_URL}/api`);
    setSimulationDelay(2.0);
    
    localStorage.removeItem("setting_blur_check");
    localStorage.removeItem("setting_threshold");
    
    alert("Configurations restored to defaults.");
  };

  return (
    <div className="relative min-h-screen py-24 px-6 overflow-hidden bg-slate-950">
      
      {/* Background glow templates */}
      <div className="absolute top-[10%] left-[10%] w-[300px] h-[300px] rounded-full bg-emerald-500/5 blur-[120px] pointer-events-none" />
      <div className="absolute bottom-[10%] right-[10%] w-[300px] h-[300px] rounded-full bg-cyan-500/5 blur-[120px] pointer-events-none" />

      <div className="max-w-4xl mx-auto space-y-6 relative z-10">
        
        <div className="flex items-center gap-3 border-b border-slate-800/60 pb-5">
          <div className="w-10 h-10 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
            <SettingsIcon className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-xl font-extrabold text-slate-100">Workstation Parameters</h1>
            <p className="text-xs text-slate-500 mt-0.5">Configure classifier thresholds and pre-processing triggers.</p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          
          {/* Left panel: category selector */}
          <div className="md:col-span-1 flex flex-col gap-2">
            <div className="p-3 rounded-lg bg-slate-900/40 border border-slate-850/80 text-xs font-semibold text-emerald-400 flex items-center gap-2">
              <Sliders className="w-4 h-4" />
              Operational Parameters
            </div>
            <div className="p-3 rounded-lg hover:bg-slate-900/20 text-xs text-slate-400 hover:text-slate-200 transition-all flex items-center gap-2 cursor-pointer">
              <Server className="w-4 h-4" />
              API Routing Config
            </div>
            <div className="p-3 rounded-lg hover:bg-slate-900/20 text-xs text-slate-400 hover:text-slate-200 transition-all flex items-center gap-2 cursor-pointer">
              <Database className="w-4 h-4" />
              Database Operations
            </div>
          </div>

          {/* Right panel: parameters form (2 cols) */}
          <div className="md:col-span-2 space-y-6">
            
            {/* Box 1: Pre-processing switches */}
            <div className="glassmorphism p-6 rounded-2xl border border-slate-800 space-y-6">
              
              <h3 className="text-[10px] font-bold font-mono text-slate-400 uppercase tracking-widest border-b border-slate-800/50 pb-2">
                Scan Quality Pre-Processing
              </h3>

              <div className="space-y-4">
                
                {/* Blur switch */}
                <div className="flex items-center justify-between">
                  <div>
                    <h4 className="text-xs font-semibold text-slate-200">Laplacian Sharpness Check</h4>
                    <p className="text-[10px] text-slate-500 mt-0.5">Reject uploaded images that fall below clinical blur standards.</p>
                  </div>
                  <button 
                    onClick={() => setBlurCheck(!blurCheck)}
                    className="text-slate-400 hover:text-slate-200 transition-all cursor-pointer"
                  >
                    {blurCheck ? (
                      <ToggleRight className="w-9 h-9 text-emerald-400" />
                    ) : (
                      <ToggleLeft className="w-9 h-9 text-slate-700" />
                    )}
                  </button>
                </div>

                {/* Orientation switch */}
                <div className="flex items-center justify-between">
                  <div>
                    <h4 className="text-xs font-semibold text-slate-200">Orientation Corrector</h4>
                    <p className="text-[10px] text-slate-500 mt-0.5">Validate scan geometry ratios (Portrait/Square vs Landscape).</p>
                  </div>
                  <button 
                    onClick={() => setOrientationCheck(!orientationCheck)}
                    className="text-slate-400 hover:text-slate-200 transition-all cursor-pointer"
                  >
                    {orientationCheck ? (
                      <ToggleRight className="w-9 h-9 text-emerald-400" />
                    ) : (
                      <ToggleLeft className="w-9 h-9 text-slate-700" />
                    )}
                  </button>
                </div>

              </div>

            </div>

            {/* Box 2: Sensitivity Sliders */}
            <div className="glassmorphism p-6 rounded-2xl border border-slate-800 space-y-6">
              
              <h3 className="text-xs font-bold font-mono text-slate-400 uppercase tracking-widest border-b border-slate-900 pb-2">
                Classifier Threshold Sensitivity
              </h3>

              <div className="space-y-6">
                
                {/* Confidence threshold slider */}
                <div className="space-y-2">
                  <div className="flex justify-between text-xs">
                    <span className="font-semibold text-slate-200">Inference Alert Cutoff</span>
                    <span className="font-mono text-emerald-400 font-bold">{threshold}%</span>
                  </div>
                  <input
                    type="range"
                    min="50"
                    max="95"
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full h-1.5 bg-slate-950 rounded-lg appearance-none cursor-pointer accent-emerald-500"
                  />
                  <p className="text-[9px] text-slate-500 leading-relaxed font-mono">
                    Hides alerts for clinical observations that do not cross the selected certainty ratio.
                  </p>
                </div>

                {/* Simulation Delay */}
                <div className="space-y-2">
                  <div className="flex justify-between text-xs">
                    <span className="font-semibold text-slate-200">Simulated Network Pipeline Delay</span>
                    <span className="font-mono text-emerald-400 font-bold">{simulationDelay}s</span>
                  </div>
                  <input
                    type="range"
                    min="0.5"
                    max="5.0"
                    step="0.5"
                    value={simulationDelay}
                    onChange={(e) => setSimulationDelay(Number(e.target.value))}
                    className="w-full h-1.5 bg-slate-950 rounded-lg appearance-none cursor-pointer accent-emerald-500"
                  />
                </div>

              </div>

            </div>

            {/* Box 3: API Destinations */}
            <div className="glassmorphism p-6 rounded-2xl border border-slate-800 space-y-6">
              
              <h3 className="text-xs font-bold font-mono text-slate-400 uppercase tracking-widest border-b border-slate-900 pb-2">
                Inference API Server Endpoint
              </h3>

              <div className="space-y-4">
                <div>
                  <label className="block text-[10px] font-semibold text-slate-400 uppercase tracking-widest mb-1.5">
                    FastAPI Engine Address
                  </label>
                  <input
                    type="text"
                    value={apiEndpoint}
                    onChange={(e) => setApiEndpoint(e.target.value)}
                    className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-850 text-xs focus:border-emerald-500 focus:outline-none text-slate-200 transition-all font-mono"
                  />
                </div>
              </div>

            </div>

            {/* Save Actions footer */}
            <div className="flex gap-4 items-center justify-between border-t border-slate-900 pt-4">
              <button
                onClick={handleFactoryReset}
                className="px-4 py-2.5 rounded-lg border border-slate-800 hover:border-slate-700 text-xs text-rose-400 flex items-center gap-1.5 cursor-pointer font-semibold bg-slate-900"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Restore Defaults
              </button>

              <button
                onClick={handleSave}
                className="btn-primary px-6 py-2.5 text-xs"
              >
                <ShieldCheck className="w-4 h-4" />
                {saveSuccess ? "Configuration Saved!" : "Save Changes"}
              </button>
            </div>

          </div>

        </div>

      </div>
    </div>
  );
}
