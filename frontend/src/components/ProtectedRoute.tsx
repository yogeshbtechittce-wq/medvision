"use client";

import { useAuth } from "@/contexts/AuthContext";
import { useRouter, usePathname } from "next/navigation";
import { useEffect } from "react";
import { Activity } from "lucide-react";

// Public routes that don't require authentication
const PUBLIC_ROUTES = ["/", "/login", "/register", "/about"];

export default function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const router = useRouter();
  const pathname = usePathname();

  const isPublicRoute = PUBLIC_ROUTES.includes(pathname);

  useEffect(() => {
    if (!loading && !user && !isPublicRoute) {
      router.push("/login");
    }
  }, [user, loading, isPublicRoute, router]);

  // Show premium loading screen while checking auth
  if (loading) {
    return (
      <div className="min-h-screen bg-slate-950 flex items-center justify-center">
        <div className="flex flex-col items-center gap-6">
          {/* Animated logo */}
          <div className="relative">
            <div className="w-16 h-16 rounded-2xl bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center">
              <Activity className="w-8 h-8 text-emerald-400 animate-pulse" />
            </div>
            {/* Spinning ring */}
            <div className="absolute inset-[-4px] rounded-2xl border-2 border-transparent border-t-emerald-500/60 animate-spin" />
          </div>
          <div className="text-center">
            <p className="text-sm font-semibold text-slate-300 tracking-wider">MEDVISION AI</p>
            <p className="text-xs text-slate-500 mt-1">Initializing secure session...</p>
          </div>
        </div>
      </div>
    );
  }

  // If not authenticated and not a public route, show nothing (redirect happening)
  if (!user && !isPublicRoute) {
    return null;
  }

  return <>{children}</>;
}
