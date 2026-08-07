"use client";

import { AuthProvider } from "@/contexts/AuthContext";
import ProtectedRoute from "@/components/ProtectedRoute";
import Navbar from "@/components/Navbar";

export default function ClientProviders({ children }: { children: React.ReactNode }) {
  return (
    <AuthProvider>
      <Navbar />
      <main className="flex-1 flex flex-col">
        <ProtectedRoute>
          {children}
        </ProtectedRoute>
      </main>
    </AuthProvider>
  );
}
