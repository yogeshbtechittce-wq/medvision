"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import {
  onAuthStateChanged,
  signInWithEmailAndPassword,
  createUserWithEmailAndPassword,
  signInWithPopup,
  signInWithRedirect,
  signOut,
  sendPasswordResetEmail,
  updateProfile,
  User,
  AuthError,
} from "firebase/auth";
import { auth, googleProvider } from "@/lib/firebase";

interface AuthContextType {
  user: User | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string, displayName?: string) => Promise<void>;
  loginWithGoogle: () => Promise<void>;
  logout: () => Promise<void>;
  resetPassword: (email: string) => Promise<void>;
}

const AuthContext = createContext<AuthContextType>({
  user: null,
  loading: true,
  login: async () => {},
  register: async () => {},
  loginWithGoogle: async () => {},
  logout: async () => {},
  resetPassword: async () => {},
});

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  // Listen for auth state changes (handles persistent sessions automatically)
  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, (currentUser) => {
      setUser(currentUser);
      setLoading(false);
    });

    return () => unsubscribe();
  }, []);

  // Email/password login
  const login = async (email: string, password: string) => {
    try {
      await signInWithEmailAndPassword(auth, email, password);
    } catch (error) {
      const authError = error as AuthError;
      switch (authError.code) {
        case "auth/user-not-found":
        case "auth/wrong-password":
        case "auth/invalid-credential":
          throw new Error("Invalid email or password. Please try again.");
        case "auth/too-many-requests":
          throw new Error("Too many failed attempts. Please try again later.");
        case "auth/user-disabled":
          throw new Error("This account has been disabled. Contact support.");
        default:
          throw new Error("Authentication failed. Please try again.");
      }
    }
  };

  // Email/password registration
  const register = async (email: string, password: string, displayName?: string) => {
    try {
      const credential = await createUserWithEmailAndPassword(auth, email, password);
      if (displayName && credential.user) {
        await updateProfile(credential.user, { displayName });
      }
    } catch (error) {
      const authError = error as AuthError;
      switch (authError.code) {
        case "auth/email-already-in-use":
          throw new Error("An account with this email already exists.");
        case "auth/weak-password":
          throw new Error("Password must be at least 6 characters.");
        case "auth/invalid-email":
          throw new Error("Please enter a valid email address.");
        default:
          throw new Error("Registration failed. Please try again.");
      }
    }
  };

  // Google sign-in
  const loginWithGoogle = async () => {
    try {
      await signInWithPopup(auth, googleProvider);
    } catch (error: unknown) {
      const authError = error as AuthError;
      // Fallback to redirect if popup is blocked (common on mobile)
      if (authError.code === "auth/popup-blocked") {
        await signInWithRedirect(auth, googleProvider);
        return;
      }
      if (authError.code === "auth/cancelled-popup-request" || authError.code === "auth/popup-closed-by-user") {
        return; // User cancelled, don't throw
      }
      throw new Error("Google sign-in failed. Please try again.");
    }
  };

  // Sign out
  const logout = async () => {
    await signOut(auth);
  };

  // Password reset
  const resetPassword = async (email: string) => {
    try {
      await sendPasswordResetEmail(auth, email);
    } catch (error) {
      const authError = error as AuthError;
      if (authError.code === "auth/user-not-found") {
        throw new Error("No account found with this email.");
      }
      throw new Error("Failed to send reset email. Please try again.");
    }
  };

  return (
    <AuthContext.Provider value={{ user, loading, login, register, loginWithGoogle, logout, resetPassword }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return context;
};
