'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import Image from 'next/image';
import { usePathname, useRouter } from 'next/navigation';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Activity,
  LayoutDashboard,
  History,
  Settings,
  Info,
  LogOut,
  User,
  Menu,
  X,
  ChevronDown,
} from 'lucide-react';
import { useAuth } from '@/contexts/AuthContext';

/* ------------------------------------------------------------------ */
/*  Navigation links config                                           */
/* ------------------------------------------------------------------ */
const NAV_LINKS = [
  { name: 'Dashboard', href: '/upload', icon: LayoutDashboard },
  { name: 'History', href: '/history', icon: History },
  { name: 'Settings', href: '/settings', icon: Settings },
  { name: 'About Engine', href: '/about', icon: Info },
] as const;

/* ------------------------------------------------------------------ */
/*  Avatar helper                                                     */
/* ------------------------------------------------------------------ */
function UserAvatar({
  photoURL,
  email,
  size = 34,
}: {
  photoURL: string | null;
  email: string | null;
  size?: number;
}) {
  const letter = email?.charAt(0).toUpperCase() ?? 'U';

  if (photoURL) {
    return (
      <Image
        src={photoURL}
        alt="User avatar"
        width={size}
        height={size}
        className="rounded-full object-cover ring-2 ring-emerald-500/40"
        referrerPolicy="no-referrer"
      />
    );
  }

  return (
    <div
      className="flex items-center justify-center rounded-full bg-emerald-500/20 ring-2 ring-emerald-500/40 font-semibold text-emerald-400 select-none"
      style={{ width: size, height: size, fontSize: size * 0.42 }}
      aria-hidden="true"
    >
      {letter}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Navbar Component                                                  */
/* ------------------------------------------------------------------ */
export default function Navbar() {
  const pathname = usePathname();
  const router = useRouter();
  const { user, loading, logout } = useAuth();

  /* ---- state ---- */
  const [scrollY, setScrollY] = useState(0);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  /* ---- blur-on-scroll ---- */
  useEffect(() => {
    const handleScroll = () => setScrollY(window.scrollY);
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  /* ---- close dropdown on outside click ---- */
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  /* ---- close mobile menu when route changes ---- */
  useEffect(() => {
    setMobileMenuOpen(false);
    setDropdownOpen(false);
  }, [pathname]);

  /* ---- close mobile menu on Escape ---- */
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMobileMenuOpen(false);
        setDropdownOpen(false);
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, []);

  /* ---- logout handler ---- */
  const handleLogout = useCallback(async () => {
    setDropdownOpen(false);
    setMobileMenuOpen(false);
    await logout();
    router.push('/');
  }, [logout, router]);

  /* ---- hide on landing page ---- */
  if (pathname === '/') return null;

  /* ---- derived values ---- */
  const blurAmount = Math.min(24, 12 + scrollY * 0.04);
  const bgOpacity = Math.min(0.85, 0.45 + scrollY * 0.002);
  const displayName = user?.displayName || user?.email?.split('@')[0] || 'User';

  /* ---- active link check ---- */
  const isActive = (href: string) => pathname === href || pathname.startsWith(href + '/');

  return (
    <>
      {/* ============================================================ */}
      {/*  NAVBAR                                                      */}
      {/* ============================================================ */}
      <motion.nav
        initial={{ y: -80, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
        className="fixed top-0 left-0 right-0 z-50 border-b border-slate-800/60"
        style={{
          background: `rgba(15, 23, 42, ${bgOpacity})`,
          backdropFilter: `blur(${blurAmount}px)`,
          WebkitBackdropFilter: `blur(${blurAmount}px)`,
        }}
        role="navigation"
        aria-label="Main navigation"
      >
        <div className="max-w-7xl mx-auto flex items-center justify-between px-4 sm:px-6 py-3">
          {/* ──── Brand Logo ──── */}
          <Link
            href="/"
            className="flex items-center gap-2 group shrink-0"
            aria-label="MedVision AI – Home"
          >
            <div className="relative flex items-center justify-center w-9 h-9 rounded-lg bg-emerald-500/10 border border-emerald-500/30 group-hover:border-emerald-400 group-hover:shadow-[0_0_18px_rgba(16,185,129,0.35)] transition-all duration-300">
              <Activity className="w-5 h-5 text-emerald-400 animate-pulse" />
            </div>
            <span className="font-bold text-lg tracking-wider text-gradient-emerald select-none">
              MEDVISION AI
            </span>
            <span className="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-400 tracking-widest font-mono select-none">
              R&D
            </span>
          </Link>

          {/* ──── Desktop Links ──── */}
          <div className="hidden md:flex items-center gap-1" role="menubar">
            {NAV_LINKS.map((link) => {
              const Icon = link.icon;
              const active = isActive(link.href);
              return (
                <Link
                  key={link.href}
                  href={link.href}
                  role="menuitem"
                  aria-current={active ? 'page' : undefined}
                  className={`relative flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium transition-all duration-200 ${
                    active
                      ? 'bg-emerald-500/10 text-emerald-400'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/40'
                  }`}
                >
                  <Icon className={`w-4 h-4 ${active ? 'text-emerald-400' : 'text-slate-500'}`} />
                  {link.name}

                  {/* animated active indicator */}
                  {active && (
                    <motion.span
                      layoutId="navbar-active-indicator"
                      className="absolute -bottom-[13px] left-3 right-3 h-[2px] rounded-full bg-emerald-400"
                      style={{ boxShadow: '0 0 8px rgba(16,185,129,0.6)' }}
                      transition={{ type: 'spring', stiffness: 380, damping: 30 }}
                    />
                  )}
                </Link>
              );
            })}
          </div>

          {/* ──── Right Section ──── */}
          <div className="flex items-center gap-3">
            {/* Auth state */}
            {loading ? (
              /* skeleton pulse while Firebase resolves */
              <div className="flex items-center gap-2">
                <div className="w-8 h-8 rounded-full bg-slate-800 animate-pulse" />
                <div className="hidden sm:block w-20 h-4 rounded bg-slate-800 animate-pulse" />
              </div>
            ) : user ? (
              /* ── LOGGED IN ── */
              <div className="relative" ref={dropdownRef}>
                <button
                  type="button"
                  onClick={() => setDropdownOpen((prev) => !prev)}
                  className="flex items-center gap-2 px-2 py-1.5 rounded-xl hover:bg-slate-800/50 transition-colors duration-200 cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/50"
                  aria-haspopup="true"
                  aria-expanded={dropdownOpen}
                  aria-label="User menu"
                >
                  <UserAvatar photoURL={user.photoURL} email={user.email} size={32} />
                  <span className="hidden sm:block text-sm font-medium text-slate-200 max-w-[120px] truncate">
                    {displayName}
                  </span>
                  <ChevronDown
                    className={`w-3.5 h-3.5 text-slate-500 transition-transform duration-200 ${
                      dropdownOpen ? 'rotate-180' : ''
                    }`}
                  />
                </button>

                {/* Dropdown */}
                <AnimatePresence>
                  {dropdownOpen && (
                    <motion.div
                      initial={{ opacity: 0, y: 8, scale: 0.95 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      exit={{ opacity: 0, y: 8, scale: 0.95 }}
                      transition={{ duration: 0.18, ease: 'easeOut' }}
                      className="absolute right-0 mt-2 w-64 rounded-xl border border-slate-700/50 shadow-2xl overflow-hidden"
                      style={{
                        background: 'rgba(15, 23, 42, 0.92)',
                        backdropFilter: 'blur(24px)',
                        WebkitBackdropFilter: 'blur(24px)',
                      }}
                      role="menu"
                      aria-label="User dropdown menu"
                    >
                      {/* Profile info */}
                      <div className="px-4 py-3 border-b border-slate-800/80">
                        <div className="flex items-center gap-3">
                          <UserAvatar photoURL={user.photoURL} email={user.email} size={40} />
                          <div className="min-w-0">
                            <p className="text-sm font-semibold text-slate-100 truncate">
                              {user.displayName || 'MedVision User'}
                            </p>
                            <p className="text-xs text-slate-400 truncate">{user.email}</p>
                          </div>
                        </div>
                      </div>

                      {/* Menu items */}
                      <div className="py-1.5">
                        <Link
                          href="/settings"
                          role="menuitem"
                          className="flex items-center gap-3 px-4 py-2.5 text-sm text-slate-300 hover:text-white hover:bg-slate-800/60 transition-colors"
                          onClick={() => setDropdownOpen(false)}
                        >
                          <User className="w-4 h-4 text-slate-500" />
                          Profile
                        </Link>
                        <Link
                          href="/settings"
                          role="menuitem"
                          className="flex items-center gap-3 px-4 py-2.5 text-sm text-slate-300 hover:text-white hover:bg-slate-800/60 transition-colors"
                          onClick={() => setDropdownOpen(false)}
                        >
                          <Settings className="w-4 h-4 text-slate-500" />
                          Settings
                        </Link>
                      </div>

                      {/* Logout */}
                      <div className="border-t border-slate-800/80 py-1.5">
                        <button
                          type="button"
                          onClick={handleLogout}
                          role="menuitem"
                          className="flex items-center gap-3 w-full px-4 py-2.5 text-sm text-rose-400 hover:text-rose-300 hover:bg-rose-500/10 transition-colors cursor-pointer"
                        >
                          <LogOut className="w-4 h-4" />
                          Sign out
                        </button>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            ) : (
              /* ── NOT LOGGED IN ── */
              <div className="hidden md:flex items-center gap-2">
                <Link
                  href="/login"
                  className="px-4 py-2 text-sm font-medium text-slate-300 hover:text-white rounded-lg hover:bg-slate-800/40 transition-all duration-200"
                >
                  Log In
                </Link>
                <Link
                  href="/register"
                  className="px-4 py-2 text-sm font-semibold rounded-lg bg-emerald-500 text-slate-950 hover:bg-emerald-400 hover:shadow-[0_0_20px_rgba(16,185,129,0.45)] transition-all duration-200"
                >
                  Sign Up
                </Link>
              </div>
            )}

            {/* ── Mobile Hamburger ── */}
            <button
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              className="md:hidden flex items-center justify-center w-9 h-9 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800/50 transition-colors cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-500/50"
              aria-label={mobileMenuOpen ? 'Close menu' : 'Open menu'}
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>
      </motion.nav>

      {/* ============================================================ */}
      {/*  MOBILE MENU — slides in from right                          */}
      {/* ============================================================ */}
      <AnimatePresence>
        {mobileMenuOpen && (
          <>
            {/* Backdrop overlay */}
            <motion.div
              key="mobile-backdrop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25 }}
              className="fixed inset-0 z-40 bg-black/60 md:hidden"
              onClick={() => setMobileMenuOpen(false)}
              aria-hidden="true"
            />

            {/* Slide-in panel */}
            <motion.aside
              key="mobile-panel"
              initial={{ x: '100%' }}
              animate={{ x: 0 }}
              exit={{ x: '100%' }}
              transition={{ type: 'spring', stiffness: 350, damping: 35 }}
              className="fixed top-0 right-0 bottom-0 z-50 w-72 border-l border-slate-800/60 flex flex-col md:hidden"
              style={{
                background: 'rgba(15, 23, 42, 0.96)',
                backdropFilter: 'blur(24px)',
                WebkitBackdropFilter: 'blur(24px)',
              }}
              role="dialog"
              aria-modal="true"
              aria-label="Mobile navigation"
            >
              {/* Close button */}
              <div className="flex items-center justify-between px-5 py-4 border-b border-slate-800/60">
                <span className="text-sm font-semibold text-gradient-emerald tracking-wider">
                  MENU
                </span>
                <button
                  type="button"
                  onClick={() => setMobileMenuOpen(false)}
                  className="flex items-center justify-center w-8 h-8 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800/60 transition-colors cursor-pointer"
                  aria-label="Close menu"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>

              {/* User info (mobile) */}
              {user && (
                <div className="px-5 py-4 border-b border-slate-800/60">
                  <div className="flex items-center gap-3">
                    <UserAvatar photoURL={user.photoURL} email={user.email} size={38} />
                    <div className="min-w-0">
                      <p className="text-sm font-semibold text-slate-100 truncate">
                        {user.displayName || 'MedVision User'}
                      </p>
                      <p className="text-xs text-slate-400 truncate">{user.email}</p>
                    </div>
                  </div>
                </div>
              )}

              {/* Nav links */}
              <nav className="flex-1 py-3 overflow-y-auto" aria-label="Mobile navigation links">
                {NAV_LINKS.map((link, i) => {
                  const Icon = link.icon;
                  const active = isActive(link.href);
                  return (
                    <motion.div
                      key={link.href}
                      initial={{ opacity: 0, x: 24 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: 0.06 * i, duration: 0.25 }}
                    >
                      <Link
                        href={link.href}
                        className={`flex items-center gap-3 mx-3 px-4 py-3 rounded-lg text-sm font-medium transition-all duration-200 ${
                          active
                            ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                            : 'text-slate-300 hover:text-white hover:bg-slate-800/40 border border-transparent'
                        }`}
                      >
                        <Icon className={`w-4.5 h-4.5 ${active ? 'text-emerald-400' : 'text-slate-500'}`} />
                        {link.name}
                        {active && (
                          <span className="ml-auto w-1.5 h-1.5 rounded-full bg-emerald-400 shadow-[0_0_6px_rgba(16,185,129,0.6)]" />
                        )}
                      </Link>
                    </motion.div>
                  );
                })}
              </nav>

              {/* Bottom actions */}
              <div className="border-t border-slate-800/60 px-5 py-4">
                {user ? (
                  <button
                    type="button"
                    onClick={handleLogout}
                    className="flex items-center gap-3 w-full px-4 py-3 rounded-lg text-sm font-medium text-rose-400 hover:text-rose-300 hover:bg-rose-500/10 transition-colors cursor-pointer"
                  >
                    <LogOut className="w-4 h-4" />
                    Sign out
                  </button>
                ) : (
                  <div className="flex flex-col gap-2">
                    <Link
                      href="/login"
                      className="flex items-center justify-center px-4 py-2.5 text-sm font-medium text-slate-300 rounded-lg border border-slate-700/50 hover:bg-slate-800/50 transition-all"
                    >
                      Log In
                    </Link>
                    <Link
                      href="/register"
                      className="flex items-center justify-center px-4 py-2.5 text-sm font-semibold rounded-lg bg-emerald-500 text-slate-950 hover:bg-emerald-400 hover:shadow-[0_0_20px_rgba(16,185,129,0.45)] transition-all"
                    >
                      Sign Up
                    </Link>
                  </div>
                )}
              </div>
            </motion.aside>
          </>
        )}
      </AnimatePresence>
    </>
  );
}
