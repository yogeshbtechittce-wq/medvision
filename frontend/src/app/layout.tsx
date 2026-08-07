import type { Metadata } from "next";
import "./globals.css";
import ClientProviders from "@/components/ClientProviders";

export const metadata: Metadata = {
  title: "MedVision AI | Clinical Decision Support Engine",
  description: "Enterprise-grade medical imaging analysis platform powered by advanced deep learning classifiers (ConvNeXt, DenseNet121, Swin UNETR). Authorized for educational and research evaluation only.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased bg-slate-950 text-slate-100 min-h-screen flex flex-col font-sans">
        
        <ClientProviders>
          {children}
        </ClientProviders>

        {/* Global Academic/Research Disclaimer Footer */}
        <footer className="w-full py-6 px-8 border-t border-slate-900 bg-slate-950/80 backdrop-blur-md text-center text-slate-500 text-xs mt-auto">
          <div className="max-w-6xl mx-auto space-y-2">
            <p className="font-semibold text-slate-400 tracking-wider">
              MEDVISION AI RESEARCH LABS &copy; {new Date().getFullYear()}
            </p>
            <p className="max-w-3xl mx-auto leading-relaxed">
              <b>RESEARCH AND EDUCATION USE ONLY.</b> This system is designed as a deep learning prototype for academic, 
              educational, and algorithm verification analysis. It is <b>NOT</b> cleared by the FDA or any medical authority 
              for active diagnostic clinical use. The platform does <b>never claim guaranteed medical diagnoses</b> or treatment advice. 
              All generated outputs, segmentation boundary approximations, and attention maps must be verified by certified medical professionals.
            </p>
          </div>
        </footer>

      </body>
    </html>
  );
}
