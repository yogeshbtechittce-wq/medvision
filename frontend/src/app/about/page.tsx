import { Activity, ShieldAlert, Brain, Eye, Heart, Cpu, FileText, Database } from "lucide-react";

export default function AboutPage() {
  
  const models = [
    {
      name: "Chest AI specialized model",
      icon: Heart,
      color: "text-emerald-400",
      bg: "bg-emerald-500/10",
      border: "border-emerald-500/20",
      backbone: "DenseNet121",
      pretraining: "ImageNet transfer learning",
      datasets: ["Chest X-Ray Pneumonia", "TB Chest Radiography Database"],
      explainability: "GradCAM Visual Heatmap Activation",
      diseases: ["Normal", "Pneumonia", "Tuberculosis"]
    },
    {
      name: "Brain MRI specialized model",
      icon: Brain,
      color: "text-cyan-400",
      bg: "bg-cyan-500/10",
      border: "border-cyan-500/20",
      backbone: "ConvNeXt Base",
      pretraining: "ImageNet transfer learning",
      datasets: ["Brain Tumor MRI Dataset"],
      explainability: "GradCAM + 2D Irregular Segmentation Contours",
      diseases: ["Normal", "Glioma", "Meningioma", "Pituitary Tumor"]
    },
    {
      name: "Eye Fundus specialized model",
      icon: Eye,
      color: "text-blue-400",
      bg: "bg-blue-500/10",
      border: "border-blue-500/20",
      backbone: "EfficientNet B5",
      pretraining: "ImageNet transfer learning",
      datasets: ["ODIR-5K"],
      explainability: "GradCAM + Optic Disc / Retinal Contour Overlays",
      diseases: ["Normal", "Diabetic Retinopathy", "Glaucoma", "Age Related Macular Degeneration", "Hypertensive Retinopathy"]
    }
  ];

  return (
    <div className="relative min-h-screen py-24 px-6 overflow-hidden bg-slate-950">
      
      {/* Background visual templates */}
      <div className="absolute top-[10%] left-[10%] w-[300px] h-[300px] rounded-full bg-emerald-500/5 blur-[120px] pointer-events-none" />
      <div className="absolute bottom-[10%] right-[10%] w-[300px] h-[300px] rounded-full bg-cyan-500/5 blur-[120px] pointer-events-none" />

      <div className="max-w-5xl mx-auto space-y-10 relative z-10">
        
        {/* Page Header */}
        <div className="text-center space-y-3 max-w-2xl mx-auto">
          <div className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-slate-900 border border-slate-800 text-[10px] text-slate-400 font-mono tracking-wider uppercase">
            MedVision Clinical Engine Docs
          </div>
          <h1 className="text-3xl font-extrabold text-slate-100 tracking-tight">
            Neural Classifier <span className="text-gradient-emerald">Specifications</span>
          </h1>
          <p className="text-slate-400 text-xs leading-relaxed">
            Detailed breakdown of our deep learning multi-modal routing algorithms, backbones, training corpuses, and explainability overlays.
          </p>
        </div>

        {/* Universal Router details */}
        <div className="glassmorphism p-6 rounded-2xl border border-slate-800 flex flex-col md:flex-row items-center gap-6">
          <div className="w-12 h-12 rounded-xl bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center text-emerald-400 flex-shrink-0">
            <Cpu className="w-6 h-6 animate-pulse" />
          </div>
          <div>
            <h2 className="text-sm font-bold text-slate-200 uppercase tracking-widest font-mono">
              Universal Input Router • ConvNeXt Base
            </h2>
            <p className="text-xs text-slate-450 leading-relaxed mt-1">
              Every upload starts with our primary routing model. The ConvNeXt Base neural network is fine-tuned to extract structural context descriptors, automatically identifying the image modality (Chest X-ray, Brain MRI, or Eye Fundus) with high specificity. The scan is then routed dynamically to the corresponding specialized worker node without clinical user intervention.
            </p>
          </div>
        </div>

        {/* Specialized Models Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {models.map((model, idx) => {
            const Icon = model.icon;
            return (
              <div key={idx} className="glassmorphism p-6 rounded-2xl border border-slate-800 flex flex-col justify-between space-y-6">
                
                {/* Header */}
                <div className="space-y-3">
                  <div className={`w-9 h-9 rounded-lg flex items-center justify-center border ${model.bg} ${model.border} ${model.color}`}>
                    <Icon className="w-5 h-5" />
                  </div>
                  <h3 className="font-bold text-slate-150 text-sm tracking-tight">{model.name}</h3>
                </div>

                {/* Specs Block */}
                <div className="space-y-4 text-xs">
                  
                  <div>
                    <span className="text-[10px] font-mono text-slate-500 uppercase block">Neural Backbone</span>
                    <span className="text-slate-300 font-semibold">{model.backbone}</span>
                  </div>

                  <div>
                    <span className="text-[10px] font-mono text-slate-500 uppercase block">Pre-Training Weights</span>
                    <span className="text-slate-300 font-mono text-[11px]">{model.pretraining}</span>
                  </div>

                  <div>
                    <span className="text-[10px] font-mono text-slate-500 uppercase block">Fine-Tuning Datasets</span>
                    <div className="flex flex-wrap gap-1.5 mt-1">
                      {model.datasets.map((ds, dIdx) => (
                        <span key={dIdx} className="px-2 py-0.5 rounded bg-slate-900 border border-slate-850 text-[9px] text-slate-400 font-mono">
                          {ds}
                        </span>
                      ))}
                    </div>
                  </div>

                  <div>
                    <span className="text-[10px] font-mono text-slate-500 uppercase block">Explainability Technique</span>
                    <span className="text-slate-350">{model.explainability}</span>
                  </div>

                  <div>
                    <span className="text-[10px] font-mono text-slate-500 uppercase block">Detected Pathologies</span>
                    <div className="flex flex-wrap gap-1.5 mt-1">
                      {model.diseases.map((d, dIdx) => (
                        <span key={dIdx} className="px-1.5 py-0.5 rounded bg-slate-950 text-[9px] text-slate-500 font-mono">
                          {d}
                        </span>
                      ))}
                    </div>
                  </div>

                </div>

              </div>
            );
          })}
        </div>

        {/* Clinical Fine-Tuning Protocols */}
        <div className="glassmorphism p-6 rounded-2xl border border-slate-800 space-y-6">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
              <Database className="w-4 h-4 animate-pulse" />
            </div>
            <h2 className="text-sm font-bold text-slate-200 uppercase tracking-widest font-mono">
              Clinical Fine-Tuning Protocols
            </h2>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-xs text-slate-400">
            <div className="space-y-2 bg-slate-950/40 p-4 rounded-xl border border-slate-900">
              <h4 className="font-bold text-slate-200 flex items-center gap-1.5">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                Chest X-ray (DenseNet121)
              </h4>
              <p className="leading-relaxed">
                Pre-trained on <b>CheXpert</b> and subsequently fine-tuned on <b>ChestXray14</b>, <b>VinDr-CXR</b>, and <b>Shenzhen TB</b> datasets. Optimization utilizes <b>Binary Cross-Entropy (BCE) loss</b> to resolve co-occurring multi-label pathology indicators.
              </p>
            </div>

            <div className="space-y-2 bg-slate-950/40 p-4 rounded-xl border border-slate-900">
              <h4 className="font-bold text-slate-200 flex items-center gap-1.5">
                <span className="w-1.5 h-1.5 rounded-full bg-cyan-400" />
                Brain MRI (Swin UNETR & nnUNet)
              </h4>
              <p className="leading-relaxed">
                End-to-end training utilizing the <b>BraTS</b> (Brain Tumor Segmentation), <b>Brain Tumor MRI</b>, and <b>RSNA Intracranial Hemorrhage</b> datasets. Optimizes segment boundaries via combined <b>Dice-Cross Entropy loss</b> for precise structural delineation.
              </p>
            </div>

            <div className="space-y-2 bg-slate-950/40 p-4 rounded-xl border border-slate-900">
              <h4 className="font-bold text-slate-200 flex items-center gap-1.5">
                <span className="w-1.5 h-1.5 rounded-full bg-blue-400" />
                Eye Fundus (EfficientNet B4 & UNet++)
              </h4>
              <p className="leading-relaxed">
                Fine-tuned on the <b>APTOS 2019</b>, <b>EyePACS</b>, <b>MESSIDOR-2</b>, and <b>REFUGE</b> corpuses to optimize macular degradation and optic disc boundary regression tasks via spatial <b>MSE / Structural Similarity Index losses</b>.
              </p>
            </div>
          </div>
        </div>

        {/* Regulatory Warnings / Disclaimer Card */}
        <div className="glassmorphism p-6 rounded-2xl border border-rose-900/40 bg-rose-950/5 space-y-3">
          <div className="flex items-center gap-2 text-rose-450 font-bold text-xs uppercase tracking-wider font-mono">
            <ShieldAlert className="w-4.5 h-4.5 text-rose-450" />
            Mandatory Regulatory Statement
          </div>
          <p className="text-slate-400 text-xs leading-relaxed">
            MedVision AI is an educational, algorithms demonstration, and academic evaluation system. It has <b>never</b> been cleared or certified by the Food and Drug Administration (FDA) or any international healthcare authority. It must <b>never</b> be used for clinical diagnoses or direct patient care actions. It serves solely to demonstrate modern multi-modal classification networks, explainability maps (GradCAM), and boundary segmentation outputs on standard research corpuses.
          </p>
        </div>

      </div>
    </div>
  );
}
