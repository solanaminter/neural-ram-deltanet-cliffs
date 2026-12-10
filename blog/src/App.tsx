import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceArea,
  BarChart,
  Bar,
} from 'recharts';
import {
  FileText,
  Github,
  Cpu,
  Zap,
  ShieldAlert,
  Layers,
  ExternalLink,
  Sliders,
} from 'lucide-react';
import rawData from './data/experimentData.json';
import { StateMatrixExplorer3D, RegimeData } from './components/StateMatrixExplorer3D';

type ExpARow = {
  arch: string;
  d: number;
  num_regs: number;
  rho: number;
  recall_mean: number;
  recall_std: number;
  ber_mean: number;
  shannon_bpp_mean: number;
  norm_eff_rank_mean: number;
  spec_entropy_mean: number;
  mean_burst_bits: number;
  max_burst_bits: number;
  ptr_hop1_mean: number;
  ptr_hop2_mean: number;
  ptr_hop3_mean: number;
};

type ExpBRow = {
  arch: string;
  d: number;
  num_regs: number;
  rho: number;
  accuracy_mean: number;
  accuracy_std: number;
  alpha_mean: number;
  norm_eff_rank_mean: number;
  param_count: number;
};

const data = rawData as unknown as {
  manifest: {
    gpu_name: string;
    torch_version: string;
    phase_fits: Record<string, { rho_c: number; rho_c_ci95: number; r2: number }>;
  };
  exp_a: { summary: ExpARow[]; phase_fits: Record<string, { rho_c: number; rho_c_ci95: number; r2: number }> };
  exp_b: { summary: ExpBRow[]; param_counts: Record<string, number> };
  exp_c: {
    alpha_ablation: Array<{ config: string; rho: number; recall_mean: number; shannon_bpp_mean: number }>;
    key_ablation: Array<{ key_geometry: string; rho: number; recall_mean: number; ber_mean: number }>;
    length_ablation: Array<{ arch: string; length: number; recall_mean: number }>;
    beta_ablation: Array<{ beta: number; recall_mean: number; frobenius_norm: number }>;
  };
  exp_d: { regimes: Record<string, RegimeData> };
};

export default function App() {
  const [selectedDim, setSelectedDim] = useState<number>(64);
  const [ablationTab, setAblationTab] = useState<'keys' | 'length' | 'alpha' | 'beta'>('keys');
  const [tableArch, setTableArch] = useState<string>('all');

  // Phase transition chart data for selected d
  const phaseChartData = useMemo(() => {
    const sub = data.exp_a.summary.filter((r) => r.d === selectedDim);
    const rhos = Array.from(new Set(sub.map((r) => r.rho))).sort((a, b) => a - b);
    return rhos.map((rho) => {
      const dn = sub.find((r) => r.arch === 'deltanet' && r.rho === rho);
      const gla = sub.find((r) => r.arch === 'gla' && r.rho === rho);
      const kv = sub.find((r) => r.arch === 'kvcache' && r.rho === rho);
      return {
        rho,
        deltanet: dn ? Number((dn.recall_mean * 100).toFixed(1)) : 0,
        gla: gla ? Number((gla.recall_mean * 100).toFixed(1)) : 0,
        kvcache: kv ? Number((kv.recall_mean * 100).toFixed(1)) : 0,
        shannon_dn: dn ? Number((dn.shannon_bpp_mean * 1000).toFixed(2)) : 0,
        shannon_gla: gla ? Number((gla.shannon_bpp_mean * 1000).toFixed(2)) : 0,
        shannon_kv: kv ? Number((kv.shannon_bpp_mean * 1000).toFixed(2)) : 0,
        burst_dn: dn ? Number(dn.mean_burst_bits.toFixed(1)) : 0,
        hop3_dn: dn ? Number((dn.ptr_hop3_mean * 100).toFixed(1)) : 0,
      };
    });
  }, [selectedDim]);

  // Trained models chart data (d=32)
  const trainedChartData = useMemo(() => {
    const sub = data.exp_b.summary.filter((r) => r.d === 32);
    const rhos = Array.from(new Set(sub.map((r) => r.rho))).sort((a, b) => a - b);
    return rhos.map((rho) => {
      const dn = sub.find((r) => r.arch === 'deltanet' && r.rho === rho);
      const gla = sub.find((r) => r.arch === 'gla' && r.rho === rho);
      const kv = sub.find((r) => r.arch === 'kvcache' && r.rho === rho);
      return {
        rho,
        deltanet: dn ? Number((dn.accuracy_mean * 100).toFixed(1)) : 0,
        gla: gla ? Number((gla.accuracy_mean * 100).toFixed(1)) : 0,
        kvcache: kv ? Number((kv.accuracy_mean * 100).toFixed(1)) : 0,
      };
    });
  }, []);

  // Ablation datasets
  const keyChartData = useMemo(() => {
    const rhos = Array.from(new Set(data.exp_c.key_ablation.map((r) => r.rho))).sort((a, b) => a - b);
    return rhos.map((rho) => {
      const o = data.exp_c.key_ablation.find((r) => r.key_geometry === 'orthonormal' && r.rho === rho);
      const i = data.exp_c.key_ablation.find((r) => r.key_geometry === 'isotropic' && r.rho === rho);
      const c = data.exp_c.key_ablation.find((r) => r.key_geometry === 'correlated' && r.rho === rho);
      return {
        rho,
        orthonormal: o ? Number((o.recall_mean * 100).toFixed(1)) : 0,
        isotropic: i ? Number((i.recall_mean * 100).toFixed(1)) : 0,
        correlated: c ? Number((c.recall_mean * 100).toFixed(1)) : 0,
      };
    });
  }, []);

  const lengthChartData = useMemo(() => {
    const lens = [64, 128, 256, 512];
    return lens.map((L) => {
      const dn = data.exp_c.length_ablation.find((r) => r.arch === 'deltanet' && r.length === L);
      const gla = data.exp_c.length_ablation.find((r) => r.arch === 'gla' && r.length === L);
      const kv = data.exp_c.length_ablation.find((r) => r.arch === 'kvcache' && r.length === L);
      return {
        length: `L=${L}`,
        deltanet: dn ? Number((dn.recall_mean * 100).toFixed(1)) : 0,
        gla: gla ? Number((gla.recall_mean * 100).toFixed(1)) : 0,
        kvcache: kv ? Number((kv.recall_mean * 100).toFixed(1)) : 0,
      };
    });
  }, []);

  const alphaChartData = useMemo(() => {
    const at75 = data.exp_c.alpha_ablation.filter((r) => Math.abs(r.rho - 0.75) < 1e-4);
    return at75.map((r) => ({
      config: r.config,
      recall: Number((r.recall_mean * 100).toFixed(1)),
      shannon_mbpp: Number((r.shannon_bpp_mean * 1000).toFixed(2)),
    }));
  }, []);

  const filteredTableRows = useMemo(() => {
    return data.exp_a.summary
      .filter((r) => r.d === selectedDim && (tableArch === 'all' || r.arch === tableArch))
      .sort((a, b) => a.rho - b.rho || a.arch.localeCompare(b.arch));
  }, [selectedDim, tableArch]);

  const dnFit = data.exp_a.phase_fits[`deltanet_d${selectedDim}`];

  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      {/* Top Sticky Nav */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060913]/85 backdrop-blur-md">
        <div className="mx-auto max-w-6xl px-4 sm:px-6 h-14 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="h-2.5 w-2.5 rounded-full bg-blue-500 shadow-[0_0_10px_#3b82f6]" />
            <span className="font-mono text-xs font-bold tracking-wider text-slate-200 uppercase">
              Neural RAM Limits
            </span>
          </div>
          <nav className="hidden md:flex items-center gap-6 text-xs font-medium text-slate-400">
            <a href="#explorer" className="hover:text-sky-300 transition">3D Explorer</a>
            <a href="#findings" className="hover:text-sky-300 transition">Phase Transition</a>
            <a href="#ablations" className="hover:text-sky-300 transition">Ablations</a>
            <a href="#figures" className="hover:text-sky-300 transition">Figures</a>
            <a href="#table" className="hover:text-sky-300 transition">Raw Data</a>
          </nav>
          <div className="flex items-center gap-2">
            <a
              href="/paper.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-blue-500/40 bg-blue-500/15 px-3 py-1.5 text-xs font-semibold text-blue-300 hover:bg-blue-500/25 transition"
            >
              <FileText className="h-3.5 w-3.5" /> Paper PDF
            </a>
            <a
              href="https://github.com/solanaminter/neural-ram-deltanet-cliffs"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500 transition"
            >
              <Github className="h-3.5 w-3.5" /> Code
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 sm:px-6 py-10 space-y-14">
        {/* Hero Title */}
        <section className="space-y-5 max-w-4xl">
          <div className="inline-flex items-center gap-2 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-xs font-mono text-sky-300">
            <Cpu className="h-3.5 w-3.5" />
            Executed on {data.manifest.gpu_name} · PyTorch {data.manifest.torch_version} · 3 Seeds
          </div>
          <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight text-white leading-[1.12]">
            Neural RAM Limits: Shannon Capacity, Associative Interference, and{' '}
            <span className="bg-gradient-to-r from-sky-400 via-blue-400 to-rose-400 bg-clip-text text-transparent">
              Bit-Flip Phase Transitions
            </span>{' '}
            in Gated DeltaNet vs. KV-Cache
          </h1>
          <p className="text-base sm:text-lg text-slate-300 leading-relaxed">
            When compiled register-machine programs (RISC-V / neural CPUs) use a linear-attention state matrix{' '}
            <span className="font-mono text-sky-300">S_t ∈ ℝ^(d×d)</span> as addressable RAM, memory fidelity does not
            degrade gently. Past a critical register load{' '}
            <span className="font-mono text-rose-300 font-semibold">ρ_c = N/d ≈ 0.63–0.71</span>, rank-1 outer-product
            writes collide and trigger <strong className="text-white">16.5×–32× associative bit-flip bursts</strong>,
            collapsing 3-hop pointer chasing to 0%—even though orthonormal keys unlock 100% recall right up to{' '}
            <span className="font-mono text-emerald-300">ρ = 1.00</span>.
          </p>
        </section>

        {/* KPI Cards Strip */}
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[
            {
              icon: <ShieldAlert className="h-4 w-4 text-rose-400" />,
              label: 'Critical Cliff Load ρ_c',
              value: '0.63 – 0.71',
              sub: 'd=32..128 (R² = 0.83–0.90), vs KV-Cache >1.25',
              accent: 'border-rose-500/30 bg-rose-500/5',
            },
            {
              icon: <Zap className="h-4 w-4 text-sky-400" />,
              label: 'Peak Shannon Density',
              value: '0.0404 b/param',
              sub: '5.2× denser than KV-Cache (L=512), 4× over GLA',
              accent: 'border-sky-500/30 bg-sky-500/5',
            },
            {
              icon: <Layers className="h-4 w-4 text-amber-400" />,
              label: 'Bit-Flip Burst Surge',
              value: '16.5× – 32×',
              sub: '1.4 bits @ ρ=0.125 → 23.3 @ ρ=0.75 → 45.2 @ ρ=1.25',
              accent: 'border-amber-500/30 bg-amber-500/5',
            },
            {
              icon: <Cpu className="h-4 w-4 text-emerald-400" />,
              label: 'Orthonormal Key Unlock',
              value: '100.0% @ ρ=1.0',
              sub: 'QR keys eliminate sub-d interference completely',
              accent: 'border-emerald-500/30 bg-emerald-500/5',
            },
          ].map((kpi) => (
            <div key={kpi.label} className={`rounded-xl border p-4 ${kpi.accent}`}>
              <div className="flex items-center justify-between text-xs font-medium text-slate-400">
                <span>{kpi.label}</span>
                {kpi.icon}
              </div>
              <div className="mt-2 text-2xl font-extrabold font-mono text-white">{kpi.value}</div>
              <div className="mt-1 text-xs text-slate-400">{kpi.sub}</div>
            </div>
          ))}
        </section>

        {/* VIRAL HERO: Interactive 3D State-Matrix Explorer */}
        <div id="explorer">
          <StateMatrixExplorer3D regimes={data.exp_d.regimes} />
        </div>

        {/* Interactive Phase Transition & Trained Models Charts */}
        <section id="findings" className="space-y-6">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-bold text-white">1. The Neural RAM Capacity Cliff</h2>
              <p className="text-sm text-slate-400 mt-1">
                Compare exact 512-step 8-bit bytecode execution (Exp A) with end-to-end trained PyTorch models (Exp B).
              </p>
            </div>
            <div className="flex items-center gap-2 bg-slate-900/90 border border-slate-800 rounded-xl p-1">
              {[32, 64, 128].map((d) => (
                <button
                  key={d}
                  onClick={() => setSelectedDim(d)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-mono font-semibold transition ${
                    selectedDim === d
                      ? 'bg-blue-600 text-white shadow'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  d = {d}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Chart 1: Exp A */}
            <div className="rounded-2xl border border-slate-800 bg-[#090f1f] p-5 space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-bold text-slate-100">
                    Exact 8-Bit Register Recall vs. ρ = N/d (d={selectedDim}, L=512)
                  </h3>
                  <p className="text-xs text-slate-400">
                    DeltaNet fitted cliff: <span className="font-mono text-rose-400">ρ_c = {dnFit?.rho_c?.toFixed(3)} ± {dnFit?.rho_c_ci95?.toFixed(3)}</span> (R²={dnFit?.r2?.toFixed(2)})
                  </p>
                </div>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={phaseChartData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <ReferenceArea x1={0.625} x2={0.75} fill="#f43f5e" fillOpacity={0.12} />
                    <XAxis dataKey="rho" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[0, 105]} stroke="#94a3b8" fontSize={11} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="kvcache" name="Softmax KV-Cache" stroke="#10b981" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="deltanet" name="Gated DeltaNet" stroke="#3b82f6" strokeWidth={2.8} dot={{ r: 3.5 }} />
                    <Line type="monotone" dataKey="gla" name="GLA / Mamba SSM" stroke="#f59e0b" strokeWidth={2} strokeDasharray="2 3" dot={{ r: 2.5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Chart 2: Exp B Trained Models */}
            <div className="rounded-2xl border border-slate-800 bg-[#090f1f] p-5 space-y-3">
              <div>
                <h3 className="text-sm font-bold text-slate-100">
                  End-to-End Trained PyTorch Models (d=32, ~39.7k Params, 3 Seeds)
                </h3>
                <p className="text-xs text-slate-400">
                  Held-out bytecode query accuracy: DeltaNet drops 88.4% → 24.9%, KV-Cache holds 86.1% → 77.7% at ρ=1.0
                </p>
              </div>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trainedChartData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <ReferenceArea x1={0.625} x2={0.875} fill="#f43f5e" fillOpacity={0.1} />
                    <XAxis dataKey="rho" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[15, 95]} stroke="#94a3b8" fontSize={11} unit="%" />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="kvcache" name="Trained KV-Cache" stroke="#10b981" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 3.5 }} />
                    <Line type="monotone" dataKey="deltanet" name="Trained Gated DeltaNet" stroke="#3b82f6" strokeWidth={2.8} dot={{ r: 3.5 }} />
                    <Line type="monotone" dataKey="gla" name="Trained GLA / Mamba" stroke="#f59e0b" strokeWidth={2} strokeDasharray="2 3" dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Shannon Capacity & Bit-Flip Burst Row */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-2xl border border-slate-800 bg-[#090f1f] p-5 space-y-3">
              <div>
                <h3 className="text-sm font-bold text-slate-100">
                  Effective Shannon Capacity (millibits / state float, d={selectedDim})
                </h3>
                <p className="text-xs text-slate-400">
                  Fixed d×d Gated DeltaNet achieves 5× higher information density per parameter than KV-Cache before collapse
                </p>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={phaseChartData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="rho" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="shannon_dn" name="DeltaNet (mbits/param)" stroke="#38bdf8" strokeWidth={2.6} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="shannon_gla" name="GLA/Mamba (mbits/param)" stroke="#f59e0b" strokeWidth={2} dot={{ r: 2.5 }} />
                    <Line type="monotone" dataKey="shannon_kv" name="KV-Cache (mbits/param)" stroke="#10b981" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 2.5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-[#090f1f] p-5 space-y-3">
              <div>
                <h3 className="text-sm font-bold text-slate-100">
                  Bit-Flip Error Bursts vs. 3-Hop Pointer Chasing (d={selectedDim})
                </h3>
                <p className="text-xs text-slate-400">
                  Mean newly flipped bits per write collision surges while 3-hop DEREF accuracy collapses to 0%
                </p>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={phaseChartData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="rho" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="burst_dn" name="Mean Burst (bits/collision)" stroke="#f43f5e" strokeWidth={2.6} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="hop3_dn" name="3-Hop DEREF Accuracy (%)" stroke="#a855f7" strokeWidth={2.4} dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>

        {/* Interactive Ablation Suite */}
        <section id="ablations" className="rounded-2xl border border-slate-800 bg-[#090f1f] p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-xl font-bold text-white flex items-center gap-2">
                <Sliders className="h-5 w-5 text-sky-400" /> 2. Mechanistic Ablations (d=64, 3 Seeds)
              </h2>
              <p className="text-sm text-slate-400 mt-0.5">
                Isolating key orthogonality, overwrite depth, forgetting gate α, and Kaczmarz step size β.
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: 'keys', label: 'Key Geometry' },
                { id: 'length', label: 'Program Length L' },
                { id: 'alpha', label: 'Forgetting Gate α' },
                { id: 'beta', label: 'Step Size β' },
              ].map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setAblationTab(tab.id as typeof ablationTab)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition ${
                    ablationTab === tab.id
                      ? 'bg-sky-500/20 border-sky-500/50 text-sky-300'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="h-72">
            {ablationTab === 'keys' && (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={keyChartData} margin={{ top: 10, right: 20, left: -10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="rho" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 105]} stroke="#94a3b8" fontSize={11} unit="%" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="orthonormal" name="Orthonormal Keys (QR)" stroke="#a855f7" strokeWidth={3} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="isotropic" name="Isotropic Random Keys" stroke="#3b82f6" strokeWidth={2.5} dot={{ r: 3.5 }} />
                  <Line type="monotone" dataKey="correlated" name="Correlated Keys (ρ_k=0.25)" stroke="#f59e0b" strokeWidth={2.5} dot={{ r: 3.5 }} />
                </LineChart>
              </ResponsiveContainer>
            )}
            {ablationTab === 'length' && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={lengthChartData} margin={{ top: 10, right: 20, left: -10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="length" stroke="#94a3b8" fontSize={11} />
                  <YAxis domain={[0, 105]} stroke="#94a3b8" fontSize={11} unit="%" />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="kvcache" name="Softmax KV-Cache" fill="#10b981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="deltanet" name="Gated DeltaNet" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="gla" name="GLA / Mamba SSM" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
            {ablationTab === 'alpha' && (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={alphaChartData} margin={{ top: 10, right: 20, left: -10, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="config" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="recall" name="Exact Recall @ ρ=0.75 (%)" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="shannon_mbpp" name="Shannon (mbits/param)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
            {ablationTab === 'beta' && (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={data.exp_c.beta_ablation.map((r) => ({
                    beta: `β=${r.beta}`,
                    recall: Number((r.recall_mean * 100).toFixed(1)),
                    frobenius: Number(r.frobenius_norm.toFixed(2)),
                  }))}
                  margin={{ top: 10, right: 20, left: -10, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="beta" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line type="monotone" dataKey="recall" name="Exact Recall @ ρ=0.75 (%)" stroke="#3b82f6" strokeWidth={2.8} dot={{ r: 4 }} />
                  <Line type="monotone" dataKey="frobenius" name="State Frobenius Norm ‖S_t‖_F" stroke="#f43f5e" strokeWidth={2.5} strokeDasharray="4 4" dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
          <p className="text-xs text-slate-400 leading-relaxed">
            {ablationTab === 'keys' &&
              'Smoking gun: QR-orthonormal register keys maintain 100.0% ± 0.0% exact recall up to ρ = 1.00 (N = d = 64) before cliffing instantaneously at N > d, proving sub-d failure is purely spectral key interference.'}
            {ablationTab === 'length' &&
              'At fixed ρ = 0.625, Gated DeltaNet is completely invariant to an 8× increase in program length (43.3% at L=64 vs 44.2% at L=512) thanks to rank-1 delta erasure, while GLA/Mamba collapses 3× (15.0% → 5.0%).'}
            {ablationTab === 'alpha' &&
              'Forgetting-gate sweep at ρ = 0.75: α = 0.999 and adaptive gating maximize Shannon density (34.8 mbits/param), while aggressive decay (α = 0.95) destroys cold registers (25.0% recall).'}
            {ablationTab === 'beta' &&
              'Exact Kaczmarz projection (β = 1.0) maximizes recall (40.3% at ρ=0.75); over-relaxation (β = 1.5) drives Frobenius norm explosion (6.66 → 11.51) and collapses recall to 18.1%.'}
          </p>
        </section>

        {/* Publication Figures Gallery */}
        <section id="figures" className="space-y-5">
          <div>
            <h2 className="text-2xl font-bold text-white">3. Publication Figures (300 DPI)</h2>
            <p className="text-sm text-slate-400 mt-1">
              All 5 figures embedded in the compiled LaTeX paper (<a href="/paper.pdf" className="text-sky-400 underline">paper/main.pdf</a>).
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {[
              { file: 'fig1_phase_transition.png', title: 'Fig 1. Phase Transition Cliffs (Exp A & Exp B)' },
              { file: 'fig2_spectral_topography.png', title: 'Fig 2. Singular-Value Spectrum & Spectral Entropy' },
              { file: 'fig3_shannon_capacity.png', title: 'Fig 3. Effective Shannon Density & Forgetting Gate α' },
              { file: 'fig4_bitflip_bursts_pointer.png', title: 'Fig 4. Bit-Flip Error Bursts & 3-Hop Pointer Collapse' },
              { file: 'fig5_ablations.png', title: 'Fig 5. Key Geometry, Program Length, and β Ablations' },
            ].map((fig) => (
              <figure
                key={fig.file}
                className={`rounded-2xl border border-slate-800 bg-[#090f1f] overflow-hidden ${
                  fig.file === 'fig5_ablations.png' ? 'md:col-span-2' : ''
                }`}
              >
                <div className="bg-white p-2">
                  <img src={`/figures/${fig.file}`} alt={fig.title} className="w-full h-auto rounded-lg" />
                </div>
                <figcaption className="px-4 py-3 text-xs font-medium text-slate-300 flex items-center justify-between">
                  <span>{fig.title}</span>
                  <a
                    href={`/figures/${fig.file}`}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-sky-400 hover:text-sky-300"
                  >
                    Full res <ExternalLink className="h-3 w-3" />
                  </a>
                </figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Filterable Raw Data Table */}
        <section id="table" className="rounded-2xl border border-slate-800 bg-[#090f1f] p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-xl font-bold text-white">4. Executed GPU Measurements (d={selectedDim}, L=512, 3 Seeds)</h2>
              <p className="text-xs text-slate-400 mt-0.5">Direct slice from <span className="font-mono">results/exp_a_phase_transition.csv</span></p>
            </div>
            <div className="flex gap-1.5">
              {['all', 'deltanet', 'gla', 'kvcache'].map((a) => (
                <button
                  key={a}
                  onClick={() => setTableArch(a)}
                  className={`px-2.5 py-1 rounded-md text-xs font-mono border transition ${
                    tableArch === a
                      ? 'bg-blue-600/20 border-blue-500/50 text-blue-300'
                      : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {a}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto max-h-96 overflow-y-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs font-mono">
              <thead className="sticky top-0 bg-slate-900 text-slate-400 uppercase text-[11px]">
                <tr>
                  <th className="px-3 py-2.5">Arch</th>
                  <th className="px-3 py-2.5">N</th>
                  <th className="px-3 py-2.5">ρ = N/d</th>
                  <th className="px-3 py-2.5">Recall</th>
                  <th className="px-3 py-2.5">BER</th>
                  <th className="px-3 py-2.5">Shannon (b/p)</th>
                  <th className="px-3 py-2.5">Mean Burst</th>
                  <th className="px-3 py-2.5">3-Hop DEREF</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {filteredTableRows.map((r, i) => (
                  <tr key={`${r.arch}-${r.rho}-${i}`} className="hover:bg-slate-800/40">
                    <td className="px-3 py-2 font-semibold text-slate-200">{r.arch}</td>
                    <td className="px-3 py-2 text-slate-300">{r.num_regs}</td>
                    <td className="px-3 py-2 text-sky-300">{r.rho.toFixed(3)}</td>
                    <td className="px-3 py-2 text-emerald-300">{(r.recall_mean * 100).toFixed(1)}%</td>
                    <td className="px-3 py-2 text-rose-300">{(r.ber_mean * 100).toFixed(2)}%</td>
                    <td className="px-3 py-2 text-indigo-300">{r.shannon_bpp_mean.toFixed(4)}</td>
                    <td className="px-3 py-2 text-amber-300">{r.mean_burst_bits.toFixed(1)} b</td>
                    <td className="px-3 py-2 text-purple-300">{(r.ptr_hop3_mean * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Design Rules & Paper CTA */}
        <section className="rounded-2xl border border-blue-500/30 bg-gradient-to-br from-blue-950/40 via-[#090f1f] to-slate-950 p-6 sm:p-8 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="space-y-2 max-w-2xl">
            <h2 className="text-xl font-bold text-white">Design Rules for Compiled Neural Computers</h2>
            <p className="text-sm text-slate-300 leading-relaxed">
              Cap per-head live register pressure below <span className="font-mono text-sky-300">ρ ≤ 0.50</span> for ALU
              programs and <span className="font-mono text-rose-300">ρ ≤ 0.25</span> for multi-hop pointer chasing—or
              constrain register address keys to be QR-orthonormal to unlock{' '}
              <span className="font-mono text-emerald-300">100% recall up to ρ = 1.00</span>.
            </p>
          </div>
          <a
            href="/paper.pdf"
            target="_blank"
            rel="noreferrer"
            className="shrink-0 inline-flex items-center gap-2 rounded-xl bg-blue-600 hover:bg-blue-500 px-5 py-3 text-sm font-bold text-white shadow-lg shadow-blue-900/40 transition"
          >
            <FileText className="h-4 w-4" /> Read Full 7-Page PDF
          </a>
        </section>
      </main>

      <footer className="border-t border-slate-800/80 py-8 text-center text-xs text-slate-500">
        Neural RAM Limits · All metrics, trajectories, and figures generated from real PyTorch 2.5.1 GPU runs on NVIDIA A10G.
      </footer>
    </div>
  );
}
