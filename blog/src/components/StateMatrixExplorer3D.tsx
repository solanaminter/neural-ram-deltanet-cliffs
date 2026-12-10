import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  RotateCcw,
  Cpu,
  AlertTriangle,
  Activity,
  Sparkles,
} from 'lucide-react';

export interface TrajectoryFrame {
  step: number;
  opcode: string;
  dst: number;
  did_write: boolean;
  assembly: string;
  live_regs: number;
  deltanet_recall: number;
  gla_recall: number;
  kvcache_recall: number;
  bit_error_rate: number;
  new_bit_flips: number;
  collateral_reg_flips: number;
  alpha_t: number;
  eff_rank: number;
  frobenius_norm: number;
  svd: number[];
  S_grid: number[][];
  reg_bit_errors: number[];
}

export interface RegimeData {
  id: string;
  label: string;
  d: number;
  num_regs: number;
  rho: number;
  length: number;
  frames: TrajectoryFrame[];
}

interface Props {
  regimes: Record<string, RegimeData>;
}

const REGIME_ORDER = ['safe', 'pre_cliff', 'critical', 'collapse'] as const;

const REGIME_BADGE: Record<string, { short: string; color: string; desc: string }> = {
  safe: {
    short: 'Safe (ρ = 0.375)',
    color: 'text-emerald-400 border-emerald-500/40 bg-emerald-500/10',
    desc: 'Sparse orthogonal subspace — clean rank-1 delta writes',
  },
  pre_cliff: {
    short: 'Pre-Cliff (ρ = 0.625)',
    color: 'text-sky-400 border-sky-500/40 bg-sky-500/10',
    desc: 'Approaching critical load — early cross-talk ripples',
  },
  critical: {
    short: 'Critical Cliff (ρ = 0.813)',
    color: 'text-amber-400 border-amber-500/40 bg-amber-500/10',
    desc: 'Past critical threshold — rank-1 collisions flip bits',
  },
  collapse: {
    short: 'Collapse (ρ = 1.125)',
    color: 'text-rose-400 border-rose-500/40 bg-rose-500/10',
    desc: 'Overloaded N > d — catastrophic associative bit-flip bursts',
  },
};

export const StateMatrixExplorer3D: React.FC<Props> = ({ regimes }) => {
  const [regimeId, setRegimeId] = useState<string>('critical');
  const [stepIdx, setStepIdx] = useState<number>(36);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [speedMs, setSpeedMs] = useState<number>(320);
  const [autoOrbit, setAutoOrbit] = useState<boolean>(true);

  const regime = regimes[regimeId] ?? regimes['critical'];
  const frame = regime.frames[Math.min(stepIdx, regime.frames.length - 1)];

  const containerRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<TrajectoryFrame>(frame);
  const rhoRef = useRef<number>(regime.rho);
  const autoOrbitRef = useRef<boolean>(autoOrbit);
  const shockwaveRef = useRef<number>(0);

  useEffect(() => {
    frameRef.current = frame;
    rhoRef.current = regime.rho;
    if (frame.new_bit_flips > 0) {
      shockwaveRef.current = 1.0;
    }
  }, [frame, regime.rho]);

  useEffect(() => {
    autoOrbitRef.current = autoOrbit;
  }, [autoOrbit]);

  // Playback loop
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      setStepIdx((prev) => (prev + 1) % regime.frames.length);
    }, speedMs);
    return () => window.clearInterval(id);
  }, [isPlaying, speedMs, regime.frames.length]);

  // Three.js scene setup
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 760;
    const height = container.clientHeight || 480;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#060a14');
    scene.fog = new THREE.FogExp2('#060a14', 0.032);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(13.5, 11.2, 14.5);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.target.set(0.8, 0.8, 0);
    controls.minDistance = 7;
    controls.maxDistance = 30;
    controls.maxPolarAngle = Math.PI * 0.48;

    // Lighting
    const ambient = new THREE.AmbientLight('#94a3b8', 0.7);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight('#60a5fa', 1.6);
    keyLight.position.set(10, 18, 12);
    scene.add(keyLight);
    const rimLight = new THREE.PointLight('#f43f5e', 1.5, 28);
    rimLight.position.set(-10, 8, -10);
    scene.add(rimLight);
    const cyanLight = new THREE.PointLight('#22d3ee', 1.2, 24);
    cyanLight.position.set(8, 6, -8);
    scene.add(cyanLight);

    // Base grid platform
    const gridHelper = new THREE.GridHelper(18, 18, '#1e3a5f', '#0f172a');
    gridHelper.position.y = -0.02;
    scene.add(gridHelper);

    // 16 x 16 Instanced 3D State Matrix S_t Pillars
    const G = 16;
    const spacing = 0.62;
    const offset = ((G - 1) * spacing) / 2;
    const pillarGeo = new THREE.BoxGeometry(0.46, 1.0, 0.46);
    const pillarMat = new THREE.MeshStandardMaterial({
      roughness: 0.25,
      metalness: 0.45,
    });
    const instanced = new THREE.InstancedMesh(pillarGeo, pillarMat, G * G);
    scene.add(instanced);

    // Smooth current height state for 60fps lerp
    const curHeights = new Float32Array(G * G);
    const dummy = new THREE.Object3D();
    const tmpColor = new THREE.Color();

    // Rank-1 Outer-Product Write Beams (Row & Column crosshairs)
    const beamMat = new THREE.MeshBasicMaterial({
      color: '#38bdf8',
      transparent: true,
      opacity: 0.28,
    });
    const rowBeam = new THREE.Mesh(new THREE.BoxGeometry(G * spacing + 0.4, 0.08, 0.56), beamMat);
    const colBeam = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.08, G * spacing + 0.4), beamMat);
    rowBeam.position.y = 0.05;
    colBeam.position.y = 0.05;
    scene.add(rowBeam);
    scene.add(colBeam);

    // Bit-Flip Shockwave Ring
    const ringGeo = new THREE.RingGeometry(0.8, 1.15, 48);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#f43f5e',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.0,
    });
    const shockRing = new THREE.Mesh(ringGeo, ringMat);
    shockRing.rotation.x = -Math.PI / 2;
    shockRing.position.y = 0.12;
    scene.add(shockRing);

    // 32-bar 3D Singular Value Spectrum Wall on the right flank
    const svdCount = 32;
    const svdGeo = new THREE.BoxGeometry(0.24, 1.0, 0.24);
    const svdMat = new THREE.MeshStandardMaterial({
      roughness: 0.2,
      metalness: 0.5,
      emissive: '#0ea5e9',
      emissiveIntensity: 0.25,
    });
    const svdMesh = new THREE.InstancedMesh(svdGeo, svdMat, svdCount);
    scene.add(svdMesh);
    const curSvd = new Float32Array(svdCount);

    let rafId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const dt = Math.min(clock.getDelta(), 0.05);
      const t = clock.getElapsedTime();
      const f = frameRef.current;

      if (autoOrbitRef.current) {
        controls.autoRotate = true;
        controls.autoRotateSpeed = 0.7;
      } else {
        controls.autoRotate = false;
      }
      controls.update();

      const hasBurst = f.new_bit_flips > 0;
      const burstIntensity = Math.min(1.0, f.new_bit_flips / 12.0);

      // Update 16x16 state matrix pillars
      let idx = 0;
      for (let r = 0; r < G; r++) {
        for (let c = 0; c < G; c++) {
          const val = f.S_grid[r]?.[c] ?? 0;
          const targetH = Math.max(0.08, Math.min(4.8, Math.abs(val) * 14.0));
          curHeights[idx] += (targetH - curHeights[idx]) * Math.min(1, dt * 10);
          const h = curHeights[idx];

          const x = c * spacing - offset - 1.2;
          const z = r * spacing - offset;
          dummy.position.set(x, h * 0.5, z);
          dummy.scale.set(1, h, 1);
          dummy.updateMatrix();
          instanced.setMatrixAt(idx, dummy.matrix);

          // Color mapping: positive = cyan/cobalt, negative = indigo/rose, bit-flip burst shifts toward crimson
          const mag = Math.min(1.0, Math.abs(val) * 3.6);
          if (hasBurst && mag > 0.45) {
            tmpColor.setRGB(
              0.92 * burstIntensity + 0.15 * (1 - burstIntensity),
              0.22 + 0.3 * (1 - burstIntensity),
              0.42 + 0.4 * (1 - burstIntensity)
            );
          } else if (val >= 0) {
            tmpColor.setRGB(0.08 + 0.18 * mag, 0.42 + 0.48 * mag, 0.78 + 0.22 * mag);
          } else {
            tmpColor.setRGB(0.45 + 0.48 * mag, 0.16 + 0.12 * mag, 0.65 + 0.25 * mag);
          }
          instanced.setColorAt(idx, tmpColor);
          idx++;
        }
      }
      instanced.instanceMatrix.needsUpdate = true;
      if (instanced.instanceColor) instanced.instanceColor.needsUpdate = true;

      // Update Rank-1 write beams
      const targetIdx = f.dst % G;
      const beamCoord = targetIdx * spacing - offset;
      rowBeam.position.set(-1.2, 0.06, beamCoord);
      colBeam.position.set(beamCoord - 1.2, 0.06, 0);
      beamMat.color.set(hasBurst ? '#f43f5e' : '#38bdf8');
      beamMat.opacity = f.did_write ? 0.32 + 0.15 * Math.sin(t * 8) : 0.05;

      // Update Bit-Flip Shockwave Ring
      if (shockwaveRef.current > 0.01) {
        shockwaveRef.current = Math.max(0, shockwaveRef.current - dt * 1.4);
        const s = 1.0 + (1.0 - shockwaveRef.current) * 6.5;
        shockRing.scale.set(s, s, 1);
        shockRing.position.set(-1.2, 0.14, 0);
        ringMat.opacity = shockwaveRef.current * 0.75;
      } else {
        ringMat.opacity = 0;
      }

      // Update 32 Singular-Value Spectrum Bars along x = +5.6
      for (let i = 0; i < svdCount; i++) {
        const sv = f.svd[i] ?? 0;
        const targetH = Math.max(0.06, Math.min(4.6, sv * 2.2));
        curSvd[i] += (targetH - curSvd[i]) * Math.min(1, dt * 10);
        const h = curSvd[i];
        const z = (i - svdCount / 2) * 0.31;
        dummy.position.set(5.8, h * 0.5, z);
        dummy.scale.set(1, h, 1);
        dummy.updateMatrix();
        svdMesh.setMatrixAt(i, dummy.matrix);

        const ratio = i / svdCount;
        if (rhoRef.current > 0.75 && sv > 0.65) {
          tmpColor.setRGB(0.95, 0.35 + 0.3 * (1 - ratio), 0.35);
        } else {
          tmpColor.setRGB(0.15 + 0.3 * ratio, 0.82 - 0.35 * ratio, 0.92);
        }
        svdMesh.setColorAt(i, tmpColor);
      }
      svdMesh.instanceMatrix.needsUpdate = true;
      if (svdMesh.instanceColor) svdMesh.instanceColor.needsUpdate = true;

      renderer.render(scene, camera);
    };

    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', handleResize);
      controls.dispose();
      pillarGeo.dispose();
      pillarMat.dispose();
      svdGeo.dispose();
      svdMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      renderer.dispose();
    };
  }, []);

  const flippedCount = useMemo(
    () => frame.reg_bit_errors.filter((e) => e > 0).length,
    [frame.reg_bit_errors]
  );

  return (
    <section className="relative rounded-2xl border border-slate-800/90 bg-[#090f1f]/90 shadow-2xl overflow-hidden">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#0b1224] px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-500/15 text-blue-400 border border-blue-500/30">
            <Cpu className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-bold tracking-wide text-slate-100 uppercase">
              Interactive 3D State-Matrix Neural RAM Explorer
            </h2>
            <p className="text-xs text-slate-400">
              Real executed PyTorch Gated DeltaNet state <span className="font-mono text-sky-300">S_t ∈ ℝ³²ˣ³²</span> + live SVD spectrum (drag to orbit, scroll to zoom)
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setAutoOrbit((v) => !v)}
            className={`px-2.5 py-1 rounded-md text-xs font-medium border transition ${
              autoOrbit
                ? 'bg-sky-500/15 border-sky-500/40 text-sky-300'
                : 'bg-slate-800/70 border-slate-700 text-slate-400 hover:text-slate-200'
            }`}
          >
            {autoOrbit ? 'Auto-Orbit: ON' : 'Auto-Orbit: OFF'}
          </button>
          <span className="px-2.5 py-1 rounded-md text-xs font-mono bg-slate-900 border border-slate-700 text-emerald-400">
            GPU Real Trace
          </span>
        </div>
      </div>

      {/* Regime Switcher Bar (N/d pressure selector) */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2 p-3.5 bg-[#070c18] border-b border-slate-800/80">
        {REGIME_ORDER.map((id) => {
          const meta = REGIME_BADGE[id];
          const active = regimeId === id;
          return (
            <button
              key={id}
              onClick={() => {
                setRegimeId(id);
                setStepIdx(Math.min(stepIdx, regimes[id].frames.length - 1));
              }}
              className={`text-left px-3 py-2 rounded-xl border transition-all ${
                active
                  ? `${meta.color} ring-1 ring-current/40 shadow-lg`
                  : 'border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <div className="text-xs font-bold font-mono">{meta.short}</div>
              <div className="text-[11px] opacity-80 truncate mt-0.5">{meta.desc}</div>
            </button>
          );
        })}
      </div>

      {/* Main 3D Canvas + Right Telemetry Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* 3D Viewport */}
        <div className="lg:col-span-8 relative min-h-[430px] lg:min-h-[490px] bg-[#060a14]">
          <div ref={containerRef} className="w-full h-full min-h-[430px] lg:min-h-[490px]" />

          {/* Floating Instruction Overlay */}
          <div className="pointer-events-none absolute top-3.5 left-3.5 flex flex-col gap-1.5">
            <div className="inline-flex items-center gap-2 rounded-lg bg-slate-950/85 backdrop-blur border border-slate-700/80 px-3 py-1.5 shadow-lg">
              <span className="text-[11px] font-mono uppercase tracking-wider text-slate-400">
                PC {String(frame.step).padStart(2, '0')}/63
              </span>
              <span className="h-3 w-px bg-slate-700" />
              <span className="text-xs font-mono font-semibold text-sky-300">
                {frame.assembly}
              </span>
            </div>
            {frame.new_bit_flips > 0 && (
              <div className="inline-flex items-center gap-1.5 rounded-lg bg-rose-950/90 border border-rose-500/60 px-3 py-1 text-xs font-mono text-rose-300 shadow-lg animate-pulse">
                <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
                COLLISION BURST: +{frame.new_bit_flips} bits flipped ({frame.collateral_reg_flips} collateral regs)
              </div>
            )}
          </div>

          {/* Legend Overlay */}
          <div className="pointer-events-none absolute bottom-3 left-3.5 flex flex-wrap gap-3 text-[11px] text-slate-400 bg-slate-950/75 backdrop-blur px-3 py-1.5 rounded-lg border border-slate-800/80">
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-sky-400" /> State Matrix <span className="font-mono">S_t</span> (+)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-purple-500" /> State Matrix <span className="font-mono">S_t</span> (-)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" /> Bit-Flip Collision
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-cyan-300" /> Right Wall: <span className="font-mono">σ₁…σ₃₂</span> SVD
            </span>
          </div>
        </div>

        {/* Right Telemetry & Register Bank HUD */}
        <div className="lg:col-span-4 border-t lg:border-t-0 lg:border-l border-slate-800/80 bg-[#080d1b] p-4 flex flex-col justify-between gap-4">
          {/* Architecture Recall Bars */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Activity className="h-3.5 w-3.5 text-sky-400" /> Live Recall @ Step {frame.step}
              </span>
              <span className="text-xs font-mono text-slate-400">
                N={regime.num_regs}, d={regime.d}
              </span>
            </div>

            {[
              { name: 'Gated DeltaNet', val: frame.deltanet_recall, bar: 'bg-blue-500', txt: 'text-blue-300' },
              { name: 'GLA / Mamba SSM', val: frame.gla_recall, bar: 'bg-amber-500', txt: 'text-amber-300' },
              { name: 'Softmax KV-Cache', val: frame.kvcache_recall, bar: 'bg-emerald-500', txt: 'text-emerald-300' },
            ].map((item) => (
              <div key={item.name} className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-300 font-medium">{item.name}</span>
                  <span className={`font-mono font-semibold ${item.txt}`}>
                    {(item.val * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-slate-800/90 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-200 ${item.bar}`}
                    style={{ width: `${Math.max(2, item.val * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          {/* Spectral Metrics Grid */}
          <div className="grid grid-cols-2 gap-2">
            <div className="rounded-lg bg-slate-900/80 border border-slate-800 p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">Bit Error Rate</div>
              <div className={`text-base font-mono font-bold mt-0.5 ${frame.bit_error_rate > 0.08 ? 'text-rose-400' : 'text-emerald-400'}`}>
                {(frame.bit_error_rate * 100).toFixed(2)}%
              </div>
            </div>
            <div className="rounded-lg bg-slate-900/80 border border-slate-800 p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">Eff. Rank r_eff</div>
              <div className="text-base font-mono font-bold text-sky-300 mt-0.5">
                {frame.eff_rank.toFixed(2)} <span className="text-xs text-slate-500">/ 32</span>
              </div>
            </div>
            <div className="rounded-lg bg-slate-900/80 border border-slate-800 p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">Frobenius ‖S_t‖_F</div>
              <div className="text-base font-mono font-bold text-indigo-300 mt-0.5">
                {frame.frobenius_norm.toFixed(2)}
              </div>
            </div>
            <div className="rounded-lg bg-slate-900/80 border border-slate-800 p-2.5">
              <div className="text-[10px] uppercase tracking-wider text-slate-500">Corrupted Regs</div>
              <div className={`text-base font-mono font-bold mt-0.5 ${flippedCount > 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                {flippedCount} <span className="text-xs text-slate-500">/ {frame.live_regs}</span>
              </div>
            </div>
          </div>

          {/* Live Register Bank Bit-Flip Map */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span className="font-semibold uppercase tracking-wider flex items-center gap-1">
                <Sparkles className="h-3 w-3 text-amber-400" /> Register Bank Status
              </span>
              <span className="font-mono">green=exact · red=bit-flip</span>
            </div>
            <div className="grid grid-cols-9 gap-1">
              {frame.reg_bit_errors.map((errs, r) => {
                const isTarget = frame.did_write && frame.dst === r;
                let cls = 'bg-slate-800/50 text-slate-600 border-slate-800';
                if (errs === 0) cls = 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40';
                else if (errs === 1) cls = 'bg-amber-500/25 text-amber-300 border-amber-500/50';
                else if (errs > 1) cls = 'bg-rose-500/30 text-rose-200 border-rose-500/60';
                return (
                  <div
                    key={r}
                    title={`R${r}: ${errs < 0 ? 'uninitialized' : errs === 0 ? 'exact 8-bit match' : `${errs} flipped bits`}`}
                    className={`h-6 rounded text-[10px] font-mono flex items-center justify-center border transition-all ${cls} ${
                      isTarget ? 'ring-2 ring-sky-400 scale-105' : ''
                    }`}
                  >
                    {r}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Playback & Scrubber Controls */}
      <div className="flex flex-wrap items-center gap-3 border-t border-slate-800/80 bg-[#0b1224] px-5 py-3">
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => {
              setIsPlaying(false);
              setStepIdx((p) => (p - 1 + regime.frames.length) % regime.frames.length);
            }}
            className="p-2 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-200 transition"
            title="Step Back"
          >
            <SkipBack className="h-4 w-4" />
          </button>
          <button
            onClick={() => setIsPlaying((p) => !p)}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-xs font-semibold transition shadow-md shadow-blue-900/40"
          >
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {isPlaying ? 'Pause' : 'Execute'}
          </button>
          <button
            onClick={() => {
              setIsPlaying(false);
              setStepIdx((p) => (p + 1) % regime.frames.length);
            }}
            className="p-2 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-200 transition"
            title="Step Forward"
          >
            <SkipForward className="h-4 w-4" />
          </button>
          <button
            onClick={() => {
              setStepIdx(0);
              setIsPlaying(true);
            }}
            className="p-2 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition"
            title="Reset Program"
          >
            <RotateCcw className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 min-w-[200px] flex items-center gap-3">
          <input
            type="range"
            min={0}
            max={regime.frames.length - 1}
            value={stepIdx}
            onChange={(e) => {
              setIsPlaying(false);
              setStepIdx(Number(e.target.value));
            }}
            className="w-full accent-blue-500 cursor-pointer"
          />
          <span className="text-xs font-mono text-slate-400 whitespace-nowrap">
            Step {stepIdx} / {regime.frames.length - 1}
          </span>
        </div>

        <div className="flex items-center gap-1 text-xs">
          {[
            { label: '1×', ms: 420 },
            { label: '2×', ms: 220 },
            { label: '4×', ms: 100 },
          ].map((sp) => (
            <button
              key={sp.label}
              onClick={() => setSpeedMs(sp.ms)}
              className={`px-2 py-1 rounded font-mono border transition ${
                speedMs === sp.ms
                  ? 'bg-blue-500/20 border-blue-500/50 text-blue-300'
                  : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
              }`}
            >
              {sp.label}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
};
