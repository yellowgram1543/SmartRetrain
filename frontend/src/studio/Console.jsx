import React, { useEffect, useState } from 'react';
import { BookOpen, ExternalLink, Menu } from 'lucide-react';
import { useRoute } from './ui';
import Dashboard from './pages/Dashboard';
import { DatasetCreate, DatasetDetail, DatasetList } from './pages/Datasets';
import { JobCreate, JobDetail, JobList } from './pages/TrainingJobs';
import { GroupDetail, GroupList, PackageDetail } from './pages/Models';
import { EndpointCreate, EndpointDetail, EndpointList } from './pages/Endpoints';
import SampleData from './pages/SampleData';
import { CompareCreate, CompareDetail, CompareList } from './pages/Comparisons';

const NAV = [
  { section: null, items: [{ to: '', label: 'Dashboard' }, { to: 'samples', label: 'Getting started' }] },
  { section: 'Data', items: [{ to: 'datasets', label: 'Datasets' }] },
  { section: 'Build & train', items: [{ to: 'compare', label: 'Compare algorithms' }, { to: 'jobs', label: 'Training jobs' }] },
  { section: 'Govern', items: [{ to: 'models', label: 'Model registry' }] },
  { section: 'Deploy & monitor', items: [{ to: 'endpoints', label: 'Endpoints' }] },
];

function resolve(parts) {
  const [a, b, c] = parts;
  switch (a) {
    case undefined:
      return <Dashboard />;
    case 'samples':
      return <SampleData />;
    case 'datasets':
      if (b === 'new') return <DatasetCreate />;
      return b ? <DatasetDetail id={b} /> : <DatasetList />;
    case 'compare':
      if (b === 'new') return <CompareCreate />;
      return b ? <CompareDetail id={b} /> : <CompareList />;
    case 'jobs':
      if (b === 'new') return <JobCreate />;
      return b ? <JobDetail id={b} /> : <JobList />;
    case 'models':
      if (b === 'packages' && c) return <PackageDetail id={c} />;
      return b ? <GroupDetail group={decodeURIComponent(b)} /> : <GroupList />;
    case 'endpoints':
      if (b === 'new') return <EndpointCreate />;
      return b ? <EndpointDetail id={b} /> : <EndpointList />;
    default:
      return <Dashboard />;
  }
}

export default function Console() {
  const { parts } = useRoute();
  const [navOpen, setNavOpen] = useState(true);
  const [healthy, setHealthy] = useState(null);
  const active = parts[0] || '';

  useEffect(() => {
    let alive = true;
    const ping = () =>
      fetch('/api/health')
        .then((r) => alive && setHealthy(r.ok))
        .catch(() => alive && setHealthy(false));
    ping();
    const t = setInterval(ping, 15000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  useEffect(() => {
    document.getElementById('studio-main')?.scrollTo(0, 0);
  }, [parts.join('/')]);

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#f4f5f7] font-sans text-[#0f141a] antialiased">
      {/* Top navigation */}
      <header className="flex h-12 shrink-0 items-center justify-between bg-[#0f1b2d] px-4 text-white">
        <div className="flex items-center gap-3">
          <button type="button" onClick={() => setNavOpen((v) => !v)} className="rounded p-1 hover:bg-white/10" aria-label="Toggle navigation">
            <Menu className="h-5 w-5" />
          </button>
          <a href="#/" className="flex items-center gap-2">
            <span className="flex h-6 w-6 items-center justify-center rounded-md bg-gradient-to-tr from-[#1E6FD9] to-[#4FA3FC]">
              <span className="h-2 w-2 rounded-full bg-white" />
            </span>
            <span className="text-[15px] font-bold tracking-tight">SmartRetrain Studio</span>
          </a>
          <span className="hidden rounded bg-white/10 px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-white/80 md:inline">
            Cost-aware MLOps
          </span>
        </div>
        <div className="flex items-center gap-4 text-[13px]">
          <span className="flex items-center gap-1.5 text-white/80">
            <span className={`h-2 w-2 rounded-full ${healthy ? 'bg-[#29ad32]' : healthy === false ? 'bg-[#ff5d64]' : 'bg-white/40'}`} />
            {healthy ? 'API online' : healthy === false ? 'API offline' : 'Connecting'}
          </span>
          <a href="/docs" target="_blank" rel="noreferrer" className="hidden items-center gap-1 text-white/80 hover:text-white md:flex">
            API reference <ExternalLink className="h-3 w-3" />
          </a>
          <a href="#/demo/overview" className="flex items-center gap-1 text-white/80 hover:text-white">
            <BookOpen className="h-3.5 w-3.5" /> Guided demo
          </a>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {navOpen && (
          <aside className="w-60 shrink-0 overflow-y-auto border-r border-[#d1d5db] bg-white py-4">
            {NAV.map((group, gi) => (
              <div key={gi} className={gi ? 'mt-4 border-t border-[#e9ebed] pt-4' : ''}>
                {group.section && (
                  <div className="px-6 pb-1 text-[12px] font-bold uppercase tracking-wide text-[#5f6b7a]">{group.section}</div>
                )}
                {group.items.map((it) => {
                  const on = active === it.to;
                  return (
                    <a
                      key={it.to}
                      href={`#/${it.to}`}
                      className={`block border-l-4 py-1.5 pl-5 pr-4 text-[14px] ${
                        on ? 'border-[#0972d3] font-bold text-[#0972d3]' : 'border-transparent text-[#414d5c] hover:text-[#0972d3]'
                      }`}
                    >
                      {it.label}
                    </a>
                  );
                })}
              </div>
            ))}
            <div className="mt-4 border-t border-[#e9ebed] px-6 pt-4 text-[12.5px] leading-relaxed text-[#5f6b7a]">
              Bring a CSV, train, approve, deploy, then upload production batches. Drift, decay and the cost-aware
              policy gate decide when retraining is worth paying for.
            </div>
          </aside>
        )}
        <main id="studio-main" className="min-w-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-[1280px] px-8 py-6">{resolve(parts)}</div>
        </main>
      </div>
    </div>
  );
}
