import React from 'react';
import { ArrowRight, Database, FlaskConical, Library, Radio, ShieldCheck } from 'lucide-react';
import { studio } from '../api';
import { ALGO_LABEL, Button, Container, Link, Loadable, PageHeader, Stat, StatusBadge, Table, fmt, navigate, useResource } from '../ui';

const STEPS = [
  { icon: Database, title: 'Bring your data', text: 'Upload any CSV. Pick a yes/no target, or build one from a number column (e.g. late = minutes > 45).', to: 'datasets/new' },
  { icon: FlaskConical, title: 'Compare & train', text: 'Compare algorithms once (cost shown up front), choose one, or run a single training job.', to: 'compare/new' },
  { icon: Library, title: 'Approve', text: 'Every job registers a versioned model package. Approve it before it can serve.', to: 'models' },
  { icon: Radio, title: 'Deploy', text: 'Create an endpoint. Call it with JSON, or score whole CSV batches.', to: 'endpoints/new' },
  { icon: ShieldCheck, title: 'Monitor & retrain', text: 'Upload production batches. Drift + decay + cost decide if retraining is worth it.', to: 'endpoints' },
];

export default function Dashboard() {
  const res = useResource(studio.summary, [], { pollMs: 5000 });
  return (
    <>
      <PageHeader
        title="SmartRetrain Studio"
        description="A self-service platform for training, deploying and monitoring tabular classification models, with retraining that only runs when drift, measured accuracy loss and compute cost justify it."
        actions={
          <>
            <Button onClick={() => navigate('samples')}>Try with sample data</Button>
            <Button variant="primary" onClick={() => navigate('datasets/new')}>Upload a dataset</Button>
          </>
        }
      />

      <Container title="How it works" padded>
        <ol className="grid grid-cols-1 gap-4 md:grid-cols-5">
          {STEPS.map((s, i) => (
            <li key={s.title}>
              <a href={`#/${s.to}`} className="group block h-full rounded-xl border border-[#e9ebed] p-4 hover:border-[#0972d3] hover:bg-[#f2f8fd]">
                <div className="flex items-center gap-2 text-[12px] font-bold text-[#5f6b7a]">
                  <span className="flex h-5 w-5 items-center justify-center rounded-full bg-[#0f1b2d] text-[11px] text-white">{i + 1}</span>
                  STEP
                </div>
                <div className="mt-2 flex items-center gap-2 text-[15px] font-bold text-[#0f141a] group-hover:text-[#0972d3]">
                  <s.icon className="h-4 w-4" /> {s.title}
                </div>
                <p className="mt-1 text-[13px] leading-snug text-[#5f6b7a]">{s.text}</p>
              </a>
            </li>
          ))}
        </ol>
      </Container>

      <Loadable res={res} label="Loading overview">
        {(s) => (
          <>
            <Container title="Resources">
              <div className="grid grid-cols-2 gap-6 md:grid-cols-6">
                <Stat label="Datasets" value={<Link to="datasets">{s.datasets}</Link>} />
                <Stat label="Training jobs" value={<Link to="jobs">{s.training_jobs}</Link>} sub={s.jobs_running ? `${s.jobs_running} running` : 'none running'} />
                <Stat label="Model versions" value={<Link to="models">{s.model_packages}</Link>} sub={`${s.pending_approval} pending approval`} tone={s.pending_approval ? 'warn' : undefined} />
                <Stat label="Endpoints" value={<Link to="endpoints">{s.endpoints}</Link>} sub={`${s.endpoints_in_service} in service`} />
                <Stat label="Batches monitored" value={s.monitoring_runs} />
                <Stat label="Training spend (proxy)" value={fmt.usd(s.total_training_cost_usd)} sub="sum of job runtimes × instance rate" />
              </div>
            </Container>

            <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
              <Container title="Recent training jobs" actions={<Button variant="link" onClick={() => navigate('jobs')}>View all <ArrowRight className="h-3.5 w-3.5" /></Button>} padded={false}>
                <Table
                  items={s.recent_jobs}
                  empty="No training jobs yet."
                  onRowClick={(j) => navigate(`jobs/${j.id}`)}
                  columns={[
                    { header: 'Name', cell: (j) => <Link to={`jobs/${j.id}`}>{j.name}</Link> },
                    { header: 'Status', cell: (j) => <StatusBadge status={j.status} />, nowrap: true },
                    { header: 'Algorithm', cell: (j) => ALGO_LABEL[j.algorithm], nowrap: true },
                    { header: 'Test F1', cell: (j) => fmt.num(j.f1), align: 'right' },
                  ]}
                />
              </Container>
              <Container title="Recent monitoring decisions" description="Policy gate outcome for each production batch" padded={false}>
                <Table
                  items={s.recent_monitoring}
                  empty="No production batches yet. Deploy an endpoint and upload a batch."
                  onRowClick={(m) => navigate(`endpoints/${m.endpoint_id}?tab=monitoring`)}
                  columns={[
                    { header: 'Batch', cell: (m) => `#${m.batch_id} · ${m.filename}` },
                    { header: 'Drift', cell: (m) => <StatusBadge status={m.drift_status} />, nowrap: true },
                    { header: 'ΔF1', cell: (m) => fmt.signed(m.delta_f1, 3), align: 'right' },
                    { header: 'Decision', cell: (m) => <StatusBadge status={m.action} />, nowrap: true },
                  ]}
                />
              </Container>
            </div>
          </>
        )}
      </Loadable>
    </>
  );
}
