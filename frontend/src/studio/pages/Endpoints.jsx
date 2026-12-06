import React, { useEffect, useMemo, useState } from 'react';
import { Download, FileUp, History, Play, RefreshCw, RotateCcw, Trash2 } from 'lucide-react';
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import { studio } from '../api';
import {
  ALGO_LABEL, Alert, Button, Container, Field, Input, KeyValue, Link, Loadable, Modal, Mono, PageHeader, Select, Stat,
  StatusBadge, Table, Tabs, Toggle, fmt, navigate, useResource, useRoute,
} from '../ui';

/* ---------------------------------------------------------------- list */
export function EndpointList() {
  const res = useResource(studio.endpoints, [], { pollMs: 4000 });
  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Endpoints' }]}
        title="Endpoints"
        description="A deployed model you can call in real time, and the place production data comes back in for monitoring and automatic retraining."
        actions={<Button variant="primary" onClick={() => navigate('endpoints/new')}>Create endpoint</Button>}
      />
      <Container title="Endpoints" counter={res.data?.length} padded={false}>
        <Loadable res={res}>
          {(items) => (
            <Table
              items={items}
              empty={<>No endpoints. Approve a model version, then <Link to="endpoints/new">create an endpoint</Link>.</>}
              onRowClick={(e) => navigate(`endpoints/${e.id}`)}
              columns={[
                { header: 'Name', cell: (e) => <Link to={`endpoints/${e.id}`}>{e.name}</Link> },
                { header: 'Status', cell: (e) => <StatusBadge status={e.status} />, nowrap: true },
                { header: 'Model', cell: (e) => `${e.group} v${e.current_version}` },
                { header: 'Instance', cell: (e) => <Mono>{e.instance_type}</Mono>, nowrap: true },
                { header: 'Predictions served', cell: (e) => fmt.int(e.invocations), align: 'right' },
                { header: 'Batches', cell: (e) => e.batch_count, align: 'right' },
                { header: 'Last decision', cell: (e) => (e.last_batch ? <StatusBadge status={e.last_batch.action} /> : '—'), nowrap: true },
                { header: 'Retraining', cell: (e) => (e.retraining_job_id ? <StatusBadge status="InProgress" /> : '—'), nowrap: true },
              ]}
            />
          )}
        </Loadable>
      </Container>
    </>
  );
}

/* ---------------------------------------------------------- monitoring form */
const MON_FIELDS = [
  ['decay_threshold', 'F1 decay threshold', 'Batch is "degraded" when baseline F1 − batch F1 reaches this'],
  ['stable_psi_threshold', 'Stable PSI below', 'Max feature PSI under this is stable'],
  ['drift_psi_threshold', 'Drift PSI at or above', 'Max feature PSI at or above this is material drift'],
  ['min_consecutive_degraded', 'Persistence (batches)', 'Degraded batches in a row before retraining is approved'],
  ['cooldown_batches', 'Cooldown (batches)', 'Minimum batches between two retrains'],
  ['min_labeled_samples', 'Minimum new labels', 'Labelled rows needed since the last training'],
  ['max_retrain_cost_usd', 'Cost cap (USD) - optional', 'Skip retraining if the estimated cost is above this'],
  ['min_f1_improvement', 'Quality gate: min ΔF1', 'Candidate must beat the champion by at least this'],
  ['min_recall_floor', 'Quality gate: recall floor', 'Candidate recall must be at least this'],
];

function MonitoringForm({ value, onChange }) {
  return (
    <>
      <Toggle
        checked={value.auto_retrain}
        onChange={(v) => onChange({ ...value, auto_retrain: v })}
        label="Automatic retraining"
        description="When the policy gate approves, start a retraining job and promote the result only if it passes the quality gate."
      />
      <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-3">
        {MON_FIELDS.map(([k, label, desc]) => (
          <Field key={k} label={label} description={desc}>
            <Input
              type="number"
              step="any"
              value={value[k] ?? ''}
              placeholder={k === 'max_retrain_cost_usd' ? 'No cap' : ''}
              onChange={(e) => onChange({ ...value, [k]: e.target.value === '' ? (k === 'max_retrain_cost_usd' ? null : '') : e.target.value })}
            />
          </Field>
        ))}
      </div>
    </>
  );
}

/* --------------------------------------------------------------- create */
export function EndpointCreate() {
  const { query } = useRoute();
  const pkgs = useResource(() => studio.packages(), []);
  const options = useResource(studio.options, []);
  const [form, setForm] = useState({ name: '', model_package_id: query.get('package') || '', instance_type: 'ml.m5.large' });
  const [mon, setMon] = useState(null);
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);
  const approved = (pkgs.data || []).filter((p) => p.approval_status === 'Approved');

  useEffect(() => {
    if (options.data && !mon) setMon(options.data.monitoring_defaults);
  }, [options.data, mon]);
  useEffect(() => {
    if (!form.model_package_id && approved.length) setForm((f) => ({ ...f, model_package_id: approved[0].id }));
    const p = approved.find((x) => x.id === form.model_package_id);
    if (p && !form.name) setForm((f) => ({ ...f, name: `${p.group}-prod`.slice(0, 60) }));
  }, [approved, form.model_package_id, form.name]);

  const submit = async () => {
    setSaving(true);
    setError(null);
    try {
      const monitoring = Object.fromEntries(Object.entries(mon).filter(([, v]) => v !== ''));
      const ep = await studio.createEndpoint({ ...form, monitoring });
      navigate(`endpoints/${ep.id}`);
    } catch (e) {
      setError(e.message);
      setSaving(false);
    }
  };

  return (
    <>
      <PageHeader crumbs={[{ label: 'Studio', to: '' }, { label: 'Endpoints', to: 'endpoints' }, { label: 'Create endpoint' }]} title="Create endpoint" />
      {error && <Alert type="error" title="Could not create endpoint" onDismiss={() => setError(null)}>{error}</Alert>}
      <Loadable res={pkgs}>
        {() =>
          approved.length === 0 ? (
            <Alert type="info" title="No approved model versions">
              Endpoints can only serve approved versions. Open the <Link to="models">Model registry</Link>, review a version and approve it.
            </Alert>
          ) : (
            <>
              <Container title="Endpoint settings">
                <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
                  <Field label="Endpoint name">
                    <Input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
                  </Field>
                  <Field label="Model version" description="Approved versions only">
                    <Select
                      value={form.model_package_id}
                      onChange={(e) => setForm({ ...form, model_package_id: e.target.value })}
                      options={approved.map((p) => ({ value: p.id, label: `${p.group} v${p.version} - F1 ${fmt.num(p.f1, 3)}` }))}
                    />
                  </Field>
                  <Field label="Instance type">
                    <Select
                      value={form.instance_type}
                      onChange={(e) => setForm({ ...form, instance_type: e.target.value })}
                      options={Object.entries(options.data?.instance_types || {}).map(([k, v]) => ({ value: k, label: `${k} - $${v.hourly_usd}/hr` }))}
                    />
                  </Field>
                </div>
              </Container>
              <Container title="Monitoring & retraining policy" description="Defaults are the thresholds validated in the SmartRetrain study.">
                {mon && <MonitoringForm value={mon} onChange={setMon} />}
              </Container>
              <div className="flex justify-end gap-2">
                <Button variant="link" onClick={() => navigate('endpoints')}>Cancel</Button>
                <Button variant="primary" loading={saving} disabled={!form.name || !form.model_package_id} onClick={submit}>Create endpoint</Button>
              </div>
            </>
          )
        }
      </Loadable>
    </>
  );
}

/* --------------------------------------------------------------- detail */
export function EndpointDetail({ id }) {
  const { query } = useRoute();
  const qTab = query.get('tab') || 'overview';
  const [tab, setTab] = useState(qTab);
  useEffect(() => setTab(qTab), [qTab, id]);
  // Poll so batches uploaded from elsewhere (API, another tab, automation) show up without a reload.
  const ep = useResource(() => studio.endpoint(id), [id], { pollMs: 3000 });
  const mon = useResource(() => studio.monitoring(id), [id], { pollMs: 5000 });
  const [error, setError] = useState(null);
  const [acting, setActing] = useState(null);
  const [showRetrain, setShowRetrain] = useState(false);
  const retraining = ep.data?.retraining_job_id;

  // Refresh monitoring history when a retraining job finishes (gate outcome is written back).
  const [wasRetraining, setWasRetraining] = useState(false);
  useEffect(() => {
    if (retraining) setWasRetraining(true);
    else if (wasRetraining) {
      setWasRetraining(false);
      mon.reload();
    }
  }, [retraining]); // eslint-disable-line react-hooks/exhaustive-deps

  const act = async (name, fn) => {
    setActing(name);
    setError(null);
    try {
      await fn();
      await ep.reload();
      await mon.reload();
    } catch (e) {
      setError(e.message);
    } finally {
      setActing(null);
    }
  };

  return (
    <Loadable res={ep} label="Loading endpoint">
      {(e) => (
        <>
          <PageHeader
            crumbs={[{ label: 'Studio', to: '' }, { label: 'Endpoints', to: 'endpoints' }, { label: e.name }]}
            title={e.name}
            info={<StatusBadge status={e.status} />}
            actions={
              <>
                <Button
                  variant="danger"
                  icon={Trash2}
                  onClick={() => window.confirm(`Delete endpoint ${e.name}?`) && act('delete', async () => { await studio.deleteEndpoint(id); navigate('endpoints'); })}
                >
                  Delete
                </Button>
                <Button icon={RotateCcw} loading={acting === 'rollback'} disabled={e.deployments.length < 2} onClick={() => act('rollback', () => studio.rollback(id))}>
                  Roll back
                </Button>
                <Button variant="primary" icon={RefreshCw} disabled={Boolean(retraining) || e.status !== 'InService'} onClick={() => setShowRetrain(true)}>
                  Retrain…
                </Button>
              </>
            }
          />
          {error && <Alert type="error" onDismiss={() => setError(null)}>{error}</Alert>}
          {showRetrain && (
            <RetrainDialog
              e={e}
              onClose={() => setShowRetrain(false)}
              onStarted={async () => {
                setShowRetrain(false);
                await ep.reload();
              }}
            />
          )}
          {retraining && (
            <Alert type="info" title="Retraining in progress">
              Training a candidate on the original data plus labelled production batches. The quality gate will compare it with the serving model on the newest labelled data.{' '}
              <Link to={`jobs/${retraining}`}>Follow the training job</Link>
            </Alert>
          )}
          <Tabs
            active={tab}
            onChange={setTab}
            tabs={[
              { id: 'overview', label: 'Overview' },
              { id: 'test', label: 'Test inference' },
              { id: 'monitoring', label: 'Monitoring', count: mon.data?.length },
              { id: 'deployments', label: 'Deployment history', count: e.deployments.length },
              { id: 'settings', label: 'Retraining policy' },
            ]}
          />
          {tab === 'overview' && <Overview e={e} history={mon.data || []} />}
          {tab === 'test' && <TestInference e={e} />}
          {tab === 'monitoring' && <Monitoring e={e} res={mon} onUploaded={() => { ep.reload(); mon.reload(); }} />}
          {tab === 'deployments' && <Deployments e={e} onChanged={() => ep.reload()} />}
          {tab === 'settings' && <Settings e={e} onSaved={() => ep.reload()} />}
        </>
      )}
    </Loadable>
  );
}

function RetrainDialog({ e, onClose, onStarted }) {
  const [algorithm, setAlgorithm] = useState('');
  const plan = useResource(() => studio.retrainPreview(e.id, algorithm || undefined), [e.id, algorithm]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const p = plan.data;

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      await studio.retrain(e.id, p.algorithm_changed ? p.algorithm : null);
      await onStarted();
    } catch (err) {
      setError(err.message);
      setBusy(false);
    }
  };

  return (
    <Modal
      title={`Retrain ${e.name}`}
      onClose={onClose}
      wide
      footer={
        <>
          <Button variant="link" onClick={onClose}>Cancel</Button>
          <Button variant="primary" icon={RefreshCw} loading={busy} disabled={!p || p.blockers.length > 0} onClick={start}>
            Start retraining{p ? ` (~${fmt.usd(p.estimate.estimated_cost_usd)})` : ''}
          </Button>
        </>
      }
    >
      {error && <Alert type="error">{error}</Alert>}
      <Loadable res={plan} label="Working out the plan">
        {(q) => (
          <>
            {q.blockers.map((b) => <Alert key={b} type="warning">{b}</Alert>)}
            {q.blockers.length === 0 && (
              q.policy_recommends ? (
                <Alert type="info" title="The policy gate recommends retraining">The last batch was approved for retraining (sustained accuracy loss).</Alert>
              ) : (
                <Alert type="warning" title={`The policy gate does not currently recommend retraining (last decision: ${q.last_decision})`}>
                  You can still retrain after reviewing the analytics. The quality gate will protect production either way: the new version replaces v{q.champion_version} only if it is clearly better.
                </Alert>
              )
            )}
            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <Field label="Algorithm" description={`Current model v${q.champion_version} uses ${ALGO_LABEL[q.champion_algorithm]}`}>
                <Select
                  value={algorithm || q.champion_algorithm}
                  onChange={(ev) => setAlgorithm(ev.target.value === q.champion_algorithm ? '' : ev.target.value)}
                  options={Object.entries(ALGO_LABEL).map(([k, v]) => ({ value: k, label: `${v}${k === q.champion_algorithm ? ' (same as now - recommended)' : ''}` }))}
                />
              </Field>
              <div className="pt-1">
                {q.algorithm_changed ? (
                  <Alert type="warning">Switching algorithm makes the comparison less like-for-like and uses default settings. Usually keep the algorithm you chose in the comparison.</Alert>
                ) : (
                  <p className="pt-6 text-[13px] text-[#5f6b7a]">Same algorithm and settings: only the data changes, so the quality gate compares like with like.</p>
                )}
              </div>
            </div>
            <div className="mt-5 rounded-xl border border-[#d1d5db] p-4">
              <div className="mb-3 text-[14px] font-bold">What will happen</div>
              <ol className="list-decimal space-y-1.5 pl-5 text-[14px] text-[#0f141a]">
                <li>Train <b>{ALGO_LABEL[q.algorithm]}</b> on <b>{fmt.int(q.train_rows)}</b> rows: the original dataset ({fmt.int(q.base_rows)}) + {q.labelled_batches} labelled production batch(es) ({fmt.int(q.new_labelled_rows)} rows), minus the hold-out.</li>
                <li>Hold out the newest <b>{fmt.int(q.holdout_rows)}</b> rows{q.holdout_batch ? ` (end of batch #${q.holdout_batch})` : ''}, which the new model never sees.</li>
                <li>On those rows, compare it with v{q.champion_version}: promote only if F1 improves by ≥ {q.quality_gate.min_f1_improvement} and recall ≥ {q.quality_gate.min_recall_floor}. Otherwise v{q.champion_version} keeps serving.</li>
              </ol>
            </div>
            <div className="mt-5 grid grid-cols-3 gap-6">
              <Stat label="Estimated training time" value={fmt.secs(q.estimate.estimated_seconds)} />
              <Stat label="Estimated cost" value={fmt.usd(q.estimate.estimated_cost_usd)} sub={`${q.instance_type} at $${q.estimate.hourly_usd}/hr`} />
              <Stat label="Estimate basis" value={<span className="text-[14px]">{q.estimate.basis}</span>} />
            </div>
          </>
        )}
      </Loadable>
    </Modal>
  );
}

function Overview({ e, history }) {
  const pkg = e.current_package;
  const last = history[history.length - 1];
  const ps = e.policy_state;
  return (
    <>
      <Container title="Endpoint summary">
        <div className="mb-5 grid grid-cols-2 gap-6 md:grid-cols-4">
          <Stat label="Serving model" value={<Link to={`models/packages/${pkg.id}`}>v{e.current_version}</Link>} sub={`${pkg.group} · F1 ${fmt.num(pkg.f1, 3)}`} />
          <Stat label="Predictions served" value={fmt.int(e.invocations)} sub={e.last_invoked_at ? `last ${fmt.ago(e.last_invoked_at)}` : 'none yet'} />
          <Stat label="Avg real-time latency" value={e.avg_latency_ms ? `${e.avg_latency_ms.toFixed(1)} ms` : '—'} sub={`${fmt.int(e.realtime_requests || 0)} real-time requests · ${e.invocation_errors} errors`} />
          <Stat
            label="Last batch decision"
            value={last ? <StatusBadge status={last.decision.action} /> : '—'}
            sub={last ? `batch #${last.batch_id} · ${last.decision.rule_key}` : 'upload a batch on the Monitoring tab'}
          />
        </div>
        <KeyValue
          cols={4}
          items={[
            ['Endpoint ID', <Mono>{e.id}</Mono>],
            ['Instance type', <Mono>{e.instance_type}</Mono>],
            ['Created', fmt.date(e.created_at)],
            ['Automatic retraining', e.monitoring.auto_retrain ? 'On' : 'Off'],
            ['Model target', <span><Mono>{pkg.target}</Mono> = <Mono>{pkg.positive_class}</Mono></span>],
            ['Decision threshold', fmt.num(pkg.threshold, 3)],
            ['Invocation URL', <Mono>POST /api/v2/endpoints/{e.id}/invocations</Mono>],
          ]}
        />
      </Container>
      <Container title="Policy gate state" description="Carried from batch to batch: the memory that stops one noisy batch from triggering a retrain.">
        <KeyValue
          cols={4}
          items={[
            ['Consecutive degraded batches', ps.consecutive_degraded_batches],
            ['Batches since last retrain', ps.batches_since_last_retrain ?? 'never retrained'],
            ['New labelled rows since training', fmt.int(ps.cumulative_new_labeled_samples)],
            ['Last retrain at batch', ps.last_retrain_batch_id ?? '—'],
          ]}
        />
      </Container>
    </>
  );
}

function TestInference({ e }) {
  const features = e.current_package.feature_types;
  const [record, setRecord] = useState(() => ({ ...e.example_instance }));
  const [raw, setRaw] = useState(false);
  const [json, setJson] = useState(() => JSON.stringify({ instances: [e.example_instance] }, null, 2));
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const invoke = async () => {
    setBusy(true);
    setError(null);
    try {
      let instances;
      if (raw) instances = JSON.parse(json).instances;
      else instances = [Object.fromEntries(Object.entries(record).map(([k, v]) => [k, features[k] === 'numeric' && v !== '' && v !== null ? Number(v) : v === '' ? null : v]))];
      setResult(await studio.invoke(e.id, instances));
    } catch (err) {
      setError(err.message);
      setResult(null);
    } finally {
      setBusy(false);
    }
  };

  const curl = `curl -X POST http://localhost:8000/api/v2/endpoints/${e.id}/invocations \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify({ instances: [e.example_instance] })}'`;

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
      <Container
        title="Request"
        description="Send one or more records; get a label and a score back."
        actions={<Toggle checked={raw} onChange={setRaw} label="JSON" />}
      >
        {raw ? (
          <textarea value={json} onChange={(ev) => setJson(ev.target.value)} rows={14} className="w-full rounded-lg border-2 border-[#8c8c94] p-3 font-mono text-[12.5px] outline-none focus:border-[#0972d3]" />
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {Object.entries(features).map(([k, kind]) => (
              <Field key={k} label={k} description={kind}>
                <Input type={kind === 'numeric' ? 'number' : 'text'} step="any" value={record[k] ?? ''} onChange={(ev) => setRecord({ ...record, [k]: ev.target.value })} />
              </Field>
            ))}
          </div>
        )}
        <div className="mt-4 flex justify-end">
          <Button variant="primary" icon={Play} loading={busy} disabled={e.status !== 'InService'} onClick={invoke}>Send request</Button>
        </div>
      </Container>
      <div>
        <Container title="Response">
          {error && <Alert type="error">{error}</Alert>}
          {!result && !error && <p className="text-[14px] text-[#5f6b7a]">Send a request to see the prediction.</p>}
          {result && (
            <>
              <div className="mb-3 space-y-2">
                {result.predictions.map((p, i) => (
                  <div key={i} className={`flex items-center justify-between rounded-xl border-2 px-4 py-3 ${p.is_positive ? 'border-[#d91515] bg-[#fff7f7]' : 'border-[#037f0c] bg-[#f2fcf3]'}`}>
                    <div>
                      <div className="text-[12px] font-bold uppercase text-[#5f6b7a]">Predicted {e.current_package.target}</div>
                      <div className="text-[22px] font-bold">{p.predicted_label}</div>
                    </div>
                    <div className="text-right">
                      <div className="text-[12px] font-bold uppercase text-[#5f6b7a]">Score</div>
                      <div className="text-[22px] font-light">{p.score.toFixed(3)}</div>
                      <div className="text-[12px] text-[#5f6b7a]">threshold {result.threshold}</div>
                    </div>
                  </div>
                ))}
              </div>
              <div className="text-[13px] text-[#5f6b7a]">Model v{result.model_version} · {result.latency_ms} ms</div>
            </>
          )}
        </Container>
        <Container title="Call it from code">
          <pre className="overflow-x-auto rounded-lg bg-[#0f1b2d] p-3 font-mono text-[12px] text-[#d1e4ff]">{curl}</pre>
        </Container>
      </div>
    </div>
  );
}

const DECISION_TEXT = {
  SKIP: 'Skip: no retraining needed or justified',
  WAIT: 'Wait: watch, gather labels or respect cooldown',
  APPROVE_RETRAINING: 'Retraining approved',
};

function Monitoring({ e, res, onUploaded }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(null);
  const history = useMemo(() => res.data || [], [res.data]);
  const current = history.find((h) => h.batch_id === selected) || history[history.length - 1];

  const upload = async (file) => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const rec = await studio.uploadBatch(e.id, file);
      setSelected(rec.batch_id);
      onUploaded();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const chart = history.map((h) => ({
    batch: `#${h.batch_id}`,
    f1: h.performance.f1,
    baseline: h.performance.baseline_f1,
    psi: h.drift.max_psi,
    version: h.model_version,
  }));
  const decayLine = history.length ? history[history.length - 1].performance.baseline_f1 - e.monitoring.decay_threshold : null;

  return (
    <>
      <Container title="Upload a production batch" description="A CSV with the model's feature columns. Include the target column when outcomes are known: that is what lets Studio measure accuracy and retrain.">
        {error && <Alert type="error" onDismiss={() => setError(null)}>{error}</Alert>}
        <label className={`flex cursor-pointer items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-5 ${busy ? 'border-[#0972d3] bg-[#f2f8fd]' : 'border-[#8c8c94] bg-[#fafafa] hover:border-[#0972d3] hover:bg-[#f2f8fd]'}`}>
          <FileUp className="h-5 w-5 text-[#5f6b7a]" />
          <span className="text-[14px] font-bold">{busy ? 'Scoring batch, checking drift and running the policy gate…' : 'Choose batch CSV'}</span>
          <input type="file" accept=".csv,text/csv" className="hidden" disabled={busy || e.status !== 'InService'} onChange={(ev) => { upload(ev.target.files?.[0]); ev.target.value = ''; }} />
        </label>
        <p className="mt-2 text-[13px] text-[#5f6b7a]">Trying it out? Upload the sample batch files <Link to="samples">from Getting started</Link> in order.</p>
      </Container>

      {history.length > 0 && (
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <Container title="Model quality per batch" description={`F1 on labelled rows. Below the dashed line the batch counts as degraded (baseline − ${e.monitoring.decay_threshold}).`}>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chart} margin={{ top: 5, right: 20, left: -10, bottom: 0 }}>
                  <CartesianGrid stroke="#e9ebed" />
                  <XAxis dataKey="batch" tick={{ fontSize: 12 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                  <Tooltip formatter={(v) => (v === null ? 'no labels' : Number(v).toFixed(4))} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {decayLine !== null && <ReferenceLine y={decayLine} stroke="#d91515" strokeDasharray="4 4" />}
                  <Line type="monotone" dataKey="baseline" name="Serving model baseline F1" stroke="#8c8c94" strokeDasharray="3 3" dot={false} />
                  <Line type="monotone" dataKey="f1" name="Batch F1" stroke="#0972d3" strokeWidth={2.5} connectNulls={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Container>
          <Container title="Feature drift per batch" description={`Highest PSI across features. Stable < ${e.monitoring.stable_psi_threshold}, drift ≥ ${e.monitoring.drift_psi_threshold}.`}>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chart} margin={{ top: 5, right: 20, left: -10, bottom: 0 }}>
                  <CartesianGrid stroke="#e9ebed" vertical={false} />
                  <XAxis dataKey="batch" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip formatter={(v) => Number(v).toFixed(4)} />
                  <ReferenceLine y={e.monitoring.stable_psi_threshold} stroke="#8d6605" strokeDasharray="4 4" />
                  <ReferenceLine y={e.monitoring.drift_psi_threshold} stroke="#d91515" strokeDasharray="4 4" />
                  <Bar dataKey="psi" name="Max PSI" fill="#5f6b7a" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Container>
        </div>
      )}

      <Container title="Batch history" counter={history.length} padded={false}>
        <Loadable res={res}>
          {() => (
            <Table
              items={[...history].reverse()}
              empty="No batches yet."
              onRowClick={(h) => setSelected(h.batch_id)}
              columns={[
                { header: 'Batch', cell: (h) => <span className={current?.id === h.id ? 'font-bold text-[#0972d3]' : ''}>#{h.batch_id} · {h.filename}</span> },
                { header: 'Model', cell: (h) => `v${h.model_version}`, align: 'right' },
                { header: 'Rows / labelled', cell: (h) => `${fmt.int(h.rows)} / ${fmt.int(h.labeled_rows)}`, align: 'right', nowrap: true },
                { header: 'Max PSI', cell: (h) => fmt.num(h.drift.max_psi, 3), align: 'right' },
                { header: 'Drift', cell: (h) => <StatusBadge status={h.drift.status} />, nowrap: true },
                { header: 'F1', cell: (h) => fmt.num(h.performance.f1, 3), align: 'right' },
                { header: 'Decay', cell: (h) => fmt.signed(h.performance.delta_f1, 3), align: 'right' },
                { header: 'Decision', cell: (h) => <StatusBadge status={h.decision.action} />, nowrap: true },
                { header: 'Outcome', cell: (h) => <OutcomeCell h={h} /> },
              ]}
            />
          )}
        </Loadable>
      </Container>

      {current && <BatchDetail e={e} h={current} />}
    </>
  );
}

function OutcomeCell({ h }) {
  const a = h.action;
  if (a.type === 'retraining_started') {
    const g = a.quality_gate;
    if (!g) return <StatusBadge status="InProgress" />;
    return <StatusBadge status={g.is_promoted ? 'PROMOTED' : g.decision === 'FAILED' || g.decision === 'ERROR' ? 'Failed' : 'REJECTED'} />;
  }
  if (a.type === 'approved_manual') return <span className="text-[13px] text-[#8d6605]">Awaiting manual retrain</span>;
  return <span className="text-[13px] text-[#5f6b7a]">Kept v{h.model_version}</span>;
}

function BatchDetail({ e, h }) {
  const [feature, setFeature] = useState(null);
  const f = h.drift.features.find((x) => x.feature === feature) || h.drift.features[0];
  const dist = f?.expected
    ? f.expected.map((v, i) => ({ bin: f.bins?.[i] ?? `${i + 1}`, reference: v, batch: f.actual?.[i] }))
    : [];
  const gate = h.action.quality_gate;
  const cost = h.retrain_cost_estimate;
  const ca = h.decision.cost_analysis;

  return (
    <>
      <Container
        title={`Batch #${h.batch_id} · ${h.filename}`}
        description={`Scored by v${h.model_version} on ${fmt.date(h.created_at)} in ${h.inference_ms} ms`}
        actions={
          <a href={studio.predictionsUrl(e.id, h.batch_id)} download className="inline-flex items-center gap-1 text-[14px] font-semibold text-[#0b63ce] hover:underline">
            <Download className="h-4 w-4" /> Download predictions
          </a>
        }
      >
        <div className={`mb-4 rounded-xl border-l-4 px-4 py-3 ${h.decision.action === 'APPROVE_RETRAINING' ? 'border-[#0972d3] bg-[#f2f8fd]' : h.decision.action === 'WAIT' ? 'border-[#8d6605] bg-[#fffce9]' : 'border-[#5f6b7a] bg-[#fafafa]'}`}>
          <div className="text-[12px] font-bold uppercase tracking-wide text-[#5f6b7a]">Policy gate · {h.decision.rule_key}</div>
          <div className="mt-0.5 text-[16px] font-bold">{DECISION_TEXT[h.decision.action]}</div>
          <div className="mt-1 text-[14px] text-[#414d5c]">{h.decision.reason}</div>
          <div className="mt-2 text-[14px] font-semibold text-[#0f141a]">→ {h.action.summary}</div>
        </div>
        <KeyValue
          cols={4}
          items={[
            ['Predicted positive rate', fmt.pct(h.predicted_positive_rate)],
            ['Batch F1 / baseline', h.performance.f1 === null ? 'no labels' : `${fmt.num(h.performance.f1, 3)} / ${fmt.num(h.performance.baseline_f1, 3)}`],
            ['Precision / recall', h.performance.f1 === null ? '—' : `${fmt.num(h.performance.precision, 3)} / ${fmt.num(h.performance.recall, 3)}`],
            ['Label coverage', fmt.pct(h.performance.label_coverage)],
            ['Max PSI', `${fmt.num(h.drift.max_psi, 4)} (${h.drift.monitored_features} features)`],
            ['Estimated retrain cost', cost?.formatted_cost || fmt.usd(cost?.estimated_cost_usd)],
            ['Consecutive degraded (after)', h.policy_state_after.consecutive_degraded_batches],
            ['Labels since training (after)', fmt.int(h.policy_state_after.cumulative_new_labeled_samples)],
            ca && ['Retrain cooldown', ca.cooldown_active ? `active, ${ca.cooldown_remaining_batches} batch(es) left` : 'not active'],
          ]}
        />
      </Container>

      {gate && gate.champion_metrics && (
        <Container title="Quality gate: champion vs. candidate" description={`Both scored on the newest ${fmt.int(gate.validation_rows)} labelled rows that the candidate never trained on`} padded={false}>
          <Table
            rowKey={(r) => r[0]}
            items={[['F1', 'f1'], ['Precision', 'precision'], ['Recall', 'recall']]}
            columns={[
              { header: 'Metric', cell: (r) => <b>{r[0]}</b> },
              { header: `Champion v${gate.champion_version}`, cell: (r) => fmt.num(gate.champion_metrics[r[1]]), align: 'right' },
              { header: `Candidate v${gate.candidate_version}`, cell: (r) => fmt.num(gate.candidate_metrics[r[1]]), align: 'right' },
              { header: 'Change', cell: (r) => fmt.signed(gate.candidate_metrics[r[1]] - gate.champion_metrics[r[1]]), align: 'right' },
            ]}
          />
          <div className="border-t border-[#e9ebed] px-5 py-3 text-[14px]">
            <StatusBadge status={gate.is_promoted ? 'PROMOTED' : 'REJECTED'} /> <span className="ml-2 text-[#414d5c]">{gate.reason}</span>
          </div>
        </Container>
      )}

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        <Container title="Drift by feature" description="Click a feature to compare distributions" padded={false}>
          <Table
            dense
            rowKey={(r) => r.feature}
            items={h.drift.features}
            onRowClick={(r) => setFeature(r.feature)}
            columns={[
              { header: 'Feature', cell: (r) => <span className={f?.feature === r.feature ? 'font-bold text-[#0972d3]' : 'font-semibold'}>{r.feature}</span> },
              { header: 'Type', cell: (r) => r.kind },
              { header: 'PSI', cell: (r) => fmt.num(r.psi, 4), align: 'right' },
              { header: 'KS D', cell: (r) => fmt.num(r.ks_statistic, 3), align: 'right' },
              { header: 'Status', cell: (r) => <StatusBadge status={r.status} />, nowrap: true },
            ]}
          />
        </Container>
        <Container title={f ? `${f.feature}: reference vs. batch` : 'Distribution'} description={f?.message}>
          {dist.length ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={dist} margin={{ top: 5, right: 10, left: -15, bottom: 30 }}>
                  <CartesianGrid stroke="#e9ebed" vertical={false} />
                  <XAxis dataKey="bin" tick={{ fontSize: 10 }} angle={-30} textAnchor="end" interval={0} />
                  <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                  <Tooltip formatter={(v) => `${(v * 100).toFixed(1)}%`} />
                  <Legend wrapperStyle={{ fontSize: 12 }} verticalAlign="top" />
                  <Bar dataKey="reference" name="Training reference" fill="#b6c2d1" />
                  <Bar dataKey="batch" name="This batch" fill="#0972d3" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-[14px] text-[#5f6b7a]">No distribution available for this feature.</p>
          )}
        </Container>
      </div>
    </>
  );
}

function Deployments({ e, onChanged }) {
  const pkgs = useResource(() => studio.packages(e.group), [e.group]);
  const [target, setTarget] = useState('');
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const approved = (pkgs.data || []).filter((p) => p.approval_status === 'Approved' && p.id !== e.current_package_id);

  const deploy = async () => {
    setBusy(true);
    setError(null);
    try {
      await studio.deploy(e.id, target || approved[0].id);
      onChanged();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      {error && <Alert type="error" onDismiss={() => setError(null)}>{error}</Alert>}
      <Container title="Deploy another approved version" description="Switch traffic to any approved version in this model group.">
        {approved.length ? (
          <div className="flex flex-wrap items-end gap-3">
            <div className="min-w-[280px]">
              <Field label="Version">
                <Select value={target || approved[0].id} onChange={(ev) => setTarget(ev.target.value)} options={approved.map((p) => ({ value: p.id, label: `v${p.version} - F1 ${fmt.num(p.f1, 3)} - ${p.lineage.trigger}` }))} />
              </Field>
            </div>
            <Button variant="primary" loading={busy} onClick={deploy}>Deploy</Button>
          </div>
        ) : (
          <p className="text-[14px] text-[#5f6b7a]">No other approved versions in <Link to={`models/${encodeURIComponent(e.group)}`}>{e.group}</Link>.</p>
        )}
      </Container>
      <Container title="Deployment history" padded={false}>
        <Table
          rowKey={(d, i) => i}
          items={[...e.deployments].reverse()}
          columns={[
            { header: 'When', cell: (d) => fmt.date(d.at), nowrap: true },
            { header: 'Version', cell: (d) => <Link to={`models/packages/${d.package_id}`}>v{d.version}</Link> },
            { header: 'Reason', cell: (d) => d.reason },
            { header: 'By', cell: (d) => <span className="inline-flex items-center gap-1">{d.by === 'quality-gate' ? <History className="h-3.5 w-3.5" /> : null}{d.by}</span> },
            { header: '', cell: (d) => (d.package_id === e.current_package_id ? <StatusBadge status="InService" /> : null) },
          ]}
        />
      </Container>
    </>
  );
}

function Settings({ e, onSaved }) {
  const [value, setValue] = useState(e.monitoring);
  const [state, setState] = useState(null);
  const save = async () => {
    setState('saving');
    try {
      const clean = Object.fromEntries(Object.entries(value).filter(([, v]) => v !== ''));
      await studio.updateMonitoring(e.id, clean);
      setState('saved');
      onSaved();
    } catch (err) {
      setState(err.message);
    }
  };
  return (
    <Container title="Monitoring & retraining policy" description="Applies to the next uploaded batch.">
      {state === 'saved' && <Alert type="success" onDismiss={() => setState(null)}>Policy saved.</Alert>}
      {state && !['saved', 'saving'].includes(state) && <Alert type="error" onDismiss={() => setState(null)}>{state}</Alert>}
      <MonitoringForm value={value} onChange={setValue} />
      <div className="mt-5 flex justify-end">
        <Button variant="primary" loading={state === 'saving'} onClick={save}>Save changes</Button>
      </div>
    </Container>
  );
}
