import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { studio } from '../api';
import {
  ALGO_LABEL, Alert, Button, Container, Field, Input, KeyValue, Link, Loadable, Mono, PageHeader, Select,
  StatusBadge, Table, Tabs, Toggle, fmt, navigate, useResource, useRoute,
} from '../ui';

const ACTIVE = (j) => j.status === 'Pending' || j.status === 'InProgress';

export function JobList() {
  const res = useResource(studio.jobs, [], { pollMs: 3000 });
  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Training jobs' }]}
        title="Training jobs"
        description="Each job trains one model on a dataset using a chosen algorithm and instance type, then registers the result as a new model version."
        actions={<Button variant="primary" onClick={() => navigate('jobs/new')}>Create training job</Button>}
      />
      <Container title="Training jobs" counter={res.data?.length} padded={false}>
        <Loadable res={res}>
          {(items) => (
            <Table
              items={items}
              empty={<>No training jobs. <Link to="jobs/new">Create one</Link>.</>}
              onRowClick={(j) => navigate(`jobs/${j.id}`)}
              columns={[
                { header: 'Name', cell: (j) => <Link to={`jobs/${j.id}`}>{j.name}</Link> },
                { header: 'Status', cell: (j) => <StatusBadge status={j.status} />, nowrap: true },
                { header: 'Algorithm', cell: (j) => ALGO_LABEL[j.algorithm], nowrap: true },
                { header: 'Instance', cell: (j) => <Mono>{j.instance_type}</Mono>, nowrap: true },
                { header: 'Trigger', cell: (j) => (j.trigger === 'manual' ? 'Manual' : <span className="text-[#0972d3]">{j.trigger}</span>) },
                { header: 'Duration', cell: (j) => fmt.secs(j.duration_seconds), align: 'right' },
                { header: 'Cost (proxy)', cell: (j) => fmt.usd(j.cost_usd), align: 'right' },
                { header: 'Test F1', cell: (j) => fmt.num(j.f1), align: 'right' },
                { header: 'Created', cell: (j) => fmt.ago(j.created_at), nowrap: true },
              ]}
            />
          )}
        </Loadable>
      </Container>
    </>
  );
}

export function JobCreate() {
  const { query } = useRoute();
  const datasets = useResource(studio.datasets, []);
  const options = useResource(studio.options, []);
  const [form, setForm] = useState({
    dataset_id: query.get('dataset') || '',
    name: '',
    model_group: '',
    algorithm: 'random_forest',
    hyperparameters: {},
    instance_type: 'ml.c5.xlarge',
    threshold_strategy: 'max_f1_recall_floor',
    recall_floor: 0.75,
    auto_approve: false,
  });
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!form.dataset_id && datasets.data?.length) setForm((f) => ({ ...f, dataset_id: datasets.data[0].id }));
  }, [datasets.data, form.dataset_id]);

  const algo = options.data?.algorithms?.[form.algorithm];
  const ds = datasets.data?.find((d) => d.id === form.dataset_id);

  const submit = async () => {
    setSaving(true);
    setError(null);
    try {
      const hp = {};
      Object.entries(form.hyperparameters).forEach(([k, v]) => {
        if (v === '' || v === undefined) return;
        hp[k] = k === 'class_weight' ? v : Number(v);
      });
      const job = await studio.createJob({
        ...form,
        name: form.name || null,
        model_group: form.model_group || null,
        hyperparameters: hp,
        recall_floor: Number(form.recall_floor),
      });
      navigate(`jobs/${job.id}`);
    } catch (e) {
      setError(e.message);
      setSaving(false);
    }
  };

  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Training jobs', to: 'jobs' }, { label: 'Create training job' }]}
        title="Create training job"
      />
      {error && <Alert type="error" title="Could not create job" onDismiss={() => setError(null)}>{error}</Alert>}
      <Loadable res={datasets} label="Loading datasets">
        {(dsList) =>
          dsList.length === 0 ? (
            <Alert type="info" title="You need a dataset first">
              <Link to="datasets/new">Upload a CSV</Link> or <Link to="samples">import a sample</Link>.
            </Alert>
          ) : (
            <>
              <Container title="Job settings">
                <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
                  <Field label="Input dataset">
                    <Select value={form.dataset_id} onChange={(e) => setForm({ ...form, dataset_id: e.target.value })} options={dsList.map((d) => ({ value: d.id, label: `${d.name} (${fmt.int(d.rows)} rows)` }))} />
                  </Field>
                  <Field label="Job name - optional" description="Generated if empty">
                    <Input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder={ds ? `${ds.name}-${form.algorithm.replace('_', '-')}-N` : ''} />
                  </Field>
                  <Field label="Model group - optional" description="Versions of one model live in one group">
                    <Input value={form.model_group} onChange={(e) => setForm({ ...form, model_group: e.target.value })} placeholder={ds?.name || ''} />
                  </Field>
                </div>
              </Container>

              <Container title="Algorithm">
                <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                  {Object.entries(options.data?.algorithms || {}).map(([key, a]) => (
                    <button
                      type="button"
                      key={key}
                      onClick={() => setForm({ ...form, algorithm: key, hyperparameters: {} })}
                      className={`rounded-xl border-2 p-4 text-left ${form.algorithm === key ? 'border-[#0972d3] bg-[#f2f8fd]' : 'border-[#d1d5db] hover:border-[#8c8c94]'}`}
                    >
                      <div className="text-[15px] font-bold">{a.label}</div>
                      <div className="mt-1 text-[13px] text-[#5f6b7a]">
                        {key === 'random_forest' && 'Robust default; the algorithm used in the original SmartRetrain study.'}
                        {key === 'gradient_boosting' && 'Often the most accurate on tabular data; handles missing values natively.'}
                        {key === 'logistic_regression' && 'Fast, simple and interpretable linear baseline.'}
                      </div>
                    </button>
                  ))}
                </div>
                {algo && (
                  <div className="mt-5 grid grid-cols-2 gap-4 md:grid-cols-4">
                    {Object.entries(algo.defaults).map(([k, v]) => (
                      <Field key={k} label={k} description={`default: ${v}`}>
                        {k === 'class_weight' ? (
                          <Select
                            value={form.hyperparameters[k] ?? v}
                            onChange={(e) => setForm({ ...form, hyperparameters: { ...form.hyperparameters, [k]: e.target.value } })}
                            options={[{ value: 'balanced', label: 'balanced' }, { value: 'none', label: 'none' }]}
                          />
                        ) : (
                          <Input
                            type="number"
                            step="any"
                            value={form.hyperparameters[k] ?? ''}
                            placeholder={String(v)}
                            onChange={(e) => setForm({ ...form, hyperparameters: { ...form.hyperparameters, [k]: e.target.value } })}
                          />
                        )}
                      </Field>
                    ))}
                  </div>
                )}
              </Container>

              <Container title="Resource configuration" description="Cost is a transparent proxy: measured runtime × the instance's on-demand hourly rate." padded={false}>
                <Table
                  rowKey={(r) => r[0]}
                  items={Object.entries(options.data?.instance_types || {})}
                  onRowClick={(r) => setForm({ ...form, instance_type: r[0] })}
                  columns={[
                    { header: '', cell: (r) => <input type="radio" readOnly checked={form.instance_type === r[0]} className="accent-[#0972d3]" /> },
                    { header: 'Instance type', cell: (r) => <Mono>{r[0]}</Mono> },
                    { header: 'vCPU', cell: (r) => r[1].vcpu, align: 'right' },
                    { header: 'Memory', cell: (r) => `${r[1].memory_gib} GiB`, align: 'right' },
                    { header: 'Price / hour', cell: (r) => `$${r[1].hourly_usd.toFixed(3)}`, align: 'right' },
                  ]}
                />
              </Container>

              <Container title="Decision threshold & approval">
                <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
                  <Field label="Threshold strategy" description="Chosen on the validation split, never the test split">
                    <Select
                      value={form.threshold_strategy}
                      onChange={(e) => setForm({ ...form, threshold_strategy: e.target.value })}
                      options={[
                        { value: 'max_f1_recall_floor', label: 'Max F1 subject to a recall floor (recommended)' },
                        { value: 'max_f1', label: 'Max F1' },
                        { value: 'default', label: 'Fixed 0.5' },
                      ]}
                    />
                  </Field>
                  {form.threshold_strategy === 'max_f1_recall_floor' && (
                    <Field label="Recall floor" description="Matches the quality gate's recall safety floor">
                      <Input type="number" step="0.01" min="0" max="1" value={form.recall_floor} onChange={(e) => setForm({ ...form, recall_floor: e.target.value })} />
                    </Field>
                  )}
                  <div className="pt-6">
                    <Toggle
                      checked={form.auto_approve}
                      onChange={(v) => setForm({ ...form, auto_approve: v })}
                      label="Auto-approve model version"
                      description="Off: a reviewer must approve it in the registry before deployment."
                    />
                  </div>
                </div>
              </Container>

              <div className="flex justify-end gap-2">
                <Button variant="link" onClick={() => navigate('jobs')}>Cancel</Button>
                <Button variant="primary" loading={saving} disabled={!form.dataset_id} onClick={submit}>Create training job</Button>
              </div>
            </>
          )
        }
      </Loadable>
    </>
  );
}

function ConfusionMatrix({ cm, pos }) {
  const cell = (v, good) => (
    <div className={`flex h-16 flex-col items-center justify-center rounded-lg text-[18px] font-semibold ${good ? 'bg-[#e6f4e7] text-[#037f0c]' : 'bg-[#fdecea] text-[#b3261e]'}`}>
      {fmt.int(v)}
    </div>
  );
  return (
    <div className="grid max-w-sm grid-cols-[auto_1fr_1fr] items-center gap-2 text-[12.5px]">
      <span />
      <span className="text-center font-bold text-[#414d5c]">Predicted not {pos}</span>
      <span className="text-center font-bold text-[#414d5c]">Predicted {pos}</span>
      <span className="pr-2 text-right font-bold text-[#414d5c]">Actual not {pos}</span>
      {cell(cm.tn, true)}
      {cell(cm.fp, false)}
      <span className="pr-2 text-right font-bold text-[#414d5c]">Actual {pos}</span>
      {cell(cm.fn, false)}
      {cell(cm.tp, true)}
    </div>
  );
}

export function MetricsTable({ metrics }) {
  const rows = ['f1', 'precision', 'recall', 'accuracy', 'roc_auc', 'pr_auc'];
  const label = { f1: 'F1', precision: 'Precision', recall: 'Recall', accuracy: 'Accuracy', roc_auc: 'ROC AUC', pr_auc: 'PR AUC' };
  return (
    <Table
      rowKey={(r) => r}
      items={rows}
      columns={[
        { header: 'Metric', cell: (r) => <b>{label[r]}</b> },
        { header: 'Validation', cell: (r) => fmt.num(metrics.validation?.[r]), align: 'right' },
        { header: 'Test (held out)', cell: (r) => fmt.num(metrics.test?.[r]), align: 'right' },
      ]}
    />
  );
}

export function ImportanceChart({ data }) {
  const top = (data || []).slice(0, 12);
  return (
    <div style={{ height: Math.max(160, top.length * 28 + 40) }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={top} layout="vertical" margin={{ left: 20, right: 20, top: 5, bottom: 5 }}>
          <CartesianGrid horizontal={false} stroke="#e9ebed" />
          <XAxis type="number" tick={{ fontSize: 12 }} />
          <YAxis type="category" dataKey="feature" width={140} tick={{ fontSize: 12 }} />
          <Tooltip formatter={(v) => [Number(v).toFixed(4), 'F1 drop when shuffled']} />
          <Bar dataKey="importance" fill="#0972d3" radius={[0, 4, 4, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function JobDetail({ id }) {
  const res = useResource(() => studio.job(id), [id], { pollMs: 1500, pollWhile: ACTIVE });
  const [tab, setTab] = useState('overview');
  const logRef = useRef(null);
  const job = res.data;
  const logs = useMemo(() => job?.logs || [], [job]);

  useEffect(() => {
    if (tab === 'logs' && logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [logs.length, tab]);

  useEffect(() => {
    if (job && ACTIVE(job)) setTab('logs');
  }, [job?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <Loadable res={res} label="Loading training job">
      {(j) => (
        <>
          <PageHeader
            crumbs={[{ label: 'Studio', to: '' }, { label: 'Training jobs', to: 'jobs' }, { label: j.name }]}
            title={j.name}
            actions={
              j.model_package_id && (
                <Button variant="primary" onClick={() => navigate(`models/packages/${j.model_package_id}`)}>View model version</Button>
              )
            }
          />
          {j.status === 'Failed' && <Alert type="error" title="Training job failed">{j.failure_reason}</Alert>}
          {j.quality_gate && (
            <Alert type={j.quality_gate.is_promoted ? 'success' : 'warning'} title={`Quality gate: ${j.quality_gate.decision}`}>
              {j.quality_gate.reason}
            </Alert>
          )}
          <Container title="Job summary">
            <KeyValue
              cols={4}
              items={[
                ['Status', <StatusBadge status={j.status} />],
                ['Secondary status', j.secondary_status],
                ['Algorithm', ALGO_LABEL[j.algorithm]],
                ['Instance type', <Mono>{j.instance_type}</Mono>],
                ['Dataset', <Link to={`datasets/${j.dataset_id}`}>{j.dataset_id}</Link>],
                ['Model group', <Link to={`models/${encodeURIComponent(j.model_group)}`}>{j.model_group}</Link>],
                ['Trigger', j.trigger],
                ['Split', j.split || '—'],
                ['Created', fmt.date(j.created_at)],
                ['Training time', fmt.secs(j.duration_seconds)],
                ['Billable seconds', j.billable_seconds ?? '—'],
                ['Cost (proxy)', fmt.usd(j.cost?.estimated_cost_usd)],
              ]}
            />
          </Container>
          <Tabs
            active={tab}
            onChange={setTab}
            tabs={[
              { id: 'overview', label: 'Metrics' },
              { id: 'logs', label: 'Logs', count: logs.length },
              { id: 'config', label: 'Configuration' },
            ]}
          />
          {tab === 'overview' &&
            (j.metrics ? (
              <>
                <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
                  <Container title="Evaluation metrics" description={`Decision threshold ${fmt.num(j.threshold, 3)} (tuned on validation)`} padded={false}>
                    <MetricsTable metrics={j.metrics} />
                  </Container>
                  <Container title="Confusion matrix (test)" description={`${fmt.int(j.metrics.test.rows)} held-out rows`}>
                    <ConfusionMatrix cm={j.metrics.test.confusion_matrix} pos="positive" />
                  </Container>
                </div>
                <Container title="Feature importance" description="Permutation importance: how much validation F1 drops when one feature is shuffled.">
                  <ImportanceChart data={j.feature_importance} />
                </Container>
              </>
            ) : (
              <Container>
                <p className="text-[14px] text-[#5f6b7a]">Metrics appear when the job completes. Follow progress in the Logs tab.</p>
              </Container>
            ))}
          {tab === 'logs' && (
            <Container title="Job logs" description={ACTIVE(j) ? 'Streaming…' : 'Complete'} padded={false}>
              <pre ref={logRef} className="max-h-[480px] overflow-auto rounded-b-2xl bg-[#0f1b2d] p-4 font-mono text-[12.5px] leading-relaxed text-[#d1e4ff]">
                {logs.join('\n') || 'Waiting for the job to start…'}
              </pre>
            </Container>
          )}
          {tab === 'config' && (
            <Container title="Configuration">
              <KeyValue
                cols={3}
                items={[
                  ['Job ID', <Mono>{j.id}</Mono>],
                  ['Hyperparameters', <Mono>{JSON.stringify(j.hyperparameters || {})}</Mono>],
                  ['Threshold strategy', j.threshold_strategy],
                  ['Auto-approve', j.auto_approve ? 'Yes' : 'No'],
                  ['Artifact SHA-256', j.artifact_sha256 ? <Mono>{j.artifact_sha256.slice(0, 24)}…</Mono> : '—'],
                  ['Split sizes', j.split_sizes ? `train ${fmt.int(j.split_sizes.train)} · val ${fmt.int(j.split_sizes.validation)} · test ${fmt.int(j.split_sizes.test)}` : '—'],
                  j.extra_batch_files && ['Production batches added', j.extra_batch_files.length],
                  j.parent_package_id && ['Parent model version', <Link to={`models/packages/${j.parent_package_id}`}>{j.parent_package_id}</Link>],
                  ['Peak memory', j.profile?.peak_ram_mb ? `${j.profile.peak_ram_mb.toFixed(0)} MB` : '—'],
                ]}
              />
            </Container>
          )}
        </>
      )}
    </Loadable>
  );
}
