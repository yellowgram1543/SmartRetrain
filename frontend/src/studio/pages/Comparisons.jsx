import React, { useEffect, useState } from 'react';
import { Award, Trophy } from 'lucide-react';
import { studio } from '../api';
import {
  ALGO_LABEL, Alert, Button, Container, Field, Input, KeyValue, Link, Loadable, Mono, PageHeader, Select, Stat,
  StatusBadge, Table, fmt, navigate, useResource, useRoute,
} from '../ui';

const ALGO_NOTE = {
  random_forest: 'Robust default; used in the original SmartRetrain study.',
  gradient_boosting: 'Often the most accurate on tables; slower to train.',
  logistic_regression: 'Fast, simple, interpretable baseline.',
};

export function CompareList() {
  const res = useResource(studio.comparisons, [], { pollMs: 4000 });
  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Compare algorithms' }]}
        title="Compare algorithms"
        description="Train several algorithms once on the same dataset, compare them side by side, and choose one. Later retrains reuse only the chosen algorithm."
        actions={<Button variant="primary" onClick={() => navigate('compare/new')}>New comparison</Button>}
      />
      <Container title="Comparisons" counter={res.data?.length} padded={false}>
        <Loadable res={res}>
          {(items) => (
            <Table
              items={items}
              empty={<>No comparisons yet. <Link to="compare/new">Start one</Link>.</>}
              onRowClick={(c) => navigate(`compare/${c.id}`)}
              columns={[
                { header: 'Comparison', cell: (c) => <Link to={`compare/${c.id}`}>{c.model_group}</Link> },
                { header: 'Dataset', cell: (c) => c.dataset_name },
                { header: 'Algorithms', cell: (c) => c.algorithms.map((a) => ALGO_LABEL[a]).join(', ') },
                { header: 'Status', cell: (c) => <StatusBadge status={c.finished ? 'Completed' : 'InProgress'} />, nowrap: true },
                { header: 'Chosen', cell: (c) => { const r = c.results.find((x) => x.model_package_id === c.chosen_package_id); return r ? ALGO_LABEL[r.algorithm] : '—'; } },
                { header: 'Total cost', cell: (c) => fmt.usd(c.actual_cost_usd), align: 'right' },
                { header: 'Created', cell: (c) => fmt.ago(c.created_at), nowrap: true },
              ]}
            />
          )}
        </Loadable>
      </Container>
    </>
  );
}

export function CompareCreate() {
  const { query } = useRoute();
  const datasets = useResource(studio.datasets, []);
  const options = useResource(studio.options, []);
  const [form, setForm] = useState({
    dataset_id: query.get('dataset') || '',
    algorithms: ['random_forest', 'gradient_boosting', 'logistic_regression'],
    instance_type: 'ml.c5.xlarge',
    model_group: '',
    recall_floor: 0.75,
  });
  const [est, setEst] = useState(null);
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!form.dataset_id && datasets.data?.length) setForm((f) => ({ ...f, dataset_id: datasets.data[0].id }));
  }, [datasets.data, form.dataset_id]);

  useEffect(() => {
    if (!form.dataset_id || form.algorithms.length === 0) return undefined;
    let alive = true;
    studio.estimate(form.dataset_id, form.instance_type, form.algorithms)
      .then((e) => alive && setEst(e))
      .catch(() => alive && setEst(null));
    return () => { alive = false; };
  }, [form.dataset_id, form.instance_type, form.algorithms]);

  const toggle = (a) =>
    setForm((f) => ({ ...f, algorithms: f.algorithms.includes(a) ? f.algorithms.filter((x) => x !== a) : [...f.algorithms, a] }));

  const submit = async () => {
    setSaving(true);
    setError(null);
    try {
      const c = await studio.createComparison({ ...form, model_group: form.model_group || null, recall_floor: Number(form.recall_floor) });
      navigate(`compare/${c.id}`);
    } catch (e) {
      setError(e.message);
      setSaving(false);
    }
  };

  const ds = datasets.data?.find((d) => d.id === form.dataset_id);
  const perRetrain = est?.items?.length ? Math.max(...est.items.map((i) => i.estimated_cost_usd)) : null;

  return (
    <>
      <PageHeader crumbs={[{ label: 'Studio', to: '' }, { label: 'Compare algorithms', to: 'compare' }, { label: 'New comparison' }]} title="New comparison" />
      {error && <Alert type="error" onDismiss={() => setError(null)}>{error}</Alert>}
      <Loadable res={datasets}>
        {(dsList) =>
          dsList.length === 0 ? (
            <Alert type="info" title="You need a dataset first"><Link to="datasets/new">Upload a CSV</Link> or <Link to="samples">import a sample</Link>.</Alert>
          ) : (
            <>
              <Container title="Dataset and model group">
                <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
                  <Field label="Dataset">
                    <Select value={form.dataset_id} onChange={(e) => setForm({ ...form, dataset_id: e.target.value })} options={dsList.map((d) => ({ value: d.id, label: `${d.name} (${fmt.int(d.rows)} rows)` }))} />
                  </Field>
                  <Field label="Model group - optional" description="All candidates become versions of this group">
                    <Input value={form.model_group} onChange={(e) => setForm({ ...form, model_group: e.target.value })} placeholder={ds?.name || ''} />
                  </Field>
                  <Field label="Instance type">
                    <Select value={form.instance_type} onChange={(e) => setForm({ ...form, instance_type: e.target.value })} options={Object.entries(options.data?.instance_types || {}).map(([k, v]) => ({ value: k, label: `${k} - $${v.hourly_usd}/hr` }))} />
                  </Field>
                </div>
              </Container>
              <Container title="Algorithms to compare" description="Pick at least two. Each one is trained once with default settings and the same data split.">
                <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
                  {Object.keys(ALGO_LABEL).map((a) => {
                    const on = form.algorithms.includes(a);
                    const e = est?.items?.find((i) => i.algorithm === a);
                    return (
                      <button type="button" key={a} onClick={() => toggle(a)} className={`rounded-xl border-2 p-4 text-left ${on ? 'border-[#0972d3] bg-[#f2f8fd]' : 'border-[#d1d5db] hover:border-[#8c8c94]'}`}>
                        <div className="flex items-center gap-2 text-[15px] font-bold">
                          <input type="checkbox" readOnly checked={on} className="h-4 w-4 accent-[#0972d3]" /> {ALGO_LABEL[a]}
                        </div>
                        <div className="mt-1 text-[13px] text-[#5f6b7a]">{ALGO_NOTE[a]}</div>
                        {on && e && <div className="mt-2 text-[13px] text-[#414d5c]">≈ {fmt.secs(e.estimated_seconds)} · {fmt.usd(e.estimated_cost_usd)}</div>}
                      </button>
                    );
                  })}
                </div>
              </Container>
              <Container title="Estimated cost - before you run anything">
                {est ? (
                  <>
                    <div className="grid grid-cols-2 gap-6 md:grid-cols-4">
                      <Stat label="This comparison (one time)" value={fmt.usd(est.total_estimated_cost_usd)} sub={`≈ ${fmt.secs(est.total_estimated_seconds)} of training`} />
                      <Stat label="Each later retrain" value={fmt.usd(perRetrain)} sub="only the chosen algorithm, at most this" />
                      <Stat label="Training rows" value={fmt.int(Math.round(est.labelled_rows * 0.7))} sub={`of ${fmt.int(est.labelled_rows)} labelled rows`} />
                      <Stat label="Rate" value={`$${options.data?.instance_types?.[form.instance_type]?.hourly_usd}/hr`} sub={form.instance_type} />
                    </div>
                    <p className="mt-4 text-[13px] text-[#5f6b7a]">
                      {est.note} Estimate basis: {est.items[0]?.basis}. The actual cost of each job is shown after it runs.
                    </p>
                  </>
                ) : (
                  <p className="text-[14px] text-[#5f6b7a]">Select a dataset and at least one algorithm.</p>
                )}
              </Container>
              <div className="flex justify-end gap-2">
                <Button variant="link" onClick={() => navigate('compare')}>Cancel</Button>
                <Button variant="primary" loading={saving} disabled={form.algorithms.length < 2 || !form.dataset_id} onClick={submit}>
                  Run comparison
                </Button>
              </div>
            </>
          )
        }
      </Loadable>
    </>
  );
}

export function CompareDetail({ id }) {
  const res = useResource(() => studio.comparison(id), [id], { pollMs: 1500, pollWhile: (c) => !c.finished });
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);

  const choose = async (pid) => {
    setBusy(pid);
    setError(null);
    try {
      await studio.chooseInComparison(id, pid);
      await res.reload();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <Loadable res={res} label="Loading comparison">
      {(c) => {
        const chosen = c.results.find((r) => r.model_package_id === c.chosen_package_id);
        const metric = (k, d = 4) => ({
          header: { f1: 'Test F1', precision: 'Precision', recall: 'Recall', roc_auc: 'ROC AUC' }[k],
          align: 'right',
          cell: (r) => {
            const vals = c.results.map((x) => x[k]).filter((v) => v !== null && v !== undefined);
            const top = vals.length > 1 && r[k] === Math.max(...vals);
            return <span className={top ? 'font-bold text-[#037f0c]' : ''}>{fmt.num(r[k], d)}</span>;
          },
        });
        return (
          <>
            <PageHeader
              crumbs={[{ label: 'Studio', to: '' }, { label: 'Compare algorithms', to: 'compare' }, { label: c.model_group }]}
              title={`Comparison: ${c.model_group}`}
              info={<StatusBadge status={c.finished ? 'Completed' : 'InProgress'} />}
              description={`Same dataset (${c.dataset_name}), same split, same instance type. Recommended = best test F1 among candidates that meet the recall floor of ${c.recall_floor}.`}
              actions={chosen && <Button variant="primary" onClick={() => navigate(`endpoints/new?package=${chosen.model_package_id}`)}>Deploy chosen model</Button>}
            />
            {error && <Alert type="error" onDismiss={() => setError(null)}>{error}</Alert>}
            {chosen && (
              <Alert type="success" title={`${ALGO_LABEL[chosen.algorithm]} chosen (v${chosen.version} approved)`}>
                The other candidates were rejected. Every future retrain of this model will use {ALGO_LABEL[chosen.algorithm]} with the same settings.
              </Alert>
            )}
            <Container title="Cost">
              <div className="grid grid-cols-2 gap-6 md:grid-cols-4">
                <Stat label="Estimated before running" value={fmt.usd(c.estimate.total_estimated_cost_usd)} />
                <Stat label="Actual (all candidates)" value={fmt.usd(c.actual_cost_usd)} sub={`${fmt.secs(c.actual_seconds)} of training`} />
                <Stat label="Instance" value={<Mono>{c.instance_type}</Mono>} />
                <Stat label="Paid" value="once" sub="retrains use one algorithm" />
              </div>
            </Container>
            <Container title="Results" description="Green = best value in each column. Metrics are on the held-out test split." padded={false}>
              <Table
                rowKey={(r) => r.job_id}
                items={c.results}
                columns={[
                  {
                    header: 'Algorithm',
                    cell: (r) => (
                      <span className="flex items-center gap-1.5 font-bold">
                        {r.job_id === c.recommended_job_id && <Trophy className="h-4 w-4 text-[#d97706]" />}
                        <Link to={`jobs/${r.job_id}`}>{ALGO_LABEL[r.algorithm]}</Link>
                      </span>
                    ),
                  },
                  { header: 'Status', cell: (r) => <StatusBadge status={r.status} />, nowrap: true },
                  metric('f1'), metric('precision'), metric('recall'), metric('roc_auc'),
                  { header: 'Training time', cell: (r) => fmt.secs(r.duration_seconds), align: 'right' },
                  { header: 'Cost', cell: (r) => fmt.usd(r.cost_usd), align: 'right' },
                  { header: 'Version', cell: (r) => (r.model_package_id ? <span className="whitespace-nowrap"><Link to={`models/packages/${r.model_package_id}`}>v{r.version}</Link> <StatusBadge status={r.approval_status} /></span> : '—') },
                  {
                    header: '',
                    cell: (r) =>
                      r.status === 'Completed' && !c.chosen_package_id ? (
                        <Button variant={r.job_id === c.recommended_job_id ? 'primary' : 'normal'} icon={Award} loading={busy === r.model_package_id} onClick={() => choose(r.model_package_id)}>
                          Choose
                        </Button>
                      ) : null,
                    align: 'right',
                  },
                ]}
              />
            </Container>
            {c.finished && c.recommended_job_id && !chosen && (
              <Alert type="info" title="Recommendation">
                {(() => {
                  const r = c.results.find((x) => x.job_id === c.recommended_job_id);
                  return `${ALGO_LABEL[r.algorithm]}: test F1 ${fmt.num(r.f1, 3)}, recall ${fmt.num(r.recall, 3)}. You can still choose another one, for example a simpler model if the scores are close.`;
                })()}
              </Alert>
            )}
            <Container title="Details">
              <KeyValue cols={3} items={[['Comparison ID', <Mono>{c.id}</Mono>], ['Dataset', <Link to={`datasets/${c.dataset_id}`}>{c.dataset_name}</Link>], ['Created', fmt.date(c.created_at)]]} />
            </Container>
          </>
        );
      }}
    </Loadable>
  );
}
