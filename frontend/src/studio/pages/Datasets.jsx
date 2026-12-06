import React, { useEffect, useMemo, useState } from 'react';
import { FileUp, Hash, ListChecks, Trash2 } from 'lucide-react';
import { studio } from '../api';
import {
  ALGO_LABEL, Alert, Button, Container, Field, Input, KeyValue, Link, Loadable, Mono, PageHeader, Select,
  StatusBadge, Table, Tabs, fmt, navigate, useResource, useRoute,
} from '../ui';

const KIND_LABEL = { numeric: 'Numeric', categorical: 'Categorical', binary: 'Binary', datetime: 'Date/time', text: 'Text / ID' };

export function DatasetList() {
  const res = useResource(studio.datasets, []);
  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Datasets' }]}
        title="Datasets"
        description="Versioned training data. A dataset fixes the target, positive class, timestamp and feature columns that every model trained on it will use."
        actions={<Button variant="primary" onClick={() => navigate('datasets/new')}>Create dataset</Button>}
      />
      <Container title="Datasets" counter={res.data?.length} padded={false}>
        <Loadable res={res}>
          {(items) => (
            <Table
              items={items}
              empty={<>No datasets. <Link to="datasets/new">Upload a CSV</Link> or <Link to="samples">use sample data</Link>.</>}
              onRowClick={(d) => navigate(`datasets/${d.id}`)}
              columns={[
                { header: 'Name', cell: (d) => <Link to={`datasets/${d.id}`}>{d.name}</Link> },
                { header: 'Target', cell: (d) => <Mono>{d.config.target}</Mono> },
                { header: 'Features', cell: (d) => d.config.features.length, align: 'right' },
                { header: 'Rows', cell: (d) => fmt.int(d.rows), align: 'right' },
                { header: 'Positive rate', cell: (d) => fmt.pct(d.config.positive_rate), align: 'right' },
                { header: 'Time range', cell: (d) => (d.time_range ? `${d.time_range[0]} → ${d.time_range[1]}` : '—'), nowrap: true },
                { header: 'Created', cell: (d) => fmt.ago(d.created_at), nowrap: true },
              ]}
            />
          )}
        </Loadable>
      </Container>
    </>
  );
}

export function DatasetCreate() {
  const [staged, setStaged] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);
  const [form, setForm] = useState(null);
  const [saving, setSaving] = useState(false);

  const onFile = async (file) => {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const s = await studio.inspectDataset(file);
      setStaged(s);
      const base = file.name.replace(/\.csv$/i, '').replace(/[^A-Za-z0-9\-_ ]/g, '-').slice(0, 50) || 'dataset';
      const numeric = s.schema.columns.filter((c) => c.kind === 'numeric');
      setForm({
        name: base,
        description: '',
        mode: s.schema.suggested_target ? 'column' : numeric.length ? 'rule' : 'column',
        target: s.schema.suggested_target || '',
        positive_class: '',
        timestamp: s.schema.suggested_timestamp || '',
        features: new Set(s.schema.suggested_features),
        rule: { source: '', op: '>', cmp: 'value', value: '', compare_column: '', name: '' },
      });
    } catch (e) {
      setError(e.message);
    } finally {
      setUploading(false);
    }
  };

  const cols = staged?.schema.columns || [];
  const targetCol = cols.find((c) => c.name === form?.target);
  const classOptions = targetCol?.top_values?.map((v) => ({ value: v.value, label: `${v.value} (${fmt.int(v.count)} rows)` })) || [];

  const submit = async () => {
    setSaving(true);
    setError(null);
    try {
      const ruleMode = form.mode === 'rule';
      const ds = await studio.createDataset({
        upload_id: staged.upload_id,
        name: form.name,
        description: form.description,
        target: ruleMode ? form.rule.name : form.target,
        positive_class: ruleMode ? 'Yes' : form.positive_class || null,
        timestamp: form.timestamp || null,
        features: cols.map((c) => c.name).filter((n) => form.features.has(n) && !(ruleMode && n === form.rule.source)),
        target_rule: ruleMode ? ruleBody(form.rule) : null,
      });
      navigate(`datasets/${ds.id}`);
    } catch (e) {
      setError(e.message);
      setSaving(false);
    }
  };

  const [preview, setPreview] = useState(null);
  const ruleKey = form ? JSON.stringify(form.rule) + form.mode : '';
  useEffect(() => {
    if (!staged || !form || form.mode !== 'rule' || !form.rule.source || !form.rule.name) {
      setPreview(null);
      return undefined;
    }
    let alive = true;
    const t = setTimeout(() => {
      studio.targetPreview(staged.upload_id, ruleBody(form.rule))
        .then((p) => alive && setPreview(p))
        .catch((e) => alive && setPreview({ error: e.message }));
    }, 350);
    return () => { alive = false; clearTimeout(t); };
  }, [ruleKey, staged]); // eslint-disable-line react-hooks/exhaustive-deps

  const setRule = (patch) =>
    setForm((f) => {
      const rule = { ...f.rule, ...patch };
      const features = new Set(f.features);
      if (patch.source) {
        features.delete(patch.source);
        const col = cols.find((c) => c.name === patch.source);
        if (rule.value === '' && col?.mean !== undefined) rule.value = String(Number(col.mean.toFixed(2)));
        if (!rule.name) rule.name = `${patch.source}_flag`.replace(/[^A-Za-z0-9_]/g, '_').slice(0, 60);
      }
      return { ...f, rule, features };
    });

  const toggle = (name) =>
    setForm((f) => {
      const next = new Set(f.features);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return { ...f, features: next };
    });

  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Datasets', to: 'datasets' }, { label: 'Create dataset' }]}
        title="Create dataset"
        description="Upload a CSV with one row per example and a binary outcome column (for example churned yes/no, fraud, default, stock-out). Max 16 MB."
      />
      {error && <Alert type="error" title="Something needs fixing" onDismiss={() => setError(null)}>{error}</Alert>}

      <Container title="Step 1 · Upload data">
        <label className="flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed border-[#8c8c94] bg-[#fafafa] px-6 py-8 text-center hover:border-[#0972d3] hover:bg-[#f2f8fd]">
          <FileUp className="h-7 w-7 text-[#5f6b7a]" />
          <span className="text-[14px] font-bold text-[#0f141a]">
            {uploading ? 'Reading file…' : staged ? `${staged.filename} · ${fmt.int(staged.schema.rows)} rows · ${cols.length} columns · ${fmt.bytes(staged.size_bytes)}` : 'Choose a CSV file'}
          </span>
          <span className="text-[13px] text-[#5f6b7a]">{staged ? 'Choose another file to replace it' : 'Headers in the first row. Comma separated.'}</span>
          <input type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => onFile(e.target.files?.[0])} />
        </label>
        {!staged && (
          <p className="mt-3 text-[13px] text-[#5f6b7a]">
            No file handy? <Link to="samples">Download a sample</Link>.
          </p>
        )}
      </Container>

      {staged && form && (
        <>
          <Container title="Step 2 · Dataset details">
            <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
              <Field label="Name" description="Letters, numbers, spaces, - and _">
                <Input value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
              </Field>
              <Field label="Description - optional">
                <Input value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} placeholder="What one row represents, where it comes from" />
              </Field>
              <Field label="Timestamp column - optional" description="With a timestamp, Studio splits train/validation/test by time (no peeking into the future).">
                <Select
                  value={form.timestamp}
                  onChange={(e) => {
                    const f = new Set(form.features);
                    f.delete(e.target.value);
                    setForm({ ...form, timestamp: e.target.value, features: f });
                  }}
                  options={[{ value: '', label: 'None - use a stratified random split' }, ...cols.filter((c) => c.name !== form.target).map((c) => ({ value: c.name, label: `${c.name}${c.kind === 'datetime' ? ' (date/time)' : ''}` }))]}
                />
              </Field>
            </div>
          </Container>

          <Container title="Step 3 · What should the model predict?" description="The target is the one column the model learns to predict. Studio predicts yes/no outcomes.">
            <div className="mb-5 grid grid-cols-1 gap-3 md:grid-cols-2">
              {[
                ['column', ListChecks, 'Use an existing yes/no column', 'The file already has the outcome, e.g. churned = Yes/No, fraud = 1/0.'],
                ['rule', Hash, 'Create yes/no from a number column', 'The file has a number, e.g. delivery_minutes. Turn it into a question like "late = more than 45 minutes".'],
              ].map(([mode, Icon, title, text]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setForm({ ...form, mode })}
                  className={`rounded-xl border-2 p-4 text-left ${form.mode === mode ? 'border-[#0972d3] bg-[#f2f8fd]' : 'border-[#d1d5db] hover:border-[#8c8c94]'}`}
                >
                  <div className="flex items-center gap-2 text-[15px] font-bold"><Icon className="h-4 w-4" /> {title}</div>
                  <div className="mt-1 text-[13px] text-[#5f6b7a]">{text}</div>
                </button>
              ))}
            </div>
            {form.mode === 'column' ? (
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                <Field label="Target column" description="Must have exactly two different values.">
                  <Select
                    value={form.target}
                    onChange={(e) => {
                      const t = e.target.value;
                      const f = new Set(form.features);
                      f.delete(t);
                      setForm({ ...form, target: t, positive_class: '', features: f });
                    }}
                    options={[{ value: '', label: 'Select a column' }, ...cols.map((c) => ({ value: c.name, label: `${c.name} (${KIND_LABEL[c.kind]}, ${c.unique} values)` }))]}
                  />
                </Field>
                <Field label="Positive class" description="The outcome you want to catch (what recall and F1 measure).">
                  <Select
                    value={form.positive_class}
                    onChange={(e) => setForm({ ...form, positive_class: e.target.value })}
                    options={[{ value: '', label: 'Automatic (1 / yes / minority class)' }, ...classOptions]}
                  />
                </Field>
              </div>
            ) : (
              <>
                <div className="grid grid-cols-1 gap-4 md:grid-cols-[1.2fr_0.6fr_0.8fr_1fr_1fr]">
                  <Field label="Number column">
                    <Select
                      value={form.rule.source}
                      onChange={(e) => setRule({ source: e.target.value })}
                      options={[{ value: '', label: 'Select' }, ...cols.filter((c) => c.kind === 'numeric').map((c) => ({ value: c.name, label: c.name }))]}
                    />
                  </Field>
                  <Field label="Condition">
                    <Select value={form.rule.op} onChange={(e) => setRule({ op: e.target.value })} options={['>', '>=', '<', '<='].map((o) => ({ value: o, label: { '>': 'more than', '>=': 'at least', '<': 'less than', '<=': 'at most' }[o] }))} />
                  </Field>
                  <Field label="Compare with">
                    <Select value={form.rule.cmp} onChange={(e) => setRule({ cmp: e.target.value })} options={[{ value: 'value', label: 'a fixed value' }, { value: 'column', label: 'another column' }]} />
                  </Field>
                  {form.rule.cmp === 'value' ? (
                    <Field label="Cut-off value">
                      <Input type="number" step="any" value={form.rule.value} onChange={(e) => setRule({ value: e.target.value })} />
                    </Field>
                  ) : (
                    <Field label="Column">
                      <Select value={form.rule.compare_column} onChange={(e) => setRule({ compare_column: e.target.value })} options={[{ value: '', label: 'Select' }, ...cols.filter((c) => c.kind === 'numeric' && c.name !== form.rule.source).map((c) => ({ value: c.name, label: c.name }))]} />
                    </Field>
                  )}
                  <Field label="New target name">
                    <Input value={form.rule.name} onChange={(e) => setRule({ name: e.target.value })} placeholder="e.g. late" />
                  </Field>
                </div>
                {preview?.error && <div className="mt-4"><Alert type="error">{preview.error}</Alert></div>}
                {preview && !preview.error && (
                  <div className="mt-4 rounded-xl border border-[#d1d5db] bg-[#fafafa] p-4">
                    <div className="text-[14px]"><b>{preview.description}</b></div>
                    <div className="mt-3 flex h-6 overflow-hidden rounded-full bg-[#e9ebed] text-[12px] font-bold text-white">
                      <div className="flex items-center justify-center bg-[#d91515]" style={{ width: `${preview.positive_rate * 100}%` }}>{preview.positive_rate > 0.08 ? `Yes ${fmt.pct(preview.positive_rate, 0)}` : ''}</div>
                      <div className="flex flex-1 items-center justify-center bg-[#037f0c]">{preview.positive_rate < 0.92 ? `No ${fmt.pct(1 - preview.positive_rate, 0)}` : ''}</div>
                    </div>
                    <div className="mt-2 text-[13px] text-[#414d5c]">
                      {fmt.int(preview.positive)} Yes · {fmt.int(preview.negative)} No{preview.rows - preview.labelled ? ` · ${fmt.int(preview.rows - preview.labelled)} rows without a value stay unlabelled` : ''}. {form.rule.source} ranges {fmt.num(preview.source_stats.min, 1)} – {fmt.num(preview.source_stats.max, 1)} (median {fmt.num(preview.source_stats.median, 1)}).
                    </div>
                    {preview.warning && <div className="mt-3"><Alert type="warning">{preview.warning}</Alert></div>}
                    <div className="mt-1 text-[12.5px] text-[#5f6b7a]">
                      <b>{form.rule.source}</b> is removed from the features automatically - otherwise the model would just read the answer. New batches that include it are labelled with the same rule.
                    </div>
                  </div>
                )}
              </>
            )}
          </Container>

          <Container
            title="Step 4 · Features"
            description="Columns the model may use. IDs, free text and the timestamp are excluded by default."
            counter={`${form.features.size} selected`}
            padded={false}
          >
            <Table
              dense
              rowKey={(c) => c.name}
              items={cols}
              columns={[
                {
                  header: 'Use',
                  cell: (c) => (
                    <input
                      type="checkbox"
                      className="h-4 w-4 accent-[#0972d3]"
                      disabled={(form.mode === 'column' && c.name === form.target) || c.name === form.timestamp || (form.mode === 'rule' && c.name === form.rule.source)}
                      checked={form.features.has(c.name)}
                      onChange={() => toggle(c.name)}
                    />
                  ),
                },
                {
                  header: 'Column',
                  cell: (c) => (
                    <span className="font-semibold">
                      {c.name}
                      {form.mode === 'rule' && c.name === form.rule.source && <span className="ml-2 rounded bg-[#d91515] px-1.5 py-0.5 text-[11px] text-white">DEFINES TARGET</span>}
                      {form.mode === 'column' && c.name === form.target && <span className="ml-2 rounded bg-[#0f1b2d] px-1.5 py-0.5 text-[11px] text-white">TARGET</span>}
                      {c.name === form.timestamp && <span className="ml-2 rounded bg-[#5f6b7a] px-1.5 py-0.5 text-[11px] text-white">TIME</span>}
                    </span>
                  ),
                },
                { header: 'Detected type', cell: (c) => KIND_LABEL[c.kind], nowrap: true },
                { header: 'Missing', cell: (c) => `${c.missing_pct}%`, align: 'right' },
                { header: 'Distinct', cell: (c) => fmt.int(c.unique), align: 'right' },
                {
                  header: 'Profile',
                  cell: (c) =>
                    c.mean !== undefined ? (
                      <span className="text-[13px] text-[#414d5c]">min {fmt.num(c.min, 2)} · mean {fmt.num(c.mean, 2)} · max {fmt.num(c.max, 2)}</span>
                    ) : c.top_values ? (
                      <span className="text-[13px] text-[#414d5c]">{c.top_values.slice(0, 4).map((v) => v.value).join(', ')}{c.top_values.length > 4 ? ', …' : ''}</span>
                    ) : (
                      <span className="text-[13px] text-[#5f6b7a]">{c.suggested_role === 'id' ? 'Looks like an identifier' : '—'}</span>
                    ),
                },
              ]}
            />
          </Container>

          <Container title="Preview" description="First rows of the file" padded={false}>
            <PreviewTable preview={staged.preview} />
          </Container>

          <div className="flex justify-end gap-2">
            <Button variant="link" onClick={() => navigate('datasets')}>Cancel</Button>
            <Button variant="primary" loading={saving} disabled={(form.mode === 'column' ? !form.target : !(form.rule.source && form.rule.name && preview && !preview.error)) || form.features.size === 0 || !form.name} onClick={submit}>
              Create dataset
            </Button>
          </div>
        </>
      )}
    </>
  );
}

function ruleBody(r) {
  return {
    source: r.source,
    op: r.op,
    value: r.cmp === 'value' ? r.value : null,
    compare_column: r.cmp === 'column' ? r.compare_column : null,
    name: r.name,
  };
}

export function PreviewTable({ preview }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-[13px]">
        <thead>
          <tr className="border-b border-[#e9ebed] bg-[#fafafa]">
            {preview.columns.map((c) => (
              <th key={c} className="whitespace-nowrap px-3 py-2 font-bold text-[#414d5c]">{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {preview.rows.map((r, i) => (
            <tr key={i} className="border-b border-[#e9ebed] last:border-0">
              {r.map((v, j) => (
                <td key={j} className="whitespace-nowrap px-3 py-1.5 font-mono text-[12.5px]">{v === null ? <span className="text-[#8c8c94]">null</span> : String(v)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function DatasetDetail({ id }) {
  const res = useResource(() => studio.dataset(id), [id]);
  const { query } = useRoute();
  const qTab = query.get('tab') || 'overview';
  const [tab, setTab] = useState(qTab);
  useEffect(() => setTab(qTab), [qTab, id]);
  const [error, setError] = useState(null);
  const schemaRows = useMemo(() => res.data?.schema || [], [res.data]);

  const remove = async () => {
    if (!window.confirm('Delete this dataset? This cannot be undone.')) return;
    try {
      await studio.deleteDataset(id);
      navigate('datasets');
    } catch (e) {
      setError(e.message);
    }
  };

  return (
    <Loadable res={res} label="Loading dataset">
      {(d) => (
        <>
          <PageHeader
            crumbs={[{ label: 'Studio', to: '' }, { label: 'Datasets', to: 'datasets' }, { label: d.name }]}
            title={d.name}
            description={d.description}
            actions={
              <>
                <Button variant="danger" icon={Trash2} onClick={remove}>Delete</Button>
                <Button onClick={() => navigate(`jobs/new?dataset=${d.id}`)}>Create training job</Button>
                <Button variant="primary" onClick={() => navigate(`compare/new?dataset=${d.id}`)}>Compare algorithms</Button>
              </>
            }
          />
          {error && <Alert type="error" onDismiss={() => setError(null)}>{error}</Alert>}
          <Tabs
            active={tab}
            onChange={setTab}
            tabs={[
              { id: 'overview', label: 'Overview' },
              { id: 'schema', label: 'Schema', count: schemaRows.length },
              { id: 'preview', label: 'Preview' },
              { id: 'jobs', label: 'Training jobs', count: d.training_jobs.length },
            ]}
          />
          {tab === 'overview' && (
            <>
              <Container title="Dataset summary">
                <KeyValue
                  cols={4}
                  items={[
                    ['Dataset ID', <Mono>{d.id}</Mono>],
                    ['Rows', fmt.int(d.rows)],
                    ['Columns', d.columns],
                    ['File size', fmt.bytes(d.size_bytes)],
                    ['Target', <Mono>{d.config.target}</Mono>],
                    d.config.target_rule_text && ['Target rule', <span>{d.config.target_rule_text}</span>],
                    ['Positive class', <Mono>{d.config.positive_class}</Mono>],
                    ['Positive rate', fmt.pct(d.config.positive_rate)],
                    ['Labelled rows', fmt.int(d.config.labeled_rows)],
                    ['Timestamp', d.config.timestamp ? <Mono>{d.config.timestamp}</Mono> : 'None (random split)'],
                    ['Time range', d.time_range ? `${d.time_range[0]} → ${d.time_range[1]}` : '—'],
                    ['Created', fmt.date(d.created_at)],
                  ]}
                />
              </Container>
              <Container title="Features" counter={d.config.features.length}>
                <div className="flex flex-wrap gap-2">
                  {d.config.features.map((f) => (
                    <span key={f} className="rounded-full border border-[#d1d5db] bg-[#fafafa] px-3 py-1 text-[13px]">
                      <b>{f}</b> <span className="text-[#5f6b7a]">· {d.config.feature_types[f]}</span>
                    </span>
                  ))}
                </div>
              </Container>
            </>
          )}
          {tab === 'schema' && (
            <Container title="Inferred schema" padded={false}>
              <Table
                rowKey={(c) => c.name}
                items={schemaRows}
                columns={[
                  { header: 'Column', cell: (c) => <b>{c.name}</b> },
                  { header: 'Role', cell: (c) => (c.name === d.config.target ? 'Target' : c.name === d.config.timestamp ? 'Timestamp' : d.config.features.includes(c.name) ? `Feature (${d.config.feature_types[c.name]})` : 'Not used') },
                  { header: 'Detected type', cell: (c) => KIND_LABEL[c.kind] },
                  { header: 'Missing', cell: (c) => `${c.missing_pct}%`, align: 'right' },
                  { header: 'Distinct', cell: (c) => fmt.int(c.unique), align: 'right' },
                  { header: 'Mean', cell: (c) => fmt.num(c.mean, 3), align: 'right' },
                  { header: 'Std', cell: (c) => fmt.num(c.std, 3), align: 'right' },
                ]}
              />
            </Container>
          )}
          {tab === 'preview' && (
            <Container title="First 20 rows" padded={false}>
              <PreviewTable preview={d.preview} />
            </Container>
          )}
          {tab === 'jobs' && (
            <Container title="Training jobs using this dataset" padded={false}>
              <Table
                items={d.training_jobs}
                empty="No training jobs yet."
                onRowClick={(j) => navigate(`jobs/${j.id}`)}
                columns={[
                  { header: 'Name', cell: (j) => <Link to={`jobs/${j.id}`}>{j.name}</Link> },
                  { header: 'Status', cell: (j) => <StatusBadge status={j.status} /> },
                  { header: 'Algorithm', cell: (j) => ALGO_LABEL[j.algorithm] },
                  { header: 'Trigger', cell: (j) => j.trigger },
                  { header: 'Test F1', cell: (j) => fmt.num(j.f1), align: 'right' },
                ]}
              />
            </Container>
          )}
        </>
      )}
    </Loadable>
  );
}
