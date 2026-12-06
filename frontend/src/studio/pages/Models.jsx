import React, { useState } from 'react';
import { CheckCircle2, XCircle } from 'lucide-react';
import { studio } from '../api';
import {
  ALGO_LABEL, Alert, Button, Container, Field, Input, KeyValue, Link, Loadable, Mono, PageHeader, StatusBadge,
  Table, fmt, navigate, useResource,
} from '../ui';
import { ImportanceChart, MetricsTable } from './TrainingJobs';

export function GroupList() {
  const res = useResource(studio.groups, [], { pollMs: 5000 });
  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Model registry' }]}
        title="Model registry"
        description="Every training job registers an immutable, SHA-256 addressed model version with its metrics and lineage. Only Approved versions can be deployed."
      />
      <Container title="Model groups" counter={res.data?.length} padded={false}>
        <Loadable res={res}>
          {(items) => (
            <Table
              rowKey={(g) => g.group}
              items={items}
              empty={<>No models yet. <Link to="jobs/new">Run a training job</Link>.</>}
              onRowClick={(g) => navigate(`models/${encodeURIComponent(g.group)}`)}
              columns={[
                { header: 'Model group', cell: (g) => <Link to={`models/${encodeURIComponent(g.group)}`}>{g.group}</Link> },
                { header: 'Versions', cell: (g) => g.versions, align: 'right' },
                { header: 'Latest', cell: (g) => `v${g.latest_version}`, align: 'right' },
                { header: 'Approved', cell: (g) => g.approved, align: 'right' },
                { header: 'Pending approval', cell: (g) => (g.pending ? <span className="font-bold text-[#8d6605]">{g.pending}</span> : 0), align: 'right' },
                { header: 'Serving on', cell: (g) => g.serving_endpoints.join(', ') || '—' },
                { header: 'Updated', cell: (g) => fmt.ago(g.updated_at), nowrap: true },
              ]}
            />
          )}
        </Loadable>
      </Container>
    </>
  );
}

export function GroupDetail({ group }) {
  const res = useResource(() => studio.packages(group), [group], { pollMs: 5000 });
  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Model registry', to: 'models' }, { label: group }]}
        title={group}
        description="Versions in this group share a schema, so an endpoint can switch between them (deploy, promote, roll back)."
      />
      <Container title="Versions" counter={res.data?.length} padded={false}>
        <Loadable res={res}>
          {(items) => (
            <Table
              items={items}
              onRowClick={(p) => navigate(`models/packages/${p.id}`)}
              columns={[
                { header: 'Version', cell: (p) => <Link to={`models/packages/${p.id}`}>v{p.version}</Link> },
                { header: 'Approval', cell: (p) => <StatusBadge status={p.approval_status} />, nowrap: true },
                { header: 'Algorithm', cell: (p) => ALGO_LABEL[p.algorithm] },
                { header: 'Trigger', cell: (p) => p.lineage.trigger },
                { header: 'Test F1', cell: (p) => fmt.num(p.f1), align: 'right' },
                { header: 'Recall', cell: (p) => fmt.num(p.recall), align: 'right' },
                { header: 'ROC AUC', cell: (p) => fmt.num(p.roc_auc), align: 'right' },
                { header: 'SHA-256', cell: (p) => <Mono>{p.artifact_sha256.slice(0, 12)}</Mono> },
                { header: 'Created', cell: (p) => fmt.ago(p.created_at), nowrap: true },
              ]}
            />
          )}
        </Loadable>
      </Container>
    </>
  );
}

export function PackageDetail({ id }) {
  const res = useResource(() => studio.pkg(id), [id]);
  const [note, setNote] = useState('');
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);

  const decide = async (status) => {
    setBusy(status);
    setError(null);
    try {
      await studio.setApproval(id, status, note);
      setNote('');
      await res.reload();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <Loadable res={res} label="Loading model version">
      {(p) => {
        const gate = p.quality_gate;
        return (
          <>
            <PageHeader
              crumbs={[
                { label: 'Studio', to: '' },
                { label: 'Model registry', to: 'models' },
                { label: p.group, to: `models/${encodeURIComponent(p.group)}` },
                { label: `v${p.version}` },
              ]}
              title={`${p.group} · v${p.version}`}
              info={<StatusBadge status={p.approval_status} />}
              actions={
                p.approval_status === 'Approved' && (
                  <Button variant="primary" onClick={() => navigate(`endpoints/new?package=${p.id}`)}>Deploy to endpoint</Button>
                )
              }
            />
            {error && <Alert type="error" onDismiss={() => setError(null)}>{error}</Alert>}
            {p.approval_status === 'PendingManualApproval' && (
              <Container title="Review this version" description="Check the metrics below. Approving allows this version to be deployed.">
                <div className="flex flex-wrap items-end gap-3">
                  <div className="min-w-[280px] flex-1">
                    <Field label="Comment - optional">
                      <Input value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. Recall acceptable for Q1 campaign" />
                    </Field>
                  </div>
                  <Button variant="danger" icon={XCircle} loading={busy === 'Rejected'} onClick={() => decide('Rejected')}>Reject</Button>
                  <Button variant="primary" icon={CheckCircle2} loading={busy === 'Approved'} onClick={() => decide('Approved')}>Approve</Button>
                </div>
              </Container>
            )}
            {gate && gate.champion_metrics && (
              <Alert type={gate.is_promoted ? 'success' : 'warning'} title={`Quality gate vs. champion v${gate.champion_version}: ${gate.decision}`}>
                Champion F1 {fmt.num(gate.champion_metrics.f1)} → candidate F1 {fmt.num(gate.candidate_metrics.f1)} (ΔF1 {fmt.signed(gate.deltas?.f1_delta ?? gate.f1_delta)}), candidate recall {fmt.num(gate.candidate_metrics.recall)} on {fmt.int(gate.validation_rows)} newest labelled rows. {gate.reason}
              </Alert>
            )}
            <Container title="Version details">
              <KeyValue
                cols={4}
                items={[
                  ['Model package ID', <Mono>{p.id}</Mono>],
                  ['Algorithm', ALGO_LABEL[p.algorithm]],
                  ['Decision threshold', fmt.num(p.threshold, 3)],
                  ['Target', <span><Mono>{p.target}</Mono> = <Mono>{p.positive_class}</Mono></span>],
                  ['Artifact SHA-256', <Mono>{p.artifact_sha256.slice(0, 20)}…</Mono>],
                  ['Created', fmt.date(p.created_at)],
                  ['Serving on', p.serving_endpoints.length ? p.serving_endpoints.map((e) => <Link key={e.id} to={`endpoints/${e.id}`}>{e.name} </Link>) : 'Not deployed'],
                  ['Features', Object.keys(p.feature_types).length],
                ]}
              />
            </Container>
            <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
              <Container title="Metrics" padded={false}>
                <MetricsTable metrics={p.metrics} />
              </Container>
              <Container title="Lineage">
                <ol className="relative space-y-4 border-l-2 border-[#d1d5db] pl-5 text-[14px]">
                  <li>
                    <div className="font-bold">Dataset</div>
                    <Link to={`datasets/${p.lineage.dataset_id}`}>{p.lineage.dataset_name}</Link>
                    {p.lineage.extra_batches > 0 && <span className="text-[#5f6b7a]"> + {p.lineage.extra_batches} labelled production batch(es)</span>}
                  </li>
                  <li>
                    <div className="font-bold">Training job</div>
                    <Link to={`jobs/${p.lineage.training_job_id}`}>{p.training_job?.name || p.lineage.training_job_id}</Link>
                    <span className="text-[#5f6b7a]"> · {p.lineage.trigger}</span>
                  </li>
                  {p.lineage.parent_package_id && (
                    <li>
                      <div className="font-bold">Retrained from</div>
                      <Link to={`models/packages/${p.lineage.parent_package_id}`}>previous champion</Link>
                    </li>
                  )}
                  <li>
                    <div className="font-bold">Approval history</div>
                    {(p.approval_history || []).map((h, i) => (
                      <div key={i} className="text-[13px] text-[#414d5c]">
                        {fmt.date(h.at)} · <StatusBadge status={h.status} /> by <b>{h.by}</b>
                        {h.note ? ` · “${h.note}”` : ''}
                      </div>
                    ))}
                  </li>
                </ol>
              </Container>
            </div>
            <Container title="Feature importance">
              <ImportanceChart data={p.feature_importance} />
            </Container>
          </>
        );
      }}
    </Loadable>
  );
}
