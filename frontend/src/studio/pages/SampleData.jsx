import React, { useState } from 'react';
import { Download } from 'lucide-react';
import { studio } from '../api';
import { Alert, Button, Container, Loadable, Mono, PageHeader, Table, fmt, navigate, useResource } from '../ui';

export default function SampleData() {
  const res = useResource(studio.samples, []);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);

  const importSample = async (key) => {
    setBusy(key);
    setError(null);
    try {
      const ds = await studio.importSample(key);
      navigate(`datasets/${ds.id}`);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  };

  return (
    <>
      <PageHeader
        crumbs={[{ label: 'Studio', to: '' }, { label: 'Getting started' }]}
        title="Getting started"
        description="No data of your own yet? These samples are ordinary CSV files. Download them, look inside, and upload them exactly as a company would upload its own data."
      />
      <Container title="The workflow in 6 steps">
        <ol className="list-decimal space-y-1.5 pl-5 text-[14px] text-[#0f141a]">
          <li><b>Create a dataset</b> from the training CSV (or press <i>Import as dataset</i> below to skip the upload form). For the delivery sample, choose <i>Create yes/no from a number column</i>: late = delivery_minutes more than 45.</li>
          <li><b>Compare algorithms</b> on that dataset: the estimated cost is shown before anything runs. Each algorithm trains once.</li>
          <li><b>Choose</b> the best one (Studio recommends it). That approves its version and rejects the others; future retrains reuse only this algorithm.</li>
          <li><b>Create an endpoint</b> from the approved package and test it with a single record.</li>
          <li>On the endpoint's <b>Monitoring</b> tab, upload the batch files <b>in order</b>. Each batch is scored, checked for drift and accuracy decay, and passed to the cost-aware policy gate.</li>
          <li>When retraining is approved, Studio retrains, runs the <b>quality gate</b>, and promotes the new version only if it is measurably better. With automatic retraining switched off, you read the analytics and press <b>Retrain…</b> yourself; a confirmation shows the algorithm, data and cost first. You can roll back at any time.</li>
        </ol>
      </Container>
      {error && <Alert type="error" title="Import failed" onDismiss={() => setError(null)}>{error}</Alert>}
      <Loadable res={res} label="Loading samples">
        {(samples) =>
          samples.map((s) => (
            <Container
              key={s.key}
              title={s.title}
              description={s.description}
              actions={<Button variant="primary" loading={busy === s.key} onClick={() => importSample(s.key)}>Import as dataset</Button>}
              padded={false}
            >
              <div className="border-b border-[#e9ebed] px-5 py-3 text-[13px] text-[#414d5c]">
                {s.target_rule ? <>Target built from a number: <Mono>{s.target_rule.name}</Mono> = Yes when <Mono>{s.target_rule.source}</Mono> {s.target_rule.op} {s.target_rule.value}</> : <>Target <Mono>{s.target}</Mono> (positive = <Mono>{s.positive_class}</Mono>)</>} · timestamp <Mono>{s.timestamp}</Mono> · {s.features.length} features
              </div>
              <Table
                rowKey={(f) => f.file}
                items={s.files}
                columns={[
                  { header: 'File', cell: (f) => <Mono>{f.file}</Mono>, nowrap: true },
                  { header: 'Use', cell: (f) => (f.file === 'training.csv' ? <b>{f.label}</b> : `Production batch: ${f.label}`) },
                  { header: 'Rows', cell: (f) => fmt.int(f.rows), align: 'right' },
                  {
                    header: '',
                    cell: (f) => (
                      <a href={studio.sampleUrl(s.key, f.file)} className="inline-flex items-center gap-1 font-semibold text-[#0b63ce] hover:underline" download>
                        <Download className="h-3.5 w-3.5" /> Download
                      </a>
                    ),
                    align: 'right',
                  },
                ]}
              />
            </Container>
          ))
        }
      </Loadable>
    </>
  );
}
