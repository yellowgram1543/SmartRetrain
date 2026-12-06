/** SmartRetrain Studio API client (/api/v2). */

const BASE = '/api/v2';

async function request(path, { method = 'GET', body, form } = {}) {
  const init = { method, headers: {} };
  if (form) {
    init.body = form;
  } else if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }
  const res = await fetch(`${BASE}${path}`, init);
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join('; ')
      : data.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return data;
}

function upload(path, file) {
  const form = new FormData();
  form.append('file', file);
  return request(path, { method: 'POST', form });
}

export const studio = {
  summary: () => request('/summary'),
  options: () => request('/options'),
  samples: () => request('/samples'),
  sampleUrl: (key, file) => `${BASE}/samples/${key}/${file}`,
  importSample: (key) => request(`/samples/${key}/import`, { method: 'POST' }),

  inspectDataset: (file) => upload('/datasets/inspect', file),
  createDataset: (body) => request('/datasets', { method: 'POST', body }),
  datasets: () => request('/datasets'),
  dataset: (id) => request(`/datasets/${id}`),
  deleteDataset: (id) => request(`/datasets/${id}`, { method: 'DELETE' }),

  targetPreview: (upload_id, rule) => request('/datasets/target-preview', { method: 'POST', body: { upload_id, rule } }),
  estimate: (id, instance_type, algorithms) =>
    request(`/datasets/${id}/estimate?instance_type=${instance_type}&algorithms=${algorithms.join(',')}`),
  createComparison: (body) => request('/comparisons', { method: 'POST', body }),
  comparisons: () => request('/comparisons'),
  comparison: (id) => request(`/comparisons/${id}`),
  chooseInComparison: (id, model_package_id) =>
    request(`/comparisons/${id}/choose`, { method: 'POST', body: { model_package_id } }),
  retrainPreview: (id, algorithm) => request(`/endpoints/${id}/retrain-preview${algorithm ? `?algorithm=${algorithm}` : ''}`),

  createJob: (body) => request('/training-jobs', { method: 'POST', body }),
  jobs: () => request('/training-jobs'),
  job: (id) => request(`/training-jobs/${id}`),

  groups: () => request('/model-groups'),
  packages: (group) => request(`/model-packages${group ? `?group=${encodeURIComponent(group)}` : ''}`),
  pkg: (id) => request(`/model-packages/${id}`),
  setApproval: (id, status, note = '') =>
    request(`/model-packages/${id}/approval`, { method: 'POST', body: { status, note } }),

  createEndpoint: (body) => request('/endpoints', { method: 'POST', body }),
  endpoints: () => request('/endpoints'),
  endpoint: (id) => request(`/endpoints/${id}`),
  deleteEndpoint: (id) => request(`/endpoints/${id}`, { method: 'DELETE' }),
  updateMonitoring: (id, monitoring) =>
    request(`/endpoints/${id}/monitoring`, { method: 'PATCH', body: { monitoring } }),
  deploy: (id, model_package_id) => request(`/endpoints/${id}/deploy`, { method: 'POST', body: { model_package_id } }),
  rollback: (id) => request(`/endpoints/${id}/rollback`, { method: 'POST' }),
  invoke: (id, instances) => request(`/endpoints/${id}/invocations`, { method: 'POST', body: { instances } }),
  uploadBatch: (id, file) => upload(`/endpoints/${id}/batches`, file),
  monitoring: (id) => request(`/endpoints/${id}/monitoring`),
  predictionsUrl: (id, batch) => `${BASE}/endpoints/${id}/batches/${batch}/predictions`,
  retrain: (id, algorithm) => request(`/endpoints/${id}/retrain`, { method: 'POST', body: { algorithm: algorithm || null } }),
};
