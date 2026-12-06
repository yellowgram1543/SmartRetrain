import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, CheckCircle2, ChevronRight, Info, Loader2, TriangleAlert, X } from 'lucide-react';

/* ------------------------------------------------------------------ routing */
export function parseRoute() {
  const raw = window.location.hash.replace(/^#\/?/, '');
  const [path, query = ''] = raw.split('?');
  return { parts: path.split('/').filter(Boolean), query: new URLSearchParams(query) };
}

export function navigate(path) {
  window.location.hash = `#/${path.replace(/^\//, '')}`;
}

export function useRoute() {
  const [route, setRoute] = useState(parseRoute);
  useEffect(() => {
    const on = () => setRoute(parseRoute());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return route;
}

export function Link({ to, children, className = '' }) {
  return (
    <a href={`#/${to}`} className={`text-[#0b63ce] hover:underline ${className}`}>
      {children}
    </a>
  );
}

/* --------------------------------------------------------------------- data */
export function useResource(loader, deps = [], { pollMs = 0, pollWhile } = {}) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const loaderRef = useRef(loader);
  loaderRef.current = loader;
  const reload = useCallback(async () => {
    try {
      const data = await loaderRef.current();
      setState({ data, error: null, loading: false });
      return data;
    } catch (e) {
      setState((s) => ({ ...s, error: e.message, loading: false }));
      return null;
    }
  }, []);
  useEffect(() => {
    setState({ data: null, error: null, loading: true });
    reload();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  useEffect(() => {
    if (!pollMs) return undefined;
    if (pollWhile && state.data && !pollWhile(state.data)) return undefined;
    const t = setInterval(reload, pollMs);
    return () => clearInterval(t);
  }, [pollMs, pollWhile, state.data, reload]);
  return { ...state, reload };
}

/* ---------------------------------------------------------------- formatting */
export const fmt = {
  date(iso) {
    if (!iso) return '—';
    const d = new Date(iso);
    return d.toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
  },
  ago(iso) {
    if (!iso) return '—';
    const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
    if (s < 60) return `${Math.round(s)}s ago`;
    if (s < 3600) return `${Math.round(s / 60)} min ago`;
    if (s < 86400) return `${Math.round(s / 3600)} h ago`;
    return `${Math.round(s / 86400)} d ago`;
  },
  num: (v, d = 4) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toFixed(d)),
  int: (v) => (v === null || v === undefined ? '—' : Number(v).toLocaleString()),
  pct: (v, d = 1) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(d)}%`),
  usd(v) {
    if (v === null || v === undefined) return '—';
    if (v === 0) return '$0.00';
    if (v < 0.01) return `$${v.toFixed(6)}`;
    return `$${v.toFixed(2)}`;
  },
  bytes(n) {
    if (!n && n !== 0) return '—';
    if (n < 1024) return `${n} B`;
    if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1024 ** 2).toFixed(1)} MB`;
  },
  secs: (v) => (v === null || v === undefined ? '—' : v < 60 ? `${v.toFixed(2)} s` : `${(v / 60).toFixed(1)} min`),
  signed: (v, d = 4) => (v === null || v === undefined ? '—' : `${v >= 0 ? '+' : ''}${Number(v).toFixed(d)}`),
};

export const ALGO_LABEL = {
  random_forest: 'Random Forest',
  gradient_boosting: 'Gradient Boosting',
  logistic_regression: 'Logistic Regression',
};

/* ------------------------------------------------------------------ widgets */
export function Button({ variant = 'normal', icon: Icon, loading, disabled, children, className = '', ...rest }) {
  const styles = {
    primary: 'bg-[#0972d3] hover:bg-[#065bb0] text-white border-[#0972d3] font-bold',
    normal: 'bg-white hover:bg-[#f2f8fd] text-[#0b63ce] border-[#0b63ce] font-bold',
    danger: 'bg-white hover:bg-[#fff1f0] text-[#d13212] border-[#d13212] font-bold',
    link: 'bg-transparent border-transparent text-[#0b63ce] hover:underline font-semibold px-1',
  };
  return (
    <button
      type="button"
      disabled={disabled || loading}
      className={`inline-flex items-center gap-1.5 rounded-full border-2 px-4 py-1.5 text-[13px] transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${styles[variant]} ${className}`}
      {...rest}
    >
      {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : Icon ? <Icon className="h-3.5 w-3.5" /> : null}
      {children}
    </button>
  );
}

const STATUS_STYLES = {
  green: 'text-[#037f0c]',
  blue: 'text-[#0972d3]',
  red: 'text-[#d91515]',
  amber: 'text-[#8d6605]',
  grey: 'text-[#5f6b7a]',
};
const STATUS_MAP = {
  InService: ['green', 'In service'], Completed: ['green', 'Completed'], Approved: ['green', 'Approved'],
  PROMOTED: ['green', 'Promoted'], SKIP: ['grey', 'Skip'], healthy: ['green', 'Healthy'], stable: ['green', 'Stable'],
  Creating: ['blue', 'Creating'], Updating: ['blue', 'Updating'], InProgress: ['blue', 'In progress'],
  Pending: ['blue', 'Pending'], WAIT: ['amber', 'Wait'], moderate: ['amber', 'Moderate'],
  PendingManualApproval: ['amber', 'Pending approval'], APPROVE_RETRAINING: ['blue', 'Retrain approved'],
  Failed: ['red', 'Failed'], Rejected: ['red', 'Rejected'], REJECTED: ['red', 'Rejected'],
  drift_detected: ['red', 'Drift detected'], degraded: ['red', 'Degraded'], critical: ['red', 'Critical'],
  unlabeled: ['grey', 'No labels'], uninformative: ['grey', 'Not monitored'], error: ['red', 'Error'],
};

export function StatusBadge({ status }) {
  const [tone, label] = STATUS_MAP[status] || ['grey', status ?? '—'];
  const Icon = tone === 'green' ? CheckCircle2 : tone === 'red' ? AlertCircle : tone === 'amber' ? TriangleAlert
    : tone === 'blue' && /progress|Pending|Creating|Updating/i.test(status || '') ? Loader2 : Info;
  const spin = Icon === Loader2 ? 'animate-spin' : '';
  return (
    <span className={`inline-flex items-center gap-1 text-[13px] font-semibold ${STATUS_STYLES[tone]}`}>
      <Icon className={`h-3.5 w-3.5 ${spin}`} />
      {label}
    </span>
  );
}

export function Breadcrumbs({ items }) {
  return (
    <nav className="mb-2 flex flex-wrap items-center gap-1 text-[13px] text-[#5f6b7a]">
      {items.map((it, i) => (
        <span key={i} className="flex items-center gap-1">
          {i > 0 && <ChevronRight className="h-3 w-3" />}
          {it.to ? <Link to={it.to}>{it.label}</Link> : <span>{it.label}</span>}
        </span>
      ))}
    </nav>
  );
}

export function PageHeader({ title, description, actions, crumbs, info }) {
  return (
    <div className="mb-5">
      {crumbs && <Breadcrumbs items={crumbs} />}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="text-[26px] font-bold leading-tight text-[#0f141a]">
            {title}
            {info && <span className="ml-2 align-middle text-[13px] font-normal text-[#5f6b7a]">{info}</span>}
          </h1>
          {description && <p className="mt-1 max-w-3xl text-[14px] text-[#5f6b7a]">{description}</p>}
        </div>
        {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
      </div>
    </div>
  );
}

export function Container({ title, description, actions, children, counter, padded = true, className = '' }) {
  return (
    <section className={`mb-5 rounded-2xl border border-[#d1d5db] bg-white shadow-[0_1px_1px_rgba(0,28,36,0.1)] ${className}`}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-3 border-b border-[#e9ebed] px-5 py-3.5">
          <div>
            <h2 className="text-[17px] font-bold text-[#0f141a]">
              {title}
              {counter !== undefined && <span className="ml-1.5 font-normal text-[#5f6b7a]">({counter})</span>}
            </h2>
            {description && <p className="mt-0.5 text-[13px] text-[#5f6b7a]">{description}</p>}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={padded ? 'px-5 py-4' : ''}>{children}</div>
    </section>
  );
}

export function KeyValue({ items, cols = 3 }) {
  const grid = { 2: 'md:grid-cols-2', 3: 'md:grid-cols-3', 4: 'md:grid-cols-4' }[cols];
  return (
    <dl className={`grid grid-cols-1 gap-x-8 gap-y-4 ${grid}`}>
      {items.filter(Boolean).map(([k, v], i) => (
        <div key={i} className="min-w-0">
          <dt className="text-[13px] font-bold text-[#414d5c]">{k}</dt>
          <dd className="mt-0.5 break-words text-[14px] text-[#0f141a]">{v ?? '—'}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Table({ columns, items, empty = 'No resources', onRowClick, rowKey = (r) => r.id, dense }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-left text-[14px]">
        <thead>
          <tr className="border-b border-[#e9ebed] bg-[#fafafa]">
            {columns.map((c) => (
              <th key={c.header} className={`whitespace-nowrap px-4 py-2.5 text-[13px] font-bold text-[#414d5c] ${c.align === 'right' ? 'text-right' : ''}`}>
                {c.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {(!items || items.length === 0) && (
            <tr>
              <td colSpan={columns.length} className="px-4 py-10 text-center text-[14px] text-[#5f6b7a]">
                {empty}
              </td>
            </tr>
          )}
          {items?.map((r, i) => (
            <tr
              key={rowKey(r, i)}
              onClick={onRowClick ? () => onRowClick(r) : undefined}
              className={`border-b border-[#e9ebed] last:border-0 ${onRowClick ? 'cursor-pointer hover:bg-[#f2f8fd]' : ''}`}
            >
              {columns.map((c) => (
                <td key={c.header} className={`${dense ? 'py-1.5' : 'py-2.5'} px-4 align-top ${c.align === 'right' ? 'text-right tabular-nums' : ''} ${c.nowrap ? 'whitespace-nowrap' : ''}`}>
                  {c.cell(r, i)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Tabs({ tabs, active, onChange }) {
  return (
    <div className="mb-4 flex gap-1 overflow-x-auto border-b border-[#d1d5db]">
      {tabs.map((t) => (
        <button
          key={t.id}
          type="button"
          onClick={() => onChange(t.id)}
          className={`-mb-px whitespace-nowrap border-b-[3px] px-4 py-2 text-[14px] font-bold transition-colors ${
            active === t.id ? 'border-[#0972d3] text-[#0972d3]' : 'border-transparent text-[#414d5c] hover:text-[#0972d3]'
          }`}
        >
          {t.label}
          {t.count !== undefined && <span className="ml-1 font-normal text-[#5f6b7a]">({t.count})</span>}
        </button>
      ))}
    </div>
  );
}

export function Alert({ type = 'info', title, children, onDismiss, action }) {
  const tone = {
    info: ['border-[#0972d3] bg-[#f2f8fd]', Info, 'text-[#0972d3]'],
    success: ['border-[#037f0c] bg-[#f2fcf3]', CheckCircle2, 'text-[#037f0c]'],
    warning: ['border-[#8d6605] bg-[#fffce9]', TriangleAlert, 'text-[#8d6605]'],
    error: ['border-[#d91515] bg-[#fff7f7]', AlertCircle, 'text-[#d91515]'],
  }[type];
  const Icon = tone[1];
  return (
    <div className={`mb-4 flex gap-3 rounded-xl border-2 px-4 py-3 ${tone[0]}`}>
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${tone[2]}`} />
      <div className="min-w-0 flex-1 text-[14px] text-[#0f141a]">
        {title && <div className="font-bold">{title}</div>}
        {children && <div className={title ? 'mt-0.5' : ''}>{children}</div>}
      </div>
      {action}
      {onDismiss && (
        <button type="button" onClick={onDismiss} className="text-[#5f6b7a] hover:text-[#0f141a]" aria-label="Dismiss">
          <X className="h-4 w-4" />
        </button>
      )}
    </div>
  );
}

export function Field({ label, description, children, error }) {
  return (
    <label className="block">
      <span className="block text-[14px] font-bold text-[#0f141a]">{label}</span>
      {description && <span className="mb-1 block text-[13px] text-[#5f6b7a]">{description}</span>}
      <div className="mt-1">{children}</div>
      {error && <span className="mt-1 block text-[13px] text-[#d91515]">{error}</span>}
    </label>
  );
}

const inputCls =
  'w-full rounded-lg border-2 border-[#8c8c94] bg-white px-2.5 py-1.5 text-[14px] text-[#0f141a] outline-none focus:border-[#0972d3] focus:ring-1 focus:ring-[#0972d3]';

export function Input(props) {
  return <input {...props} className={`${inputCls} ${props.className || ''}`} />;
}

export function Select({ options, ...props }) {
  return (
    <select {...props} className={`${inputCls} ${props.className || ''}`}>
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  );
}

export function Toggle({ checked, onChange, label, description }) {
  return (
    <label className="flex cursor-pointer items-start gap-3">
      <span
        onClick={(e) => {
          e.preventDefault();
          onChange(!checked);
        }}
        className={`relative mt-0.5 inline-block h-5 w-9 shrink-0 rounded-full transition-colors ${checked ? 'bg-[#0972d3]' : 'bg-[#8c8c94]'}`}
      >
        <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition-all ${checked ? 'left-[18px]' : 'left-0.5'}`} />
      </span>
      <span>
        <span className="block text-[14px] font-bold text-[#0f141a]">{label}</span>
        {description && <span className="block text-[13px] text-[#5f6b7a]">{description}</span>}
      </span>
    </label>
  );
}

export function Spinner({ label = 'Loading' }) {
  return (
    <div className="flex items-center gap-2 py-10 text-[14px] text-[#5f6b7a]">
      <Loader2 className="h-4 w-4 animate-spin" /> {label}…
    </div>
  );
}

export function Loadable({ res, children, label }) {
  if (res.loading && !res.data) return <Spinner label={label} />;
  if (res.error && !res.data) return <Alert type="error" title="Could not load">{res.error}</Alert>;
  return children(res.data);
}

export function Mono({ children }) {
  return <code className="rounded bg-[#f4f4f4] px-1 py-0.5 font-mono text-[12.5px] text-[#0f141a]">{children}</code>;
}

export function Stat({ label, value, sub, tone }) {
  const color = { good: 'text-[#037f0c]', bad: 'text-[#d91515]', warn: 'text-[#8d6605]' }[tone] || 'text-[#0f141a]';
  return (
    <div>
      <div className="text-[13px] font-bold text-[#414d5c]">{label}</div>
      <div className={`mt-0.5 text-[26px] font-light leading-tight ${color}`}>{value}</div>
      {sub && <div className="text-[12.5px] text-[#5f6b7a]">{sub}</div>}
    </div>
  );
}

export function Modal({ title, children, footer, onClose, wide }) {
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-[#0f1b2d]/50 px-4 py-12" onClick={onClose}>
      <div
        className={`w-full ${wide ? 'max-w-3xl' : 'max-w-xl'} rounded-2xl bg-white shadow-2xl`}
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
      >
        <header className="flex items-start justify-between border-b border-[#e9ebed] px-6 py-4">
          <h2 className="text-[19px] font-bold text-[#0f141a]">{title}</h2>
          <button type="button" onClick={onClose} className="text-[#5f6b7a] hover:text-[#0f141a]" aria-label="Close">
            <X className="h-5 w-5" />
          </button>
        </header>
        <div className="px-6 py-5">{children}</div>
        {footer && <footer className="flex justify-end gap-2 border-t border-[#e9ebed] px-6 py-4">{footer}</footer>}
      </div>
    </div>
  );
}
