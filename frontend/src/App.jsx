import React, { useEffect, useState } from 'react';
import DemoApp from './DemoApp';
import Console from './studio/Console';

/**
 * Top-level switch:
 *   #/demo/...  -> the original guided SmartRetrain demo (fixed FreshRetail walkthrough)
 *   anything else -> SmartRetrain Studio, the bring-your-own-data console
 * Old demo links (#/overview, #/dataset, #/training, #/batches) still open the demo.
 */
const LEGACY = /^#\/?(overview|dataset|dataset-validation|training|model-training|batches|batch-simulation)\/?$/i;

function isDemo() {
  return /^#\/?demo(\/|$)/i.test(window.location.hash) || LEGACY.test(window.location.hash);
}

export default function App() {
  const [demo, setDemo] = useState(isDemo);
  useEffect(() => {
    const on = () => setDemo(isDemo());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return demo ? <DemoApp /> : <Console />;
}
