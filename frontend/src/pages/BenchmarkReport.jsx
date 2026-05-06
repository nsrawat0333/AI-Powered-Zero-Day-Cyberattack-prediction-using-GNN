import React, { useEffect, useMemo, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AlertTriangle, BarChart3, CheckCircle2, Gauge, PlayCircle } from 'lucide-react';
import { getDatasets, runPaperBenchmark } from '../utils/api';

const benchmarkDefaults = ['nf-bot-iot', 'nf-ton-iot', 'bot-iot', 'ton-iot'];

const BenchmarkReport = () => {
  const [datasets, setDatasets] = useState({});
  const [selectedDatasets, setSelectedDatasets] = useState(benchmarkDefaults);
  const [epochs, setEpochs] = useState(2);
  const [maxSamples, setMaxSamples] = useState(8000);
  const [runtimeCompare, setRuntimeCompare] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [benchmark, setBenchmark] = useState(null);
  const [focusDataset, setFocusDataset] = useState('');

  useEffect(() => {
    getDatasets().then((data) => {
      if (!data || data.error || !data.datasets) return;
      setDatasets(data.datasets);
      const available = benchmarkDefaults.filter((name) => data.datasets[name]);
      setSelectedDatasets(available.length > 0 ? available : Object.keys(data.datasets));
    });
  }, []);

  useEffect(() => {
    if (!benchmark) return;
    const first = benchmark?.evaluation_table?.[0]?.dataset || '';
    if (first) setFocusDataset(first);
  }, [benchmark]);

  const toggleDataset = (name) => {
    setSelectedDatasets((prev) => {
      if (prev.includes(name)) return prev.filter((item) => item !== name);
      return [...prev, name];
    });
  };

  const runBenchmark = async () => {
    if (selectedDatasets.length === 0) {
      setError('Select at least one dataset to run benchmark.');
      return;
    }

    setLoading(true);
    setError(null);
    setBenchmark(null);

    const response = await runPaperBenchmark({
      datasets: selectedDatasets,
      classification: 'binary',
      epochs,
      max_samples: maxSamples,
      learning_rate: 0.001,
      hidden_dim: 128,
      sampling_mode: 'non_uniform',
      loss_name: 'focal',
      threshold_tuning: true,
      threshold_objective: 'f1',
      num_layers: 3,
      use_batchnorm: true,
      runtime_compare: runtimeCompare,
      runtime_compare_epochs: 1,
      seed_edges_per_batch: 1024,
      neighbors_per_hop: 12,
      hops: 2,
      min_seeds_per_missing_class: 12,
      preserve_top_k: 3,
    });

    if (!response || response.error || response.status === 'error') {
      setError(response?.error || response?.message || 'Benchmark failed.');
      setLoading(false);
      return;
    }

    setBenchmark(response);
    setLoading(false);
  };

  const evaluationRows = benchmark?.evaluation_table || [];

  const f1Data = useMemo(
    () =>
      (benchmark?.f1_comparison || []).map((row) => ({
        dataset: row.dataset,
        achieved: Number(row.achieved_f1 || 0),
        target: Number(row.target_f1 ?? 0),
      })),
    [benchmark],
  );

  const prCurveData = benchmark?.pr_curves?.[focusDataset] || [];
  const confusionMatrix = benchmark?.confusion_matrices?.[focusDataset]?.matrix || [];
  const confusionLabels = benchmark?.confusion_matrices?.[focusDataset]?.label_names || ['Benign', 'Attack'];

  const samplingRows = useMemo(() => {
    const payload = benchmark?.sampling_comparison?.[focusDataset];
    if (!payload) return [];

    const pretty = {
      none: 'Full Batch',
      uniform: 'Uniform',
      non_uniform: 'Non-Uniform',
    };

    return Object.entries(payload).map(([mode, metrics]) => ({
      mode: pretty[mode] || mode,
      time: Number(metrics.total_time_sec || 0),
      speedup: Number(metrics.speedup_vs_full_batch || 0),
      accuracy: Number(metrics.final_test_accuracy || 0),
      recall: Number(metrics.final_test_recall || 0),
      f1: Number(metrics.final_test_f1 || 0),
    }));
  }, [benchmark, focusDataset]);

  return (
    <div className="animate-fade-in">
      <header className="mb-4">
        <h1 style={{ fontSize: '2rem' }}>
          <BarChart3 size={28} style={{ display: 'inline', verticalAlign: 'middle', marginRight: '0.5rem', color: 'var(--acc-cyan)' }} />
          Paper Benchmark Reproduction
        </h1>
        <p className="text-secondary">Run multi-dataset benchmark and compare against reported E-GraphSAGE targets.</p>
      </header>

      <div className="grid-cols-2 mb-4">
        <div className="glass-card">
          <h3 className="mb-4">Benchmark Configuration</h3>

          <div className="mb-4">
            <p className="text-secondary mb-2">Datasets</p>
            <div className="flex" style={{ flexWrap: 'wrap', gap: '0.75rem' }}>
              {Object.keys(datasets).map((name) => (
                <label key={name} className="flex items-center gap-2" style={{ cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={selectedDatasets.includes(name)}
                    onChange={() => toggleDataset(name)}
                  />
                  <span>{datasets[name]?.name || name}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="grid-cols-2 mb-4" style={{ gap: '0.75rem' }}>
            <div>
              <label className="text-secondary mb-2" style={{ display: 'block' }}>Epochs</label>
              <input
                className="btn"
                type="number"
                min={1}
                max={30}
                value={epochs}
                onChange={(e) => setEpochs(Math.max(1, Number(e.target.value || 1)))}
                style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
              />
            </div>
            <div>
              <label className="text-secondary mb-2" style={{ display: 'block' }}>Max Samples / Dataset</label>
              <input
                className="btn"
                type="number"
                min={1000}
                max={80000}
                value={maxSamples}
                onChange={(e) => setMaxSamples(Math.max(1000, Number(e.target.value || 1000)))}
                style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
              />
            </div>
          </div>

          <div className="mb-4 flex items-center gap-2">
            <input
              id="runtime-benchmark"
              type="checkbox"
              checked={runtimeCompare}
              onChange={(e) => setRuntimeCompare(e.target.checked)}
            />
            <label htmlFor="runtime-benchmark" className="text-secondary">Include sampling runtime comparison</label>
          </div>

          <button className="btn btn-primary" style={{ width: '100%' }} onClick={runBenchmark} disabled={loading}>
            <PlayCircle size={16} />
            {loading ? 'Running Benchmark...' : 'Run Paper Benchmark'}
          </button>

          {error && (
            <div className="mt-4 flex items-center gap-2" style={{
              padding: '0.75rem 1rem',
              background: 'rgba(255,51,102,0.08)',
              borderRadius: '8px',
              border: '1px solid rgba(255,51,102,0.2)',
            }}>
              <AlertTriangle size={16} className="text-red" />
              <span className="text-red" style={{ fontSize: '0.85rem' }}>{error}</span>
            </div>
          )}
        </div>

        <div className="glass-card">
          <h3 className="mb-4">Benchmark Objective</h3>
          <p className="text-secondary mb-2">Primary goals of this run:</p>
          <div className="flex" style={{ flexDirection: 'column', gap: '0.6rem' }}>
            <div className="flex items-center gap-2"><CheckCircle2 size={16} className="text-green" /> Match paper-level metrics table</div>
            <div className="flex items-center gap-2"><CheckCircle2 size={16} className="text-green" /> Improve recall and F1 under non-uniform sampling</div>
            <div className="flex items-center gap-2"><CheckCircle2 size={16} className="text-green" /> Compare full, uniform, and non-uniform runtime/performance</div>
            <div className="flex items-center gap-2"><CheckCircle2 size={16} className="text-green" /> Export confusion matrix and PR curve diagnostics</div>
          </div>
        </div>
      </div>

      {benchmark && (
        <>
          <div className="glass-card mb-4">
            <h3 className="mb-4">Evaluation Table (Paper-style)</h3>
            <div className="data-table-wrapper" style={{ border: 'none' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>FAR</th>
                    <th>Target Acc</th>
                    <th>Target F1</th>
                    <th>Delta Acc</th>
                    <th>Delta F1</th>
                  </tr>
                </thead>
                <tbody>
                  {evaluationRows.map((row) => (
                    <tr key={`row-${row.dataset}`}>
                      <td>{row.dataset}</td>
                      <td className="mono">{(Number(row.accuracy || 0) * 100).toFixed(2)}%</td>
                      <td className="mono">{(Number(row.precision || 0) * 100).toFixed(2)}%</td>
                      <td className="mono">{(Number(row.recall || 0) * 100).toFixed(2)}%</td>
                      <td className="mono">{(Number(row.f1_score || 0) * 100).toFixed(2)}%</td>
                      <td className="mono">{row.far === null || row.far === undefined ? '-' : `${(Number(row.far) * 100).toFixed(2)}%`}</td>
                      <td className="mono">{row.target_accuracy === null || row.target_accuracy === undefined ? '-' : `${(Number(row.target_accuracy) * 100).toFixed(2)}%`}</td>
                      <td className="mono">{row.target_f1_score === null || row.target_f1_score === undefined ? '-' : `${(Number(row.target_f1_score) * 100).toFixed(2)}%`}</td>
                      <td className={`mono ${Number(row.delta_accuracy || 0) >= 0 ? 'text-green' : 'text-red'}`}>
                        {row.delta_accuracy === null || row.delta_accuracy === undefined ? '-' : `${(Number(row.delta_accuracy) * 100).toFixed(2)}%`}
                      </td>
                      <td className={`mono ${Number(row.delta_f1_score || 0) >= 0 ? 'text-green' : 'text-red'}`}>
                        {row.delta_f1_score === null || row.delta_f1_score === undefined ? '-' : `${(Number(row.delta_f1_score) * 100).toFixed(2)}%`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid-cols-2 mb-4">
            <div className="glass-card">
              <h3 className="mb-4">F1 Comparison (Achieved vs Target)</h3>
              <div style={{ width: '100%', height: 300 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={f1Data}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                    <XAxis dataKey="dataset" stroke="var(--text-secondary)" />
                    <YAxis stroke="var(--text-secondary)" domain={[0, 1]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }}
                      formatter={(value, name) => [`${(Number(value) * 100).toFixed(2)}%`, name]}
                    />
                    <Legend />
                    <Bar dataKey="achieved" name="Achieved F1" fill="var(--acc-cyan)" />
                    <Bar dataKey="target" name="Target F1" fill="var(--neon-red)" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card">
              <h3 className="mb-4">Focus Dataset Diagnostics</h3>
              <select
                className="btn mb-4"
                style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
                value={focusDataset}
                onChange={(e) => setFocusDataset(e.target.value)}
              >
                {(benchmark?.evaluation_table || []).map((row) => (
                  <option key={row.dataset} value={row.dataset}>{row.dataset}</option>
                ))}
              </select>

              <div className="data-table-wrapper" style={{ border: 'none' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Actual / Pred</th>
                      {confusionLabels.map((label) => (
                        <th key={`lbl-${label}`}>{label}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {confusionMatrix.map((row, rowIdx) => (
                      <tr key={`cm-${rowIdx}`}>
                        <td>{confusionLabels[rowIdx] || `Class ${rowIdx}`}</td>
                        {row.map((value, colIdx) => (
                          <td key={`cm-cell-${rowIdx}-${colIdx}`} className="mono">{value}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="grid-cols-2 mb-4">
            <div className="glass-card">
              <h3 className="mb-4">Precision-Recall Curve</h3>
              <div style={{ width: '100%', height: 300 }}>
                {prCurveData.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={prCurveData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                      <XAxis dataKey="recall" type="number" domain={[0, 1]} stroke="var(--text-secondary)" />
                      <YAxis dataKey="precision" type="number" domain={[0, 1]} stroke="var(--text-secondary)" />
                      <Tooltip
                        contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }}
                        formatter={(value, name) => [Number(value).toFixed(4), name]}
                      />
                      <Line type="monotone" dataKey="precision" stroke="var(--acc-cyan)" dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <p className="text-secondary">PR curve unavailable for this dataset/result.</p>
                )}
              </div>
            </div>

            <div className="glass-card">
              <h3 className="mb-4">
                <Gauge size={18} style={{ verticalAlign: 'middle', marginRight: '0.4rem' }} />
                Sampling Comparison ({focusDataset || 'N/A'})
              </h3>

              {samplingRows.length > 0 ? (
                <>
                  <div style={{ width: '100%', height: 240 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={samplingRows}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                        <XAxis dataKey="mode" stroke="var(--text-secondary)" />
                        <YAxis stroke="var(--text-secondary)" />
                        <Tooltip
                          contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }}
                          formatter={(value, name) => {
                            if (name === 'time') return [`${Number(value).toFixed(2)} sec`, 'Time'];
                            if (name === 'f1') return [`${(Number(value) * 100).toFixed(2)}%`, 'F1'];
                            return [Number(value).toFixed(2), name];
                          }}
                        />
                        <Bar dataKey="time" fill="var(--acc-cyan)" radius={[4, 4, 0, 0]}>
                          {samplingRows.map((row, idx) => (
                            <Cell key={`sampling-cell-${idx}`} fill={row.mode === 'Full Batch' ? 'var(--neon-red)' : 'var(--acc-cyan)'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="data-table-wrapper mt-4" style={{ border: 'none' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Mode</th>
                          <th>Time</th>
                          <th>Speedup</th>
                          <th>Accuracy</th>
                          <th>Recall</th>
                          <th>F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {samplingRows.map((row) => (
                          <tr key={`srow-${row.mode}`}>
                            <td>{row.mode}</td>
                            <td className="mono">{row.time.toFixed(2)}s</td>
                            <td className="mono">{row.speedup.toFixed(2)}x</td>
                            <td className="mono">{(row.accuracy * 100).toFixed(2)}%</td>
                            <td className="mono">{(row.recall * 100).toFixed(2)}%</td>
                            <td className="mono">{(row.f1 * 100).toFixed(2)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <p className="text-secondary">Sampling comparison was not requested or not available.</p>
              )}
            </div>
          </div>

          {benchmark?.errors && Object.keys(benchmark.errors).length > 0 && (
            <div className="glass-card mt-4" style={{ borderColor: 'rgba(255,51,102,0.25)' }}>
              <h3 className="mb-2 text-red">Dataset Errors</h3>
              <div className="data-table-wrapper" style={{ border: 'none' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Error</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(benchmark.errors).map(([name, message]) => (
                      <tr key={`err-${name}`}>
                        <td>{name}</td>
                        <td className="text-red">{message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};

export default BenchmarkReport;
