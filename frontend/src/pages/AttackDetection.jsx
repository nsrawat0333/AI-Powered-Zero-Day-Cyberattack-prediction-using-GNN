import React, { useEffect, useMemo, useState } from 'react';
import { getDatasets, runPrediction, trainModel } from '../utils/api';
import { Activity, AlertTriangle, CheckCircle, Cpu, Database, Gauge, ShieldAlert } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const samplingOptions = [
  { value: 'none', label: 'Full-Batch (No Sampling)' },
  { value: 'uniform', label: 'Uniform Neighborhood Sampling' },
  { value: 'non_uniform', label: 'Non-Uniform Sampling' },
];

const AttackDetection = () => {
  const [datasets, setDatasets] = useState({});
  const [selectedDs, setSelectedDs] = useState('nf-bot-iot');
  const [status, setStatus] = useState('idle');
  const [modelType, setModelType] = useState('binary');
  const [samplingMode, setSamplingMode] = useState('non_uniform');
  const [lossName, setLossName] = useState('focal');
  const [thresholdObjective, setThresholdObjective] = useState('f1');
  const [numLayers, setNumLayers] = useState(3);
  const [useBatchnorm, setUseBatchnorm] = useState(true);
  const [runtimeCompare, setRuntimeCompare] = useState(true);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [statusMessage, setStatusMessage] = useState('');

  useEffect(() => {
    getDatasets().then((data) => {
      if (data && data.datasets) {
        setDatasets(data.datasets);
      }
    });
  }, []);

  const handleTrainAndPredict = async () => {
    setStatus('training');
    setResults(null);
    setError(null);
    setStatusMessage('Loading dataset and building graph...');

    try {
      const trainRes = await trainModel({
        dataset: selectedDs,
        classification: modelType,
        epochs: 8,
        max_samples: 12000,
        sampling_mode: samplingMode,
        loss_name: lossName,
        focal_gamma: 2.0,
        threshold_tuning: true,
        threshold_objective: thresholdObjective,
        num_layers: numLayers,
        use_batchnorm: useBatchnorm,
        min_seeds_per_missing_class: 12,
        preserve_top_k: 3,
        runtime_compare: runtimeCompare,
        runtime_compare_epochs: 2,
        neighbors_per_hop: 12,
        hops: 2,
        seed_edges_per_batch: 1024,
      });

      if (trainRes?.error) {
        throw new Error(trainRes.error);
      }
      if (trainRes?.status === 'error') {
        throw new Error(trainRes.message || 'Training failed');
      }

      setStatus('predicting');
      setStatusMessage('Running edge classification on trained graph...');
      const predRes = await runPrediction({ dataset: selectedDs, sample_size: 500 });

      if (predRes?.error) {
        throw new Error(predRes.error);
      }

      setResults({ train: trainRes, predict: predRes });
      setStatus('complete');
      setStatusMessage('Detection complete. Metrics and runtime comparisons updated.');
    } catch (err) {
      setStatus('error');
      setError(err?.message || 'Detection pipeline failed.');
      setStatusMessage('');
    }
  };

  const metrics = results?.predict?.metrics || results?.train?.metrics || null;
  const confusionMatrix = metrics?.confusion_matrix || [];
  const runtime = results?.train?.runtime || null;
  const runtimeComparison = results?.train?.runtime_comparison || null;

  const classDistributionData = useMemo(() => {
    const distribution = results?.predict?.class_distribution || {};
    return Object.keys(distribution).map((name) => ({ name, count: distribution[name] }));
  }, [results]);

  const runtimeComparisonData = useMemo(() => {
    if (!runtimeComparison) return [];
    const pretty = {
      none: 'Full Batch',
      uniform: 'Uniform',
      non_uniform: 'Non-Uniform',
    };
    return Object.entries(runtimeComparison).map(([mode, payload]) => ({
      mode: pretty[mode] || mode,
      total: Number(payload.total_time_sec || 0),
      speedup: Number(payload.speedup_vs_full_batch || 0),
      acc: Number(payload.final_test_accuracy || 0),
      recall: Number(payload.final_test_recall || 0),
      f1: Number(payload.final_test_f1 || 0),
    }));
  }, [runtimeComparison]);

  const bestThreshold = Number(results?.train?.best_threshold ?? results?.predict?.best_threshold ?? 0.5);

  return (
    <div className="animate-fade-in">
      <header className="mb-4">
        <h1 style={{ fontSize: '2rem' }}>
          <Cpu size={28} style={{ display: 'inline', verticalAlign: 'middle', marginRight: '0.5rem', color: 'var(--acc-cyan)' }} />
          Attack Detection Pipeline
        </h1>
        <p className="text-secondary">Train E-GraphSAGE, compare sampling runtime, and inspect confusion matrix.</p>
      </header>

      <div className="grid-cols-2 mb-4">
        <div className="glass-card">
          <h3 className="mb-4">Configuration</h3>

          <div className="mb-4">
            <label className="text-secondary mb-2" style={{ display: 'block' }}>Dataset</label>
            <select
              className="btn"
              style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
              value={selectedDs}
              onChange={(e) => setSelectedDs(e.target.value)}
            >
              {Object.keys(datasets).map((key) => (
                <option key={key} value={key}>{datasets[key]?.name || key}</option>
              ))}
            </select>
          </div>

          <div className="mb-4">
            <label className="text-secondary mb-2" style={{ display: 'block' }}>Task</label>
            <div className="flex gap-4">
              <label className="flex items-center gap-2" style={{ cursor: 'pointer' }}>
                <input type="radio" name="cls" value="binary" checked={modelType === 'binary'} onChange={() => setModelType('binary')} />
                Binary
              </label>
              <label className="flex items-center gap-2" style={{ cursor: 'pointer' }}>
                <input type="radio" name="cls" value="multi" checked={modelType === 'multi'} onChange={() => setModelType('multi')} />
                Multi-class
              </label>
            </div>
          </div>

          <div className="mb-4">
            <label className="text-secondary mb-2" style={{ display: 'block' }}>Sampling Mode</label>
            <select
              className="btn"
              style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
              value={samplingMode}
              onChange={(e) => setSamplingMode(e.target.value)}
            >
              {samplingOptions.map((option) => (
                <option key={option.value} value={option.value}>{option.label}</option>
              ))}
            </select>
          </div>

          <div className="grid-cols-2 mb-4" style={{ gap: '0.75rem' }}>
            <div>
              <label className="text-secondary mb-2" style={{ display: 'block' }}>Loss</label>
              <select
                className="btn"
                style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
                value={lossName}
                onChange={(e) => setLossName(e.target.value)}
              >
                <option value="cross_entropy">Cross Entropy</option>
                <option value="focal">Focal Loss</option>
              </select>
            </div>

            <div>
              <label className="text-secondary mb-2" style={{ display: 'block' }}>Threshold Objective</label>
              <select
                className="btn"
                style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
                value={thresholdObjective}
                onChange={(e) => setThresholdObjective(e.target.value)}
              >
                <option value="f1">Max F1</option>
                <option value="recall">Max Recall</option>
              </select>
            </div>
          </div>

          <div className="grid-cols-2 mb-4" style={{ gap: '0.75rem' }}>
            <div>
              <label className="text-secondary mb-2" style={{ display: 'block' }}>GNN Layers</label>
              <input
                className="btn"
                type="number"
                min={2}
                max={4}
                value={numLayers}
                onChange={(e) => setNumLayers(Math.max(2, Number(e.target.value || 2)))}
                style={{ width: '100%', background: 'rgba(0,0,0,0.2)', textAlign: 'left' }}
              />
            </div>

            <div className="flex items-center gap-2" style={{ paddingTop: '1.75rem' }}>
              <input
                id="use-bn"
                type="checkbox"
                checked={useBatchnorm}
                onChange={(e) => setUseBatchnorm(e.target.checked)}
              />
              <label htmlFor="use-bn" className="text-secondary">Use BatchNorm</label>
            </div>
          </div>

          <div className="mb-4 flex items-center gap-2">
            <input
              id="runtime-compare"
              type="checkbox"
              checked={runtimeCompare}
              onChange={(e) => setRuntimeCompare(e.target.checked)}
            />
            <label htmlFor="runtime-compare" className="text-secondary">Run runtime benchmark (none vs uniform vs non-uniform)</label>
          </div>

          <button
            className="btn btn-primary pulse-alert"
            style={{ width: '100%', marginTop: '1rem', padding: '1rem' }}
            onClick={handleTrainAndPredict}
            disabled={status === 'training' || status === 'predicting'}
          >
            {status === 'training' ? 'Training...' : status === 'predicting' ? 'Predicting...' : 'Run Detection Pipeline'}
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
          <h3 className="mb-4">Pipeline Status</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <div className="flex items-center justify-between" style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
              <span className="flex items-center gap-2"><Database size={18} className="text-cyan" /> Graph Construction</span>
              <span className={status !== 'idle' && status !== 'error' ? 'text-green' : 'text-secondary'}>
                {status !== 'idle' && status !== 'error' ? 'Complete' : 'Pending'}
              </span>
            </div>
            <div className="flex items-center justify-between" style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
              <span className="flex items-center gap-2"><Cpu size={18} className="text-cyan" /> E-GraphSAGE Training</span>
              <span className={status === 'training' ? 'text-cyan' : (status === 'predicting' || status === 'complete') ? 'text-green' : 'text-secondary'}>
                {status === 'training' ? 'Running' : (status === 'predicting' || status === 'complete') ? 'Complete' : 'Pending'}
              </span>
            </div>
            <div className="flex items-center justify-between" style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
              <span className="flex items-center gap-2"><Gauge size={18} className="text-cyan" /> Sampling Runtime Analysis</span>
              <span className={runtimeCompare && (status === 'predicting' || status === 'complete') ? 'text-green' : 'text-secondary'}>
                {runtimeCompare ? ((status === 'predicting' || status === 'complete') ? 'Complete' : 'Pending') : 'Skipped'}
              </span>
            </div>
            <div className="flex items-center justify-between" style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
              <span className="flex items-center gap-2"><ShieldAlert size={18} className="text-cyan" /> Edge Classification</span>
              <span className={status === 'complete' ? 'text-green' : status === 'predicting' ? 'text-cyan' : 'text-secondary'}>
                {status === 'complete' ? 'Complete' : status === 'predicting' ? 'Running' : 'Pending'}
              </span>
            </div>
          </div>

          {statusMessage && (
            <div className="mt-4" style={{
              padding: '0.75rem',
              background: 'rgba(0,212,255,0.05)',
              borderRadius: '8px',
              border: '1px solid rgba(0,212,255,0.15)',
              fontSize: '0.85rem',
            }}>
              <span className="text-cyan">{statusMessage}</span>
            </div>
          )}
        </div>
      </div>

      {metrics && (
        <div className="animate-fade-in mt-4">
          <h2 className="mb-4" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <CheckCircle size={24} className="text-green" /> Detection Results
          </h2>

          <div className="grid-cols-4 mb-4">
            <div className="glass-card">
              <span className="text-secondary">Accuracy</span>
              <p className="metric-value text-green">{((metrics.accuracy || 0) * 100).toFixed(2)}%</p>
            </div>
            <div className="glass-card">
              <span className="text-secondary">Precision</span>
              <p className="metric-value text-cyan">{((metrics.precision || 0) * 100).toFixed(2)}%</p>
            </div>
            <div className="glass-card">
              <span className="text-secondary">Recall</span>
              <p className="metric-value">{((metrics.recall || 0) * 100).toFixed(2)}%</p>
            </div>
            <div className="glass-card" style={{ borderTop: '4px solid var(--neon-red)' }}>
              <span className="text-secondary">F1-Score</span>
              <p className="metric-value text-red">{((metrics.f1_score || 0) * 100).toFixed(2)}%</p>
            </div>
          </div>

          {modelType === 'binary' && (
            <div className="glass-card mb-4" style={{ borderLeft: '4px solid var(--acc-cyan)' }}>
              <div className="flex justify-between mb-2"><span className="text-secondary">Optimized Threshold</span><span className="mono">{bestThreshold.toFixed(4)}</span></div>
              <div className="flex justify-between mb-2"><span className="text-secondary">Threshold Objective</span><span className="mono">{results?.train?.threshold_objective || thresholdObjective}</span></div>
              <div className="flex justify-between"><span className="text-secondary">Validation Objective Score</span><span className="mono">{Number(metrics.validation_objective_score || 0).toFixed(4)}</span></div>
            </div>
          )}

          <div className="grid-cols-2 mb-4">
            <div className="glass-card">
              <h3 className="mb-4">Prediction Distribution</h3>
              <div style={{ height: 250, width: '100%' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={classDistributionData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                    <XAxis dataKey="name" stroke="var(--text-secondary)" />
                    <YAxis stroke="var(--text-secondary)" />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }} />
                    <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                      {classDistributionData.map((entry, index) => (
                        <Cell
                          key={`pred-dist-${index}`}
                          fill={(entry.name || '').toLowerCase().includes('benign') || (entry.name || '').toLowerCase().includes('normal') ? 'var(--neon-green)' : 'var(--neon-red)'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card">
              <h3 className="mb-4">Confusion Matrix</h3>
              {confusionMatrix.length > 0 ? (
                <div className="data-table-wrapper" style={{ border: 'none' }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Actual / Pred</th>
                        {(metrics.label_names || ['Benign', 'Attack']).map((name, idx) => (
                          <th key={`pred-${idx}`}>{name}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {confusionMatrix.map((row, rowIdx) => (
                        <tr key={`cm-row-${rowIdx}`}>
                          <td>{(metrics.label_names || ['Benign', 'Attack'])[rowIdx] || `Class ${rowIdx}`}</td>
                          {row.map((value, colIdx) => (
                            <td key={`cm-cell-${rowIdx}-${colIdx}`} className="mono">{value}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="text-secondary">Confusion matrix unavailable for this run.</p>
              )}
            </div>
          </div>

          <div className="grid-cols-2">
            <div className="glass-card">
              <h3 className="mb-4">Training Runtime</h3>
              <p className="text-secondary mb-2">Mode: <span className="mono">{results?.train?.sampling_mode || samplingMode}</span></p>
              <div className="flex justify-between mb-2"><span className="text-secondary">Loss</span><span className="mono">{results?.train?.loss_name || lossName}</span></div>
              <div className="flex justify-between mb-2"><span className="text-secondary">Total Time</span><span className="mono">{(runtime?.total_time_sec || 0).toFixed(2)}s</span></div>
              <div className="flex justify-between mb-2"><span className="text-secondary">Avg Epoch Time</span><span className="mono">{(runtime?.avg_epoch_time_sec || 0).toFixed(2)}s</span></div>
              <div className="flex justify-between"><span className="text-secondary">Max Epoch Time</span><span className="mono">{(runtime?.max_epoch_time_sec || 0).toFixed(2)}s</span></div>
            </div>

            <div className="glass-card">
              <h3 className="mb-4">Sampling Runtime Benchmark</h3>
              {runtimeComparisonData.length > 0 ? (
                <>
                  <div style={{ width: '100%', height: 250 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={runtimeComparisonData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                        <XAxis dataKey="mode" stroke="var(--text-secondary)" />
                        <YAxis stroke="var(--text-secondary)" />
                        <Tooltip
                          contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }}
                          formatter={(value, name) => {
                            if (name === 'total') return [`${Number(value).toFixed(2)} sec`, 'Total Time'];
                            return [Number(value).toFixed(2), name];
                          }}
                        />
                        <Bar dataKey="total" radius={[4, 4, 0, 0]}>
                          {runtimeComparisonData.map((entry, index) => (
                            <Cell key={`rt-cell-${index}`} fill={entry.mode === 'Full Batch' ? 'var(--neon-red)' : 'var(--acc-cyan)'} />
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
                          <th>Speedup</th>
                          <th>Accuracy</th>
                          <th>Recall</th>
                          <th>F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {runtimeComparisonData.map((row) => (
                          <tr key={`runtime-row-${row.mode}`}>
                            <td>{row.mode}</td>
                            <td className="mono">{row.speedup.toFixed(2)}x</td>
                            <td className="mono">{(row.acc * 100).toFixed(2)}%</td>
                            <td className="mono">{(row.recall * 100).toFixed(2)}%</td>
                            <td className="mono">{(row.f1 * 100).toFixed(2)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <p className="text-secondary">Enable runtime benchmark to compare sampling strategies.</p>
              )}
            </div>
          </div>

          {results?.train?.cross_dataset_metrics && (
            <div className="glass-card mt-4">
              <h3 className="mb-4">Cross-Dataset Generalization</h3>
              <div className="data-table-wrapper" style={{ border: 'none' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(results.train.cross_dataset_metrics).map(([name, payload]) => {
                      if (payload.error) {
                        return (
                          <tr key={name}>
                            <td>{name}</td>
                            <td colSpan={4} className="text-red">{payload.error}</td>
                          </tr>
                        );
                      }

                      const m = payload.metrics || {};
                      return (
                        <tr key={name}>
                          <td>{name}</td>
                          <td className="mono">{((m.accuracy || 0) * 100).toFixed(2)}%</td>
                          <td className="mono">{((m.precision || 0) * 100).toFixed(2)}%</td>
                          <td className="mono">{((m.recall || 0) * 100).toFixed(2)}%</td>
                          <td className="mono">{((m.f1_score || 0) * 100).toFixed(2)}%</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {!results && status === 'idle' && (
        <div className="glass-card mt-4" style={{ textAlign: 'center' }}>
          <Activity size={36} className="text-cyan" style={{ margin: '0 auto 0.75rem' }} />
          <p className="text-secondary">Configure sampling strategy and run the detection pipeline.</p>
        </div>
      )}
    </div>
  );
};

export default AttackDetection;
