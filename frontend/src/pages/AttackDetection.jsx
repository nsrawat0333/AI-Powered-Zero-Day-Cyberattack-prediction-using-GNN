import React, { useState, useEffect } from 'react';
import { getDatasets, trainModel, runPrediction } from '../utils/api';
import { Activity, ShieldAlert, Cpu, Database, AlertTriangle, CheckCircle } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

const AttackDetection = () => {
  const [datasets, setDatasets] = useState({});
  const [selectedDs, setSelectedDs] = useState('nf-bot-iot');
  const [status, setStatus] = useState('idle');
  const [modelType, setModelType] = useState('binary');
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [statusMessage, setStatusMessage] = useState('');

  useEffect(() => {
    getDatasets().then(data => {
      if (data && data.datasets) setDatasets(data.datasets);
    });
  }, []);

  const handleTrainAndPredict = async () => {
    setStatus('training');
    setResults(null);
    setError(null);
    setStatusMessage('Loading dataset and building graph...');
    try {
      // 1. Train the model
      const trainRes = await trainModel({
        dataset: selectedDs,
        classification: modelType,
        epochs: 5,
        max_samples: 5000
      });

      if (trainRes && trainRes.error) {
        throw new Error(trainRes.error);
      }
      if (trainRes && trainRes.message) {
        throw new Error(trainRes.message);
      }

      // 2. Run prediction
      setStatus('predicting');
      setStatusMessage('Running edge classification...');
      const predRes = await runPrediction({ dataset: selectedDs, sample_size: 500 });

      if (predRes && predRes.error) {
        throw new Error(predRes.error);
      }

      setResults(predRes);
      setStatus('complete');
      setStatusMessage('Detection complete!');
    } catch (err) {
      console.error(err);
      setStatus('error');
      setError(err.message || 'An error occurred during detection pipeline.');
      setStatusMessage('');
    }
  };

  return (
    <div className="animate-fade-in">
      <header className="mb-4">
        <h1 style={{ fontSize: '2rem' }}>
          <Cpu size={28} style={{ display: 'inline', verticalAlign: 'middle', marginRight: '0.5rem', color: 'var(--acc-cyan)' }} />
          Attack Detection Pipeline
        </h1>
        <p className="text-secondary">Train E-GraphSAGE model and run predictions on IoT traffic</p>
      </header>

      <div className="grid-cols-2 mb-4">
        {/* Configuration */}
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
              {Object.keys(datasets).map(k => <option key={k} value={k}>{datasets[k]?.name || k}</option>)}
            </select>
          </div>

          <div className="mb-4">
            <label className="text-secondary mb-2" style={{ display: 'block' }}>Classification Task</label>
            <div className="flex gap-4">
              <label className="flex items-center gap-2" style={{ cursor: 'pointer' }}>
                <input type="radio" name="cls" value="binary" checked={modelType === 'binary'} onChange={() => setModelType('binary')} />
                Binary (Attack / Benign)
              </label>
              <label className="flex items-center gap-2" style={{ cursor: 'pointer' }}>
                <input type="radio" name="cls" value="multi" checked={modelType === 'multi'} onChange={() => setModelType('multi')} />
                Multi-class (Attack Types)
              </label>
            </div>
          </div>

          <button
            className="btn btn-primary pulse-alert"
            style={{ width: '100%', marginTop: '1rem', padding: '1rem' }}
            onClick={handleTrainAndPredict}
            disabled={status === 'training' || status === 'predicting'}
          >
            {status === 'idle' || status === 'complete' || status === 'error' ? 'Run Detection Pipeline' :
              status === 'training' ? 'Training E-GraphSAGE...' : 'Running Predictions...'}
          </button>

          {/* Error */}
          {error && (
            <div className="mt-4 flex items-center gap-2" style={{
              padding: '0.75rem 1rem', background: 'rgba(255,51,102,0.08)',
              borderRadius: '8px', border: '1px solid rgba(255,51,102,0.2)',
            }}>
              <AlertTriangle size={16} className="text-red" />
              <span className="text-red" style={{ fontSize: '0.85rem' }}>{error}</span>
            </div>
          )}
        </div>

        {/* Pipeline Status */}
        <div className="glass-card">
          <h3 className="mb-4">Pipeline Status</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <div className="flex items-center justify-between" style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
              <span className="flex items-center gap-2"><Database size={18} className="text-cyan" /> Graph Construction</span>
              <span className={status !== 'idle' && status !== 'error' ? "text-green" : "text-secondary"}>
                {status !== 'idle' && status !== 'error' ? '✓ Complete' : 'Pending'}
              </span>
            </div>
            <div className="flex items-center justify-between" style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
              <span className="flex items-center gap-2"><Cpu size={18} className="text-cyan" /> E-GraphSAGE Layers</span>
              <span className={status === 'training' ? 'text-cyan' : (status === 'predicting' || status === 'complete') ? 'text-green' : 'text-secondary'}>
                {status === 'training' ? 'Processing...' : (status === 'predicting' || status === 'complete') ? '✓ Complete' : 'Pending'}
              </span>
            </div>
            <div className="flex items-center justify-between" style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 8 }}>
              <span className="flex items-center gap-2"><ShieldAlert size={18} className="text-cyan" /> Edge Classification</span>
              <span className={status === 'complete' ? 'text-green' : status === 'predicting' ? 'text-cyan' : 'text-secondary'}>
                {status === 'complete' ? '✓ Complete' : status === 'predicting' ? 'Processing...' : 'Pending'}
              </span>
            </div>
          </div>

          {statusMessage && (
            <div className="mt-4" style={{
              padding: '0.75rem', background: 'rgba(0,212,255,0.05)',
              borderRadius: '8px', border: '1px solid rgba(0,212,255,0.15)',
              fontSize: '0.85rem',
            }}>
              <span className="text-cyan">{statusMessage}</span>
            </div>
          )}
        </div>
      </div>

      {/* Results */}
      {results && results.metrics && (
        <div className="animate-fade-in mt-4">
          <h2 className="mb-4" style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <CheckCircle size={24} className="text-green" /> Detection Results
          </h2>

          {/* Metrics Cards */}
          <div className="grid-cols-4 mb-4">
            <div className="glass-card">
              <span className="text-secondary" style={{ display: 'block' }}>Accuracy</span>
              <p className="metric-value text-green">{((results.metrics.accuracy || 0) * 100).toFixed(2)}%</p>
            </div>
            <div className="glass-card">
              <span className="text-secondary" style={{ display: 'block' }}>F1-Score</span>
              <p className="metric-value text-cyan">{((results.metrics.f1_score || 0) * 100).toFixed(2)}%</p>
            </div>
            <div className="glass-card">
              <span className="text-secondary" style={{ display: 'block' }}>Detection Rate</span>
              <p className="metric-value">{((results.metrics.detection_rate || results.metrics.recall || 0) * 100).toFixed(2)}%</p>
            </div>
            <div className="glass-card" style={{ borderTop: '4px solid var(--neon-red)' }}>
              <span className="text-secondary" style={{ display: 'block' }}>False Alarm Rate</span>
              <p className="metric-value text-red">{((results.metrics.false_alarm_rate || 0) * 100).toFixed(2)}%</p>
            </div>
          </div>

          {/* Charts */}
          <div className="grid-cols-2">
            <div className="glass-card">
              <h3 className="mb-4">Prediction Distribution</h3>
              <div style={{ height: 250, width: '100%' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={Object.keys(results.class_distribution || {}).map(k => ({ name: k, count: results.class_distribution[k] }))}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
                    <XAxis dataKey="name" stroke="var(--text-secondary)" />
                    <YAxis stroke="var(--text-secondary)" />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }} />
                    <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                      {Object.keys(results.class_distribution || {}).map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={(entry.toLowerCase() === 'normal' || entry === '0' || entry.toLowerCase() === 'benign') ? 'var(--neon-green)' : 'var(--neon-red)'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card">
              <h3 className="mb-4">Recent Inferences</h3>
              <div className="data-table-wrapper" style={{ border: 'none', maxHeight: '250px', overflowY: 'auto' }}>
                <table className="data-table">
                  <thead style={{ position: 'sticky', top: 0, backgroundColor: 'var(--bg-card)' }}>
                    <tr><th>Flow</th><th>Pred</th><th>Prob</th></tr>
                  </thead>
                  <tbody>
                    {(results.predictions || []).slice(0, 10).map((p, i) => (
                      <tr key={i}>
                        <td className="mono" style={{ fontSize: '0.8rem' }}>{p.source} &rarr; {p.target}</td>
                        <td><span className={`badge ${p.is_attack ? 'badge-danger' : 'badge-safe'}`}>{p.predicted_label || 'Attack'}</span></td>
                        <td className="mono">{((p.probability || 0) * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default AttackDetection;
