import React, { useState, useEffect } from 'react';
import { getDatasets, getExplanation, buildGraph } from '../utils/api';
import { Activity, Zap, Cpu, AlertTriangle, Info } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

const Explainability = () => {
  const [datasets, setDatasets] = useState({});
  const [selectedDs, setSelectedDs] = useState('nf-bot-iot');
  const [edgeIdx, setEdgeIdx] = useState('');
  const [explanation, setExplanation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    getDatasets().then(data => {
      if (data && data.datasets) setDatasets(data.datasets);
    });
  }, []);

  const handleExplain = async () => {
    if (edgeIdx === '') return;
    setLoading(true);
    setError(null);
    try {
      const expRes = await getExplanation({ dataset: selectedDs, edge_idx: parseInt(edgeIdx), top_k: 8 });
      if (expRes && expRes.error) {
        setError(expRes.error);
      } else {
        setExplanation(expRes);
      }
    } catch (err) {
      console.error(err);
      setError('Failed to generate explanation. Check if backend is running.');
    } finally {
      setLoading(false);
    }
  };

  const handleRandomExplain = async () => {
    setLoading(true);
    setError(null);
    try {
      // Pick a random edge index
      const randomIdx = Math.floor(Math.random() * 500);
      setEdgeIdx(randomIdx.toString());

      const expRes = await getExplanation({ dataset: selectedDs, edge_idx: randomIdx, top_k: 8 });
      if (expRes && expRes.error) {
        setError(expRes.error);
      } else {
        setExplanation(expRes);
      }
    } catch (err) {
      console.error(err);
      setError('Failed to generate explanation.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', minHeight: 'calc(100vh - 4rem)' }}>
      <header className="mb-4 flex gap-4 justify-between items-center">
        <div>
          <h1 style={{ fontSize: '2rem' }}>
            <Activity size={28} style={{ display: 'inline', verticalAlign: 'middle', marginRight: '0.5rem', color: 'var(--acc-cyan)' }} />
            E-Explainer Module
          </h1>
          <p className="text-secondary">Unbox GNN predictions. Learn which nodes and features triggered the alert.</p>
        </div>
      </header>

      {/* Controls */}
      <div className="glass-card mb-4">
        <div className="flex gap-4 items-center" style={{ flexWrap: 'wrap' }}>
          <select
            className="btn"
            style={{ background: 'rgba(0,0,0,0.2)' }}
            value={selectedDs}
            onChange={(e) => setSelectedDs(e.target.value)}
          >
            {Object.keys(datasets).map(k => <option key={k} value={k}>{datasets[k]?.name || k}</option>)}
          </select>
          <input
            type="number"
            className="btn"
            style={{ background: 'rgba(0,0,0,0.2)', width: '150px' }}
            placeholder="Edge ID (e.g. 42)"
            value={edgeIdx}
            onChange={(e) => setEdgeIdx(e.target.value)}
          />
          <button className="btn btn-primary" onClick={handleExplain} disabled={loading || edgeIdx === ''}>
            {loading ? 'Analyzing...' : 'Explain Edge'}
          </button>
          <span className="text-secondary">or</span>
          <button className="btn" onClick={handleRandomExplain} disabled={loading}>
            🎲 Random Attack Flow
          </button>
        </div>
      </div>

      {/* Error State */}
      {error && (
        <div className="glass-card mb-4 animate-fade-in" style={{ borderColor: 'rgba(255,51,102,0.3)', display: 'flex', alignItems: 'center', gap: '1rem' }}>
          <AlertTriangle size={20} className="text-red" />
          <span className="text-red">{error}</span>
        </div>
      )}

      {/* Empty State */}
      {!explanation && !loading && !error && (
        <div style={{ flex: 1, display: 'flex', justifyContent: 'center', alignItems: 'center' }}>
          <div className="text-secondary" style={{ textAlign: 'center' }}>
            <Activity size={48} style={{ opacity: 0.2, margin: '0 auto 1rem' }} />
            <p>Select an edge to generate XAI analysis via GNN mask learning.</p>
            <p style={{ fontSize: '0.85rem', marginTop: '0.5rem', opacity: 0.7 }}>
              Tip: Click "Random Attack Flow" to see a demo explanation
            </p>
          </div>
        </div>
      )}

      {/* Loading State */}
      {loading && (
        <div style={{ flex: 1, display: 'flex', justifyContent: 'center', alignItems: 'center' }}>
          <div className="text-cyan" style={{ textAlign: 'center', padding: '2rem' }}>
            <Cpu size={48} style={{ animation: 'spin 2s linear infinite' }} />
            <p className="mt-4">Optimizing Explainer Masks...</p>
            <p className="text-secondary" style={{ fontSize: '0.85rem', marginTop: '0.5rem' }}>
              Learning edge mask (M_e) and feature mask (M_f)
            </p>
          </div>
        </div>
      )}

      {/* Results */}
      {explanation && !loading && (
        <div style={{ flex: 1, overflowY: 'auto' }}>

          {/* Demo Mode Banner */}
          {explanation.demo_mode && (
            <div className="glass-card mb-4 animate-fade-in" style={{
              borderColor: 'rgba(0,212,255,0.3)',
              display: 'flex', alignItems: 'center', gap: '1rem',
              background: 'rgba(0,212,255,0.05)',
            }}>
              <Info size={20} className="text-cyan" />
              <div>
                <span style={{ color: 'var(--acc-cyan)', fontWeight: 600 }}>Demo Mode</span>
                <span className="text-secondary" style={{ marginLeft: '0.5rem', fontSize: '0.85rem' }}>
                  — Train the model first for real XAI results. Showing simulated explanation data.
                </span>
              </div>
            </div>
          )}

          {/* Prediction Info */}
          <div className="glass-card mb-4 flex items-center justify-between animate-fade-in" style={{
            borderColor: (explanation.predicted_class || 0) > 0 ? 'var(--neon-red)' : 'var(--neon-green)',
            borderWidth: '1px',
          }}>
            <div>
              <h3 className="mb-2">Analyzed Flow: Edge {explanation.edge_idx}</h3>
              <p className="text-secondary mono" style={{ fontSize: '0.9rem' }}>
                Prediction: <span className={(explanation.predicted_class || 0) > 0 ? "text-red" : "text-green"} style={{ fontWeight: 700 }}>
                  {explanation.predicted_class_name || 'Attack'}
                </span>
                &nbsp;&nbsp;|&nbsp;&nbsp;Confidence: <span style={{ fontWeight: 600 }}>{((explanation.original_probability || 0) * 100).toFixed(2)}%</span>
                {explanation.true_class !== undefined && (
                  <span>&nbsp;&nbsp;|&nbsp;&nbsp;Ground Truth: <span style={{ fontWeight: 600 }}>
                    {explanation.true_class_name || (explanation.true_class > 0 ? 'Attack' : 'Benign')}
                  </span></span>
                )}
              </p>
            </div>
            <div className={`badge ${(explanation.predicted_class || 0) > 0 ? 'badge-danger pulse-alert' : 'badge-safe'}`}>
              {(explanation.predicted_class || 0) > 0 ? 'Alert Generated' : 'Safe'}
            </div>
          </div>

          {/* Feature Importance & Attack Path */}
          <div className="grid-cols-2 mb-4">

            {/* Feature Importance Chart */}
            <div className="glass-card" style={{ display: 'flex', flexDirection: 'column' }}>
              <h3 className="mb-4">Feature Importance (M_f)</h3>
              <p className="text-secondary mb-4" style={{ fontSize: '0.85rem' }}>Top factors contributing to this prediction (GNNExplainer mask).</p>

              {explanation.feature_importance && explanation.feature_importance.length > 0 ? (
                <div style={{ width: '100%', height: 300 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={explanation.feature_importance} layout="vertical" margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" horizontal={false} />
                      <XAxis type="number" stroke="var(--text-secondary)" domain={[0, 1]} />
                      <YAxis dataKey="name" type="category" stroke="var(--text-secondary)" width={120} tick={{ fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{ backgroundColor: 'var(--bg-dark)', borderColor: 'var(--border-color)', borderRadius: '8px' }}
                        formatter={(value) => [value.toFixed(4), 'Importance']}
                      />
                      <Bar dataKey="importance" fill="var(--acc-cyan)" radius={[0, 4, 4, 0]}>
                        {explanation.feature_importance.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={`rgba(0, 212, 255, ${0.4 + ((entry.importance || 0) * 0.6)})`} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="text-secondary" style={{ textAlign: 'center', padding: '2rem' }}>No feature importance data available</div>
              )}
            </div>

            {/* Attack Path */}
            <div className="glass-card" style={{ display: 'flex', flexDirection: 'column' }}>
              <h3 className="mb-4">Attack Path (M_e)</h3>
              <p className="text-secondary mb-4" style={{ fontSize: '0.85rem' }}>Top edges aggregating malicious neighborhood features.</p>

              {explanation.attack_path && explanation.attack_path.length > 0 ? (
                <div style={{ flex: 1, overflowY: 'auto' }}>
                  <table className="data-table">
                    <thead><tr><th>Score</th><th>Source</th><th>Target</th></tr></thead>
                    <tbody>
                      {explanation.attack_path.map((path, idx) => (
                        <tr key={idx}>
                          <td>
                            <div className="flex items-center gap-2">
                              <div style={{ width: 40, height: 6, background: 'rgba(255,255,255,0.1)', borderRadius: 3 }}>
                                <div style={{ width: `${(path.importance || 0) * 100}%`, height: '100%', background: 'var(--neon-red)', borderRadius: 3 }}></div>
                              </div>
                              <span className="mono" style={{ fontSize: '0.8rem' }}>{(path.importance || 0).toFixed(2)}</span>
                            </div>
                          </td>
                          <td className="mono" style={{ fontSize: '0.8rem' }}>{path.source_label}</td>
                          <td className="mono" style={{ fontSize: '0.8rem' }}>{path.target_label}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="text-secondary" style={{ textAlign: 'center', padding: '2rem' }}>No attack path data available</div>
              )}
            </div>
          </div>

          {/* Node Vulnerability Context */}
          {explanation.important_nodes && explanation.important_nodes.length > 0 && (
            <div className="glass-card">
              <h3 className="mb-4">Node Vulnerability Context</h3>
              <div className="flex gap-4 items-center" style={{ flexWrap: 'wrap' }}>
                {explanation.important_nodes.slice(0, 4).map((node, i) => (
                  <div key={i} style={{
                    flex: '1 1 200px', padding: '1rem',
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                    background: 'rgba(255,51,102,0.05)', borderRadius: 8,
                    border: '1px solid rgba(255,51,102,0.2)',
                  }}>
                    <div>
                      <span className="text-secondary" style={{ fontSize: '0.8rem', display: 'block' }}>Node {node.node_id}</span>
                      <span className="mono" style={{ fontSize: '1rem' }}>{node.label}</span>
                    </div>
                    <div style={{ textAlign: 'right' }}>
                      <span className="text-secondary" style={{ fontSize: '0.8rem', display: 'block' }}>Risk Score</span>
                      <span className="text-red" style={{ fontWeight: 700, fontFamily: 'JetBrains Mono, monospace' }}>
                        {((node.importance || 0) * 100).toFixed(1)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default Explainability;
