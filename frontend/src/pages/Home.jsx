import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { getDatasets } from '../utils/api';
import { Activity, ShieldAlert, Cpu, Database, Network, Zap, ArrowRight } from 'lucide-react';

const Home = () => {
  const navigate = useNavigate();
  const [stats, setStats] = useState({ loaded: false });

  useEffect(() => {
    // Simulate loading basic stats
    setTimeout(() => {
      setStats({
        loaded: true,
        totalFlows: '26M+',
        attacksDetected: '1.2M',
        accuracy: '99.4%',
        activeModels: 2
      });
    }, 800);
  }, []);

  const quickActions = [
    {
      title: 'View Datasets',
      description: 'Browse IoT network flow data',
      icon: <Database size={24} />,
      path: '/datasets',
      color: 'var(--acc-cyan)',
    },
    {
      title: 'Graph Visualization',
      description: 'See malicious vs benign nodes',
      icon: <Network size={24} />,
      path: '/graph',
      color: 'var(--neon-green)',
    },
    {
      title: 'Detect Attacks',
      description: 'Train model & run predictions',
      icon: <Zap size={24} />,
      path: '/detect',
      color: 'var(--neon-red)',
    },
    {
      title: 'Explainability (XAI)',
      description: 'Understand model predictions',
      icon: <Activity size={24} />,
      path: '/explain',
      color: '#a78bfa',
    },
  ];

  return (
    <div className="animate-fade-in">
      <header className="mb-4">
        <h1 style={{ fontSize: '2.5rem', marginBottom: '0.5rem' }}>
          E-GraphSAGE <span style={{ color: 'var(--acc-cyan)' }}>Dashboard</span>
        </h1>
        <p className="text-secondary" style={{ fontSize: '1.1rem' }}>
          Explainable AI for IoT Intrusion Detection using Graph Neural Networks
        </p>
      </header>

      {/* Stats Cards */}
      <div className="grid-cols-4 mb-4" style={{ marginTop: '2rem' }}>
        <div className="glass-card">
          <div className="flex items-center gap-2 mb-2">
            <Database style={{ color: 'var(--acc-cyan)' }} size={20} />
            <span className="text-secondary" style={{ fontWeight: 600 }}>Total Network Flows</span>
          </div>
          <p className="metric-value">{stats.loaded ? stats.totalFlows : '...'}</p>
        </div>
        
        <div className="glass-card" style={{ borderTop: '4px solid var(--neon-red)' }}>
          <div className="flex items-center gap-2 mb-2">
            <ShieldAlert style={{ color: 'var(--neon-red)' }} size={20} />
            <span className="text-secondary">Attacks Detected</span>
          </div>
          <p className="metric-value text-red">{stats.loaded ? stats.attacksDetected : '...'}</p>
        </div>
        
        <div className="glass-card" style={{ borderTop: '4px solid var(--neon-green)' }}>
          <div className="flex items-center gap-2 mb-2">
            <Activity style={{ color: 'var(--neon-green)' }} size={20} />
            <span className="text-secondary">Model Accuracy</span>
          </div>
          <p className="metric-value text-green">{stats.loaded ? stats.accuracy : '...'}</p>
        </div>
        
        <div className="glass-card">
          <div className="flex items-center gap-2 mb-2">
            <Cpu style={{ color: 'var(--acc-cyan)' }} size={20} />
            <span className="text-secondary">Active Models</span>
          </div>
          <p className="metric-value">{stats.loaded ? stats.activeModels : '...'}</p>
        </div>
      </div>

      {/* Quick Actions */}
      <div className="grid-cols-2 mt-4" style={{ marginBottom: '1.5rem' }}>
        {quickActions.map((action) => (
          <div
            key={action.path}
            className="glass-card"
            onClick={() => navigate(action.path)}
            style={{
              cursor: 'pointer',
              borderLeft: `4px solid ${action.color}`,
              transition: 'all 0.3s ease',
            }}
            onMouseOver={(e) => { e.currentTarget.style.transform = 'translateY(-4px)'; e.currentTarget.style.borderColor = action.color; }}
            onMouseOut={(e) => { e.currentTarget.style.transform = 'translateY(0)'; e.currentTarget.style.borderColor = 'var(--border-color)'; }}
          >
            <div className="flex justify-between items-center">
              <div className="flex items-center gap-4">
                <div style={{
                  width: 48, height: 48, borderRadius: '12px',
                  background: `${action.color}15`, display: 'flex',
                  alignItems: 'center', justifyContent: 'center',
                  color: action.color,
                }}>
                  {action.icon}
                </div>
                <div>
                  <h3 style={{ fontSize: '1.1rem', marginBottom: '0.25rem' }}>{action.title}</h3>
                  <p className="text-secondary" style={{ fontSize: '0.9rem' }}>{action.description}</p>
                </div>
              </div>
              <ArrowRight size={20} className="text-secondary" />
            </div>
          </div>
        ))}
      </div>

      {/* Bottom Grid */}
      <div className="grid-cols-2 mt-4">
        <div className="glass-card">
          <h3>Recent Alerts</h3>
          <div className="data-table-wrapper" style={{ marginTop: '1rem', border: 'none' }}>
            <table className="data-table">
              <tbody>
                <tr>
                  <td><span className="badge badge-danger">DDoS</span></td>
                  <td className="mono">172.16.8.55 &rarr; 192.168.1.10</td>
                  <td className="text-secondary">2 mins ago</td>
                </tr>
                <tr>
                  <td><span className="badge badge-danger">Recon</span></td>
                  <td className="mono">10.0.5.12 &rarr; 172.16.0.4</td>
                  <td className="text-secondary">15 mins ago</td>
                </tr>
                <tr>
                  <td><span className="badge badge-safe">Benign</span></td>
                  <td className="mono">192.168.1.5 &rarr; 192.168.1.20</td>
                  <td className="text-secondary">18 mins ago</td>
                </tr>
                <tr>
                  <td><span className="badge badge-danger">DoS</span></td>
                  <td className="mono">203.0.113.5 &rarr; 192.168.1.3</td>
                  <td className="text-secondary">32 mins ago</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="glass-card">
          <h3>System Architecture</h3>
          <div style={{ padding: '1rem', background: 'rgba(0,0,0,0.2)', borderRadius: '8px', marginTop: '1rem' }}>
            <div className="flex items-center gap-2 mb-2" style={{ color: 'var(--acc-cyan)' }}>
              <div style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--acc-cyan)' }}></div>
              <p className="text-secondary">1. Network flows converted to IP-Port graph</p>
            </div>
            <div className="flex items-center gap-2 mb-2" style={{ color: 'var(--acc-cyan)' }}>
              <div style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--acc-cyan)' }}></div>
              <p className="text-secondary">2. E-GraphSAGE (K=2) processes edge features</p>
            </div>
            <div className="flex items-center gap-2 mb-2" style={{ color: 'var(--acc-cyan)' }}>
              <div style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--acc-cyan)' }}></div>
              <p className="text-secondary">3. Edge classification (Benign vs Attack)</p>
            </div>
            <div className="flex items-center gap-2" style={{ color: 'var(--acc-cyan)' }}>
              <div style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--acc-cyan)' }}></div>
              <p className="text-secondary">4. E-Explainer identifies important edges/features</p>
            </div>
          </div>
          <button className="btn btn-primary mt-4" onClick={() => navigate('/detect')} style={{ width: '100%', marginTop: '1rem' }}>
            Run Detection Pipeline
          </button>
        </div>
      </div>
    </div>
  );
};

export default Home;
