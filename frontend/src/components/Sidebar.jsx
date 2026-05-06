import React, { useState, useEffect, useRef } from 'react';
import { NavLink } from 'react-router-dom';
import { Shield, Database, Network, Activity, Zap, Wifi, WifiOff } from 'lucide-react';
import { checkHealth } from '../utils/api';

const Sidebar = () => {
  const [backendStatus, setBackendStatus] = useState('checking');
  const failuresRef = useRef(0);

  useEffect(() => {
    const check = async () => {
      const result = await checkHealth();
      if (result && !result.error) {
        failuresRef.current = 0;
        setBackendStatus('connected');
        return;
      }

      failuresRef.current += 1;
      if (failuresRef.current >= 3) {
        setBackendStatus('disconnected');
      } else {
        setBackendStatus((prev) => (prev === 'connected' ? 'connected' : 'checking'));
      }
    };
    check();
    const interval = setInterval(check, 15000);
    return () => clearInterval(interval);
  }, []);

  const menuItems = [
    { name: 'Overview', path: '/', icon: <Shield size={20} /> },
    { name: 'Datasets', path: '/datasets', icon: <Database size={20} /> },
    { name: 'Graph Model', path: '/graph', icon: <Network size={20} /> },
    { name: 'Detect Attacks', path: '/detect', icon: <Zap size={20} /> },
    { name: 'Benchmark Report', path: '/benchmark', icon: <Database size={20} /> },
    { name: 'Explainability (XAI)', path: '/explain', icon: <Activity size={20} /> },
  ];

  return (
    <aside style={{
      width: 'var(--sidebar-width)',
      height: '100vh',
      position: 'fixed',
      top: 0,
      left: 0,
      background: 'var(--bg-card)',
      borderRight: '1px solid var(--border-color)',
      padding: '2rem 1.5rem',
      display: 'flex',
      flexDirection: 'column',
      backdropFilter: 'blur(10px)',
      zIndex: 100
    }}>
      <div style={{ marginBottom: '3rem', display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
        <div style={{
          width: 40, height: 40, borderRadius: '10px',
          background: 'linear-gradient(135deg, var(--acc-cyan), var(--neon-green))',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          boxShadow: '0 0 15px var(--acc-cyan-shadow)'
        }}>
          <Network color="#000" size={24} />
        </div>
        <div>
          <h2 style={{ fontSize: '1.2rem', margin: 0, fontWeight: 700, letterSpacing: '1px', textTransform: 'uppercase' }}>
            E-<span style={{ color: 'var(--acc-cyan)' }}>GraphSAGE</span>
          </h2>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>IoT Intrusion Detection</span>
        </div>
      </div>

      <nav style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
        {menuItems.map((item) => (
          <NavLink
            key={item.path}
            to={item.path}
            end={item.path === '/'}
            style={({ isActive }) => ({
              display: 'flex',
              alignItems: 'center',
              gap: '1rem',
              padding: '0.875rem 1.25rem',
              borderRadius: '12px',
              color: isActive ? 'var(--acc-cyan)' : 'var(--text-primary)',
              background: isActive ? 'rgba(0, 212, 255, 0.08)' : 'transparent',
              textDecoration: 'none',
              fontWeight: 500,
              transition: 'all 0.2s',
              border: isActive ? '1px solid rgba(0, 212, 255, 0.2)' : '1px solid transparent'
            })}
            className="sidebar-link"
          >
            {item.icon}
            {item.name}
          </NavLink>
        ))}
      </nav>

      <div style={{ marginTop: 'auto' }}>
        <div className="glass-card" style={{
          padding: '1rem',
          background: backendStatus === 'connected' ? 'rgba(0, 255, 136, 0.05)' : 'rgba(255, 51, 102, 0.05)',
          borderColor: backendStatus === 'connected' ? 'rgba(0, 255, 136, 0.2)' : 'rgba(255, 51, 102, 0.2)',
        }}>
          <h4 style={{
            fontSize: '0.85rem',
            color: backendStatus === 'connected' ? 'var(--neon-green)' : 'var(--neon-red)',
            margin: '0 0 0.5rem'
          }}>
            System Status
          </h4>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.85rem' }}>
            {backendStatus === 'connected' ? (
              <>
                <div style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--neon-green)', boxShadow: '0 0 8px var(--neon-green)' }}></div>
                Backend Connected
              </>
            ) : backendStatus === 'checking' ? (
              <>
                <div style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--acc-cyan)', animation: 'pulse-red 1s infinite' }}></div>
                Checking...
              </>
            ) : (
              <>
                <div style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--neon-red)', boxShadow: '0 0 8px var(--neon-red)' }}></div>
                <span style={{ color: 'var(--neon-red)' }}>Backend Offline</span>
              </>
            )}
          </div>
          {backendStatus === 'disconnected' && (
            <p style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginTop: '0.5rem' }}>
              Start backend: cd backend; .\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
            </p>
          )}
        </div>
      </div>
    </aside>
  );
};

export default Sidebar;
