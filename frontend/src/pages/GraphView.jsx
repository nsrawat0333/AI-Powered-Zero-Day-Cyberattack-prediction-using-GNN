import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as d3 from 'd3';
import { buildGraph, getDatasets } from '../utils/api';
import { Network, ShieldAlert, Shield, Eye, ZoomIn, ZoomOut, RotateCcw } from 'lucide-react';

const DEFAULT_DATASETS = {
  'nf-bot-iot': { name: 'NF-BoT-IoT' },
  'nf-ton-iot': { name: 'NF-ToN-IoT' },
  'bot-iot': { name: 'BoT-IoT' },
  'ton-iot': { name: 'ToN-IoT' },
};

const GraphView = () => {
  const [datasets, setDatasets] = useState({});
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [selectedDs, setSelectedDs] = useState('nf-bot-iot');
  const [graphData, setGraphData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [selectedNode, setSelectedNode] = useState(null);
  const [hoveredNode, setHoveredNode] = useState(null);
  const svgRef = useRef(null);
  const containerRef = useRef(null);
  const simRef = useRef(null);

  useEffect(() => {
    let active = true;

    const loadDatasetCatalog = async () => {
      setDatasetsLoading(true);
      const data = await getDatasets();
      if (!active) return;

      const availableDatasets = data && data.datasets && Object.keys(data.datasets).length > 0
        ? data.datasets
        : DEFAULT_DATASETS;

      setDatasets(availableDatasets);
      setSelectedDs((current) => (availableDatasets[current] ? current : Object.keys(availableDatasets)[0]));
      setDatasetsLoading(false);
    };

    loadDatasetCatalog();

    return () => {
      active = false;
    };
  }, []);

  const loadGraph = useCallback(async () => {
    if (!selectedDs || datasetsLoading) return;

    setLoading(true);
    setSelectedNode(null);

    const data = await buildGraph(selectedDs, 120, 280);
    if (data && !data.error) {
      setGraphData(data);
    } else {
      setGraphData(null);
    }
    setLoading(false);
  }, [selectedDs, datasetsLoading]);

  useEffect(() => {
    if (!selectedDs || datasetsLoading) return;
    loadGraph();
  }, [loadGraph, selectedDs, datasetsLoading]);

  const datasetKeys = Object.keys(datasets);
  const selectedDatasetValue = datasetKeys.includes(selectedDs) ? selectedDs : '';

  useEffect(() => {
    if (!graphData || !svgRef.current || !containerRef.current) return;

    const container = containerRef.current;
    const width = container.clientWidth;
    const height = container.clientHeight;

    d3.select(svgRef.current).selectAll('*').remove();

    const svg = d3.select(svgRef.current)
      .attr('width', width)
      .attr('height', height);

    const defs = svg.append('defs');
    
    const maliciousGlow = defs.append('filter').attr('id', 'glow-red');
    maliciousGlow.append('feGaussianBlur').attr('stdDeviation', '4').attr('result', 'coloredBlur');
    const maliciousMerge = maliciousGlow.append('feMerge');
    maliciousMerge.append('feMergeNode').attr('in', 'coloredBlur');
    maliciousMerge.append('feMergeNode').attr('in', 'SourceGraphic');

    const benignGlow = defs.append('filter').attr('id', 'glow-cyan');
    benignGlow.append('feGaussianBlur').attr('stdDeviation', '3').attr('result', 'coloredBlur');
    const benignMerge = benignGlow.append('feMerge');
    benignMerge.append('feMergeNode').attr('in', 'coloredBlur');
    benignMerge.append('feMergeNode').attr('in', 'SourceGraphic');

    defs.append('marker')
      .attr('id', 'arrow-attack')
      .attr('viewBox', '0 -5 10 10')
      .attr('refX', 20).attr('refY', 0)
      .attr('markerWidth', 6).attr('markerHeight', 6)
      .attr('orient', 'auto')
      .append('path')
      .attr('d', 'M0,-5L10,0L0,5')
      .attr('fill', '#ff3366');

    defs.append('marker')
      .attr('id', 'arrow-benign')
      .attr('viewBox', '0 -5 10 10')
      .attr('refX', 20).attr('refY', 0)
      .attr('markerWidth', 6).attr('markerHeight', 6)
      .attr('orient', 'auto')
      .append('path')
      .attr('d', 'M0,-5L10,0L0,5')
      .attr('fill', 'rgba(0, 255, 136, 0.5)');

    const g = svg.append('g');

    const zoom = d3.zoom()
      .scaleExtent([0.2, 5])
      .on('zoom', (event) => {
        g.attr('transform', event.transform);
      });

    svg.call(zoom);

    const nodes = graphData.nodes.map(n => ({ ...n }));
    const links = graphData.edges.map(e => ({
      ...e,
      source: e.source,
      target: e.target,
    }));

    const maxDegree = Math.max(...nodes.map(n => n.degree || 1), 1);
    const sizeScale = d3.scaleSqrt().domain([0, maxDegree]).range([5, 22]);

    const simulation = d3.forceSimulation(nodes)
      .force('link', d3.forceLink(links).id(d => d.id).distance(80).strength(0.3))
      .force('charge', d3.forceManyBody().strength(-200).distanceMax(300))
      .force('center', d3.forceCenter(width / 2, height / 2))
      .force('collision', d3.forceCollide().radius(d => sizeScale(d.degree || 1) + 5))
      .force('x', d3.forceX(width / 2).strength(0.05))
      .force('y', d3.forceY(height / 2).strength(0.05));

    simRef.current = simulation;

    const link = g.append('g')
      .attr('class', 'links')
      .selectAll('line')
      .data(links)
      .join('line')
      .attr('stroke', d => d.is_attack ? '#ff3366' : 'rgba(0, 255, 136, 0.25)')
      .attr('stroke-width', d => d.is_attack ? 2 : 1)
      .attr('stroke-opacity', d => d.is_attack ? 0.8 : 0.4)
      .attr('marker-end', d => d.is_attack ? 'url(#arrow-attack)' : 'url(#arrow-benign)');

    const node = g.append('g')
      .attr('class', 'nodes')
      .selectAll('g')
      .data(nodes)
      .join('g')
      .attr('cursor', 'pointer')
      .call(d3.drag()
        .on('start', (event, d) => {
          if (!event.active) simulation.alphaTarget(0.3).restart();
          d.fx = d.x;
          d.fy = d.y;
        })
        .on('drag', (event, d) => {
          d.fx = event.x;
          d.fy = event.y;
        })
        .on('end', (event, d) => {
          if (!event.active) simulation.alphaTarget(0);
          d.fx = null;
          d.fy = null;
        })
      );

    node.append('circle')
      .attr('r', d => sizeScale(d.degree || 1))
      .attr('fill', d => {
        if (d.is_malicious) return '#ff3366';
        if (d.is_suspicious) return '#ff9f43';
        return '#00d4ff';
      })
      .attr('stroke', d => {
        if (d.is_malicious) return '#ff6b8a';
        if (d.is_suspicious) return '#ffbe76';
        return '#4dd8ff';
      })
      .attr('stroke-width', 2)
      .attr('filter', d => d.is_malicious ? 'url(#glow-red)' : 'url(#glow-cyan)')
      .attr('opacity', 0.9);

    node.filter(d => d.is_malicious)
      .append('circle')
      .attr('r', d => sizeScale(d.degree || 1) + 4)
      .attr('fill', 'none')
      .attr('stroke', '#ff3366')
      .attr('stroke-width', 1.5)
      .attr('opacity', 0)
      .each(function() {
        const el = d3.select(this);
        function pulse() {
          el.attr('opacity', 0.7)
            .attr('r', function() { return sizeScale(d3.select(this.parentNode).datum().degree || 1) + 4; })
            .transition()
            .duration(1500)
            .attr('opacity', 0)
            .attr('r', function() { return sizeScale(d3.select(this.parentNode).datum().degree || 1) + 14; })
            .on('end', pulse);
        }
        pulse();
      });

    node.append('text')
      .text(d => {
        const ip = d.ip || d.label || '';
        const parts = ip.split('.');
        return parts.length >= 4 ? `${parts[2]}.${parts[3]}` : ip.substring(0, 12);
      })
      .attr('x', 0)
      .attr('y', d => sizeScale(d.degree || 1) + 14)
      .attr('text-anchor', 'middle')
      .attr('fill', d => d.is_malicious ? '#ff6b8a' : '#8ab4f8')
      .attr('font-size', '9px')
      .attr('font-family', 'JetBrains Mono, monospace')
      .attr('opacity', 0.8)
      .attr('pointer-events', 'none');

    node.on('mouseover', function(event, d) {
      d3.select(this).select('circle').transition().duration(200)
        .attr('r', sizeScale(d.degree || 1) * 1.3);
      setHoveredNode(d);
    })
    .on('mouseout', function(event, d) {
      d3.select(this).select('circle').transition().duration(200)
        .attr('r', sizeScale(d.degree || 1));
      setHoveredNode(null);
    })
    .on('click', (event, d) => {
      event.stopPropagation();
      setSelectedNode(d);
      
      link.attr('stroke-opacity', l => {
        const srcId = typeof l.source === 'object' ? l.source.id : l.source;
        const tgtId = typeof l.target === 'object' ? l.target.id : l.target;
        return (srcId === d.id || tgtId === d.id) ? 1 : 0.1;
      }).attr('stroke-width', l => {
        const srcId = typeof l.source === 'object' ? l.source.id : l.source;
        const tgtId = typeof l.target === 'object' ? l.target.id : l.target;
        return (srcId === d.id || tgtId === d.id) ? 3 : 0.5;
      });

      node.select('circle').attr('opacity', n => {
        const connected = links.some(l => {
          const srcId = typeof l.source === 'object' ? l.source.id : l.source;
          const tgtId = typeof l.target === 'object' ? l.target.id : l.target;
          return (srcId === d.id && tgtId === n.id) || (tgtId === d.id && srcId === n.id);
        });
        return (n.id === d.id || connected) ? 1 : 0.2;
      });
    });

    svg.on('click', () => {
      setSelectedNode(null);
      link.attr('stroke-opacity', d => d.is_attack ? 0.8 : 0.4)
          .attr('stroke-width', d => d.is_attack ? 2 : 1);
      node.select('circle').attr('opacity', 0.9);
    });

    simulation.on('tick', () => {
      link
        .attr('x1', d => d.source.x)
        .attr('y1', d => d.source.y)
        .attr('x2', d => d.target.x)
        .attr('y2', d => d.target.y);

      node.attr('transform', d => `translate(${d.x},${d.y})`);
    });

    setTimeout(() => {
      svg.transition().duration(800).call(
        zoom.transform,
        d3.zoomIdentity.translate(width * 0.05, height * 0.05).scale(0.9)
      );
    }, 500);

    return () => {
      simulation.stop();
    };
  }, [graphData]);

  const handleZoomIn = () => {
    const svg = d3.select(svgRef.current);
    svg.transition().duration(300).call(
      d3.zoom().scaleExtent([0.2, 5]).on('zoom', () => {}).scaleBy, 1.3
    );
  };

  const handleZoomOut = () => {
    const svg = d3.select(svgRef.current);
    svg.transition().duration(300).call(
      d3.zoom().scaleExtent([0.2, 5]).on('zoom', () => {}).scaleBy, 0.7
    );
  };

  const handleReset = () => {
    loadGraph();
  };

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', height: 'calc(100vh - 4rem)' }}>
      <header className="mb-4 flex justify-between items-center">
        <div>
          <h1 style={{ fontSize: '2rem' }}>
            <Network size={28} style={{ display: 'inline', verticalAlign: 'middle', marginRight: '0.5rem', color: 'var(--acc-cyan)' }} />
            Network Graph Visualization
          </h1>
          <p className="text-secondary">Interactive topology of IoT device communications — Red nodes indicate malicious devices</p>
        </div>
        <div className="flex gap-2">
          <select
            className="btn"
            style={{ background: 'var(--bg-card)', minWidth: '220px' }}
            value={selectedDatasetValue}
            onChange={(e) => setSelectedDs(e.target.value)}
            disabled={datasetsLoading || datasetKeys.length === 0 || loading}
          >
            {datasetKeys.length === 0 && (
              <option value="">{datasetsLoading ? 'Loading datasets...' : 'No datasets available'}</option>
            )}
            {datasetKeys.map(k => <option key={k} value={k}>{datasets[k]?.name || k}</option>)}
          </select>
          <button className="btn btn-primary" onClick={loadGraph} disabled={loading || !selectedDs}>
            {loading ? 'Loading...' : 'Refresh Graph'}
          </button>
        </div>
      </header>

      <div className="flex gap-4" style={{ flex: 1, minHeight: 0 }}>
        
        <div className="glass-card" style={{ flex: 1, padding: 0, overflow: 'hidden', position: 'relative', borderRadius: '16px' }} ref={containerRef}>
          {loading && (
            <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', zIndex: 10, textAlign: 'center' }}>
              <div className="text-cyan" style={{ fontSize: '1.2rem' }}>
                <Network size={40} style={{ animation: 'spin 2s linear infinite', marginBottom: '1rem' }} />
                <p>Building Network Graph...</p>
              </div>
            </div>
          )}

          <svg ref={svgRef} style={{ width: '100%', height: '100%', background: '#06060c' }}></svg>

          
          <div style={{ position: 'absolute', top: '1rem', right: '1rem', display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
            <button className="btn" style={{ padding: '0.5rem', background: 'rgba(0,0,0,0.7)' }} onClick={handleReset} title="Reset">
              <RotateCcw size={16} />
            </button>
          </div>

          
          <div style={{
            position: 'absolute', bottom: '1rem', left: '1rem',
            background: 'rgba(0,0,0,0.85)', padding: '1rem 1.25rem', borderRadius: '12px',
            border: '1px solid var(--border-color)', backdropFilter: 'blur(8px)',
          }}>
            <h4 style={{ marginBottom: '0.75rem', fontSize: '0.85rem', color: '#fff' }}>Legend</h4>
            <div className="flex items-center gap-2 mb-1" style={{ fontSize: '0.8rem' }}>
              <div style={{ width: 14, height: 14, borderRadius: '50%', background: '#ff3366', boxShadow: '0 0 8px #ff3366' }}></div>
              <span>Malicious Node</span>
            </div>
            <div className="flex items-center gap-2 mb-1" style={{ fontSize: '0.8rem' }}>
              <div style={{ width: 14, height: 14, borderRadius: '50%', background: '#ff9f43' }}></div>
              <span>Suspicious Node</span>
            </div>
            <div className="flex items-center gap-2 mb-1" style={{ fontSize: '0.8rem' }}>
              <div style={{ width: 14, height: 14, borderRadius: '50%', background: '#00d4ff', boxShadow: '0 0 8px #00d4ff' }}></div>
              <span>Benign Node</span>
            </div>
            <div style={{ height: 1, background: 'var(--border-color)', margin: '0.5rem 0' }}></div>
            <div className="flex items-center gap-2 mb-1" style={{ fontSize: '0.8rem' }}>
              <div style={{ width: 22, height: 2, background: '#ff3366' }}></div>
              <span>Attack Flow</span>
            </div>
            <div className="flex items-center gap-2" style={{ fontSize: '0.8rem' }}>
              <div style={{ width: 22, height: 2, background: 'rgba(0, 255, 136, 0.4)' }}></div>
              <span>Benign Flow</span>
            </div>
          </div>

          
          {hoveredNode && (
            <div style={{
              position: 'absolute', top: '1rem', left: '1rem',
              background: 'rgba(0,0,0,0.9)', padding: '0.75rem 1rem', borderRadius: '10px',
              border: `1px solid ${hoveredNode.is_malicious ? '#ff3366' : '#00d4ff'}`,
              fontSize: '0.85rem', minWidth: '180px',
            }}>
              <div className="mono" style={{ color: hoveredNode.is_malicious ? '#ff3366' : '#00d4ff', fontWeight: 600 }}>
                {hoveredNode.ip || hoveredNode.label}
              </div>
              <div className="text-secondary" style={{ fontSize: '0.75rem', marginTop: '0.25rem' }}>
                Connections: {hoveredNode.degree} | Attack Ratio: {((hoveredNode.attack_ratio || 0) * 100).toFixed(0)}%
              </div>
            </div>
          )}
        </div>

        
        <div style={{ width: '280px', display: 'flex', flexDirection: 'column', gap: '1rem', flexShrink: 0 }}>
          
          {graphData && graphData.stats && (
            <div className="glass-card">
              <h3 style={{ fontSize: '1rem', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Eye size={16} className="text-cyan" /> Network Stats
              </h3>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
                <div style={{ background: 'rgba(0,212,255,0.06)', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                  <div className="text-secondary" style={{ fontSize: '0.7rem', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Nodes</div>
                  <div className="mono" style={{ fontSize: '1.4rem', fontWeight: 700, color: '#00d4ff' }}>{graphData.total_nodes}</div>
                </div>
                <div style={{ background: 'rgba(0,212,255,0.06)', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                  <div className="text-secondary" style={{ fontSize: '0.7rem', textTransform: 'uppercase', letterSpacing: '0.5px' }}>Edges</div>
                  <div className="mono" style={{ fontSize: '1.4rem', fontWeight: 700, color: '#00d4ff' }}>{graphData.total_edges}</div>
                </div>
                <div style={{ background: 'rgba(255,51,102,0.06)', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                  <div className="text-secondary" style={{ fontSize: '0.7rem', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
                    <ShieldAlert size={12} style={{ display: 'inline', verticalAlign: 'middle' }} /> Malicious
                  </div>
                  <div className="mono" style={{ fontSize: '1.4rem', fontWeight: 700, color: '#ff3366' }}>{graphData.stats.malicious_nodes}</div>
                </div>
                <div style={{ background: 'rgba(0,255,136,0.06)', padding: '0.75rem', borderRadius: '10px', textAlign: 'center' }}>
                  <div className="text-secondary" style={{ fontSize: '0.7rem', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
                    <Shield size={12} style={{ display: 'inline', verticalAlign: 'middle' }} /> Benign
                  </div>
                  <div className="mono" style={{ fontSize: '1.4rem', fontWeight: 700, color: '#00ff88' }}>{graphData.stats.benign_nodes}</div>
                </div>
              </div>

              
              <div style={{ marginTop: '1rem', padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: '8px' }}>
                <div className="flex justify-between mb-2" style={{ fontSize: '0.8rem' }}>
                  <span className="text-secondary">Attack Flows</span>
                  <span className="mono text-red">{graphData.stats.attack_edges}</span>
                </div>
                <div style={{ width: '100%', height: 6, background: 'rgba(255,255,255,0.05)', borderRadius: 3 }}>
                  <div style={{
                    width: `${(graphData.stats.attack_edges / Math.max(graphData.total_edges, 1)) * 100}%`,
                    height: '100%', background: 'linear-gradient(90deg, #ff3366, #ff6b8a)',
                    borderRadius: 3, transition: 'width 0.5s ease',
                  }}></div>
                </div>
                <div className="flex justify-between mt-2" style={{ fontSize: '0.8rem' }}>
                  <span className="text-secondary">Benign Flows</span>
                  <span className="mono text-green">{graphData.stats.benign_edges}</span>
                </div>
                <div style={{ width: '100%', height: 6, background: 'rgba(255,255,255,0.05)', borderRadius: 3 }}>
                  <div style={{
                    width: `${(graphData.stats.benign_edges / Math.max(graphData.total_edges, 1)) * 100}%`,
                    height: '100%', background: 'linear-gradient(90deg, #00ff88, #4dffaa)',
                    borderRadius: 3, transition: 'width 0.5s ease',
                  }}></div>
                </div>
              </div>
            </div>
          )}

          
          {graphData && graphData.stats && graphData.stats.attack_type_distribution && (
            <div className="glass-card">
              <h3 style={{ fontSize: '1rem', marginBottom: '0.75rem' }}>Attack Types</h3>
              {Object.entries(graphData.stats.attack_type_distribution)
                .filter(([k]) => k.toLowerCase() !== 'benign' && k.toLowerCase() !== 'normal')
                .sort((a, b) => b[1] - a[1])
                .slice(0, 6)
                .map(([type, count]) => (
                  <div key={type} className="flex justify-between items-center mb-2" style={{ fontSize: '0.85rem' }}>
                    <span className="badge badge-danger" style={{ fontSize: '0.7rem' }}>{type}</span>
                    <span className="mono text-secondary">{count}</span>
                  </div>
                ))}
            </div>
          )}

          
          {selectedNode && (
            <div className="glass-card animate-fade-in" style={{
              borderColor: selectedNode.is_malicious ? 'rgba(255,51,102,0.4)' : 'rgba(0,212,255,0.4)'
            }}>
              <h3 style={{ fontSize: '1rem', marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                {selectedNode.is_malicious ? <ShieldAlert size={16} className="text-red" /> : <Shield size={16} className="text-cyan" />}
                Node Details
              </h3>
              <div style={{ fontSize: '0.85rem' }}>
                <div className="flex justify-between mb-2">
                  <span className="text-secondary">IP Address</span>
                  <span className="mono">{selectedNode.ip || selectedNode.label}</span>
                </div>
                <div className="flex justify-between mb-2">
                  <span className="text-secondary">Status</span>
                  <span className={`badge ${selectedNode.is_malicious ? 'badge-danger' : 'badge-safe'}`}>
                    {selectedNode.is_malicious ? 'MALICIOUS' : selectedNode.is_suspicious ? 'SUSPICIOUS' : 'BENIGN'}
                  </span>
                </div>
                <div className="flex justify-between mb-2">
                  <span className="text-secondary">Connections</span>
                  <span className="mono">{selectedNode.degree}</span>
                </div>
                <div className="flex justify-between mb-2">
                  <span className="text-secondary">Attack Ratio</span>
                  <span className="mono" style={{ color: selectedNode.attack_ratio > 0.5 ? '#ff3366' : '#00ff88' }}>
                    {((selectedNode.attack_ratio || 0) * 100).toFixed(1)}%
                  </span>
                </div>
                {selectedNode.attack_count !== undefined && (
                  <div className="flex justify-between mb-2">
                    <span className="text-secondary">Attack Flows</span>
                    <span className="mono text-red">{selectedNode.attack_count}</span>
                  </div>
                )}
                {selectedNode.benign_count !== undefined && (
                  <div className="flex justify-between mb-2">
                    <span className="text-secondary">Benign Flows</span>
                    <span className="mono text-green">{selectedNode.benign_count}</span>
                  </div>
                )}
                {selectedNode.ports && selectedNode.ports.length > 0 && (
                  <div style={{ marginTop: '0.5rem' }}>
                    <span className="text-secondary" style={{ fontSize: '0.8rem', display: 'block', marginBottom: '0.25rem' }}>Active Ports</span>
                    <div className="flex gap-2" style={{ flexWrap: 'wrap' }}>
                      {selectedNode.ports.slice(0, 5).map(p => (
                        <span key={p} className="mono" style={{
                          fontSize: '0.75rem', padding: '2px 6px', background: 'rgba(0,212,255,0.1)',
                          borderRadius: '4px', border: '1px solid rgba(0,212,255,0.2)',
                        }}>{p}</span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {!selectedNode && !loading && graphData && (
            <div className="glass-card" style={{ textAlign: 'center', padding: '1.5rem', opacity: 0.6 }}>
              <Eye size={24} style={{ margin: '0 auto 0.5rem', opacity: 0.4 }} />
              <p style={{ fontSize: '0.85rem' }}>Click a node to view details</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default GraphView;
