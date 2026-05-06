import React, { useState, useEffect } from 'react';
import { getDatasets, getDatasetDetails, getCommonFeatures, uploadDataset } from '../utils/api';
import { Database, Download, Filter } from 'lucide-react';

const DatasetViewer = () => {
  const [datasets, setDatasets] = useState({});
  const [selectedDs, setSelectedDs] = useState('nf-bot-iot');
  const [details, setDetails] = useState(null);
  const [commonFeatures, setCommonFeatures] = useState(null);
  const [uploadFileState, setUploadFileState] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getDatasets().then(data => {
      if (data && data.datasets) {
        setDatasets(data.datasets);
      }
    });
  }, []);

  useEffect(() => {
    setLoading(true);
    getDatasetDetails(selectedDs, 1).then(data => {
      setDetails(data);
      setLoading(false);
    }).catch(() => setLoading(false));
  }, [selectedDs]);

  useEffect(() => {
    getCommonFeatures(['nf-bot-iot', 'nf-ton-iot']).then((data) => {
      if (data && !data.error) {
        setCommonFeatures(data);
      }
    });
  }, []);

  const handleUpload = async () => {
    if (!uploadFileState) return;
    const uploaded = await uploadDataset(uploadFileState, 'dashboard_upload');
    setUploadResult(uploaded);
  };

  return (
    <div className="animate-fade-in">
      <header className="mb-4 flex justify-between items-center">
        <div>
          <h1>IoT Datasets</h1>
          <p className="text-secondary">Browse and analyze training data</p>
        </div>
        <div className="flex gap-2">
          {Object.keys(datasets).map(key => (
            <button 
              key={key}
              className={`btn ${selectedDs === key ? 'btn-primary' : ''}`}
              onClick={() => setSelectedDs(key)}
            >
              {datasets[key].name || key}
            </button>
          ))}
        </div>
      </header>

      {loading ? (
        <div className="glass-card flex justify-center" style={{ padding: '3rem' }}>
          <div style={{ color: 'var(--acc-cyan)' }}>Loading dataset {selectedDs}...</div>
        </div>
      ) : details && !details.error ? (
        <div className="grid-cols-1" style={{ gap: '1.5rem', display: 'flex', flexDirection: 'column' }}>

          <div className="glass-card">
            <h3 className="mb-2">Upload Custom Dataset (CSV/Parquet)</h3>
            <p className="text-secondary mb-2" style={{ fontSize: '0.9rem' }}>
              Use upload for quick preview, then keep using built-in datasets for model training.
            </p>
            <div className="flex gap-2 items-center" style={{ flexWrap: 'wrap' }}>
              <input
                type="file"
                accept=".csv,.parquet"
                onChange={(e) => setUploadFileState(e.target.files?.[0] || null)}
              />
              <button className="btn btn-primary" onClick={handleUpload} disabled={!uploadFileState}>Upload & Preview</button>
            </div>
            {uploadResult && !uploadResult.error && (
              <div className="mt-4" style={{ fontSize: '0.85rem' }}>
                <div className="flex justify-between mb-1"><span className="text-secondary">File</span><span className="mono">{uploadResult.file}</span></div>
                <div className="flex justify-between mb-1"><span className="text-secondary">Rows Previewed</span><span className="mono">{uploadResult.rows_previewed}</span></div>
                <div className="flex justify-between"><span className="text-secondary">Columns</span><span className="mono">{(uploadResult.columns || []).length}</span></div>
              </div>
            )}
            {uploadResult?.error && <p className="text-red mt-4">{uploadResult.error}</p>}
          </div>

          {commonFeatures && (
            <div className="glass-card">
              <h3 className="mb-2">Common Feature Space (NF Datasets)</h3>
              <p className="text-secondary mb-2">Aligned numeric features: {commonFeatures.num_common_features}</p>
              <div className="data-table-wrapper" style={{ border: 'none', maxHeight: '160px', overflowY: 'auto' }}>
                <table className="data-table">
                  <thead><tr><th>Feature</th></tr></thead>
                  <tbody>
                    {(commonFeatures.common_features || []).slice(0, 60).map((feat) => (
                      <tr key={feat}><td className="mono">{feat}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
          
          <div className="grid-cols-3">
            <div className="glass-card">
              <h3 className="mb-2 text-cyan">{details.name}</h3>
              <p className="text-secondary mb-4">{details.description}</p>
              <div className="flex justify-between border-b" style={{ borderColor: 'var(--border-color)', paddingBottom: '0.5rem', marginBottom: '0.5rem' }}>
                <span className="text-secondary">Rows Displayed</span>
                <span className="mono">{details.data.length} / {details.total_rows}</span>
              </div>
              <div className="flex justify-between mb-4">
                <span className="text-secondary">Total Features</span>
                <span className="mono">{details.columns.length}</span>
              </div>
            </div>

            <div className="glass-card">
              <h3 className="mb-2">Class Distribution</h3>
              {Object.entries(details.class_distribution || {}).map(([c, count]) => (
                <div key={c} className="flex justify-between items-center mb-2">
                  <span className={`badge ${c.toLowerCase() === 'normal' || c === '0' ? 'badge-safe' : 'badge-danger'}`}>
                    {c}
                  </span>
                  <span className="mono">{count}</span>
                </div>
              ))}
            </div>
            
            <div className="glass-card">
              <h3 className="mb-2">Attack Types</h3>
              {Object.entries(details.attack_distribution || {}).slice(0,5).map(([c, count]) => (
                <div key={c} className="flex justify-between mb-1" style={{ fontSize: '0.9rem' }}>
                  <span>{c}</span>
                  <span className="mono text-secondary">{count}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="glass-card">
            <div className="flex justify-between items-center mb-4">
              <h3>Raw Flow Data</h3>
              <button className="btn"><Filter size={16}/> Filter</button>
            </div>
            <div className="data-table-wrapper" style={{ maxHeight: '500px', overflowY: 'auto' }}>
              <table className="data-table">
                <thead style={{ position: 'sticky', top: 0, backgroundColor: 'var(--bg-card)', zIndex: 10 }}>
                  <tr>
                    {details.columns.slice(0, 10).map(col => <th key={col}>{col}</th>)}
                  </tr>
                </thead>
                <tbody className="mono" style={{ fontSize: '0.85rem' }}>
                  {details.data.map((row, i) => (
                    <tr key={i}>
                      {details.columns.slice(0, 10).map(col => (
                        <td key={col}>{row[col]}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          
        </div>
      ) : (
        <div className="glass-card text-red">Error loading dataset: {details?.error}</div>
      )}
    </div>
  );
};

export default DatasetViewer;
