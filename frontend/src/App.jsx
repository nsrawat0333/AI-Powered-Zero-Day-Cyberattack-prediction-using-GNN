import React from 'react';
import { Routes, Route } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import Home from './pages/Home';
import DatasetViewer from './pages/DatasetViewer';
import GraphView from './pages/GraphView';
import AttackDetection from './pages/AttackDetection';
import BenchmarkReport from './pages/BenchmarkReport';
import Explainability from './pages/Explainability';

function App() {
  return (
    <div className="app-container">
      <Sidebar />
      <main className="main-content">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/datasets" element={<DatasetViewer />} />
          <Route path="/graph" element={<GraphView />} />
          <Route path="/detect" element={<AttackDetection />} />
          <Route path="/benchmark" element={<BenchmarkReport />} />
          <Route path="/explain" element={<Explainability />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
