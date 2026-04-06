import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
  timeout: 120000, // 2 minutes for training
});

// Error wrapper
const safeCall = async (fn) => {
  try {
    return await fn();
  } catch (err) {
    console.error('API Error:', err?.response?.data || err.message);
    return { error: err?.response?.data?.detail || err.message || 'Server unreachable' };
  }
};

export const getDatasets = () => safeCall(async () => {
  const { data } = await api.get('/datasets');
  return data;
});

export const getDatasetDetails = (dataset, page = 1) => safeCall(async () => {
  const { data } = await api.get(`/datasets/${dataset}?page=${page}`);
  return data;
});

export const trainModel = (payload) => safeCall(async () => {
  const { data } = await api.post('/train-model', payload);
  return data;
});

export const getTrainingStatus = (dataset) => safeCall(async () => {
  const { data } = await api.get(`/training-status/${dataset}`);
  return data;
});

export const runPrediction = (payload) => safeCall(async () => {
  const { data } = await api.post('/predict', payload);
  return data;
});

export const getGraphData = (dataset, maxNodes = 200) => safeCall(async () => {
  const { data } = await api.get(`/get-graph/${dataset}?max_nodes=${maxNodes}`);
  return data;
});

// New: Build graph from raw data (no training needed)
export const buildGraph = (dataset, maxNodes = 150, maxEdges = 400) => safeCall(async () => {
  const { data } = await api.get(`/build-graph/${dataset}?max_nodes=${maxNodes}&max_edges=${maxEdges}`);
  return data;
});

export const getExplanation = (payload) => safeCall(async () => {
  const { data } = await api.post('/explain', payload);
  return data;
});

// Health check
export const checkHealth = () => safeCall(async () => {
  const { data } = await api.get('/health');
  return data;
});

export default api;
