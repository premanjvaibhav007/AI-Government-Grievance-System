import axios from 'axios';

// Dynamically determine backend base URL
const isStandaloneOrProd = typeof window !== 'undefined' && (window.location.port === '8000' || window.location.port === '');
const defaultApiUrl = isStandaloneOrProd ? '/api' : 'http://localhost:8000/api';
const defaultMlUrl  = isStandaloneOrProd ? '' : 'http://localhost:8000';

const API_BASE_URL = import.meta.env.VITE_API_URL || defaultApiUrl;
const ML_BASE_URL  = import.meta.env.VITE_ML_URL  || defaultMlUrl;

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem('token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export const authService = {
  login: async (email, password) => {
    const res = await apiClient.post('/auth/login', { email, password });
    if (res.data.token) {
      localStorage.setItem('token', res.data.token);
      localStorage.setItem('user', JSON.stringify(res.data));
    }
    return res.data;
  },
  register: async (name, email, password) => {
    const res = await apiClient.post('/auth/register', { name, email, password });
    if (res.data.token) {
      localStorage.setItem('token', res.data.token);
      localStorage.setItem('user', JSON.stringify(res.data));
    }
    return res.data;
  },
  logout: () => {
    localStorage.removeItem('token');
    localStorage.removeItem('user');
  },
  getCurrentUser: () => {
    const userStr = localStorage.getItem('user');
    return userStr ? JSON.parse(userStr) : null;
  }
};

export const complaintService = {
  submitComplaint: async (data) => {
    const res = await apiClient.post('/complaints/submit', data);
    return res.data;
  },
  getMyComplaints: async () => {
    const res = await apiClient.get('/complaints/my');
    return res.data;
  },
  getComplaintById: async (id) => {
    const res = await apiClient.get(`/complaints/${id}`);
    return res.data;
  },
  // Real-time AI preview prior to submission
  previewAiTriage: async (text, location, language = 'en') => {
    try {
      const res = await axios.post(`${ML_BASE_URL}/predict/full`, {
        complaint_text: text,
        location: location || 'Unspecified',
        language: language
      });
      return res.data;
    } catch (e) {
      console.warn("AI preview endpoint unavailable, using mock:", e);
      return null;
    }
  }
};

export const adminService = {
  getAllComplaints: async (priority = null, status = null) => {
    const params = {};
    if (priority) params.priority = priority;
    if (status) params.status = status;
    const res = await apiClient.get('/admin/complaints', { params });
    return res.data;
  },
  getDashboardStats: async () => {
    const res = await apiClient.get('/admin/stats');
    return res.data;
  },
  overridePriority: async (id, data) => {
    const res = await apiClient.post(`/admin/complaints/${id}/override`, data);
    return res.data;
  },
  getDepartments: async () => {
    const res = await apiClient.get('/admin/departments');
    return res.data;
  }
};

export default apiClient;

