import axios from 'axios';
import { useAuthStore } from './store';
import {
  Token,
  User,
  Document,
  ChatResponse,
  Conversation,
  ConversationDetail,
  EvaluationRun,
  ExperimentRun,
  ExperimentRunRequest,
  HealthStatus,
  ComparisonResult,
  Source,
  VoiceTurnResponse
} from '@/types';

export const api = axios.create({
  baseURL: process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'
});

api.interceptors.request.use((config) => {
  const token = useAuthStore.getState().token;
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

api.interceptors.response.use(
  (r) => r,
  (error) => {
    if (error.response?.status === 401) {
      useAuthStore.getState().logout();
      if (typeof window !== 'undefined' && !window.location.pathname.includes('/login')) {
        window.location.href = '/login';
      }
    }
    return Promise.reject(error);
  }
);

export const apiClient = {
  auth: {
    login: async (username: string, password: string): Promise<Token> => {
      const data = new URLSearchParams();
      data.append('username', username);
      data.append('password', password);
      return api
        .post<Token>('/api/auth/login', data, {
          headers: { 'Content-Type': 'application/x-www-form-urlencoded' }
        })
        .then((r) => r.data);
    },
    register: async (email: string, password: string, full_name: string): Promise<Token> =>
      api.post<Token>('/api/auth/register', { email, password, full_name }).then((r) => r.data),
    me: async (): Promise<User> => api.get<User>('/api/auth/me').then((r) => r.data)
  },
  documents: {
    list: async (): Promise<Document[]> => api.get<Document[]>('/api/documents').then((r) => r.data),
    get: async (id: string): Promise<Document> => api.get<Document>(`/api/documents/${id}`).then((r) => r.data),
    upload: async (file: File): Promise<Document> => {
      const form = new FormData();
      form.append('file', file);
      return api.post<Document>('/api/documents/upload', form).then((r) => r.data);
    },
    delete: async (id: string): Promise<{ message: string }> =>
      api.delete<{ message: string }>(`/api/documents/${id}`).then((r) => r.data),
    summary: async (id: string): Promise<{ summary: string; sources: Source[] }> =>
      api.post<{ summary: string; sources: Source[] }>(`/api/documents/${id}/summary`).then((r) => r.data),
    compare: async (ids: string[], query?: string): Promise<ComparisonResult> =>
      api.post<ComparisonResult>('/api/documents/compare', { document_ids: ids, query }).then((r) => r.data)
  },
  chat: {
    send: async (query: string, conversation_id?: string): Promise<ChatResponse> =>
      api.post<ChatResponse>('/api/chat', { query, conversation_id }).then((r) => r.data),
    listConversations: async (): Promise<Conversation[]> =>
      api.get<Conversation[]>('/api/chat/conversations').then((r) => r.data),
    getConversation: async (id: string): Promise<ConversationDetail> =>
      api.get<ConversationDetail>(`/api/chat/conversations/${id}`).then((r) => r.data),
    updateConversation: async (id: string, title: string): Promise<Conversation> =>
      api.patch<Conversation>(`/api/chat/conversations/${id}`, { title }).then((r) => r.data),
    deleteConversation: async (id: string): Promise<{ message: string }> =>
      api.delete<{ message: string }>(`/api/chat/conversations/${id}`).then((r) => r.data),
    stream: (query: string, conversation_id?: string): EventSource => {
      const token = useAuthStore.getState().token;
      const base = (api.defaults.baseURL || '').replace(/\/+$/, '');
      const url = new URL(`${base}/api/chat/stream`);
      if (token) url.searchParams.append('token', token);
      url.searchParams.append('query', query);
      if (conversation_id) url.searchParams.append('conversation_id', conversation_id);
      return new EventSource(url.toString());
    }
  },
  voice: {
    turn: async (audio: Blob, conversation_id?: string, fault?: string): Promise<VoiceTurnResponse> => {
      const form = new FormData();
      const ext = audio.type.includes('ogg') ? 'ogg' : audio.type.includes('mp4') ? 'm4a' : 'webm';
      form.append('audio', audio, `question.${ext}`);
      if (conversation_id) form.append('conversation_id', conversation_id);
      if (fault) form.append('fault', fault);
      return api.post<VoiceTurnResponse>('/api/voice/turn', form).then((r) => r.data);
    },
    faults: async (): Promise<{ enabled: boolean; faults: Record<string, string> }> =>
      api.get('/api/voice/faults').then((r) => r.data)
  },
  feedback: {
    submit: async (message_id: string, rating: number, text?: string): Promise<any> =>
      api.post('/api/feedback', { message_id, rating, feedback_text: text }).then((r) => r.data)
  },
  evaluations: {
    list: async (): Promise<EvaluationRun[]> => api.get<EvaluationRun[]>('/api/evaluations').then((r) => r.data),
    run: async (name?: string): Promise<EvaluationRun> =>
      api.post<EvaluationRun>('/api/evaluations/run', { name }).then((r) => r.data)
  },
  experiments: {
    list: async (): Promise<ExperimentRun[]> => api.get<ExperimentRun[]>('/api/experiments').then((r) => r.data),
    get: async (id: string): Promise<ExperimentRun> => api.get<ExperimentRun>(`/api/experiments/${id}`).then((r) => r.data),
    run: async (req: ExperimentRunRequest): Promise<ExperimentRun> =>
      api.post<ExperimentRun>('/api/experiments/run', req).then((r) => r.data),
    delete: async (id: string): Promise<{ message: string }> =>
      api.delete<{ message: string }>(`/api/experiments/${id}`).then((r) => r.data)
  },
  health: {
    check: async (): Promise<HealthStatus> => api.get<HealthStatus>('/api/health').then((r) => r.data)
  }
};