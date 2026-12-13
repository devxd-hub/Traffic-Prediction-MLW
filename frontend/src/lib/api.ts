/**
 * Centralized ROADGUARD Backend API v1 Client (C30).
 * Single source of truth for base URL resolution, auth tokens, timeouts, and typed error parsing.
 */

import type {
  AIChatData,
  AIChatRequest,
  APIResponse,
  AccidentRiskFeatureInput,
  AnomalyDetectData,
  AnomalyDetectRequest,
  AnomalyEventsListData,
  ErrorResponse,
  HealthCheckData,
  KnowledgeSearchData,
  KnowledgeSearchRequest,
  LogoutData,
  ReportGenerateData,
  ReportGenerateRequest,
  ReportArchiveListData,
  RiskExplanationData,
  RiskHotspotsData,
  RiskHotspotsQueryParams,
  RiskPredictionData,
  RiskSamplesData,
  ScenarioSimulateData,
  ScenarioSimulateRequest,
  SystemInfoData,
  TokenData,
  TrafficForecastData,
  TrafficForecastRequest,
  TrafficHistoryData,
  TrafficSensorsListData,
  TrafficWindowData,
  UserLoginRequest,
  UserPublic,
  UserRegisterRequest,
} from '../types/roadguard';

const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000/api/v1';
const AUTH_STORAGE_KEY = 'roadguard_access_token';
const DEFAULT_TIMEOUT_MS = 25_000;
const HEAVY_TIMEOUT_MS = 60_000;

let memoryAuthToken: string | null = null;

export class ApiClientError extends Error {
  readonly statusCode: number;
  readonly code: string;
  readonly details: Array<Record<string, unknown>>;
  readonly isTimeout: boolean;
  readonly isNetworkError: boolean;

  constructor(options: {
    message: string;
    statusCode: number;
    code: string;
    details?: Array<Record<string, unknown>>;
    isTimeout?: boolean;
    isNetworkError?: boolean;
  }) {
    super(options.message);
    this.name = 'ApiClientError';
    this.statusCode = options.statusCode;
    this.code = options.code;
    this.details = options.details ?? [];
    this.isTimeout = Boolean(options.isTimeout);
    this.isNetworkError = Boolean(options.isNetworkError);
  }
}

export function resolveApiBaseUrl(overrideBaseUrl?: string): string {
  const raw =
    overrideBaseUrl ??
    (typeof process !== 'undefined' ? process.env.NEXT_PUBLIC_API_BASE_URL : undefined) ??
    DEFAULT_API_BASE_URL;
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) return DEFAULT_API_BASE_URL;
  try {
    const parsed = new URL(trimmed);
    if (!parsed.pathname || parsed.pathname === '/') {
      return `${parsed.origin}/api/v1`;
    }
  } catch {
    // Non-standard relative prefix: preserve caller string cleanly
  }
  return trimmed;
}

export function getAuthToken(): string | null {
  if (memoryAuthToken) return memoryAuthToken;
  if (typeof window !== 'undefined') {
    try {
      const stored = window.localStorage.getItem(AUTH_STORAGE_KEY);
      if (stored) {
        memoryAuthToken = stored;
        return stored;
      }
    } catch {
      // Storage unavailable (e.g., restricted privacy context)
    }
  }
  return null;
}

export function setAuthToken(token: string | null): void {
  memoryAuthToken = token ? token.trim() : null;
  if (typeof window !== 'undefined') {
    try {
      if (memoryAuthToken) {
        window.localStorage.setItem(AUTH_STORAGE_KEY, memoryAuthToken);
      } else {
        window.localStorage.removeItem(AUTH_STORAGE_KEY);
      }
    } catch {
      // Ignore browser storage quota/privacy failures gracefully
    }
  }
}

export function clearAuthToken(): void {
  setAuthToken(null);
}

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'PATCH' | 'DELETE';
  query?: Record<string, string | number | boolean | null | undefined>;
  body?: unknown;
  timeoutMs?: number;
  signal?: AbortSignal;
  baseUrl?: string;
  token?: string | null;
  headers?: Record<string, string>;
}

function buildUrl(
  baseUrl: string,
  path: string,
  query?: Record<string, string | number | boolean | null | undefined>,
): string {
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  const url = new URL(`${baseUrl}${cleanPath}`);
  if (query) {
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined && value !== null && value !== '') {
        url.searchParams.set(key, String(value));
      }
    }
  }
  return url.toString();
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<APIResponse<T>> {
  const baseUrl = resolveApiBaseUrl(options.baseUrl);
  const url = buildUrl(baseUrl, path, options.query);
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;

  const controller = new AbortController();
  const timeoutHandle = setTimeout(() => controller.abort('timeout'), timeoutMs);

  const forwardAbort = () => controller.abort(options.signal?.reason);
  if (options.signal) {
    if (options.signal.aborted) {
      controller.abort(options.signal.reason);
    } else {
      options.signal.addEventListener('abort', forwardAbort, { once: true });
    }
  }

  const reqHeaders: Record<string, string> = {
    Accept: 'application/json',
    ...options.headers,
  };
  if (options.body !== undefined) {
    reqHeaders['Content-Type'] = 'application/json';
  }
  const activeToken = options.token !== undefined ? options.token : getAuthToken();
  if (activeToken) {
    reqHeaders.Authorization = `Bearer ${activeToken}`;
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method: options.method ?? 'GET',
      headers: reqHeaders,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      signal: controller.signal,
    });
  } catch {
    clearTimeout(timeoutHandle);
    if (options.signal) {
      options.signal.removeEventListener('abort', forwardAbort);
    }
    const abortedByTimeout = controller.signal.aborted && controller.signal.reason === 'timeout';
    if (abortedByTimeout) {
      throw new ApiClientError({
        message: `Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s.`,
        statusCode: 408,
        code: 'REQUEST_TIMEOUT',
        isTimeout: true,
      });
    }
    throw new ApiClientError({
      message: 'Backend service is currently offline. Please start the server or retry in a moment.',
      statusCode: 0,
      code: 'BACKEND_UNREACHABLE',
      isNetworkError: true,
    });
  } finally {
    clearTimeout(timeoutHandle);
    if (options.signal) {
      options.signal.removeEventListener('abort', forwardAbort);
    }
  }

  let parsed: unknown = null;
  try {
    parsed = await response.json();
  } catch {
    if (!response.ok) {
      throw new ApiClientError({
        message: `Backend returned HTTP ${response.status} (${response.statusText}) with non-JSON body.`,
        statusCode: response.status,
        code: `HTTP_${response.status}`,
      });
    }
    throw new ApiClientError({
      message: 'Backend returned malformed JSON response.',
      statusCode: response.status,
      code: 'MALFORMED_RESPONSE',
    });
  }

  if (!response.ok) {
    const errPayload = parsed as Partial<ErrorResponse> | null;
    const detailObj = errPayload?.error;
    throw new ApiClientError({
      message: detailObj?.message || `Request failed with HTTP ${response.status}.`,
      statusCode: detailObj?.status_code ?? response.status,
      code: detailObj?.code ?? `HTTP_${response.status}`,
      details: Array.isArray(detailObj?.details) ? detailObj.details : [],
    });
  }

  return parsed as APIResponse<T>;
}

// ==============================================================================
// TYPED ENDPOINT HELPERS (C1–C4, C16–C29 -> C30–C39)
// ==============================================================================

export function fetchHealth(opts?: RequestOptions): Promise<APIResponse<HealthCheckData>> {
  return apiRequest<HealthCheckData>('/health', { ...opts, method: 'GET' });
}

export function fetchSystemInfo(opts?: RequestOptions): Promise<APIResponse<SystemInfoData>> {
  return apiRequest<SystemInfoData>('/system/info', { ...opts, method: 'GET' });
}

// Auth (C26)
export function registerUser(
  payload: UserRegisterRequest,
  opts?: RequestOptions,
): Promise<APIResponse<UserPublic>> {
  return apiRequest<UserPublic>('/auth/register', { ...opts, method: 'POST', body: payload });
}

export async function loginUser(
  payload: UserLoginRequest,
  opts?: RequestOptions,
): Promise<APIResponse<TokenData>> {
  const res = await apiRequest<TokenData>('/auth/login', { ...opts, method: 'POST', body: payload });
  if (res.data?.access_token) {
    setAuthToken(res.data.access_token);
  }
  return res;
}

export function fetchCurrentUser(opts?: RequestOptions): Promise<APIResponse<UserPublic>> {
  return apiRequest<UserPublic>('/auth/me', { ...opts, method: 'GET' });
}

export async function logoutUser(opts?: RequestOptions): Promise<APIResponse<LogoutData>> {
  try {
    return await apiRequest<LogoutData>('/auth/logout', { ...opts, method: 'POST' });
  } finally {
    clearAuthToken();
  }
}

// Traffic (C16–C17 / C32)
export function postTrafficForecast(
  payload: TrafficForecastRequest,
  opts?: RequestOptions,
): Promise<APIResponse<TrafficForecastData>> {
  return apiRequest<TrafficForecastData>('/traffic/forecast', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

export function fetchTrafficHistory(
  params?: {
    dataset_id?: string;
    sensor_id?: string;
    road_id?: string;
    start_utc?: string;
    end_utc?: string;
    limit?: number;
  },
  opts?: RequestOptions,
): Promise<APIResponse<TrafficHistoryData>> {
  return apiRequest<TrafficHistoryData>('/traffic/history', {
    ...opts,
    method: 'GET',
    query: params,
  });
}

export function fetchTrafficSensors(
  params?: {
    dataset_id?: 'metr_la' | 'pems_bay';
    limit?: number;
  },
  opts?: RequestOptions,
): Promise<APIResponse<TrafficSensorsListData>> {
  return apiRequest<TrafficSensorsListData>('/traffic/sensors', {
    ...opts,
    method: 'GET',
    query: params,
  });
}

export function fetchTrafficWindow(
  params?: {
    dataset_id?: 'metr_la' | 'pems_bay';
    sensor_id?: string;
    test_index?: number;
  },
  opts?: RequestOptions,
): Promise<APIResponse<TrafficWindowData>> {
  return apiRequest<TrafficWindowData>('/traffic/window', {
    ...opts,
    method: 'GET',
    query: params,
  });
}

export function fetchRiskSamples(
  params?: {
    limit?: number;
  },
  opts?: RequestOptions,
): Promise<APIResponse<RiskSamplesData>> {
  return apiRequest<RiskSamplesData>('/risk/samples', {
    ...opts,
    method: 'GET',
    query: params,
  });
}

// Risk, Hotspots, Explainability & Anomalies (C18–C21 / C33–C36)
export function postRiskPredict(
  payload: AccidentRiskFeatureInput,
  opts?: RequestOptions,
): Promise<APIResponse<RiskPredictionData>> {
  return apiRequest<RiskPredictionData>('/risk/predict', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

export function fetchRiskHotspots(
  params: RiskHotspotsQueryParams,
  opts?: RequestOptions,
): Promise<APIResponse<RiskHotspotsData>> {
  return apiRequest<RiskHotspotsData>('/risk/hotspots', {
    ...opts,
    method: 'GET',
    query: { ...params },
  });
}

export function postRiskExplain(
  payload: AccidentRiskFeatureInput,
  opts?: RequestOptions,
): Promise<APIResponse<RiskExplanationData>> {
  return apiRequest<RiskExplanationData>('/risk/explain', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

export function postAnomalyDetect(
  payload: AnomalyDetectRequest,
  opts?: RequestOptions,
): Promise<APIResponse<AnomalyDetectData>> {
  return apiRequest<AnomalyDetectData>('/anomalies/detect', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

export function fetchAnomalyEvents(
  params?: {
    dataset_id?: string;
    sensor_id?: string;
    road_id?: string;
    detection_status?: string;
    start_utc?: string;
    end_utc?: string;
    limit?: number;
  },
  opts?: RequestOptions,
): Promise<APIResponse<AnomalyEventsListData>> {
  return apiRequest<AnomalyEventsListData>('/anomalies/events', {
    ...opts,
    method: 'GET',
    query: params,
  });
}

// Knowledge & AI Chat (C22–C23 / C37)
export function postKnowledgeSearch(
  payload: KnowledgeSearchRequest,
  opts?: RequestOptions,
): Promise<APIResponse<KnowledgeSearchData>> {
  return apiRequest<KnowledgeSearchData>('/knowledge/search', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

export function postAiChat(
  payload: AIChatRequest,
  opts?: RequestOptions,
): Promise<APIResponse<AIChatData>> {
  return apiRequest<AIChatData>('/ai/chat', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

// Scenarios & Reports (C24–C25 / C38–C39)
export function postScenarioSimulate(
  payload: ScenarioSimulateRequest,
  opts?: RequestOptions,
): Promise<APIResponse<ScenarioSimulateData>> {
  return apiRequest<ScenarioSimulateData>('/scenarios/simulate', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

export function postReportGenerate(
  payload: ReportGenerateRequest,
  opts?: RequestOptions,
): Promise<APIResponse<ReportGenerateData>> {
  return apiRequest<ReportGenerateData>('/reports/generate', {
    timeoutMs: HEAVY_TIMEOUT_MS,
    ...opts,
    method: 'POST',
    body: payload,
  });
}

export function fetchPersistedReports(
  params?: { limit?: number },
  opts?: RequestOptions,
): Promise<APIResponse<ReportArchiveListData>> {
  return apiRequest<ReportArchiveListData>('/reports', {
    ...opts,
    method: 'GET',
    query: params,
  });
}
