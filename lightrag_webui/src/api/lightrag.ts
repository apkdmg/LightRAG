import axios, { AxiosError } from 'axios'
import { backendBaseUrl, popularLabelsDefaultLimit, searchLabelsDefaultLimit } from '@/lib/constants'
import { errorMessage } from '@/lib/utils'
import { useSettingsStore } from '@/stores/settings'
import { useAuthStore } from '@/stores/state'
import { actingHeaderFor, useActingStore } from '@/stores/actingWorkspace'
import { navigationService } from '@/services/navigation'

// Types
export type LightragNodeType = {
  id: string
  labels: string[]
  properties: Record<string, any>
}

export type LightragEdgeType = {
  id: string
  source: string
  target: string
  type: string
  properties: Record<string, any>
}

export type LightragGraphType = {
  nodes: LightragNodeType[]
  edges: LightragEdgeType[]
}

export type LightragQueueStatus = {
  available: boolean
  queue_name?: string
  max_async?: number
  max_queue_size?: number
  queued?: number
  running?: number
  in_flight?: number
  worker_count?: number
  initialized?: boolean
  submitted_total?: number
  completed_total?: number
  failed_total?: number
  cancelled_total?: number
  rejected_total?: number
}

export type LightragRoleLLMConfig = {
  binding?: string | null
  model?: string | null
  host?: string | null
  max_async?: number
  timeout?: number
  has_model_kwargs?: boolean
  metadata?: Record<string, any>
}

export type LightragStatus = {
  status: 'healthy'
  working_directory: string
  input_directory: string
  configuration: {
    llm_binding: string
    llm_binding_host: string
    llm_model: string
    embedding_binding: string
    embedding_binding_host: string
    embedding_model: string
    kv_storage: string
    doc_status_storage: string
    graph_storage: string
    vector_storage: string
    workspace?: string
    storage_workspaces?: {
      kv_storage?: string | null
      doc_status_storage?: string | null
      graph_storage?: string | null
      vector_storage?: string | null
    }
    max_graph_nodes?: string
    enable_rerank?: boolean
    rerank_binding?: string | null
    rerank_model?: string | null
    rerank_binding_host?: string | null
    rerank_max_async?: number
    rerank_timeout?: number
    summary_language: string
    force_llm_summary_on_merge: boolean
    max_parallel_insert: number
    max_async: number
    llm_timeout?: number
    embedding_func_max_async: number
    embedding_batch_num: number
    embedding_timeout?: number
    cosine_threshold: number
    min_rerank_score: number
    related_chunk_number: number
    role_llm_config?: Record<string, LightragRoleLLMConfig>
  }
  update_status?: Record<string, any>
  core_version?: string
  api_version?: string
  auth_mode?: 'enabled' | 'disabled'
  pipeline_busy: boolean
  pipeline_active?: boolean
  pipeline_scanning?: boolean
  pipeline_destructive_busy?: boolean
  pipeline_pending_enqueues?: number
  llm_queue_status?: Record<string, LightragQueueStatus>
  embedding_queue_status?: LightragQueueStatus
  rerank_queue_status?: LightragQueueStatus
  keyed_locks?: {
    process_id: number
    cleanup_performed: {
      mp_cleaned: number
      async_cleaned: number
    }
    current_status: {
      total_mp_locks: number
      pending_mp_cleanup: number
      total_async_locks: number
      pending_async_cleanup: number
    }
  }
  webui_title?: string
  webui_description?: string
}

export type LightragDocumentsScanProgress = {
  is_scanning: boolean
  current_file: string
  indexed_count: number
  total_files: number
  progress: number
}

/**
 * Specifies the retrieval mode:
 * - "naive": Performs a basic search without advanced techniques.
 * - "local": Focuses on context-dependent information.
 * - "global": Utilizes global knowledge.
 * - "hybrid": Combines local and global retrieval methods.
 * - "mix": Integrates knowledge graph and vector retrieval.
 * - "bypass": Bypasses knowledge retrieval and directly uses the LLM.
 */
export type QueryMode = 'naive' | 'local' | 'global' | 'hybrid' | 'mix' | 'bypass'

export type Message = {
  role: 'user' | 'assistant' | 'system'
  content: string
  thinkingContent?: string
  displayContent?: string
  thinkingTime?: number | null
}

export type QueryRequest = {
  query: string
  /** Specifies the retrieval mode. */
  mode: QueryMode
  /** If True, only returns the retrieved context without generating a response. */
  only_need_context?: boolean
  /** If True, only returns the generated prompt without producing a response. */
  only_need_prompt?: boolean
  /** Defines the response format. Examples: 'Multiple Paragraphs', 'Single Paragraph', 'Bullet Points'. */
  response_type?: string
  /** If True, enables streaming output for real-time responses. */
  stream?: boolean
  /** Number of top items to retrieve. Represents entities in 'local' mode and relationships in 'global' mode. */
  top_k?: number
  /** Maximum number of text chunks to retrieve and keep after reranking. */
  chunk_top_k?: number
  /** Maximum number of tokens allocated for entity context in unified token control system. */
  max_entity_tokens?: number
  /** Maximum number of tokens allocated for relationship context in unified token control system. */
  max_relation_tokens?: number
  /** Maximum total tokens budget for the entire query context (entities + relations + chunks + system prompt). */
  max_total_tokens?: number
  /**
   * Stores past conversation history to maintain context.
   * Format: [{"role": "user/assistant", "content": "message"}].
   */
  conversation_history?: Message[]
  /** Number of complete conversation turns (user-assistant pairs) to consider in the response context. */
  history_turns?: number
  /** User-provided prompt for the query. If provided, this will be used instead of the default value from prompt template. */
  user_prompt?: string
  /** Enable reranking for retrieved text chunks. If True but no rerank model is configured, a warning will be issued. Default is True. */
  enable_rerank?: boolean
}

export type QueryResponse = {
  response: string
}

export type EntityUpdateResponse = {
  status: string
  message: string
  data: Record<string, any>
  operation_summary?: {
    merged: boolean
    merge_status: 'success' | 'failed' | 'not_attempted'
    merge_error: string | null
    operation_status: 'success' | 'partial_success' | 'failure'
    target_entity: string | null
    final_entity?: string | null
    renamed?: boolean
  }
}

export type DocActionResponse = {
  status: 'success' | 'partial_success' | 'failure'
  message: string
  track_id?: string
}

export type ScanResponse = {
  status: 'scanning_started' | 'scanning_skipped_pipeline_busy'
  message: string
  track_id: string
}

export type ReprocessFailedResponse = {
  status: 'reprocessing_started'
  message: string
  track_id: string
}

export type DeleteDocResponse = {
  status: 'deletion_started' | 'busy' | 'not_allowed'
  message: string
  doc_id: string
}

export type DocStatus =
  | 'pending'
  | 'parsing'
  | 'analyzing'
  | 'processing'
  | 'preprocessed'
  | 'processed'
  | 'failed'

export type DocStatusResponse = {
  id: string
  content_summary: string
  content_length: number
  status: DocStatus
  created_at: string
  updated_at: string
  track_id?: string
  chunks_count?: number
  error_msg?: string
  metadata?: Record<string, any>
  file_path: string
}

export type DocsStatusesResponse = {
  statuses: Partial<Record<DocStatus, DocStatusResponse[]>>
}

export type TrackStatusResponse = {
  track_id: string
  documents: DocStatusResponse[]
  total_count: number
  status_summary: Record<string, number>
}

export type DocumentsRequest = {
  status_filter?: DocStatus | null
  status_filters?: DocStatus[] | null
  page: number
  page_size: number
  sort_field: 'created_at' | 'updated_at' | 'id' | 'file_path'
  sort_direction: 'asc' | 'desc'
}

export type PaginationInfo = {
  page: number
  page_size: number
  total_count: number
  total_pages: number
  has_next: boolean
  has_prev: boolean
}

export type PaginatedDocsResponse = {
  documents: DocStatusResponse[]
  pagination: PaginationInfo
  status_counts: Record<string, number>
}

export type StatusCountsResponse = {
  status_counts: Record<string, number>
}

export type AuthStatusResponse = {
  auth_configured: boolean
  access_token?: string
  token_type?: string
  auth_mode?: 'enabled' | 'disabled'
  message?: string
  core_version?: string
  api_version?: string
  webui_title?: string
  webui_description?: string
  oauth2_enabled?: boolean
  oauth2_provider?: string | null
}

export type PipelineStatusResponse = {
  autoscanned: boolean
  busy: boolean
  job_name: string
  job_start?: string
  docs: number
  batchs: number
  cur_batch: number
  request_pending: boolean
  cancellation_requested?: boolean
  // Passed through from pipeline_status (the response allows extra keys).
  scanning?: boolean
  destructive_busy?: boolean
  pending_enqueues?: number
  latest_message: string
  history_messages?: string[]
  update_status?: Record<string, any>
}

export type LoginResponse = {
  access_token: string
  token_type: string
  auth_mode?: 'enabled' | 'disabled' | 'sso'  // Authentication mode identifier
  message?: string                    // Optional message
  role?: string
  username?: string
  core_version?: string
  api_version?: string
  webui_title?: string
  webui_description?: string
}

// OAuth2 / SSO types
export type OAuth2ConfigResponse = {
  oauth2_enabled: boolean
  oauth2_provider: string | null
}

export type OAuth2AuthorizeResponse = {
  authorization_url: string
  state: string
}

export type OAuth2CallbackResponse = {
  access_token: string
  token_type: string
  auth_mode: 'sso'
  role: string
  username: string
  core_version?: string
  api_version?: string
  webui_title?: string
  webui_description?: string
}

export const InvalidApiKeyError = 'Invalid API Key'
export const RequireApiKeError = 'API Key required'

// Axios instance
export const axiosInstance = axios.create({
  baseURL: backendBaseUrl,
  headers: {
    'Content-Type': 'application/json',
    // Lets usage records tell WebUI questions from other REST API clients.
    'X-LightRAG-Client': 'webui'
  },
  withCredentials: true  // Send cookies (HTTP-only SSO token cookie) with requests
})

// ========== Token Management ==========
// Prevent multiple requests from triggering token refresh simultaneously
let isRefreshingGuestToken = false;
let refreshTokenPromise: Promise<string> | null = null;

// Silent refresh for guest token
const silentRefreshGuestToken = async (): Promise<string> => {
  // If already refreshing, return the same Promise
  if (isRefreshingGuestToken && refreshTokenPromise) {
    return refreshTokenPromise;
  }

  isRefreshingGuestToken = true;
  refreshTokenPromise = (async () => {
    try {
      // Call /auth-status to get new guest token
      const response = await axios.get('/auth-status', {
        baseURL: backendBaseUrl,
        // This request must skip the interceptor to avoid adding expired token
        headers: { 'X-Skip-Interceptor': 'true' }
      });

      if (response.data.access_token && !response.data.auth_configured) {
        const newToken = response.data.access_token;
        // Update localStorage
        localStorage.setItem('LIGHTRAG-API-TOKEN', newToken);
        // Update auth state
        useAuthStore.getState().login(
          newToken,
          true,
          response.data.core_version,
          response.data.api_version,
          response.data.webui_title || null,
          response.data.webui_description || null
        );
        return newToken;
      } else {
        throw new Error('Failed to get guest token');
      }
    } finally {
      isRefreshingGuestToken = false;
      refreshTokenPromise = null;
    }
  })();

  return refreshTokenPromise;
};

// Interceptor: add api key and check authentication
axiosInstance.interceptors.request.use((config) => {
  // Skip interceptor for token refresh requests
  if (config.headers['X-Skip-Interceptor']) {
    delete config.headers['X-Skip-Interceptor'];
    return config;
  }

  const apiKey = useSettingsStore.getState().apiKey
  const token = localStorage.getItem('LIGHTRAG-API-TOKEN');
  const isSSOMode = localStorage.getItem('LIGHTRAG-SSO-MODE') === 'true';

  // In SSO mode, rely on the HTTP-only cookie (withCredentials) and do not
  // send an Authorization header — the stored token is a placeholder.
  if (token && !isSSOMode) {
    config.headers['Authorization'] = `Bearer ${token}`
  }
  if (apiKey) {
    config.headers['X-API-Key'] = apiKey
  }
  // Admin "act on workspace" (OQ-13): Documents calls go to the chosen
  // workspace. The server accepts the header from admins only and audits it.
  const acting = actingHeaderFor(config.url, useActingStore.getState().acting, useAuthStore.getState())
  if (acting) {
    for (const [name, value] of Object.entries(acting)) {
      config.headers[name] = value
    }
  }
  return config
})

// Interceptor：handle token renewal and authentication errors
axiosInstance.interceptors.response.use(
  (response) => {
    // ========== Check for new token from backend ==========
    const newToken = response.headers['x-new-token'];
    if (newToken) {
      localStorage.setItem('LIGHTRAG-API-TOKEN', newToken);

      // Optional: log in development mode
      if (import.meta.env.DEV) {
        console.log('[Auth] Token auto-renewed by backend');
      }

      // Update auth state with renewal tracking
      try {
        const payload = JSON.parse(atob(newToken.split('.')[1]));
        const authStore = useAuthStore.getState();
        if (authStore.isAuthenticated) {
          // Track token renewal time and expiration
          const renewalTime = Date.now();
          const expiresAt = payload.exp ? payload.exp * 1000 : 0;
          authStore.setTokenRenewal(renewalTime, expiresAt);

          // Update username (usually unchanged, but just in case)
          const newUsername = payload.sub;
          if (newUsername && newUsername !== authStore.username) {
            // Need to add setUsername method or just update via login
            // For now, we'll skip username update as it's rare
          }
        }
      } catch (error) {
        console.warn('[Auth] Failed to parse renewed token:', error);
      }
    }
    // ========== End of token renewal check ==========

    return response;
  },
  async (error: AxiosError) => {
    if (error.response) {
      if (error.response?.status === 401) {
        const originalRequest = error.config;

        // 1. For login API, throw error directly
        if (originalRequest?.url?.includes('/login')) {
          throw error;
        }

        // 2. Prevent infinite retry
        if (originalRequest && (originalRequest as any)._retry) {
          navigationService.navigateToLogin();
          return Promise.reject(new Error('Authentication required'));
        }

        // 3. Check if in guest mode
        const authStore = useAuthStore.getState();
        const currentToken = localStorage.getItem('LIGHTRAG-API-TOKEN');
        const isGuest = currentToken && authStore.isGuestMode;

        // 4. Guest mode: silent refresh and retry
        if (isGuest && originalRequest) {
          try {
            const newToken = await silentRefreshGuestToken();

            // Mark as retried to prevent infinite loop
            (originalRequest as any)._retry = true;

            // Update token in request headers
            originalRequest.headers['Authorization'] = `Bearer ${newToken}`;

            // Retry original request
            return axiosInstance(originalRequest);
          } catch (refreshError) {
            console.error('Failed to refresh guest token:', refreshError);
            // Refresh failed, navigate to login
            navigationService.navigateToLogin();
            return Promise.reject(new Error('Failed to refresh authentication'));
          }
        }

        // 5. Non-guest mode: navigate to login page
        navigationService.navigateToLogin();
        return Promise.reject(new Error('Authentication required'));
      }
      throw toApiError(error.response, error.config?.url)
    }
    throw error
  }
)

/**
 * An HTTP error from the API. The message keeps the long-standing
 * "<status> <statusText>\n<body>\n<url>" format that callers match on;
 * the fields carry the parts so a view can map them without parsing.
 */
export type ApiError = Error & {
  status: number
  detail: unknown
  requestId: string | null
}

type ErrorResponseLike = {
  status: number
  statusText?: string
  data?: unknown
  headers?: unknown
}

const readHeader = (headers: unknown, name: string): string | null => {
  if (!headers || typeof headers !== 'object') return null
  const h = headers as { get?: (key: string) => unknown } & Record<string, unknown>
  // AxiosHeaders exposes get(); plain objects (tests, adapters) use lower-case keys.
  const value = typeof h.get === 'function' ? h.get(name) : h[name] ?? h[name.toLowerCase()]
  return typeof value === 'string' && value ? value : null
}

export const toApiError = (response: ErrorResponseLike, url?: string): ApiError => {
  const err = new Error(
    `${response.status} ${response.statusText ?? ''}\n${JSON.stringify(response.data)}\n${url}`
  ) as ApiError
  const data = response.data as { detail?: unknown; request_id?: unknown } | null | undefined
  const bodyRequestId = data && typeof data === 'object' && typeof data.request_id === 'string' ? data.request_id : null
  err.status = response.status
  err.detail = data && typeof data === 'object' && 'detail' in data ? data.detail : null
  err.requestId = readHeader(response.headers, 'x-request-id') ?? bodyRequestId
  return err
}

// API methods
export const queryGraphs = async (
  label: string,
  maxDepth: number,
  maxNodes: number
): Promise<LightragGraphType> => {
  const response = await axiosInstance.get(`/graphs?label=${encodeURIComponent(label)}&max_depth=${maxDepth}&max_nodes=${maxNodes}`)
  return response.data
}

export const getGraphLabels = async (): Promise<string[]> => {
  const response = await axiosInstance.get('/graph/label/list')
  return response.data
}

export const getPopularLabels = async (limit: number = popularLabelsDefaultLimit): Promise<string[]> => {
  const response = await axiosInstance.get(`/graph/label/popular?limit=${limit}`)
  return response.data
}

export const searchLabels = async (query: string, limit: number = searchLabelsDefaultLimit): Promise<string[]> => {
  const response = await axiosInstance.get(`/graph/label/search?q=${encodeURIComponent(query)}&limit=${limit}`)
  return response.data
}

export const checkHealth = async (): Promise<
  LightragStatus | { status: 'error'; message: string }
> => {
  try {
    const response = await axiosInstance.get('/health')
    return response.data
  } catch (error) {
    return {
      status: 'error',
      message: errorMessage(error)
    }
  }
}

export const getDocuments = async (): Promise<DocsStatusesResponse> => {
  const response = await axiosInstance.get('/documents')
  return response.data
}

export const scanNewDocuments = async (): Promise<ScanResponse> => {
  const response = await axiosInstance.post('/documents/scan')
  return response.data
}

export const reprocessFailedDocuments = async (): Promise<ReprocessFailedResponse> => {
  const response = await axiosInstance.post('/documents/reprocess_failed')
  return response.data
}

export const getDocumentsScanProgress = async (): Promise<LightragDocumentsScanProgress> => {
  const response = await axiosInstance.get('/documents/scan-progress')
  return response.data
}

export const queryText = async (request: QueryRequest): Promise<QueryResponse> => {
  const response = await axiosInstance.post('/query', request)
  return response.data
}

export const queryTextStream = async (
  request: QueryRequest,
  onChunk: (chunk: string) => void,
  onError?: (error: string) => void
) => {
  const apiKey = useSettingsStore.getState().apiKey;
  const token = localStorage.getItem('LIGHTRAG-API-TOKEN');
  const isSSOMode = localStorage.getItem('LIGHTRAG-SSO-MODE') === 'true';
  const headers: HeadersInit = {
    'X-LightRAG-Client': 'webui',
    'Content-Type': 'application/json',
    'Accept': 'application/x-ndjson',
  };
  // In SSO mode, rely on the HTTP-only cookie instead of the header.
  if (token && !isSSOMode) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  if (apiKey) {
    headers['X-API-Key'] = apiKey;
  }

  try {
    const response = await fetch(`${backendBaseUrl}/query/stream`, {
      method: 'POST',
      headers: headers,
      body: JSON.stringify(request),
      credentials: 'include',  // Send cookies (SSO HTTP-only cookie) with the request
    });

    if (!response.ok) {
      // Handle 401 Unauthorized error specifically
      if (response.status === 401) {
        // Check if in guest mode
        const authStore = useAuthStore.getState();
        const currentToken = localStorage.getItem('LIGHTRAG-API-TOKEN');
        const isGuest = currentToken && authStore.isGuestMode;

        if (isGuest) {
          try {
            // Silent refresh token for guest mode
            const newToken = await silentRefreshGuestToken();

            // Retry stream request with new token
            const retryHeaders = { ...headers };
            retryHeaders['Authorization'] = `Bearer ${newToken}`;

            const retryResponse = await fetch(`${backendBaseUrl}/query/stream`, {
              method: 'POST',
              headers: retryHeaders,
              body: JSON.stringify(request),
            });

            if (!retryResponse.ok) {
              throw new Error(`HTTP error! status: ${retryResponse.status}`);
            }

            // Retry successful, process stream response
            // Re-execute the stream processing logic with retryResponse
            if (!retryResponse.body) {
              throw new Error('Response body is null');
            }

            const reader = retryResponse.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            while (true) {
              const { done, value } = await reader.read();
              if (done) break;

              buffer += decoder.decode(value, { stream: true });
              const lines = buffer.split('\n');
              buffer = lines.pop() || '';

              for (const line of lines) {
                if (line.trim()) {
                  try {
                    const parsed = JSON.parse(line);
                    if (parsed.response) {
                      onChunk(parsed.response);
                    } else if (parsed.error) {
                      onError?.(parsed.error);
                    }
                  } catch (parseError) {
                    console.error('Failed to parse JSON:', parseError, 'Line:', line);
                    onError?.(`JSON parse error: ${parseError}`);
                  }
                }
              }
            }

            // Process any remaining data in buffer
            if (buffer.trim()) {
              try {
                const parsed = JSON.parse(buffer);
                if (parsed.response) {
                  onChunk(parsed.response);
                } else if (parsed.error) {
                  onError?.(parsed.error);
                }
              } catch (parseError) {
                console.error('Failed to parse final buffer:', parseError);
              }
            }

            return; // Successfully completed retry
          } catch (refreshError) {
            console.error('Failed to refresh guest token for streaming:', refreshError);
            navigationService.navigateToLogin();
            throw new Error('Failed to refresh authentication', { cause: refreshError });
          }
        }

        // Non-guest mode: navigate to login page
        navigationService.navigateToLogin();

        // Create a specific authentication error
        const authError = new Error('Authentication required');
        throw authError;
      }

      // Handle other common HTTP errors with specific messages
      let errorBody = 'Unknown error';
      try {
        errorBody = await response.text(); // Try to get error details from body
      } catch { /* ignore */ }

      // Format error message similar to axios interceptor for consistency
      const url = `${backendBaseUrl}/query/stream`;
      throw new Error(
        `${response.status} ${response.statusText}\n${JSON.stringify(
          { error: errorBody }
        )}\n${url}`
      );
    }

    if (!response.body) {
      throw new Error('Response body is null');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break; // Stream finished
      }

      // Decode the chunk and add to buffer
      buffer += decoder.decode(value, { stream: true }); // stream: true handles multi-byte chars split across chunks

      // Process complete lines (NDJSON)
      const lines = buffer.split('\n');
      buffer = lines.pop() || ''; // Keep potentially incomplete line in buffer

      for (const line of lines) {
        if (line.trim()) {
          try {
            const parsed = JSON.parse(line);
            if (parsed.response) {
              onChunk(parsed.response);
            } else if (parsed.error && onError) {
              onError(parsed.error);
            }
          } catch (error) {
            console.error('Error parsing stream chunk:', line, error);
            if (onError) onError(`Error parsing server response: ${line}`);
          }
        }
      }
    }

    // Process any remaining data in the buffer after the stream ends
    if (buffer.trim()) {
      try {
        const parsed = JSON.parse(buffer);
        if (parsed.response) {
          onChunk(parsed.response);
        } else if (parsed.error && onError) {
          onError(parsed.error);
        }
      } catch (error) {
        console.error('Error parsing final chunk:', buffer, error);
        if (onError) onError(`Error parsing final server response: ${buffer}`);
      }
    }

  } catch (error) {
    const message = errorMessage(error);

    // Check if this is an authentication error
    if (message === 'Authentication required') {
      // Already navigated to login page in the response.status === 401 block
      console.error('Authentication required for stream request');
      if (onError) {
        onError('Authentication required');
      }
      return; // Exit early, no need for further error handling
    }

    // Check for specific HTTP error status codes in the error message
    const statusCodeMatch = message.match(/^(\d{3})\s/);
    if (statusCodeMatch) {
      const statusCode = parseInt(statusCodeMatch[1], 10);

      // Handle specific status codes with user-friendly messages
      let userMessage = message;

      switch (statusCode) {
        case 403:
          userMessage = 'You do not have permission to access this resource (403 Forbidden)';
          console.error('Permission denied for stream request:', message);
          break;
        case 404:
          userMessage = 'The requested resource does not exist (404 Not Found)';
          console.error('Resource not found for stream request:', message);
          break;
        case 429:
          userMessage = 'Too many requests, please try again later (429 Too Many Requests)';
          console.error('Rate limited for stream request:', message);
          break;
        case 500:
        case 502:
        case 503:
        case 504:
          userMessage = `Server error, please try again later (${statusCode})`;
          console.error('Server error for stream request:', message);
          break;
        default:
          console.error('Stream request failed with status code:', statusCode, message);
      }

      if (onError) {
        onError(userMessage);
      }
      return;
    }

    // Handle network errors (like connection refused, timeout, etc.)
    if (message.includes('NetworkError') ||
        message.includes('Failed to fetch') ||
        message.includes('Network request failed')) {
      console.error('Network error for stream request:', message);
      if (onError) {
        onError('Network connection error, please check your internet connection');
      }
      return;
    }

    // Handle JSON parsing errors during stream processing
    if (message.includes('Error parsing') || message.includes('SyntaxError')) {
      console.error('JSON parsing error in stream:', message);
      if (onError) {
        onError('Error processing response data');
      }
      return;
    }

    // Handle other errors
    console.error('Unhandled stream error:', message);
    if (onError) {
      onError(message);
    } else {
      console.error('No error handler provided for stream error:', message);
    }
  }
};

export const insertText = async (text: string): Promise<DocActionResponse> => {
  const response = await axiosInstance.post('/documents/text', { text })
  return response.data
}

export const insertTexts = async (texts: string[]): Promise<DocActionResponse> => {
  const response = await axiosInstance.post('/documents/texts', { texts })
  return response.data
}

export const uploadDocument = async (
  file: File,
  onUploadProgress?: (percentCompleted: number) => void
): Promise<DocActionResponse> => {
  const formData = new FormData()
  formData.append('file', file)

  const response = await axiosInstance.post('/documents/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data'
    },
    // prettier-ignore
    onUploadProgress:
      onUploadProgress !== undefined
        ? (progressEvent) => {
          const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total!)
          onUploadProgress(percentCompleted)
        }
        : undefined
  })
  return response.data
}

export const batchUploadDocuments = async (
  files: File[],
  onUploadProgress?: (fileName: string, percentCompleted: number) => void
): Promise<DocActionResponse[]> => {
  return await Promise.all(
    files.map(async (file) => {
      return await uploadDocument(file, (percentCompleted) => {
        onUploadProgress?.(file.name, percentCompleted)
      })
    })
  )
}

export const clearDocuments = async (): Promise<DocActionResponse> => {
  const response = await axiosInstance.delete('/documents')
  return response.data
}

export const clearCache = async (): Promise<{
  status: 'success' | 'fail'
  message: string
}> => {
  const response = await axiosInstance.post('/documents/clear_cache', {})
  return response.data
}

export const deleteDocuments = async (
  docIds: string[],
  deleteFile: boolean = false,
  deleteLLMCache: boolean = false
): Promise<DeleteDocResponse> => {
  const response = await axiosInstance.delete('/documents/delete_document', {
    data: { doc_ids: docIds, delete_file: deleteFile, delete_llm_cache: deleteLLMCache }
  })
  return response.data
}

export const getAuthStatus = async (): Promise<AuthStatusResponse> => {
  try {
    // Add a timeout to the request to prevent hanging
    const response = await axiosInstance.get('/auth-status', {
      timeout: 5000, // 5 second timeout
      headers: {
        'Accept': 'application/json' // Explicitly request JSON
      }
    });

    // Check if response is HTML (which indicates a redirect or wrong endpoint)
    const contentTypeHeader = response.headers['content-type'];
    const contentType = typeof contentTypeHeader === 'string' ? contentTypeHeader : '';
    if (contentType.includes('text/html')) {
      console.warn('Received HTML response instead of JSON for auth-status endpoint');
      return {
        auth_configured: true,
        auth_mode: 'enabled'
      };
    }

    // Strict validation of the response data
    if (response.data &&
        typeof response.data === 'object' &&
        'auth_configured' in response.data &&
        typeof response.data.auth_configured === 'boolean') {

      // For unconfigured auth, ensure we have an access token
      if (!response.data.auth_configured) {
        if (response.data.access_token && typeof response.data.access_token === 'string') {
          return response.data;
        } else {
          console.warn('Auth not configured but no valid access token provided');
        }
      } else {
        // For configured auth, just return the data
        return response.data;
      }
    }

    // If response data is invalid but we got a response, log it
    console.warn('Received invalid auth status response:', response.data);

    // Default to auth configured if response is invalid
    return {
      auth_configured: true,
      auth_mode: 'enabled'
    };
  } catch (error) {
    // If the request fails, assume authentication is configured
    console.error('Failed to get auth status:', errorMessage(error));
    return {
      auth_configured: true,
      auth_mode: 'enabled'
    };
  }
}

export const getPipelineStatus = async (): Promise<PipelineStatusResponse> => {
  const response = await axiosInstance.get('/documents/pipeline_status')
  return response.data
}

export const cancelPipeline = async (): Promise<{
  status: 'cancellation_requested' | 'not_busy'
  message: string
}> => {
  const response = await axiosInstance.post('/documents/cancel_pipeline')
  return response.data
}

export const loginToServer = async (username: string, password: string): Promise<LoginResponse> => {
  const formData = new URLSearchParams();
  formData.append('username', username);
  formData.append('password', password);
  formData.append('grant_type', 'password');

  const response = await axiosInstance.post('/login', formData, {
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' }
  });

  return response.data;
}

/**
 * Updates an entity's properties in the knowledge graph
 * @param entityName The name of the entity to update
 * @param updatedData Dictionary containing updated attributes
 * @param allowRename Whether to allow renaming the entity (default: false)
 * @param allowMerge Whether to merge into an existing entity when renaming to a duplicate name
 * @returns Promise with the updated entity information
 */
export const updateEntity = async (
  entityName: string,
  updatedData: Record<string, any>,
  allowRename: boolean = false,
  allowMerge: boolean = false
): Promise<EntityUpdateResponse> => {
  const response = await axiosInstance.post('/graph/entity/edit', {
    entity_name: entityName,
    updated_data: updatedData,
    allow_rename: allowRename,
    allow_merge: allowMerge
  })
  return response.data
}

/**
 * Updates a relation's properties in the knowledge graph
 * @param sourceEntity The source entity name
 * @param targetEntity The target entity name
 * @param updatedData Dictionary containing updated attributes
 * @returns Promise with the updated relation information
 */
export const updateRelation = async (
  sourceEntity: string,
  targetEntity: string,
  updatedData: Record<string, any>
): Promise<DocActionResponse> => {
  const response = await axiosInstance.post('/graph/relation/edit', {
    source_id: sourceEntity,
    target_id: targetEntity,
    updated_data: updatedData
  })
  return response.data
}

/**
 * Checks if an entity name already exists in the knowledge graph
 * @param entityName The entity name to check
 * @returns Promise with boolean indicating if the entity exists
 */
export const checkEntityNameExists = async (entityName: string): Promise<boolean> => {
  try {
    const response = await axiosInstance.get(`/graph/entity/exists?name=${encodeURIComponent(entityName)}`)
    return response.data.exists
  } catch (error) {
    console.error('Error checking entity name:', error)
    return false
  }
}

/**
 * Get the processing status of documents by tracking ID
 * @param trackId The tracking ID returned from upload, text, or texts endpoints
 * @returns Promise with the track status response containing documents and summary
 */
export const getTrackStatus = async (trackId: string): Promise<TrackStatusResponse> => {
  const response = await axiosInstance.get(`/documents/track_status/${encodeURIComponent(trackId)}`)
  return response.data
}

type InFlightPaginatedDocumentRequest = {
  controller: AbortController
  promise: Promise<PaginatedDocsResponse>
  subscriberCount: number
}

const getPaginatedDocumentsRequestKey = (request: DocumentsRequest): string =>
  JSON.stringify(request)

// Deduplicate in-flight paginated document requests with identical parameters.
// This prevents duplicate backend calls caused by overlapping timers/effects or
// React StrictMode double-mount behavior in development.
const inFlightPaginatedDocumentRequests = new Map<
  string,
  InFlightPaginatedDocumentRequest
>()

const releasePaginatedDocumentSubscriber = (
  requestKey: string,
  requestEntry: InFlightPaginatedDocumentRequest,
  abortIfLastSubscriber: boolean
): void => {
  requestEntry.subscriberCount = Math.max(0, requestEntry.subscriberCount - 1)

  if (requestEntry.subscriberCount !== 0) {
    return
  }

  if (inFlightPaginatedDocumentRequests.get(requestKey) === requestEntry) {
    inFlightPaginatedDocumentRequests.delete(requestKey)
  }

  if (abortIfLastSubscriber) {
    requestEntry.controller.abort()
  }
}

const subscribeToPaginatedDocumentsRequest = (
  request: DocumentsRequest
): {
  requestKey: string
  requestEntry: InFlightPaginatedDocumentRequest
  release: (abortIfLastSubscriber: boolean) => void
} => {
  const requestKey = getPaginatedDocumentsRequestKey(request)
  let requestEntry = inFlightPaginatedDocumentRequests.get(requestKey)

  if (!requestEntry) {
    const controller = new AbortController()
    requestEntry = {
      controller,
      subscriberCount: 0,
      promise: paginatedDocumentsPost(request, controller)
        .finally(() => {
          if (inFlightPaginatedDocumentRequests.get(requestKey) === requestEntry) {
            inFlightPaginatedDocumentRequests.delete(requestKey)
          }
        })
    }
    inFlightPaginatedDocumentRequests.set(requestKey, requestEntry)
  }

  requestEntry.subscriberCount += 1

  let released = false
  const release = (abortIfLastSubscriber: boolean): void => {
    if (released) {
      return
    }
    released = true
    releasePaginatedDocumentSubscriber(
      requestKey,
      requestEntry,
      abortIfLastSubscriber
    )
  }

  return {
    requestKey,
    requestEntry,
    release
  }
}

const defaultPaginatedDocumentsPost = async (
  request: DocumentsRequest,
  controller: AbortController
): Promise<PaginatedDocsResponse> => {
  const response = await axiosInstance.post('/documents/paginated', request, {
    signal: controller.signal
  })
  return response.data
}

let paginatedDocumentsPost = defaultPaginatedDocumentsPost

export const abortDocumentsPaginated = (request: DocumentsRequest): void => {
  const requestKey = getPaginatedDocumentsRequestKey(request)
  const inFlightRequest = inFlightPaginatedDocumentRequests.get(requestKey)

  if (!inFlightRequest) {
    return
  }

  inFlightPaginatedDocumentRequests.delete(requestKey)
  inFlightRequest.controller.abort()
}

export const __resetPaginatedDocumentRequestsForTests = (): void => {
  for (const { controller } of inFlightPaginatedDocumentRequests.values()) {
    controller.abort()
  }
  inFlightPaginatedDocumentRequests.clear()
  paginatedDocumentsPost = defaultPaginatedDocumentsPost
}

export const __setPaginatedDocumentsPostForTests = (
  post: typeof defaultPaginatedDocumentsPost
): void => {
  paginatedDocumentsPost = post
}

/**
 * Get documents with pagination support
 * @param request The pagination request parameters
 * @returns Promise with paginated documents response
 */
export const getDocumentsPaginated = async (request: DocumentsRequest): Promise<PaginatedDocsResponse> => {
  const { requestEntry, release } = subscribeToPaginatedDocumentsRequest(request)

  try {
    return await requestEntry.promise
  } finally {
    release(false)
  }
}

export const getDocumentsPaginatedWithTimeout = (
  request: DocumentsRequest,
  timeoutMs: number = 30000,
  errorMsg: string = 'Document fetch timeout'
): Promise<PaginatedDocsResponse> => {
  const { requestEntry, release } = subscribeToPaginatedDocumentsRequest(request)

  return new Promise<PaginatedDocsResponse>((resolve, reject) => {
    let timedOut = false
    const timeoutId = setTimeout(() => {
      timedOut = true
      release(true)
      reject(new Error(errorMsg))
    }, timeoutMs)

    requestEntry.promise
      .then(response => {
        if (timedOut) {
          return
        }
        clearTimeout(timeoutId)
        release(false)
        resolve(response)
      })
      .catch(error => {
        if (timedOut) {
          return
        }
        clearTimeout(timeoutId)
        release(false)
        reject(error)
      })
  })
}

/**
 * Get counts of documents by status
 * @returns Promise with status counts response
 */
export const getDocumentStatusCounts = async (): Promise<StatusCountsResponse> => {
  const response = await axiosInstance.get('/documents/status_counts')
  return response.data
}

// ==================== OAuth2 / SSO API ====================

/**
 * Get OAuth2 configuration status (enabled flag and provider).
 */
export const getOAuth2Config = async (): Promise<OAuth2ConfigResponse> => {
  try {
    const response = await axiosInstance.get('/oauth2/config')
    return response.data
  } catch (error) {
    console.error('Failed to get OAuth2 config:', error)
    return { oauth2_enabled: false, oauth2_provider: null }
  }
}

/**
 * Initiate the OAuth2 login flow; returns the provider authorization URL.
 */
export const initiateOAuth2Login = async (): Promise<OAuth2AuthorizeResponse> => {
  const response = await axiosInstance.get('/oauth2/authorize')
  return response.data
}

/**
 * Exchange an OAuth2 authorization code for tokens.
 */
export const handleOAuth2Callback = async (
  code: string,
  state: string
): Promise<OAuth2CallbackResponse> => {
  const response = await axiosInstance.get('/oauth2/callback', {
    params: { code, state }
  })
  return response.data
}

/**
 * Per-workspace BYO LLM / Vision-LLM provider configuration.
 * The owner supplies an OpenAI-compatible provider per slot; the system default
 * is the fallback. Secrets are never returned by the server — only a masked view.
 */
/** The provider actually in effect for a slot (custom override or system default). */
export type ReasoningEffort = 'none' | 'low' | 'medium' | 'high'

export type ProviderEffective = {
  binding: string | null
  model: string | null
  host: string | null
  reasoning_effort: string | null
  source: 'custom' | 'system_default'
}

export type ProviderSlotMasked = {
  base_url: string | null
  model: string | null
  reasoning_effort: string | null
  preset_id: string | null
  api_key_set: boolean
  api_key_preview: string
  active: boolean
  /** Present on GET; the live provider in use (incl. the default's host/model). */
  effective?: ProviderEffective
}

/** The three role-group slots. */
export type ProviderSlotKey = 'extraction' | 'query' | 'vision'

export type ProviderConfigMasked = {
  extraction: ProviderSlotMasked
  query: ProviderSlotMasked
  vision: ProviderSlotMasked
  updated_at: string | null
  updated_by: string | null
}

/** One slot in an update request. Omit `api_key` to keep the stored key. */
export type ProviderSlotInput = {
  base_url?: string
  api_key?: string
  model?: string
  reasoning_effort?: string
  preset_id?: string
}

export type UpdateProviderConfigRequest = {
  extraction?: ProviderSlotInput
  query?: ProviderSlotInput
  vision?: ProviderSlotInput
}

/**
 * Build the optional X-Target-Workspace header for admin on-behalf-of calls.
 * When `targetWorkspace` is falsy the request acts on the caller's own workspace.
 */
const targetWorkspaceHeader = (targetWorkspace?: string | null) =>
  targetWorkspace ? { 'X-Target-Workspace': targetWorkspace } : undefined

/** Fetch the masked provider config for a workspace (own, or an admin's target). */
export const getProviderConfig = async (
  targetWorkspace?: string | null
): Promise<ProviderConfigMasked> => {
  const response = await axiosInstance.get('/workspace/provider-config', {
    headers: targetWorkspaceHeader(targetWorkspace)
  })
  return response.data
}

/** Set/update one or both provider slots. `test` probes connectivity first. */
export const updateProviderConfig = async (
  body: UpdateProviderConfigRequest,
  test = false,
  targetWorkspace?: string | null
): Promise<ProviderConfigMasked> => {
  const response = await axiosInstance.put('/workspace/provider-config', body, {
    params: { test },
    headers: targetWorkspaceHeader(targetWorkspace)
  })
  return response.data
}

/** Clear a provider override (slot = 'all' | 'extraction' | 'query' | 'vision'). */
export const deleteProviderConfig = async (
  slot: 'all' | ProviderSlotKey = 'all',
  targetWorkspace?: string | null
): Promise<ProviderConfigMasked> => {
  const response = await axiosInstance.delete('/workspace/provider-config', {
    params: { slot },
    headers: targetWorkspaceHeader(targetWorkspace)
  })
  return response.data
}

/** One LLM role's live, credential-scrubbed effective configuration. */
export type EffectiveRoleConfig = {
  binding: string | null
  model: string | null
  host: string | null
  reasoning_effort: string | null
  is_cross_provider: boolean
  source: 'custom' | 'system_default'
}

export type EffectiveRolesResponse = {
  roles: Record<string, EffectiveRoleConfig>
}

/** Ground-truth: what each LLM role (incl. vlm) is actually calling right now. */
export const getEffectiveRoleConfig = async (
  targetWorkspace?: string | null
): Promise<EffectiveRolesResponse> => {
  const response = await axiosInstance.get('/workspace/provider-config/effective', {
    headers: targetWorkspaceHeader(targetWorkspace)
  })
  return response.data
}

/** One slot of the server default, with what's in use and the .env fallback. */
export type ServerProviderSlot = Omit<ProviderSlotMasked, 'effective'> & {
  effective: Omit<ProviderEffective, 'source'> & {
    source: 'webui' | 'env'
    api_key_preview: string
  }
  env: {
    binding: string | null
    host: string | null
    model: string | null
    api_key_preview: string
  }
}

/** Counts, not names: an outage can pause thousands of workspaces. */
export type ServerProviderPauses = {
  total: number
  by_slot: Record<ProviderSlotKey, number>
  reasons: { kind: string | null; status_code: number | null; count: number }[]
  since: number | null
}

export type ServerProviderView = {
  extraction: ServerProviderSlot
  query: ServerProviderSlot
  vision: ServerProviderSlot
  updated_at: string | null
  updated_by: string | null
  status: 'ok' | 'unreadable' | 'no_secret'
  impact: {
    total_workspaces: number
    own_provider_by_slot: Record<ProviderSlotKey, number>
    own_provider_total: number
  }
  paused: ServerProviderPauses
  /** Set on a change: how many workspaces resumed ingestion because of it. */
  resumed?: number
}

export type ServerProviderTestResult = {
  ok: boolean
  outcome:
    | 'ok'
    | 'invalid_key'
    | 'spend_limit'
    | 'model_rejected'
    | 'unreachable'
    | 'provider_error'
  status_code: number | null
  message: string
  latency_ms: number
  can_apply_anyway: boolean
}

/** Admin-only: the server default provider and who a change would affect. */
export const getServerProvider = async (): Promise<ServerProviderView> => {
  const response = await axiosInstance.get('/admin/system-provider')
  return response.data
}

/** Admin-only: whether the server default can be managed here. Cheap to call. */
export const getServerProviderAvailability = async (): Promise<{ available: boolean }> => {
  const response = await axiosInstance.get('/admin/system-provider/status')
  return response.data
}

export type OwnProviderWorkspaceList = {
  workspaces: { workspace_id: string; slots: ProviderSlotKey[] }[]
  total: number
  page: number
  page_size: number
}

/** Admin-only: one page of the workspaces a server default doesn't reach. */
export const listOwnProviderWorkspaces = async (
  page = 1,
  pageSize = 20,
  search?: string
): Promise<OwnProviderWorkspaceList> => {
  const response = await axiosInstance.get('/admin/system-provider/own-providers', {
    params: { page, page_size: pageSize, search }
  })
  return response.data
}

/** Admin-only: try a slot as it stands in the form. Saves nothing. */
export const testServerProvider = async (
  slot: ProviderSlotKey,
  input: ProviderSlotInput
): Promise<ServerProviderTestResult> => {
  const response = await axiosInstance.post('/admin/system-provider/test', { slot, ...input })
  return response.data
}

/** Admin-only: set the server default for a slot. It applies immediately. */
export const updateServerProvider = async (
  slot: ProviderSlotKey,
  input: ProviderSlotInput
): Promise<ServerProviderView> => {
  const response = await axiosInstance.put('/admin/system-provider', { [slot]: input })
  return response.data
}

/** Admin-only: return a slot to the .env configuration. */
export const clearServerProvider = async (slot: ProviderSlotKey): Promise<ServerProviderView> => {
  const response = await axiosInstance.delete('/admin/system-provider', { params: { slot } })
  return response.data
}

/** How a pool member is paid for. Subscriptions are always used first. */
export type PoolBilling = 'subscription' | 'payg'

/** One member of a slot's provider pool, as stored. Never carries a key. */
export type PoolMemberView = {
  name: string
  billing: PoolBilling
  base_url: string
  model: string
  limit: number
  enabled: boolean
  bulk_only: boolean
  stream: boolean
  wait_budget: number
  timeout: number | null
  reasoning_effort: string | null
  api_key_set: boolean
  api_key_preview: string
}

/** What a member is doing right now in the running pool. */
export type PoolLiveMember = {
  name: string
  limit: number
  enabled: boolean
  in_flight: number
  resting_seconds: number
  resting_for: string
  call_seconds: number
  answered: number
  rejected: number
  failed: number
}

export type SlotPoolView = {
  enabled: boolean
  members: PoolMemberView[]
  running: boolean
  live: { waiting: number; workspace_limit: number; members: PoolLiveMember[] } | null
}

export type ServerPoolsView = {
  /** False when pools cannot run on this server; `reason` says why. */
  available: boolean
  reason: string
  pools: Record<ProviderSlotKey, SlotPoolView>
  resumed?: number
}

/** A member as submitted. Omit `api_key` to keep or reuse a key for its base URL. */
export type PoolMemberInput = Omit<PoolMemberView, 'api_key_set' | 'api_key_preview'> & {
  api_key?: string
}

export type PoolMemberPatch = Partial<
  Pick<
    PoolMemberView,
    'enabled' | 'billing' | 'model' | 'limit' | 'bulk_only' | 'stream' | 'wait_budget' | 'timeout'
  >
>

/** Admin-only: each slot's provider pool and its live state. */
export const getServerPools = async (): Promise<ServerPoolsView> => {
  const response = await axiosInstance.get('/admin/system-provider/pools')
  return response.data
}

/** Admin-only: replace a slot's pool. It applies immediately. */
export const setServerPool = async (
  slot: ProviderSlotKey,
  pool: { enabled: boolean; members: PoolMemberInput[] }
): Promise<ServerPoolsView> => {
  const response = await axiosInstance.put(`/admin/system-provider/pools/${slot}`, pool)
  return response.data
}

/** Admin-only: switch a slot's pool on or off, keeping its members. */
export const switchServerPool = async (
  slot: ProviderSlotKey,
  enabled: boolean
): Promise<ServerPoolsView> => {
  const response = await axiosInstance.patch(`/admin/system-provider/pools/${slot}`, { enabled })
  return response.data
}

/** Admin-only: activate, deactivate or retune one member of a slot's pool. */
export const updateServerPoolMember = async (
  slot: ProviderSlotKey,
  name: string,
  patch: PoolMemberPatch
): Promise<ServerPoolsView> => {
  const response = await axiosInstance.patch(
    `/admin/system-provider/pools/${slot}/members/${encodeURIComponent(name)}`,
    patch
  )
  return response.data
}

/** Admin-only: remove a slot's pool. The slot goes back to its single provider. */
export const deleteServerPool = async (slot: ProviderSlotKey): Promise<ServerPoolsView> => {
  const response = await axiosInstance.delete(`/admin/system-provider/pools/${slot}`)
  return response.data
}

/** A workspace as listed by the admin endpoint. */
export type AdminWorkspace = {
  workspace_id: string
  owner_username: string
  is_active: boolean
}

export type AdminWorkspaceListResponse = {
  workspaces: AdminWorkspace[]
  total: number
  page: number
  page_size: number
}

/** Admin-only: list workspaces (used by the provider "Manage workspace" selector). */
export const listAdminWorkspaces = async (
  page = 1,
  pageSize = 20,
  search?: string
): Promise<AdminWorkspaceListResponse> => {
  const response = await axiosInstance.get('/admin/workspaces', {
    params: { page, page_size: pageSize, search }
  })
  return response.data
}

/** The signed-in user's own workspace, and whether they may delete it now. */
export type OwnWorkspace = {
  workspace_id: string
  can_delete: boolean
  /** Seconds left before deleting requires signing in again; 0 = sign in again now. */
  sign_in_seconds_left: number
}

/** Phrase the server requires to confirm deleting a workspace. */
export const DELETE_WORKSPACE_CONFIRMATION = 'DELETE MY WORKSPACE'

export const getOwnWorkspace = async (): Promise<OwnWorkspace> => {
  const response = await axiosInstance.get('/workspace')
  return response.data
}

/**
 * Permanently delete the caller's own workspace and all its data. The server
 * takes the workspace from the session; no workspace ID is sent.
 */
export const deleteOwnWorkspace = async (): Promise<{ status: string; message: string }> => {
  const response = await axiosInstance.delete('/workspace', {
    data: { confirm: DELETE_WORKSPACE_CONFIRMATION }
  })
  return response.data
}
