import type { AnalyzeRequest, AnalyzeResponse, GraphResponse, GraphView, MatchesResponse, User } from './types'

const apiKeyStorageKey = 'maybee.apiKey'

export const getApiKey = () => sessionStorage.getItem(apiKeyStorageKey)
export const setApiKey = (key: string) => sessionStorage.setItem(apiKeyStorageKey, key)
export const clearApiKey = () => sessionStorage.removeItem(apiKeyStorageKey)

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, retryAfter: string | null) {
    super({
      401: 'Your API key is missing or invalid.',
      403: 'You do not have access to this resource.',
      429: retryAfter ? `Too many requests. Try again in ${retryAfter} seconds.` : 'Too many requests. Try again shortly.',
    }[status] ?? `Request failed (HTTP ${status}).`)
    this.status = status

  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const headers = new Headers(options?.headers)
  const key = getApiKey()
  if (key) headers.set('X-API-Key', key)
  const response = await fetch(path, { ...options, headers })
  if (!response.ok) throw new ApiError(response.status, response.headers.get('Retry-After'))
  return response.json()
}

export interface Caller {
  user_id: string
  admin: boolean
  dev: boolean
}

export const getMe = (signal: AbortSignal) => request<Caller>('/api/me', { signal })

export const getUsers = (signal: AbortSignal) => request<User[]>('/api/users', { signal })

export interface Session {
  session_id: string
  participants: string[]
}

export const getSessions = (signal: AbortSignal) => request<Session[]>('/api/sessions', { signal })

export const createSession = (withUser: string) =>
  request<{ session_id: string }>('/api/sessions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ with_user: withUser }),
  })

export const getGraph = (sessionId: string | undefined, view: GraphView, signal: AbortSignal) =>
  request<GraphResponse>(`/api/graph/${encodeURIComponent(view === 'network' ? 'global' : sessionId ?? '')}?view=${view}`, { signal })

export const getMatches = (userId: string, signal: AbortSignal) =>
  request<MatchesResponse>(`/api/matches/${encodeURIComponent(userId)}`, { signal })

export const analyze = (body: AnalyzeRequest) =>
  request<AnalyzeResponse>('/api/chat/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
