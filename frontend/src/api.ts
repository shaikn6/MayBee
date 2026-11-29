import type { AnalyzeRequest, AnalyzeResponse, GraphResponse, GraphView, MatchesResponse, User } from './types'

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options)
  if (!response.ok) throw new Error(`Request failed (HTTP ${response.status}).`)
  return response.json()
}

export const getUsers = (signal: AbortSignal) => request<User[]>('/api/users', { signal })

export const getGraph = (sessionId: string, view: GraphView, signal: AbortSignal) =>
  request<GraphResponse>(`/api/graph/${encodeURIComponent(view === 'network' ? 'global' : sessionId)}?view=${view}`, { signal })

export const getMatches = (userId: string, signal: AbortSignal) =>
  request<MatchesResponse>(`/api/matches/${encodeURIComponent(userId)}`, { signal })

export const analyze = (body: AnalyzeRequest) =>
  request<AnalyzeResponse>('/api/chat/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
