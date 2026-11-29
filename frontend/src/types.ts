export interface OKLCHColor {
  l: number
  c: number
  h: number
  css: string
  hex: string
}

export interface TokenAttribution {
  token: string
  start: number
  end: number
  intent: string
  weight: number
  color: OKLCHColor
}

export interface UtteranceTelemetry {
  turn_id: string
  session_id: string
  sender_id: string
  text: string
  timestamp: string
  intent_label: string
  abstained: boolean
  intent_scores: Record<string, number>
  color: OKLCHColor
  chroma_urgency: number
  authenticity: number
  tokens: TokenAttribution[]
  embedding_id: string
}

export interface Subtext {
  breakdown: string
  suggested_replies: [string, string, string]
  mirroring_warning: string | null
  writer: 'template' | 'mlx'
}

export interface GraphEdgeMetrics {
  latency_s: number
  semantic_shift: number
  lsm: number
  weight: number
}

export interface CytoElements {
  nodes: { data: { id: string; label: string; color: string; css: string; flagged?: boolean } }[]
  edges: { data: { id: string; source: string; target: string; lsm?: number; width?: number } }[]
}

export interface Alert {
  type: 'asymmetric_mirroring' | 'velocity_quarantine'
  user_id: string
  target_id: string
  severity: number
  detail: string
}

export const ALERT_LABELS: Record<Alert['type'], string> = {
  asymmetric_mirroring: 'Asymmetric mirroring',
  velocity_quarantine: 'Velocity quarantine',
}

export type GraphView = 'conversation' | 'network'

export interface GraphResponse {
  view: GraphView
  elements: CytoElements
  alerts: Alert[]
  symmetry?: number
}

export interface User {
  user_id: string
  name: string
  bio?: string
  color: OKLCHColor
  flagged: boolean
}

export interface MatchesResponse {
  user_id: string
  matches: { user_id: string; name: string; score: number; reasons: string[] }[]
  excluded: { user_id: string; name: string; reason: string }[]
  alerts: Alert[]
}

export interface AnalyzeRequest {
  session_id: string
  sender_id: string
  text: string
  timestamp?: string
}

export interface AnalyzeResponse {
  telemetry: UtteranceTelemetry
  subtext: Subtext
  graph: CytoElements
}
