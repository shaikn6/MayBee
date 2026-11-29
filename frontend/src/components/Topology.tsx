import cytoscape from 'cytoscape'
import { useEffect, useRef, useState } from 'react'
import { getGraph, getMatches } from '../api'
import { ALERT_LABELS } from '../types'
import type { CytoElements, GraphResponse, GraphView, MatchesResponse, User } from '../types'

function Graph({ elements, view }: { elements: CytoElements; view: GraphView }) {
  const container = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const host = container.current
    if (!host) return
    const cy = cytoscape({
      container: host,
      elements,
      style: [
        { selector: 'node', style: {
          'background-color': 'data(color)', label: 'data(label)', color: '#edf2ef',
          'font-size': 12, 'text-valign': 'bottom', 'text-margin-y': 7,
          'text-wrap': 'ellipsis', 'text-max-width': '112px', width: 22, height: 22,
        } },
        { selector: 'node[?flagged]', style: {
          'border-width': 4, 'border-color': '#ffb080', 'border-style': 'double',
        } },
        { selector: 'edge', style: {
          width: 'data(width)',
          'line-color': '#6a7d77', 'target-arrow-color': '#6a7d77',
          'target-arrow-shape': view === 'conversation' ? 'triangle' : 'none',
          'curve-style': 'bezier',
        } },
      ],
      maxZoom: 1.5,
      layout: view === 'conversation'
        ? { name: 'breadthfirst', directed: true, padding: 40 }
        : { name: 'circle', padding: 48 },
    })
    const observer = new ResizeObserver(() => {
      cy.resize()
      cy.fit(undefined, 40)
    })
    observer.observe(host)
    return () => {
      observer.disconnect()
      cy.destroy()
    }
  }, [elements, view])

  return <div ref={container} className="graph-canvas" role="img"
    aria-label={`${view} graph with ${elements.nodes.length} nodes and ${elements.edges.length} edges`} />
}

interface Props {
  sessionId?: string
  conversation?: CytoElements
  selected?: User
  usersById: ReadonlyMap<string, User>
}

export function Topology({ sessionId, conversation, selected, usersById }: Props) {
  const [view, setView] = useState<GraphView>('conversation')
  const [graph, setGraph] = useState<GraphResponse>()
  const [matches, setMatches] = useState<MatchesResponse>()
  const [graphError, setGraphError] = useState<{ view: GraphView; message: string }>()
  const [matchError, setMatchError] = useState<{ userId: string; message: string }>()
  const userId = selected?.user_id

  const conversationUpdate = view === 'conversation' ? conversation : undefined

  useEffect(() => {
    if (!sessionId && view === 'conversation') return
    const controller = new AbortController()
    getGraph(sessionId, view, controller.signal).then(result => {
      if (controller.signal.aborted) return
      setGraph(result)
      setGraphError(undefined)
    }).catch(error => {
      if (!controller.signal.aborted) setGraphError({ view, message: error.message })
    })
    return () => controller.abort()
  }, [sessionId, view, conversationUpdate])

  useEffect(() => {
    if (!userId) return
    const controller = new AbortController()
    getMatches(userId, controller.signal).then(result => {
      if (controller.signal.aborted) return
      setMatches(result)
      setMatchError(undefined)
    }).catch(error => {
      if (!controller.signal.aborted) setMatchError({ userId, message: error.message })
    })
    return () => controller.abort()
  }, [userId, conversation])

  const currentGraph = graph?.view === view ? graph : undefined
  const elements = view === 'conversation' && conversation ? conversation : currentGraph?.elements
  const currentMatches = matches?.user_id === userId ? matches : undefined
  const alerts = graph?.alerts ?? currentMatches?.alerts ?? []
  const name = (id: string) => usersById.get(id)?.name ?? id

  return (
    <section className="pane topology" aria-labelledby="graph-heading">
      <header className="pane-header">
        <h2 id="graph-heading">Graphify</h2>
        <div className="toggle" role="group" aria-label="Graph view">
          {(['conversation', 'network'] as const).map(option => (
            <button type="button" key={option} aria-pressed={view === option} onClick={() => setView(option)}>
              {option === 'conversation' ? 'Conversation' : 'User network'}
            </button>
          ))}
        </div>
      </header>
      <div className="graph">
        {elements?.nodes.length ? <Graph elements={elements} view={view} /> :
          <p className="empty">{elements ? 'No nodes in this view yet.' : graphError?.view !== view &&
            (view === 'conversation' && !sessionId ? 'Choose a conversation to see its graph.' : 'Loading topology…')}</p>}
      </div>
      <div className="graph-key">
        <span>{elements ? `${elements.nodes.length} nodes · ${elements.edges.length} links` : 'Topology'}</span>
        {currentGraph?.symmetry !== undefined && <span>Symmetry {currentGraph.symmetry.toFixed(2)}</span>}
        <span><i /> Flagged user</span>
      </div>
      {graphError?.view === view && <p role="alert" className="warning graph-section">{graphError.message}</p>}
      <section className="graph-section">
        <h3>Anomaly alerts</h3>
        {alerts.length ? <ul className="results">
          {alerts.map(alert => (
            <li key={`${alert.type}:${alert.user_id}:${alert.target_id}`}>
              <strong className="warning">{name(alert.user_id)}{alert.target_id && ` → ${name(alert.target_id)}`}</strong>
              <span className="result-score">{Math.round(alert.severity * 100)}% severity</span>
              <p>{ALERT_LABELS[alert.type]}</p>
              <p>{alert.detail}</p>
            </li>
          ))}
        </ul> : <p className="muted">{graph || currentMatches ? 'No anomalies reported.' : 'Alerts appear when graph or match data loads.'}</p>}
      </section>
      <section className="graph-section">
        <h3>{selected ? `Matches for ${selected.name}` : 'User matches'}</h3>
        {userId && matchError?.userId === userId && <p role="alert" className="warning">{matchError.message}</p>}
        {currentMatches ? <>
          {currentMatches.matches.length ? <ul className="results">
            {currentMatches.matches.map(match => <li key={match.user_id}>
              <strong>{match.name}</strong><span className="result-score">{Math.round(match.score * 100)}%</span>
              <ul className="reasons">{match.reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul>
            </li>)}
          </ul> : <p className="muted">No matches found.</p>}
          <h4>Excluded</h4>
          {currentMatches.excluded.length ? <ul className="results">
            {currentMatches.excluded.map(match => <li key={match.user_id}>
              <strong>{match.name}</strong><p>{match.reason}</p>
            </li>)}
          </ul> : <p className="muted">No excluded users.</p>}
        </> : <p className="muted">{selected ? matchError?.userId !== userId && 'Loading matches…' : 'Select a sender to see matches.'}</p>}
      </section>
    </section>
  )
}
