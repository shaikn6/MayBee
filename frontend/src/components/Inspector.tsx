import type { AnalyzeResponse } from '../types'

export function Inspector({ turn, onReply }: { turn?: Pick<AnalyzeResponse, 'telemetry' | 'subtext'>; onReply: (text: string) => void }) {
  return (
    <details className="inspector" open>
      <summary><span>maybee co-pilot</span> Subtext &amp; Intent Inspector</summary>
      {!turn ? <p className="muted">Send a message to see its intent and suggested replies.</p> : (
        <div className="inspector-body">
          <p>{turn.subtext.breakdown}</p>
          {turn.subtext.mirroring_warning && <p className="warning">{turn.subtext.mirroring_warning}</p>}
          <div className="metrics">
            <span>Chroma <strong>{turn.telemetry.chroma_urgency.toFixed(2)}</strong></span>
            <span>Authenticity <strong>{Math.round(turn.telemetry.authenticity * 100)}%</strong></span>
          </div>
          <h3>Intent scores</h3>
          <dl className="scores">
            {Object.entries(turn.telemetry.intent_scores).sort((a, b) => b[1] - a[1]).map(([intent, score]) => (
              <div key={intent}><dt>{intent}</dt><dd>{score.toFixed(2)}</dd></div>
            ))}
          </dl>
          <h3>Suggested replies</h3>
          <div className="replies">
            {turn.subtext.suggested_replies.map((reply, index) => (
              <button key={index} type="button" onClick={() => onReply(reply)}>{reply}</button>
            ))}
          </div>
        </div>
      )}
    </details>
  )
}
