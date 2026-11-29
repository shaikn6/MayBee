import type { AnalyzeResponse } from '../types'
import { IntentChip } from './IntentChip'

export function Inspector({ turn, onReply }: { turn?: Pick<AnalyzeResponse, 'telemetry' | 'subtext'>; onReply: (text: string) => void }) {
  const { telemetry, subtext } = turn ?? {}
  return (
    <details className="inspector" open>
      <summary><span>maybee co-pilot</span> Subtext &amp; Intent Inspector</summary>
      {!telemetry || !subtext ? <p className="muted">Send a message to see its intent and suggested replies.</p> : (
        <div className="inspector-body">
          <p>{subtext.breakdown}</p>
          {subtext.mirroring_warning && <p className="warning">{subtext.mirroring_warning}</p>}
          <div className="metrics">
            <span>Chroma <strong>{telemetry.chroma_urgency.toFixed(2)}</strong></span>
            <span>Authenticity <strong>{Math.round(telemetry.authenticity * 100)}%</strong></span>
          </div>
          <div className="intent-summary">
            <IntentChip telemetry={telemetry} />
            <small className="muted">
              {telemetry.abstained
                ? 'Abstained · no confident intent'
                : `Intent score ${Math.round((telemetry.intent_scores[telemetry.intent_label] ?? 0) * 100)}%`}
            </small>
          </div>
          <h3>Intent scores</h3>
          <dl className="scores">
            {Object.entries(telemetry.intent_scores).sort((a, b) => b[1] - a[1]).map(([intent, score]) => (
              <div key={intent}><dt>{intent}</dt><dd>{score.toFixed(2)}</dd></div>
            ))}
          </dl>
          <div className="reply-heading">
            <h3>Suggested replies</h3>
            <small className="muted">writer: {subtext.writer}</small>
          </div>
          <div className="replies">
            {subtext.suggested_replies.map((reply, index) => (
              <button key={index} type="button" onClick={() => onReply(reply)}>{reply}</button>
            ))}
          </div>
        </div>
      )}
    </details>
  )
}
