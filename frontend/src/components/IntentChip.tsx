import type { UtteranceTelemetry } from '../types'

export function IntentChip({ telemetry }: { telemetry: UtteranceTelemetry }) {
  return (
    <span className={telemetry.abstained ? 'intent-chip neutral-chip' : 'intent-chip'}>
      {telemetry.abstained ? 'neutral' : telemetry.intent_label}
    </span>
  )
}
