import type { UtteranceTelemetry } from './types'

export function displayIntent(telemetry: Pick<UtteranceTelemetry, 'abstained' | 'intent_label'>) {
  return telemetry.abstained ? 'neutral' : telemetry.intent_label
}
