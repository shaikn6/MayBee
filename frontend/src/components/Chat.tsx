import { memo, useEffect, useRef, useState } from 'react'
import type { CSSProperties, FormEvent, KeyboardEvent, ReactNode } from 'react'
import { analyze } from '../api'
import type { AnalyzeResponse, User, UtteranceTelemetry } from '../types'
import { Inspector } from './Inspector'
import { IntentChip } from './IntentChip'

function attributedText({ text, tokens }: UtteranceTelemetry) {
  const characters = Array.from(text)
  const parts: ReactNode[] = []
  let cursor = 0
  for (const token of [...tokens].sort((a, b) => a.start - b.start)) {
    if (token.start < cursor || token.end <= token.start || token.end > characters.length) continue
    parts.push(characters.slice(cursor, token.start).join(''))
    parts.push(
      <mark key={token.start} title={token.intent} style={{ '--token': token.color.css } as CSSProperties}>
        {characters.slice(token.start, token.end).join('')}
      </mark>,
    )
    cursor = token.end
  }
  parts.push(characters.slice(cursor).join(''))
  return parts
}

const Bubble = memo(function Bubble({ telemetry, senderName, selected, onSelect }: {
  telemetry: UtteranceTelemetry
  senderName: string
  selected: boolean
  onSelect: (id: string) => void
}) {
  return (
    <button className="bubble" type="button" aria-pressed={selected}
      onClick={() => onSelect(telemetry.turn_id)} style={{ '--tone': telemetry.color.css } as CSSProperties}>
      <span className="bubble-meta">
        <strong>{senderName}</strong>
        <IntentChip telemetry={telemetry} />
      </span>
      <span className="message-text">{attributedText(telemetry)}</span>
    </button>
  )
})

interface Props {
  sessionId?: string
  sessionPicker?: ReactNode
  users: User[]
  usersById: ReadonlyMap<string, User>
  usersStatus: string
  sender: string
  senderLocked: boolean
  onSender: (id: string) => void
  onAnalyze: (result: AnalyzeResponse) => void
}

export function Chat({ sessionId, sessionPicker, users, usersById, usersStatus, sender, senderLocked, onSender, onAnalyze }: Props) {
  const [turns, setTurns] = useState<Pick<AnalyzeResponse, 'telemetry' | 'subtext'>[]>([])
  const [selected, setSelected] = useState<string>()
  const [draft, setDraft] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  const input = useRef<HTMLTextAreaElement>(null)
  const log = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight
  }, [turns])

  function submitOnEnter(event: KeyboardEvent<HTMLTextAreaElement>) {
    // isComposing: Enter confirms an IME candidate and must not send.
    if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    event.currentTarget.form?.requestSubmit()
  }

  async function send(event: FormEvent) {
    event.preventDefault()
    if (!sessionId || !sender || !draft.trim() || sending) return
    const text = draft
    setSending(true)
    setError('')
    try {
      const result = await analyze({ session_id: sessionId, sender_id: sender, text })
      const { telemetry, subtext } = result
      setTurns(previous => [...previous, { telemetry, subtext }])
      setSelected(result.telemetry.turn_id)
      setDraft(current => current === text ? '' : current)
      onAnalyze(result)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Message analysis failed.')
    } finally {
      setSending(false)
    }
  }

  return (
    <section className="pane chat" aria-labelledby="chat-heading">
      <header className="pane-header">
        <h2 id="chat-heading">Chromatic chat</h2>
        {sessionPicker ?? <label className="sender">
          Sender
          <select value={sender} onChange={event => onSender(event.target.value)} disabled={senderLocked || !users.length}>
            {users.length ? users.map(user => <option key={user.user_id} value={user.user_id}>{user.name}</option>) :
              <option value={sender}>{usersStatus}</option>}
          </select>
        </label>}
      </header>
      <div className="messages" role="log" aria-label="Conversation" ref={log}>
        {!turns.length && <p className="empty">{sessionId ? 'Send a message to start the conversation.' : 'Choose someone to chat with.'}</p>}
        {turns.map(({ telemetry }) => (
          <Bubble key={telemetry.turn_id} telemetry={telemetry}
            senderName={usersById.get(telemetry.sender_id)?.name ?? telemetry.sender_id}
            selected={selected === telemetry.turn_id} onSelect={setSelected} />
        ))}
      </div>
      <Inspector turn={turns.find(turn => turn.telemetry.turn_id === selected)} onReply={reply => {
        setDraft(reply)
        input.current?.focus()
      }} />
      <form className="composer" onSubmit={send}>
        {error && <p role="alert" className="warning">{error}</p>}
        <div className="compose-row">
          <textarea ref={input} aria-label="Message" placeholder="Write a message…" rows={2} maxLength={2000} disabled={!sessionId}
            value={draft} onChange={event => setDraft(event.target.value)}
            onKeyDown={submitOnEnter} />
          <button type="submit" disabled={!sessionId || sending || !sender || !draft.trim()}>
            {sending ? 'Analyzing…' : 'Send'} <span aria-hidden="true">↑</span>
          </button>
        </div>
      </form>
    </section>
  )
}
