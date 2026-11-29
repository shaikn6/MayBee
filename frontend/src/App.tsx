import { useEffect, useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import { ApiError, clearApiKey, createSession, getMe, getSessions, getUsers, setApiKey } from './api'
import type { Caller, Session } from './api'
import { Chat } from './components/Chat'
import { Topology } from './components/Topology'
import type { CytoElements, User } from './types'

function upsertSession(list: Session[], session: Session, prepend = false): Session[] {
  if (prepend) return [session, ...list.filter(item => item.session_id !== session.session_id)]
  if (list.some(item => item.session_id === session.session_id)) {
    return list.map(item => item.session_id === session.session_id ? session : item)
  }
  return [...list, session]
}

function Workspace({ caller }: { caller: Caller }) {
  const [active, setActive] = useState<{ id: string; conversation?: CytoElements }>()
  const sessionId = caller.dev ? 'default' : active?.id
  const [sessions, setSessions] = useState<Session[]>([])
  const [opening, setOpening] = useState(false)
  const [sessionError, setSessionError] = useState('')
  const [users, setUsers] = useState<User[]>([])
  const usersById = useMemo(() => new Map(users.map(user => [user.user_id, user])), [users])
  const [usersStatus, setUsersStatus] = useState('Loading users…')
  const [sender, setSender] = useState(caller.dev ? '' : caller.user_id)

  useEffect(() => {
    const controller = new AbortController()
    getUsers(controller.signal).then(result => {
      if (controller.signal.aborted) return
      setUsers(result)
      if (caller.dev) setSender(result[0]?.user_id ?? '')
      setUsersStatus('No users available')
    }).catch(error => {
      if (!controller.signal.aborted) setUsersStatus(error.message)
    })
    if (!caller.dev) {
      getSessions(controller.signal).then(result => {
        if (!controller.signal.aborted) setSessions(current => result.reduce((list, session) => upsertSession(list, session), current))
      }).catch(error => {
        if (!controller.signal.aborted) setSessionError(error.message)
      })
    }
    return () => controller.abort()
  }, [caller])

  async function openChat(choice: string) {
    if (!choice || opening) return
    setSessionError('')
    if (choice.startsWith('session:')) {
      setActive({ id: choice.slice('session:'.length) })
      return
    }
    const partner = choice.slice('user:'.length)
    setOpening(true)
    try {
      const { session_id } = await createSession(partner)
      setSessions(current => upsertSession(current, { session_id, participants: [caller.user_id, partner] }, true))
      setActive({ id: session_id })
    } catch (cause) {
      setSessionError(cause instanceof Error ? cause.message : 'Could not open the conversation.')
    } finally {
      setOpening(false)
    }
  }

  return (
    <main className="workspace">
      <Chat key={sessionId} sessionId={sessionId} users={users} usersById={usersById} usersStatus={usersStatus} sender={sender}
        senderLocked={!caller.admin} onSender={setSender} sessionPicker={caller.dev ? undefined : <>
          <label className="sender">
            Chat with
            <select value={active ? `session:${active.id}` : ''} disabled={opening || (!users.length && !sessions.length)}
              onChange={event => { void openChat(event.target.value) }}>
              <option value="" disabled>{opening ? 'Opening…' : users.length ? 'Select a person' : usersStatus}</option>
              <optgroup label="New chat">
                {users.filter(user => user.user_id !== caller.user_id).map(user =>
                  <option key={user.user_id} value={`user:${user.user_id}`}>{user.name}</option>)}
              </optgroup>
              {!!sessions.length && <optgroup label="Existing chats">
                {sessions.map(session => <option key={session.session_id} value={`session:${session.session_id}`}>
                  {session.participants.filter(id => id !== caller.user_id)
                    .map(id => usersById.get(id)?.name ?? id).join(', ') || 'Saved chat'}
                </option>)}
              </optgroup>}
            </select>
          </label>
          {sessionError && <p role="alert" className="warning">{sessionError}</p>}
        </>}
        onAnalyze={result => {
          setActive(current => (caller.dev && !current) || current?.id === result.telemetry.session_id
            ? { ...current, id: result.telemetry.session_id, conversation: result.graph }
            : current)
        }} />
      <Topology key={sessionId} sessionId={sessionId} conversation={active?.conversation}
        usersById={usersById} selected={usersById.get(sender)} />
    </main>
  )
}

export default function App() {
  const [caller, setCaller] = useState<Caller>()
  const [needsKey, setNeedsKey] = useState(false)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [pending, setPending] = useState(true)

  useEffect(() => {
    const controller = new AbortController()
    getMe(controller.signal).then(result => {
      if (!controller.signal.aborted) setCaller(result)
    }).catch(cause => {
      if (controller.signal.aborted) return
      if (cause instanceof ApiError && cause.status === 401) {
        clearApiKey()
        setNeedsKey(true)
        if (attempt === 0) return
      }
      setError(cause.message)
    }).finally(() => {
      if (!controller.signal.aborted) setPending(false)
    })
    return () => controller.abort()
  }, [attempt])

  function retry(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (needsKey) {
      const key = new FormData(event.currentTarget).get('key')
      if (typeof key !== 'string' || !key.trim()) return
      setApiKey(key.trim())
    }
    setError('')
    setPending(true)
    setAttempt(previous => previous + 1)
  }

  return (
    <>
      <header className="masthead">
        <div className="brand-mark" aria-hidden="true"><i /><i /><i /></div>
        <h1>maybee</h1>
      </header>
      {caller ? <Workspace caller={caller} /> : (
        <main className="key-gate">
          {error && <p role="alert" className="warning">{error}</p>}
          {needsKey ? (
            <form onSubmit={retry}>
              <label htmlFor="api-key">Enter API key</label>
              <input id="api-key" name="key" type="password" autoComplete="off" required />
              <button type="submit" disabled={pending}>Continue</button>
            </form>
          ) : pending ? <p role="status">Checking access…</p> : (
            <form onSubmit={retry}><button type="submit">Try again</button></form>
          )}
        </main>
      )}
    </>
  )
}
