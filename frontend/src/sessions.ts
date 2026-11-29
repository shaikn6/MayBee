import type { Session } from './api'

export function upsertSession(list: Session[], session: Session, prepend = false): Session[] {
  if (prepend) return [session, ...list.filter(item => item.session_id !== session.session_id)]
  if (list.some(item => item.session_id === session.session_id)) {
    return list.map(item => item.session_id === session.session_id ? session : item)
  }
  return [...list, session]
}
