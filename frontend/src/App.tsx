import { useEffect, useState } from 'react'
import { getUsers } from './api'
import { Chat } from './components/Chat'
import { Topology } from './components/Topology'
import type { CytoElements, User } from './types'

const sessionId = 'default'

export default function App() {
  const [users, setUsers] = useState<User[]>([])
  const [usersStatus, setUsersStatus] = useState('Loading users…')
  const [sender, setSender] = useState('')
  const [conversation, setConversation] = useState<CytoElements>()

  useEffect(() => {
    const controller = new AbortController()
    getUsers(controller.signal).then(result => {
      if (controller.signal.aborted) return
      setUsers(result)
      setSender(result[0]?.user_id ?? '')
      setUsersStatus('No users available')
    }).catch(() => {
      if (!controller.signal.aborted) setUsersStatus('Could not load users')
    })
    return () => controller.abort()
  }, [])

  return (
    <>
      <header className="masthead">
        <div className="brand-mark" aria-hidden="true"><i /><i /><i /></div>
        <h1>maybee</h1>
      </header>
      <main className="workspace">
        <Chat sessionId={sessionId} users={users} usersStatus={usersStatus} sender={sender}
          onSender={setSender} onAnalyze={result => setConversation(result.graph)} />
        <Topology sessionId={sessionId} conversation={conversation}
          users={users} selected={users.find(user => user.user_id === sender)} />
      </main>
    </>
  )
}
