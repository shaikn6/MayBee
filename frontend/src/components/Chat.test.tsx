import { fireEvent, render, screen } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import { analyze } from '../api'
import { Chat } from './Chat'

vi.mock('../api', () => ({ analyze: vi.fn() }))

function renderChat() {
  render(<Chat sessionId="chat" users={[]} usersById={new Map()} usersStatus="Ready"
    sender="u_ada" senderLocked onSender={vi.fn()} onAnalyze={vi.fn()} />)
  const input = screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Message' })
  fireEvent.change(input, { target: { value: 'Hello' } })
  return input
}

test('Enter sends the current draft through analyze', async () => {
  vi.mocked(analyze).mockRejectedValueOnce(new Error('Analysis unavailable'))
  const input = renderChat()
  expect(fireEvent.keyDown(input, { key: 'Enter' })).toBe(false)
  expect(analyze).toHaveBeenCalledExactlyOnceWith({ session_id: 'chat', sender_id: 'u_ada', text: 'Hello' })
  expect((await screen.findByRole('alert')).textContent).toBe('Analysis unavailable')
  expect(input.value).toBe('Hello')
})

test('Shift+Enter does not call analyze', () => {
  const input = renderChat()
  fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })
  expect(analyze).not.toHaveBeenCalled()
})
