import { fireEvent, render, screen } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import App from './App'
import { getApiKey, setApiKey } from './api'

vi.mock('./components/Topology', () => ({ Topology: () => null }))

test('a 401 clears a stale key and prompts for a replacement', async () => {
  setApiKey('stale')
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 401 })))
  render(<App />)
  expect(await screen.findByLabelText('Enter API key')).toBeTruthy()
  expect(getApiKey()).toBeNull()
})

test('submitting a valid key retries access and unlocks chat', async () => {
  const fetch = vi.fn(async (path: string, options: RequestInit) => {
    if (path !== '/api/me') return Response.json([])
    if (new Headers(options.headers).get('X-API-Key') === 'valid-key') {
      return Response.json({ user_id: 'u_ada', admin: false, dev: false })
    }
    return new Response(null, { status: 401 })
  })
  vi.stubGlobal('fetch', fetch)
  render(<App />)
  fireEvent.change(await screen.findByLabelText('Enter API key'), { target: { value: ' valid-key ' } })
  fireEvent.click(screen.getByRole('button', { name: 'Continue' }))
  expect(await screen.findByRole('heading', { name: 'Chromatic chat' })).toBeTruthy()
  expect(screen.queryByLabelText('Enter API key')).toBeNull()
  expect(getApiKey()).toBe('valid-key')
})
