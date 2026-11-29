import { expect, test } from 'vitest'
import { clearApiKey, getApiKey, setApiKey } from './api'
import { upsertSession } from './sessions'

test('stores the API key in session storage and clears only that key', () => {
  sessionStorage.setItem('unrelated', 'keep')
  expect(getApiKey()).toBeNull()
  setApiKey('first')
  expect(sessionStorage.getItem('maybee.apiKey')).toBe('first')
  setApiKey('replacement')
  expect(getApiKey()).toBe('replacement')
  clearApiKey()
  expect(getApiKey()).toBeNull()
  expect(sessionStorage.getItem('unrelated')).toBe('keep')
})

const first = { session_id: 'first', participants: ['ada', 'ben'] }
const second = { session_id: 'second', participants: ['ada', 'cleo'] }
const updated = { ...second, participants: ['ada', 'dev'] }

test('appends a new session and updates an existing session in place in the list order', () => {
  const original = [first]
  expect(upsertSession(original, second)).toEqual([first, second])
  expect(upsertSession([first, second], updated)).toEqual([first, updated])
  expect(original).toEqual([first])
})

test('moves a reopened session to the front without duplicating it', () => {
  expect(upsertSession([first, second], updated, true)).toEqual([updated, first])
})
