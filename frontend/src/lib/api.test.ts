import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, describeDetail } from './api'

const reply = (body: unknown, status = 200) =>
  new Response(typeof body === 'string' ? body : JSON.stringify(body), { status })

function stubFetch(result: Response | Error) {
  const fetch = vi.fn(async () => {
    if (result instanceof Error) throw result
    return result
  })
  vi.stubGlobal('fetch', fetch)
  return fetch
}

afterEach(() => vi.unstubAllGlobals())

describe('request errors', () => {
  it('says the backend cannot be reached when no response arrives', async () => {
    stubFetch(new TypeError('Failed to fetch'))

    await expect(api.status()).rejects.toMatchObject({
      status: 0,
      message: expect.stringContaining('Cannot reach the backend'),
    })
  })

  it('shows the detail the API sent', async () => {
    stubFetch(reply({ detail: 'A benchmark is already running.' }, 409))

    const error = await api.startBenchmark().catch((problem) => problem)

    expect(error).toBeInstanceOf(ApiError)
    expect(error.message).toBe('A benchmark is already running.')
    expect(error.status).toBe(409)
  })

  it('turns validation lists into a sentence', async () => {
    stubFetch(
      reply(
        { detail: [{ loc: ['body', 'question'], msg: 'String should have at least 3 characters' }] },
        422,
      ),
    )

    await expect(api.compare('a')).rejects.toThrow(
      'question: String should have at least 3 characters',
    )
  })

  it('explains a proxy error that has no JSON body', async () => {
    stubFetch(reply('', 500))

    await expect(api.status()).rejects.toThrow(/500.*backend is running/)
  })

  it('rejects a successful reply that is not JSON', async () => {
    stubFetch(reply('<!doctype html>'))

    await expect(api.status()).rejects.toThrow('was not JSON')
  })

  it('describes details of any shape', () => {
    expect(describeDetail([{ odd: true }])).toBe('{"odd":true}')
    expect(describeDetail({ a: 1 })).toBe('{"a":1}')
  })
})

describe('request bodies', () => {
  const sent = (fetch: ReturnType<typeof stubFetch>) => {
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit]
    return { url, method: init.method, body: init.body }
  }

  it('asks for every question when none are named', async () => {
    const fetch = stubFetch(reply({}))
    await api.startBenchmark()

    expect(sent(fetch)).toEqual({
      url: '/api/benchmark/jobs',
      method: 'POST',
      body: '{"questionIds":null}',
    })
  })

  it('sends the chosen questions', async () => {
    const fetch = stubFetch(reply({}))
    await api.startBenchmark(['Q01', 'Q10'])

    expect(sent(fetch).body).toBe('{"questionIds":["Q01","Q10"]}')
  })

  it('says whether a rebuild is forced', async () => {
    const fetch = stubFetch(reply({}))
    await api.build(true)

    expect(sent(fetch).body).toBe('{"force":true}')
  })

  it('escapes identifiers placed in the path', async () => {
    const fetch = stubFetch(reply({}))
    await api.document('a/../b')

    expect(sent(fetch).url).toBe('/api/dataset/a%2F..%2Fb')
  })
})
