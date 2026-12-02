import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError } from './api'
import type { BenchmarkJob, BenchmarkResponse, EngineStatus } from '../types'

const FAST_MS = 1500
const SLOW_MS = 5000

const message = (error: unknown) => (error as Error).message

/**
 * The engine's status, polled for as long as the page is open: quickly while it
 * builds, slowly otherwise, so a restart or a rebuild is always noticed.
 */
export function useEngineStatus() {
  const [status, setStatus] = useState<EngineStatus | null>(null)
  const [unreachable, setUnreachable] = useState('')
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    let cancelled = false
    let timer: number | undefined

    const poll = async () => {
      let delay = FAST_MS
      try {
        const payload = await api.status()
        if (cancelled) return
        setStatus(payload)
        setUnreachable('')
        const busy = payload.state === 'building' || payload.state === 'idle' || payload.rebuilding
        delay = busy ? FAST_MS : SLOW_MS
      } catch (error) {
        if (cancelled) return
        setUnreachable(message(error))
      }
      timer = window.setTimeout(poll, delay)
    }

    poll()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [revision])

  /** Ask again now, for instance right after requesting a build. */
  const refresh = useCallback(() => setRevision((value) => value + 1), [])

  return { status, unreachable, refresh }
}

/** The current benchmark job, followed until it finishes. */
export function useBenchmark(reachable: boolean) {
  const [job, setJob] = useState<BenchmarkJob | null>(null)
  const [result, setResult] = useState<BenchmarkResponse | null>(null)
  const [resultJobId, setResultJobId] = useState('')
  const [error, setError] = useState('')
  const [starting, setStarting] = useState(false)
  const recovered = useRef(false)

  const accept = useCallback((next: BenchmarkJob) => {
    setJob(next)
    if (next.status === 'running') return
    if (next.result) {
      setResult(next.result)
      setResultJobId(next.id)
    }
    if (next.status === 'failed') setError(next.error || 'The benchmark failed.')
  }, [])

  // After a page reload, pick up the latest job the backend knows about.
  useEffect(() => {
    if (!reachable || recovered.current) return
    recovered.current = true
    api
      .jobs()
      .then(async ({ jobs }) => {
        if (jobs.length) accept(await api.job(jobs[0].id))
      })
      .catch(() => {
        recovered.current = false
      })
  }, [reachable, accept])

  const runningId = job?.status === 'running' ? job.id : ''
  useEffect(() => {
    if (!runningId) return
    let cancelled = false
    let timer: number | undefined

    const follow = async () => {
      try {
        const next = await api.job(runningId)
        if (cancelled) return
        setError('')
        accept(next)
        if (next.status !== 'running') return
      } catch (problem) {
        if (cancelled) return
        if (problem instanceof ApiError && problem.status === 404) {
          setJob(null)
          setError('The benchmark was lost: the backend restarted while it ran.')
          return
        }
        setError(message(problem))
      }
      timer = window.setTimeout(follow, 1000)
    }

    timer = window.setTimeout(follow, 500)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [runningId, accept])

  const launch = useCallback(
    async (begin: () => Promise<BenchmarkJob>) => {
      setStarting(true)
      setError('')
      try {
        accept(await begin())
      } catch (problem) {
        setError(message(problem))
      } finally {
        setStarting(false)
      }
    },
    [accept],
  )

  return {
    job,
    result,
    error,
    running: starting || job?.status === 'running',
    run: (questionIds?: string[]) => launch(() => api.startBenchmark(questionIds)),
    retry: resultJobId ? () => launch(() => api.retryBenchmark(resultJobId)) : undefined,
    cancel: () => {
      if (!runningId) return
      api
        .cancelBenchmark(runningId)
        // Only note the request. The job may have finished already, and only the
        // polling above brings its result.
        .then(() =>
          setJob((current) =>
            current?.id === runningId ? { ...current, cancelRequested: true } : current,
          ),
        )
        .catch((problem) => setError(message(problem)))
    },
  }
}
