import type {
  AppConfig,
  BenchmarkJob,
  BenchmarkQuestion,
  CompareResponse,
  DatasetDocument,
  EngineStatus,
  GraphPayload,
} from '../types'

const BASE = import.meta.env.VITE_API_BASE ?? ''

export class ApiError extends Error {
  constructor(
    message: string,
    /** HTTP status, or 0 when no response arrived. */
    readonly status: number,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

/** A readable sentence from FastAPI's ``detail``, which may be a list. */
export function describeDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const { loc, msg } = (item ?? {}) as { loc?: unknown[]; msg?: string }
        const field = loc?.filter((part) => part !== 'body').join('.')
        return msg ? (field ? `${field}: ${msg}` : msg) : JSON.stringify(item)
      })
      .join('; ')
  }
  return JSON.stringify(detail)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
    })
  } catch {
    throw new ApiError('Cannot reach the backend. Check that it is running.', 0)
  }

  if (!response.ok) {
    let detail = ''
    try {
      const body = await response.json()
      if (body?.detail) detail = describeDetail(body.detail)
    } catch {
      /* no JSON body: a proxy answered for a backend that is not there */
    }
    throw new ApiError(
      detail ||
        `Request failed (${response.status} ${response.statusText}). Check that the backend is running.`,
      response.status,
    )
  }

  try {
    return (await response.json()) as T
  } catch {
    throw new ApiError(`The reply from ${path} was not JSON.`, response.status)
  }
}

const post = (body?: unknown): RequestInit => ({
  method: 'POST',
  ...(body === undefined ? {} : { body: JSON.stringify(body) }),
})

const id = (value: string) => encodeURIComponent(value)

export const api = {
  status: () => request<EngineStatus>('/api/status'),
  config: () => request<AppConfig>('/api/config'),
  /** ``force`` rebuilds an engine that is already ready. */
  build: (force = false) => request<EngineStatus>('/api/build', post({ force })),

  dataset: () =>
    request<{ count: number; documents: DatasetDocument[] }>('/api/dataset'),

  document: (docId: string) =>
    request<{ docId: string; title: string; text: string }>(`/api/dataset/${id(docId)}`),

  questions: () =>
    request<{ count: number; questions: BenchmarkQuestion[] }>('/api/benchmark/questions'),

  compare: (question: string) =>
    request<CompareResponse>('/api/compare', post({ question })),

  graph: () => request<GraphPayload>('/api/graph'),

  jobs: () => request<{ jobs: BenchmarkJob[] }>('/api/benchmark/jobs'),
  job: (jobId: string) => request<BenchmarkJob>(`/api/benchmark/jobs/${id(jobId)}`),
  /** Omitting the ids runs every question. */
  startBenchmark: (questionIds?: string[]) =>
    request<BenchmarkJob>(
      '/api/benchmark/jobs',
      post({ questionIds: questionIds ?? null }),
    ),
  cancelBenchmark: (jobId: string) =>
    request<BenchmarkJob>(`/api/benchmark/jobs/${id(jobId)}/cancel`, post()),
  retryBenchmark: (jobId: string) =>
    request<BenchmarkJob>(`/api/benchmark/jobs/${id(jobId)}/retry`, post()),
}
