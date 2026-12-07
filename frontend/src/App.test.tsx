// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { api, ApiError } from './lib/api'
import type {
  BenchmarkJob,
  BenchmarkQuestion,
  BenchmarkResponse,
  CompareResponse,
  EngineStatus,
  MetricSummary,
  QuestionScore,
} from './types'

const status = (overrides: Partial<EngineStatus> = {}): EngineStatus => ({
  state: 'ready',
  stage: '',
  error: '',
  builtAt: 1,
  rebuilding: false,
  warnings: [],
  basic: {},
  semantic: {},
  ...overrides,
})

const question = (id: string, difficulty: 'easy' | 'hard'): BenchmarkQuestion => ({
  id,
  question: `Question ${id}?`,
  hops: 1,
  difficulty,
  relevantDocs: [],
  goldPath: [],
  note: '',
})

const side = {
  answer: 'The basic answer',
  chunks: [],
  sources: ['d1'],
  rankedDocs: ['d1'],
  context: 'ctx',
  latency: { total_ms: 1, retrieval_ms: 1, generation_ms: 0 },
  stats: {},
}

const comparison = (overrides: Partial<CompareResponse> = {}): CompareResponse => ({
  question: 'Who owns R-17?',
  basic: side,
  semantic: null,
  errors: { semantic: 'LLMError: gateway returned 503' },
  warnings: [],
  shared: {
    llmModel: 'm',
    embeddingModel: 'e',
    documents: 1,
    temperature: 0,
    systemPrompt: 'SYSTEM TEXT',
    instruction: 'INSTRUCTION TEXT',
  },
  ...overrides,
})

const METRICS = {
  precision: null,
  recall: null,
  f1: null,
  mrr: null,
  context_coverage: null,
  answer_correctness: null,
  latency_ms: null,
  retrieval_ms: null,
  generation_ms: null,
  context_chars: null,
}

const failedRun = (id: string): QuestionScore => ({
  ...METRICS,
  question_id: id,
  question: id,
  pipeline: 'basic',
  hops: 1,
  difficulty: 'easy',
  retrieved_docs: [],
  relevant_docs: [],
  missed_keypoints: [],
  answer: '',
  error: 'LLMError: down',
  truncated: false,
})

const nothing: MetricSummary = { ...METRICS, questions: 0, errored: 1, excluded: 1 }

const failedResult: BenchmarkResponse = {
  questions: [
    {
      id: 'Q01',
      question: 'Q01',
      hops: 1,
      difficulty: 'easy',
      relevantDocs: [],
      basic: failedRun('Q01'),
      semantic: failedRun('Q01'),
    },
  ],
  summary: { basic: nothing, semantic: nothing },
  byDifficulty: { basic: { easy: nothing }, semantic: { easy: nothing } },
  byHops: { basic: { '1': nothing }, semantic: { '1': nothing } },
  meta: {
    questionCount: 1,
    comparedQuestionIds: [],
    excluded: [{ id: 'Q01', failed: ['basic', 'semantic'] }],
    cancelled: false,
    stopped: '',
    reused: [],
    wallClockMs: 1,
    errors: ['LLMError: down', 'LLMError: down'],
  },
}

const job = (overrides: Partial<BenchmarkJob> = {}): BenchmarkJob => ({
  id: 'job1',
  status: 'running',
  questionIds: ['Q01'],
  retryOf: null,
  progress: { done: 1, total: 2, current: 'Q01 (semantic)' },
  cancelRequested: false,
  createdAt: '',
  finishedAt: '',
  error: '',
  ...overrides,
})

/** Let pending promises and timers up to ``ms`` run. */
const settle = (ms = 0) => act(() => vi.advanceTimersByTimeAsync(ms))
const click = async (name: RegExp | string) => {
  fireEvent.click(screen.getByRole('button', { name }))
  await settle()
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(api, 'status').mockResolvedValue(status())
  vi.spyOn(api, 'config').mockRejectedValue(new Error('not needed'))
  vi.spyOn(api, 'questions').mockResolvedValue({
    count: 2,
    questions: [question('Q01', 'easy'), question('Q10', 'hard')],
  })
  vi.spyOn(api, 'graph').mockRejectedValue(new Error('graph unavailable'))
  vi.spyOn(api, 'jobs').mockResolvedValue({ jobs: [] })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

async function open() {
  render(<App />)
  await settle()
}

async function ask(text: string) {
  fireEvent.change(screen.getByRole('textbox', { name: 'Question' }), {
    target: { value: text },
  })
  await click('Compare Both')
}

describe('engine state', () => {
  it('reports an unreachable backend and recovers on its own', async () => {
    vi.mocked(api.status).mockRejectedValueOnce(new ApiError('Cannot reach the backend.', 0))
    await open()

    expect(screen.getByRole('alert').textContent).toContain('Backend unreachable')

    await settle(2000)
    expect(screen.queryByRole('alert')).toBeNull()
    expect(api.questions).toHaveBeenCalled()
  })

  it('keeps following the engine after a failed build is retried', async () => {
    vi.mocked(api.status).mockResolvedValue(status({ state: 'error', error: 'no embeddings' }))
    const build = vi.spyOn(api, 'build').mockResolvedValue(status({ state: 'building' }))
    await open()
    expect(screen.getByRole('alert').textContent).toContain('no embeddings')

    vi.mocked(api.status).mockResolvedValue(status({ state: 'building', stage: 'extracting' }))
    await click('Retry build')
    expect(build).toHaveBeenCalledWith(false)
    expect(screen.getByText(/Building pipelines/).textContent).toContain('extracting')

    vi.mocked(api.status).mockResolvedValue(status())
    await settle(2000)
    expect(screen.queryByText(/Building pipelines/)).toBeNull()
  })

  it('notices a change after the engine was ready', async () => {
    await open()
    vi.mocked(api.status).mockResolvedValue(status({ rebuilding: true }))

    await settle(6000)

    expect(screen.getByText(/Rebuilding pipelines/)).toBeTruthy()
  })

  it('shows warnings and offers a forced rebuild', async () => {
    vi.mocked(api.status).mockResolvedValue(
      status({ warnings: ['The knowledge graph is partial'] }),
    )
    const build = vi.spyOn(api, 'build').mockResolvedValue(status({ rebuilding: true }))
    await open()
    expect(screen.getByText('The knowledge graph is partial')).toBeTruthy()

    await click('Rebuild pipelines')

    expect(build).toHaveBeenCalledWith(true)
  })
})

describe('dataset', () => {
  it('offers to rebuild after the documents were edited', async () => {
    vi.spyOn(api, 'dataset').mockResolvedValue({ count: 0, documents: [] })
    const build = vi.spyOn(api, 'build').mockResolvedValue(status({ rebuilding: true }))
    await open()
    await click('Dataset')

    await click('Rebuild from documents')

    expect(build).toHaveBeenCalledWith(true)
  })
})

describe('comparison', () => {
  it('shows the answer of one side next to the failure of the other', async () => {
    vi.spyOn(api, 'compare').mockResolvedValue(comparison())
    await open()

    await ask('Who owns R-17?')

    expect(screen.getByText('The basic answer')).toBeTruthy()
    expect(screen.getByRole('alert').textContent).toContain('gateway returned 503')
    expect(screen.getByText(/INSTRUCTION TEXT/)).toBeTruthy()
  })

  it('offers to try a failed comparison again', async () => {
    const compare = vi
      .spyOn(api, 'compare')
      .mockRejectedValueOnce(new ApiError('Both pipelines failed.', 503))
      .mockResolvedValue(comparison())
    await open()
    await ask('Who owns R-17?')
    expect(screen.getByRole('alert').textContent).toContain('Both pipelines failed.')

    await click('Try again')

    expect(compare).toHaveBeenLastCalledWith('Who owns R-17?')
    expect(screen.getByText('The basic answer')).toBeTruthy()
  })

  it('discards an answer that arrives after a rebuild', async () => {
    let answer: (value: CompareResponse) => void = () => undefined
    vi.spyOn(api, 'compare').mockReturnValue(
      new Promise<CompareResponse>((resolve) => {
        answer = resolve
      }),
    )
    await open()
    await ask('Who owns R-17?')

    vi.mocked(api.status).mockResolvedValue(status({ builtAt: 2 }))
    await settle(6000)
    answer(comparison())
    await settle()

    expect(screen.queryByText('The basic answer')).toBeNull()
    expect(screen.getByRole('alert').textContent).toContain('rebuilt while this question ran')
  })

  it('drops an answer that predates a rebuild', async () => {
    vi.spyOn(api, 'compare').mockResolvedValue(comparison())
    await open()
    await ask('Who owns R-17?')

    vi.mocked(api.status).mockResolvedValue(status({ builtAt: 2 }))
    await settle(6000)

    expect(screen.queryByText('The basic answer')).toBeNull()
  })
})

describe('benchmark', () => {
  const openBenchmark = async () => {
    await open()
    await click(/^Benchmark$/)
  }

  it('runs the chosen questions only', async () => {
    const start = vi.spyOn(api, 'startBenchmark').mockResolvedValue(job())
    vi.spyOn(api, 'job').mockResolvedValue(job())
    await openBenchmark()

    await click('Choose questions')
    await click('hard only')
    await click('Run 1 question')

    expect(start).toHaveBeenCalledWith(['Q10'])
  })

  it('runs everything by default and cannot run nothing', async () => {
    const start = vi.spyOn(api, 'startBenchmark').mockResolvedValue(job())
    vi.spyOn(api, 'job').mockResolvedValue(job())
    await openBenchmark()
    await click('Choose questions')
    await click('none')
    expect(screen.getByRole('button', { name: 'Run 0 questions' })).toHaveProperty(
      'disabled',
      true,
    )

    await click('all')
    await click('Run full benchmark')

    expect(start).toHaveBeenCalledWith(undefined)
  })

  it('follows progress, cancels, and shows the partial result', async () => {
    vi.spyOn(api, 'startBenchmark').mockResolvedValue(job())
    const follow = vi.spyOn(api, 'job').mockResolvedValue(job())
    const cancel = vi
      .spyOn(api, 'cancelBenchmark')
      .mockResolvedValue(job({ cancelRequested: true }))
    await openBenchmark()
    await click('Run full benchmark')
    expect(screen.getByText('1 of 2 model runs finished')).toBeTruthy()

    await click('Cancel')
    expect(cancel).toHaveBeenCalledWith('job1')

    follow.mockResolvedValue(job({ status: 'cancelled', result: failedResult }))
    await settle(2000)
    expect(screen.queryByRole('progressbar')).toBeNull()
    expect(screen.getByRole('button', { name: /Retry 2 failed runs/ })).toBeTruthy()
  })

  it('still shows the result when cancel arrives as the job finishes', async () => {
    vi.spyOn(api, 'startBenchmark').mockResolvedValue(job())
    const follow = vi.spyOn(api, 'job').mockResolvedValue(job())
    // The server answers with a finished summary, which carries no result.
    vi.spyOn(api, 'cancelBenchmark').mockResolvedValue(job({ status: 'completed' }))
    await openBenchmark()
    await click('Run full benchmark')

    follow.mockResolvedValue(job({ status: 'completed', result: failedResult }))
    await click('Cancel')
    await settle(2000)

    expect(screen.queryByRole('progressbar')).toBeNull()
    expect(screen.getByText('Per-question results')).toBeTruthy()
  })

  it('picks up a running job after a reload', async () => {
    vi.mocked(api.jobs).mockResolvedValue({ jobs: [job()] })
    vi.spyOn(api, 'job').mockResolvedValue(job())

    await openBenchmark()

    expect(screen.getByRole('progressbar')).toBeTruthy()
  })

  it('says when a running benchmark was lost to a restart', async () => {
    vi.mocked(api.jobs).mockResolvedValue({ jobs: [job()] })
    vi.spyOn(api, 'job')
      .mockResolvedValueOnce(job())
      .mockRejectedValue(new ApiError('No benchmark job', 404))
    await openBenchmark()

    await settle(2000)

    expect(screen.getByRole('alert').textContent).toContain('the backend restarted')
    expect(screen.queryByRole('progressbar')).toBeNull()
  })

  it('shows why a benchmark could not start', async () => {
    vi.spyOn(api, 'startBenchmark').mockRejectedValue(
      new ApiError('A benchmark is already running.', 409),
    )
    await openBenchmark()

    await click('Run full benchmark')

    expect(screen.getByRole('alert').textContent).toContain('already running')
  })

  it('retries the failed runs of the shown result', async () => {
    vi.mocked(api.jobs).mockResolvedValue({ jobs: [job({ status: 'completed' })] })
    vi.spyOn(api, 'job').mockResolvedValue(
      job({ status: 'completed', result: failedResult }),
    )
    const retry = vi.spyOn(api, 'retryBenchmark').mockResolvedValue(job({ id: 'job2' }))
    await openBenchmark()

    await click(/Retry 2 failed runs/)

    expect(retry).toHaveBeenCalledWith('job1')
  })
})
