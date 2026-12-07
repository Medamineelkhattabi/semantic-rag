import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { BenchmarkView } from './BenchmarkView'
import type { BenchmarkResponse, MetricSummary, QuestionScore } from '../types'

const METRIC_KEYS = [
  'precision',
  'recall',
  'f1',
  'mrr',
  'context_coverage',
  'answer_correctness',
  'latency_ms',
  'retrieval_ms',
  'generation_ms',
  'context_chars',
] as const

/** As the API returns them: ``null`` where there is no result. */
const metrics = (value: number | null) =>
  Object.fromEntries(METRIC_KEYS.map((key) => [key, value])) as Record<
    (typeof METRIC_KEYS)[number],
    number | null
  >

const summary = (questions: number, errored: number, excluded: number): MetricSummary => ({
  ...metrics(questions ? 0 : null),
  questions,
  errored,
  excluded,
})

const score = (id: string, correctness: number, error = ''): QuestionScore => ({
  question_id: id,
  question: id,
  pipeline: '',
  hops: 1,
  difficulty: 'easy',
  ...metrics(error ? null : 0),
  answer_correctness: error ? null : correctness,
  retrieved_docs: [],
  relevant_docs: [],
  missed_keypoints: [],
  answer: '',
  error,
  truncated: false,
})

/** A run over the given [basic, semantic] score pairs. */
function response(pairs: [QuestionScore, QuestionScore][]): BenchmarkResponse {
  const failed = pairs.filter(([basic, semantic]) => basic.error || semantic.error)
  const compared = pairs.length - failed.length
  const side = (index: 0 | 1) =>
    summary(compared, pairs.filter((pair) => pair[index].error).length, failed.length)

  return {
    questions: pairs.map(([basic, semantic]) => ({
      id: basic.question_id,
      question: basic.question_id,
      hops: 1,
      difficulty: 'easy',
      relevantDocs: [],
      basic,
      semantic,
    })),
    summary: { basic: side(0), semantic: side(1) },
    byDifficulty: { basic: { easy: side(0) }, semantic: { easy: side(1) } },
    byHops: { basic: { '1': side(0) }, semantic: { '1': side(1) } },
    meta: {
      questionCount: pairs.length,
      cancelled: false,
      stopped: '',
      reused: [],
      wallClockMs: 1,
      errors: failed.flatMap((pair) => pair.map((s) => s.error).filter(Boolean)),
      comparedQuestionIds: pairs
        .filter((pair) => !failed.includes(pair))
        .map(([basic]) => basic.question_id),
      excluded: failed.map(([basic, semantic]) => ({
        id: basic.question_id,
        failed: [
          ...(basic.error ? ['basic'] : []),
          ...(semantic.error ? ['semantic'] : []),
        ],
      })),
    },
  }
}

const render = (result: BenchmarkResponse) =>
  renderToStaticMarkup(
    <BenchmarkView result={result} loading={false} onRun={() => {}} disabled={false} />,
  )

describe('BenchmarkView with failed questions', () => {
  it('shows no averages when no question was answered by both pipelines', () => {
    const html = render(response([[score('Q01', 0, 'gateway 503'), score('Q01', 1)]]))

    expect(html).toContain('No question was answered by both pipelines')
    expect(html).not.toContain('Overall comparison')
    expect(html).not.toContain('By difficulty')
    expect(html).toContain('Per-question results')
  })

  it('says how many questions were compared and which were left out', () => {
    const html = render(
      response([
        [score('Q01', 1), score('Q01', 1)],
        [score('Q06', 0, 'gateway 503'), score('Q06', 1)],
      ]),
    )

    expect(html).toContain('Overall comparison')
    expect(html).toContain('1 of 2 questions compared')
    expect(html).toContain('Q06 (basic)')
  })

  it('does not score a failed run or call the other side better', () => {
    const html = render(response([[score('Q06', 0, 'gateway 503'), score('Q06', 1)]]))

    // The failed side is one cell saying so, in place of four metric cells.
    expect(html).toMatch(/<td colSpan="4" title="gateway 503"[^>]*>failed<\/td>/i)
    expect(html).not.toContain('▲')
  })

  it('says so when a difficulty group has no compared question', () => {
    const result = response([
      [score('Q01', 1), score('Q01', 1)],
      [score('Q10', 0, 'gateway 503'), score('Q10', 1)],
    ])
    result.byDifficulty.basic.hard = summary(0, 1, 1)
    result.byDifficulty.semantic.hard = summary(0, 0, 1)

    const html = render(result)

    expect(html.match(/No compared questions\./g)).toHaveLength(1)
  })

  it('marks the better side only when both answered', () => {
    const html = render(response([[score('Q01', 0), score('Q01', 1)]]))

    expect(html).toContain('▲')
    expect(html).not.toContain('left out')
  })
})
