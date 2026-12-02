import { Fragment, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertTriangle, Download, FlaskConical, Play, RotateCcw } from 'lucide-react'
import type { BenchmarkJob, BenchmarkQuestion, BenchmarkResponse } from '../types'
import { BenchmarkProgress, QuestionPicker } from './BenchmarkControls'
import { Card, EmptyState, ErrorNotice, ScoreBar, SectionTitle, Spinner, ms, pct } from './ui'

const METRICS = [
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'mrr', label: 'MRR' },
  { key: 'context_coverage', label: 'Context coverage' },
  { key: 'answer_correctness', label: 'Answer correctness' },
] as const

const LEVELS = ['easy', 'medium', 'hard']
const levelOrder = (a: string, b: string) => LEVELS.indexOf(a) - LEVELS.indexOf(b)

const AXIS = { stroke: '#64748b', fontSize: 12 }
const TOOLTIP_STYLE = {
  background: '#ffffff',
  border: '1px solid #cbd5e1',
  borderRadius: 8,
  fontSize: 13,
  color: '#0f172a',
  boxShadow: '0 8px 24px rgba(15,23,42,0.12)',
}

const chars = (value: number | null) =>
  value === null ? '—' : Math.round(value).toLocaleString()

/** Semantic minus Basic, as a signed duration. */
function signedMs(basic: number | null, semantic: number | null) {
  if (basic === null || semantic === null) return '—'
  const delta = semantic - basic
  return `${delta > 0 ? '+' : delta < 0 ? '−' : ''}${ms(Math.abs(delta))}`
}

/** How many times as much context Semantic RAG sent. */
function ratio(basic: number | null, semantic: number | null) {
  if (!basic || semantic === null) return '—'
  return `×${(semantic / basic).toFixed(1)}`
}

/** A mean or score on the 0..100 chart axis; ``null`` leaves a gap. */
const percent = (value: number | null) =>
  value === null ? null : Number((value * 100).toFixed(1))

const rounded = (value: number | null) =>
  value === null ? null : Number(value.toFixed(0))

function download(result: BenchmarkResponse) {
  const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  const stamp = (result.meta.run?.startedAt ?? '').replace(/[^0-9]/g, '').slice(0, 14)
  link.href = url
  link.download = `benchmark-${stamp || 'result'}.json`
  link.click()
  URL.revokeObjectURL(url)
}

export function BenchmarkView({
  result,
  loading,
  onRun,
  disabled,
  questions = [],
  progress,
  cancelRequested,
  onCancel,
  onRetry,
  error,
}: {
  result: BenchmarkResponse | null
  loading: boolean
  /** Runs the given questions, or all of them when none are given. */
  onRun: (questionIds?: string[]) => void
  disabled: boolean
  questions?: BenchmarkQuestion[]
  progress?: BenchmarkJob['progress']
  cancelRequested?: boolean
  onCancel?: () => void
  /** Runs the failed runs of the shown result again. */
  onRetry?: () => void
  error?: string
}) {
  const [expanded, setExpanded] = useState<string | null>(null)
  const [choosing, setChoosing] = useState(false)
  // null means "every question", whatever the list turns out to be.
  const [picked, setPicked] = useState<Set<string> | null>(null)
  const selected = picked ?? new Set(questions.map((q) => q.id))
  const everything = picked === null || selected.size === questions.length

  const run = () =>
    onRun(everything ? undefined : questions.filter((q) => selected.has(q.id)).map((q) => q.id))

  // Both summaries cover the same questions; with none, there is nothing to average.
  const compared = result ? result.summary.basic.questions : 0
  const failedRuns = result?.meta.errors.length ?? 0

  const metricChartData = result
    ? METRICS.map((metric) => ({
        metric: metric.label,
        Basic: percent(result.summary.basic[metric.key]),
        Semantic: percent(result.summary.semantic[metric.key]),
      }))
    : []

  const hopChartData = result
    ? Object.keys(result.byHops.basic)
        .sort((a, b) => Number(a) - Number(b))
        .map((hop) => {
          const basic = result.byHops.basic[hop]
          const semantic = result.byHops.semantic[hop]
          // null leaves a gap in the chart instead of plotting a false zero.
          return {
            hops: `${hop}-hop`,
            Basic: percent(basic.answer_correctness),
            Semantic: percent(semantic.answer_correctness),
          }
        })
    : []

  const latencyData = result
    ? (
        [
          ['Retrieval', 'retrieval_ms'],
          ['Generation', 'generation_ms'],
          ['Total', 'latency_ms'],
        ] as const
      ).map(([name, key]) => ({
        name,
        Basic: rounded(result.summary.basic[key]),
        Semantic: rounded(result.summary.semantic[key]),
      }))
    : []

  return (
    <div className="flex flex-col gap-4">
      <Card className="flex flex-wrap items-center justify-between gap-3 p-5">
        <div className="flex items-center gap-2">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-violet-50 text-violet-700">
            <FlaskConical className="h-4 w-4" />
          </span>
          <div>
            <h2 className="text-[15px] font-semibold text-slate-900">Benchmark</h2>
            <p className="text-[13px] text-slate-600">
              Same questions, ground truth, model and instructions for both pipelines.
            </p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {questions.length ? (
            <button
              onClick={() => setChoosing((value) => !value)}
              aria-expanded={choosing}
              disabled={loading}
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-[13px] text-slate-800 hover:bg-slate-100 disabled:opacity-40"
            >
              Choose questions
            </button>
          ) : null}
          <button
            onClick={run}
            disabled={loading || disabled || (!everything && selected.size === 0)}
            className="flex items-center gap-2 rounded-lg bg-gradient-to-br from-violet-500 to-sky-500 px-4 py-2 text-[15px] font-semibold text-white shadow-lg shadow-violet-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {loading ? <Spinner /> : <Play className="h-4 w-4" />}
            {loading
              ? 'Running…'
              : everything
                ? 'Run full benchmark'
                : `Run ${selected.size} question${selected.size === 1 ? '' : 's'}`}
          </button>
        </div>
        {choosing && !loading ? (
          <QuestionPicker questions={questions} selected={selected} onChange={setPicked} />
        ) : null}
      </Card>

      {error ? <ErrorNotice title="Benchmark problem">{error}</ErrorNotice> : null}

      {loading ? (
        <BenchmarkProgress
          progress={progress}
          cancelRequested={cancelRequested}
          onCancel={progress ? onCancel : undefined}
        />
      ) : null}

      {!result && !loading ? (
        <EmptyState
          title="No benchmark run yet"
          body="Run the benchmark to score both pipelines on retrieval precision, recall, MRR, context coverage, answer correctness and latency."
        />
      ) : null}

      {result && !loading ? (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-[13px] text-slate-600">
              {result.meta.run
                ? `Run of ${new Date(result.meta.run.startedAt).toLocaleString()} · ${result.meta.run.llmModel}`
                : 'Latest run'}
              {result.meta.retryOf
                ? ` · retry: ${result.meta.reused.length} results reused, so latencies mix two runs`
                : ''}
            </p>
            <div className="flex flex-wrap gap-2">
              {onRetry && failedRuns ? (
                <button
                  onClick={onRetry}
                  disabled={disabled}
                  className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-[13px] text-slate-800 hover:bg-slate-100 disabled:opacity-40"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Retry {failedRuns} failed run{failedRuns === 1 ? '' : 's'}
                </button>
              ) : null}
              <button
                onClick={() => download(result)}
                className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-[13px] text-slate-800 hover:bg-slate-100"
              >
                <Download className="h-3.5 w-3.5" />
                Download JSON
              </button>
            </div>
          </div>

          {result.meta.warnings?.length ? (
            <Card className="border-amber-300 bg-amber-50 p-4">
              <ul className="flex flex-col gap-1 text-[13px] text-slate-800">
                {result.meta.warnings.map((warning) => (
                  <li key={warning} className="break-words">
                    {warning}
                  </li>
                ))}
              </ul>
            </Card>
          ) : null}

          {result.meta.cancelled || result.meta.stopped ? (
            <Card className="border-amber-300 bg-amber-50 p-4">
              <p className="text-[13px] text-slate-800">
                {result.meta.cancelled
                  ? 'This benchmark was cancelled. The remaining runs have no result.'
                  : `Incomplete: ${result.meta.stopped}`}
              </p>
            </Card>
          ) : null}

          {result.meta.excluded.length ? (
            <Card className="border-rose-300 p-4">
              <div className="flex items-start gap-2">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                <div>
                  <div className="text-[13px] font-semibold text-rose-700">
                    {result.meta.excluded.length} question(s) left out of both pipelines’
                    averages because a run has no result:{' '}
                    {result.meta.excluded
                      .map((item) => `${item.id} (${item.failed.join(', ')})`)
                      .join('; ')}
                  </div>
                  <ul className="mt-1 list-disc break-words pl-4 text-[13px] text-slate-600">
                    {[...new Set(result.meta.errors)].slice(0, 5).map((error) => (
                      <li key={error}>{error}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </Card>
          ) : null}

          {compared === 0 ? (
            <Card className="p-5">
              <p className="text-[15px] text-slate-800">
                No question was answered by both pipelines, so there are no averages to
                compare.
              </p>
            </Card>
          ) : null}

          {/* Averages: shown only when at least one question was compared. */}
          {compared > 0 ? (
            <>
              {/* Summary ------------------------------------------------ */}
              <Card className="p-5">
                <SectionTitle
                  right={
                    <span className="text-[12px] text-slate-600">
                      {compared} of {result.meta.questionCount} questions compared ·{' '}
                      {ms(result.meta.wallClockMs)} wall clock
                    </span>
                  }
                >
                  Overall comparison
                </SectionTitle>

                <div className="overflow-x-auto">
                  <table className="w-full min-w-[560px] text-[15px]">
                    <thead>
                      <tr className="border-b border-slate-200 text-[12px] uppercase tracking-wider text-slate-600">
                        <th className="py-2 text-left font-medium">Metric</th>
                        <th className="py-2 text-right font-medium text-amber-700">Basic RAG</th>
                        <th className="py-2 text-right font-medium text-emerald-700">Semantic RAG</th>
                        <th className="py-2 text-right font-medium">Δ</th>
                      </tr>
                    </thead>
                    <tbody>
                      {METRICS.map((metric) => {
                        const basic = result.summary.basic[metric.key]
                        const semantic = result.summary.semantic[metric.key]
                        const delta = (semantic ?? 0) - (basic ?? 0)
                        return (
                          <tr key={metric.key} className="border-b border-slate-200">
                            <td className="py-2.5 text-slate-800">{metric.label}</td>
                            <td className="py-2.5">
                              <div className="flex items-center justify-end gap-2">
                                <div className="w-20">
                                  <ScoreBar value={basic} tone="basic" />
                                </div>
                                <span className="w-11 text-right font-mono tabular-nums text-slate-800">
                                  {pct(basic)}
                                </span>
                              </div>
                            </td>
                            <td className="py-2.5">
                              <div className="flex items-center justify-end gap-2">
                                <div className="w-20">
                                  <ScoreBar value={semantic} tone="semantic" />
                                </div>
                                <span className="w-11 text-right font-mono tabular-nums text-slate-800">
                                  {pct(semantic)}
                                </span>
                              </div>
                            </td>
                            <td
                              className={`py-2.5 text-right font-mono text-[13px] tabular-nums ${
                                delta > 0.001
                                  ? 'text-emerald-600'
                                  : delta < -0.001
                                    ? 'text-rose-600'
                                    : 'text-slate-600'
                              }`}
                            >
                              {delta > 0 ? '+' : ''}
                              {(delta * 100).toFixed(1)}pp
                            </td>
                          </tr>
                        )
                      })}
                      <tr className="border-b border-slate-200">
                        <td className="py-2.5 text-slate-800">Mean latency</td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {ms(result.summary.basic.latency_ms)}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {ms(result.summary.semantic.latency_ms)}
                        </td>
                        <td className="py-2.5 text-right font-mono text-[13px] tabular-nums text-slate-600">
                          {signedMs(
                            result.summary.basic.latency_ms,
                            result.summary.semantic.latency_ms,
                          )}
                        </td>
                      </tr>
                      <tr>
                        <td className="py-2.5 text-slate-800">Mean context size (characters)</td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {chars(result.summary.basic.context_chars)}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-slate-800">
                          {chars(result.summary.semantic.context_chars)}
                        </td>
                        <td className="py-2.5 text-right font-mono text-[13px] tabular-nums text-slate-600">
                          {ratio(
                            result.summary.basic.context_chars,
                            result.summary.semantic.context_chars,
                          )}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </Card>

              {/* Charts ------------------------------------------------- */}
              <div className="grid gap-4 lg:grid-cols-2">
                <Card className="p-5">
                  <SectionTitle>Retrieval &amp; answer quality (%)</SectionTitle>
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={metricChartData} margin={{ top: 4, right: 8, bottom: 4, left: -18 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                      <XAxis dataKey="metric" tick={AXIS} interval={0} angle={-25} textAnchor="end" height={78} />
                      <YAxis domain={[0, 100]} tick={AXIS} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: 'rgba(15,23,42,0.04)' }} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Bar dataKey="Basic" fill="#d97706" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="Semantic" fill="#059669" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </Card>

                <Card className="p-5">
                  <SectionTitle>Answer correctness by hop count (%)</SectionTitle>
                  <ResponsiveContainer width="100%" height={260}>
                    <LineChart data={hopChartData} margin={{ top: 4, right: 8, bottom: 4, left: -18 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                      <XAxis dataKey="hops" tick={AXIS} />
                      <YAxis domain={[0, 100]} tick={AXIS} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Line
                        type="linear"
                        dataKey="Basic"
                        stroke="#d97706"
                        strokeWidth={2}
                        dot={{ r: 3, fill: '#d97706' }}
                      />
                      <Line
                        type="linear"
                        dataKey="Semantic"
                        stroke="#059669"
                        strokeWidth={2}
                        dot={{ r: 3, fill: '#059669' }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                  <p className="mt-1 text-[12px] text-slate-600">
                    Hop counts are the benchmark’s labels. A few questions per group are too
                    few to generalise from.
                  </p>
                </Card>

                <Card className="p-5 lg:col-span-2">
                  <SectionTitle>Mean latency breakdown (ms)</SectionTitle>
                  <ResponsiveContainer width="100%" height={200}>
                    <BarChart
                      data={latencyData}
                      layout="vertical"
                      margin={{ top: 4, right: 16, bottom: 4, left: 26 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                      <XAxis type="number" tick={AXIS} />
                      <YAxis type="category" dataKey="name" tick={AXIS} width={70} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: 'rgba(15,23,42,0.04)' }} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Bar dataKey="Basic" fill="#d97706" radius={[0, 3, 3, 0]} />
                      <Bar dataKey="Semantic" fill="#059669" radius={[0, 3, 3, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </Card>
              </div>
            </>
          ) : null}

          {/* Per-question table ------------------------------------- */}
          <Card className="p-5">
            <SectionTitle
              right={<span className="text-[12px] text-slate-600">select a row for answers</span>}
            >
              Per-question results
            </SectionTitle>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[900px] text-[13px]">
                <thead>
                  <tr className="border-b border-slate-200 text-[12px] uppercase tracking-wider text-slate-600">
                    <th className="py-2 pr-2 text-left font-medium">Question</th>
                    <th className="px-1 py-2 text-center font-medium">Hops</th>
                    <th className="px-2 py-2 text-center font-medium text-amber-700" colSpan={4}>
                      Basic
                    </th>
                    <th className="px-2 py-2 text-center font-medium text-emerald-700" colSpan={4}>
                      Semantic
                    </th>
                  </tr>
                  <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-600">
                    <th />
                    <th />
                    <th className="px-1 py-1 text-right">P</th>
                    <th className="px-1 py-1 text-right">R</th>
                    <th className="px-1 py-1 text-right">MRR</th>
                    <th className="px-1 py-1 text-right">Ans</th>
                    <th className="px-1 py-1 text-right">P</th>
                    <th className="px-1 py-1 text-right">R</th>
                    <th className="px-1 py-1 text-right">MRR</th>
                    <th className="px-1 py-1 text-right">Ans</th>
                  </tr>
                </thead>
                <tbody>
                  {result.questions.map((row) => {
                    const open = expanded === row.id
                    const better =
                      !row.basic.error &&
                      !row.semantic.error &&
                      (row.semantic.answer_correctness ?? 0) > (row.basic.answer_correctness ?? 0)
                    return (
                      <Fragment key={row.id}>
                        <tr
                          onClick={() => setExpanded(open ? null : row.id)}
                          className={`cursor-pointer border-b border-slate-200 transition hover:bg-slate-100 ${
                            open ? 'bg-slate-100' : ''
                          }`}
                        >
                          <td className="max-w-[380px] py-2 pr-2">
                            <button
                              className="flex w-full min-w-0 items-center gap-1.5 text-left"
                              aria-expanded={open}
                            >
                              <span className="font-mono text-[12px] text-slate-600">{row.id}</span>
                              {better ? (
                                <span className="text-emerald-600" title="Semantic answered better">
                                  ▲
                                </span>
                              ) : null}
                              <span className="truncate text-slate-800">{row.question}</span>
                            </button>
                          </td>
                          <td className="px-1 py-2 text-center font-mono text-slate-600">
                            {row.hops}
                          </td>
                          {[row.basic, row.semantic].map((score, index) =>
                            score.error ? (
                              <td
                                key={index}
                                colSpan={4}
                                title={score.error}
                                className="px-1 py-2 text-center text-rose-600"
                              >
                                failed
                              </td>
                            ) : (
                            <Fragment key={index}>
                              <td
                                className="px-1 py-2 text-right font-mono tabular-nums text-slate-600"
                              >
                                {pct(score.precision)}
                              </td>
                              <td
                                className="px-1 py-2 text-right font-mono tabular-nums text-slate-600"
                              >
                                {pct(score.recall)}
                              </td>
                              <td
                                className="px-1 py-2 text-right font-mono tabular-nums text-slate-600"
                              >
                                {score.mrr === null ? '—' : score.mrr.toFixed(2)}
                              </td>
                              <td
                                className={`px-1 py-2 text-right font-mono tabular-nums ${
                                  (score.answer_correctness ?? 0) >= 0.999
                                    ? 'text-emerald-600'
                                    : (score.answer_correctness ?? 0) <= 0.001
                                      ? 'text-rose-600'
                                      : 'text-slate-800'
                                }`}
                              >
                                {pct(score.answer_correctness)}
                              </td>
                            </Fragment>
                            ),
                          )}
                        </tr>
                        {open ? (
                          <tr className="border-b border-slate-200 bg-slate-50">
                            <td colSpan={10} className="px-3 py-3">
                              <div className="grid gap-3 md:grid-cols-2">
                                {(
                                  [
                                    ['Basic RAG', row.basic, 'amber'],
                                    ['Semantic RAG', row.semantic, 'emerald'],
                                  ] as const
                                ).map(([label, score, tone]) => (
                                  <div
                                    key={label}
                                    className={`rounded-lg border p-3 ${
                                      tone === 'amber'
                                        ? 'border-amber-300'
                                        : 'border-emerald-300'
                                    }`}
                                  >
                                    <div
                                      className={`mb-1.5 text-[12px] font-semibold uppercase tracking-wider ${
                                        tone === 'amber' ? 'text-amber-700' : 'text-emerald-700'
                                      }`}
                                    >
                                      {label}
                                    </div>
                                    <p
                                      className={`mb-2 max-h-32 overflow-y-auto whitespace-pre-wrap break-words text-[13px] leading-relaxed ${
                                        score.error ? 'text-rose-700' : 'text-slate-600'
                                      }`}
                                    >
                                      {score.error || score.answer || '—'}
                                    </p>
                                    {score.truncated ? (
                                      <p className="mb-2 text-[12px] text-rose-700">
                                        Cut off at the model’s token limit.
                                      </p>
                                    ) : null}
                                    <div className="flex flex-wrap gap-1">
                                      {score.retrieved_docs.map((doc) => (
                                        <span
                                          key={doc}
                                          className={`rounded px-1 py-0.5 font-mono text-[11px] ${
                                            row.relevantDocs.includes(doc)
                                              ? 'bg-emerald-50 text-emerald-700'
                                              : 'bg-slate-100 text-slate-600'
                                          }`}
                                        >
                                          {doc}
                                        </span>
                                      ))}
                                    </div>
                                    {!score.error && score.missed_keypoints.length ? (
                                      <div className="mt-1.5 text-[12px] text-rose-600">
                                        missed: {score.missed_keypoints.join(', ')}
                                      </div>
                                    ) : null}
                                  </div>
                                ))}
                              </div>
                              <div className="mt-2 text-[12px] text-slate-600">
                                Ground-truth documents: {row.relevantDocs.join(', ')}
                              </div>
                            </td>
                          </tr>
                        ) : null}
                      </Fragment>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </Card>

          {/* By difficulty ------------------------------------------ */}
          {compared > 0 ? (
            <Card className="p-5">
              <SectionTitle>By difficulty</SectionTitle>
              <div className="grid gap-3 sm:grid-cols-3">
                {Object.keys(result.byDifficulty.basic).sort(levelOrder).map((level) => {
                  const basic = result.byDifficulty.basic[level]
                  const semantic = result.byDifficulty.semantic[level]
                  return (
                    <div key={level} className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                      <div className="mb-2 flex items-center justify-between">
                        <span className="text-[13px] font-semibold capitalize text-slate-800">{level}</span>
                        <span className="text-[12px] text-slate-600">{basic.questions}q</span>
                      </div>
                      {basic.questions === 0 ? (
                        <p className="text-[12px] text-slate-600">No compared questions.</p>
                      ) : (
                        [
                          ['Answer', 'answer_correctness'],
                          ['Recall', 'recall'],
                          ['Coverage', 'context_coverage'],
                        ] as const
                      ).map(([label, key]) => (
                        <div key={key} className="mb-1.5">
                          <div className="flex justify-between text-[12px] text-slate-600">
                            <span>{label}</span>
                            <span className="font-mono">
                              <span className="text-amber-700">{pct(basic[key])}</span>
                              <span className="mx-1 text-slate-500">/</span>
                              <span className="text-emerald-700">{pct(semantic[key])}</span>
                            </span>
                          </div>
                          <div className="mt-0.5 flex gap-1">
                            <div className="flex-1">
                              <ScoreBar value={basic[key]} tone="basic" />
                            </div>
                            <div className="flex-1">
                              <ScoreBar value={semantic[key]} tone="semantic" />
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )
                })}
              </div>
            </Card>
          ) : null}
        </>
      ) : null}
    </div>
  )
}
