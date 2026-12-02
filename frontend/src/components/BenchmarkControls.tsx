import type { BenchmarkJob, BenchmarkQuestion } from '../types'
import { Card, Spinner } from './ui'

const PRESETS = ['easy', 'medium', 'hard'] as const

/** Checkboxes for choosing which questions to run. */
export function QuestionPicker({
  questions,
  selected,
  onChange,
}: {
  questions: BenchmarkQuestion[]
  selected: Set<string>
  onChange: (selected: Set<string>) => void
}) {
  const only = (keep: (question: BenchmarkQuestion) => boolean) =>
    onChange(new Set(questions.filter(keep).map((q) => q.id)))

  const toggle = (questionId: string) => {
    const next = new Set(selected)
    if (!next.delete(questionId)) next.add(questionId)
    onChange(next)
  }

  const button =
    'rounded border border-slate-300 bg-white px-2 py-1 text-[12px] capitalize text-slate-800 hover:bg-slate-100'

  return (
    <fieldset className="w-full border-t border-slate-200 pt-3">
      <legend className="sr-only">Questions to run</legend>
      <div className="mb-2 flex flex-wrap items-center gap-1.5">
        <button type="button" className={button} onClick={() => only(() => true)}>
          all
        </button>
        <button type="button" className={button} onClick={() => only(() => false)}>
          none
        </button>
        {PRESETS.map((level) => (
          <button
            type="button"
            key={level}
            className={button}
            onClick={() => only((q) => q.difficulty === level)}
          >
            {level} only
          </button>
        ))}
        <span className="text-[12px] text-slate-600">
          {selected.size} of {questions.length} selected
        </span>
      </div>
      <div className="grid gap-1 md:grid-cols-2">
        {questions.map((question) => (
          <label
            key={question.id}
            className="flex min-w-0 cursor-pointer items-center gap-2 rounded px-1 py-0.5 text-[13px] hover:bg-slate-50"
          >
            <input
              type="checkbox"
              checked={selected.has(question.id)}
              onChange={() => toggle(question.id)}
            />
            <span className="font-mono text-[12px] text-slate-600">{question.id}</span>
            <span className="shrink-0 text-[12px] text-slate-600">{question.hops}-hop</span>
            <span className="truncate text-slate-800" title={question.question}>
              {question.question}
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}

/** How far a running benchmark has got, with a way to stop it. */
export function BenchmarkProgress({
  progress,
  cancelRequested,
  onCancel,
}: {
  progress?: BenchmarkJob['progress']
  cancelRequested?: boolean
  onCancel?: () => void
}) {
  const done = progress?.done ?? 0
  const total = progress?.total ?? 0

  return (
    <Card className="p-8">
      <div className="mx-auto flex max-w-xl flex-col items-center gap-3" role="status">
        <Spinner className="h-6 w-6 text-sky-600" />
        <p className="text-[15px] text-slate-800">
          {total ? `${done} of ${total} model runs finished` : 'Starting the benchmark…'}
        </p>
        <div
          className="h-2 w-full overflow-hidden rounded-full bg-slate-200"
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={total || 1}
          aria-valuenow={done}
        >
          <div
            className="h-full rounded-full bg-sky-500 transition-all"
            style={{ width: total ? `${(done / total) * 100}%` : '0%' }}
          />
        </div>
        <p className="text-[13px] text-slate-600">
          {progress?.current
            ? `Now: ${progress.current}`
            : 'Each question makes one model call per pipeline.'}
        </p>
        {onCancel ? (
          <button
            onClick={onCancel}
            disabled={cancelRequested}
            className="rounded border border-slate-300 bg-white px-3 py-1 text-[13px] text-slate-800 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {cancelRequested ? 'Cancelling after the current call…' : 'Cancel'}
          </button>
        ) : null}
      </div>
    </Card>
  )
}
