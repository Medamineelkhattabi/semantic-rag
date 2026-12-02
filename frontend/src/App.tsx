import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  BrainCircuit,
  Database,
  FlaskConical,
  GitBranch,
  Network,
} from 'lucide-react'
import { api } from './lib/api'
import { useBenchmark, useEngineStatus } from './lib/hooks'
import type {
  AppConfig,
  BenchmarkQuestion,
  CompareResponse,
  EngineStatus,
  GraphPayload,
} from './types'
import { BasicColumn, FailedColumn, SemanticColumn } from './components/ComparisonColumns'
import { BenchmarkView } from './components/BenchmarkView'
import { ContextInspector } from './components/ContextInspector'
import { DatasetView } from './components/DatasetView'
import { KnowledgeGraphView } from './components/KnowledgeGraphView'
import { QueryPanel } from './components/QueryPanel'
import { WhySemanticRag } from './components/WhySemanticRag'
import { Card, EmptyState, ErrorNotice, Spinner } from './components/ui'

type Tab = 'compare' | 'graph' | 'benchmark' | 'dataset'

const TABS: { id: Tab; label: string; icon: typeof Network }[] = [
  { id: 'compare', label: 'Compare', icon: GitBranch },
  { id: 'graph', label: 'Knowledge Graph', icon: Network },
  { id: 'benchmark', label: 'Benchmark', icon: FlaskConical },
  { id: 'dataset', label: 'Dataset', icon: Database },
]

export default function App() {
  const [tab, setTab] = useState<Tab>('compare')
  const { status, unreachable, refresh } = useEngineStatus()
  const [config, setConfig] = useState<AppConfig | null>(null)
  const [questions, setQuestions] = useState<BenchmarkQuestion[]>([])

  const [comparison, setComparison] = useState<CompareResponse | null>(null)
  const [asked, setAsked] = useState('')
  const [comparing, setComparing] = useState(false)
  const [compareError, setCompareError] = useState('')

  const [graph, setGraph] = useState<GraphPayload | null>(null)
  const [graphError, setGraphError] = useState('')
  const [graphAttempt, setGraphAttempt] = useState(0)
  const [buildError, setBuildError] = useState('')

  const reachable = status !== null && !unreachable
  const ready = reachable && status.state === 'ready'
  const builtAt = status?.builtAt ?? null
  const benchmark = useBenchmark(reachable)
  const latestBuild = useRef(builtAt)
  latestBuild.current = builtAt

  /* Settings and questions: fetched when the backend answers, again after a restart. */
  useEffect(() => {
    if (!reachable) return
    api.config().then(setConfig).catch(() => undefined)
    api.questions().then((p) => setQuestions(p.questions)).catch(() => undefined)
  }, [reachable, builtAt])

  /* A new build makes the previous answer and graph out of date. */
  useEffect(() => {
    setComparison(null)
    setCompareError('')
    setGraph(null)
  }, [builtAt])

  useEffect(() => {
    if (!ready) return
    let cancelled = false
    setGraphError('')
    api
      .graph()
      .then((payload) => !cancelled && setGraph(payload))
      .catch((error: Error) => !cancelled && setGraphError(error.message))
    return () => {
      cancelled = true
    }
  }, [ready, builtAt, graphAttempt])

  const runCompare = useCallback(async (question: string) => {
    setAsked(question)
    setComparing(true)
    setCompareError('')
    setComparison(null)
    const askedOn = latestBuild.current
    try {
      const answer = await api.compare(question)
      if (latestBuild.current !== askedOn) {
        setCompareError('The pipelines were rebuilt while this question ran. Ask it again.')
        return
      }
      setComparison(answer)
    } catch (error) {
      setCompareError((error as Error).message)
    } finally {
      setComparing(false)
    }
  }, [])

  const requestBuild = (force: boolean) => {
    setBuildError('')
    api
      .build(force)
      .then(refresh)
      .catch((error: Error) => setBuildError(error.message))
  }

  const primaryPath = comparison?.semantic?.primaryPath ?? null
  const stats = (graph?.stats ?? {}) as {
    entities?: number
    relationships?: number
    fallback_documents?: string[]
  }
  const retryCompare = () => runCompare(asked)

  return (
    <div className="min-h-screen">
      {/* Header ---------------------------------------------------- */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/85 backdrop-blur-xl shadow-sm shadow-slate-900/5">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-500 to-emerald-500 shadow-lg shadow-sky-500/25">
              <BrainCircuit className="h-5 w-5 text-white" />
            </span>
            <div>
              <h1 className="text-[17px] font-semibold tracking-tight text-slate-900">
                RAG Intelligence Lab
              </h1>
              <p className="text-[13px] text-slate-600">
                Basic RAG vs Semantic (graph) RAG
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {config ? (
              <>
                <Chip label="LLM" value={config.llmModel} />
                <Chip label="Embeddings" value={config.embeddingModel} />
                <Chip label="top-K" value={String(config.topK)} />
                <Chip label="max hops" value={String(config.graphMaxHops)} />
              </>
            ) : null}
            <StatusPill status={status} unreachable={Boolean(unreachable)} />
          </div>
        </div>

        <nav className="mx-auto flex max-w-[1600px] flex-wrap gap-1 px-4 sm:px-6">
          {TABS.map((item) => {
            const Icon = item.icon
            const active = tab === item.id
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2 text-[13px] font-medium transition ${
                  active
                    ? 'border-sky-600 text-slate-900'
                    : 'border-transparent text-slate-600 hover:text-slate-800'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </button>
            )
          })}
        </nav>
      </header>

      <main className="mx-auto max-w-[1600px] px-4 py-5 sm:px-6">
        {unreachable ? (
          <ErrorNotice title="Backend unreachable" className="mb-4">
            {unreachable} Retrying automatically.
          </ErrorNotice>
        ) : null}

        {reachable && (status.state === 'building' || status.rebuilding) ? (
          <Card className="mb-4 border-sky-400/25 p-4">
            <div className="flex items-center gap-3" role="status">
              <Spinner className="h-4 w-4 text-sky-600" />
              <div>
                <div className="text-[13px] font-medium text-slate-800">
                  {status.rebuilding ? 'Rebuilding' : 'Building'} pipelines —{' '}
                  {status.stage || 'starting'}
                </div>
                <div className="text-[13px] text-slate-600">
                  {status.rebuilding
                    ? 'The previous pipelines keep answering until the rebuild succeeds.'
                    : 'The model extracts the knowledge graph one document at a time. Successful extractions are cached.'}
                </div>
              </div>
            </div>
          </Card>
        ) : null}

        {reachable && status.state === 'error' ? (
          <ErrorNotice
            title="Engine build failed"
            className="mb-4"
            actionLabel="Retry build"
            onAction={() => requestBuild(false)}
          >
            {status.error}
          </ErrorNotice>
        ) : null}

        {ready && status.error ? (
          <ErrorNotice
            title="The last rebuild failed; the previous pipelines are still in use"
            className="mb-4"
          >
            {status.error}
          </ErrorNotice>
        ) : null}

        {reachable && status.warnings.length ? (
          <Card className="mb-4 border-amber-300 bg-amber-50 p-4">
            <div className="flex items-start gap-2">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
              <div className="min-w-0 flex-1">
                <ul className="flex flex-col gap-1 text-[13px] text-slate-800">
                  {status.warnings.map((warning) => (
                    <li key={warning} className="break-words">
                      {warning}
                    </li>
                  ))}
                </ul>
                {ready ? (
                  <button
                    onClick={() => requestBuild(true)}
                    disabled={status.rebuilding || benchmark.running}
                    className="mt-2 rounded border border-amber-400 bg-white px-2 py-1 text-[13px] text-slate-800 hover:bg-amber-100 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    Rebuild pipelines
                  </button>
                ) : null}
              </div>
            </div>
          </Card>
        ) : null}

        {buildError ? (
          <ErrorNotice title="Could not start a build" className="mb-4">
            {buildError}
          </ErrorNotice>
        ) : null}

        {/* Compare ------------------------------------------------- */}
        {tab === 'compare' ? (
          <div className="flex flex-col gap-4">
            <QueryPanel
              questions={questions}
              onCompare={runCompare}
              loading={comparing}
              disabled={!ready}
            />

            {compareError ? (
              <ErrorNotice
                title="The comparison failed"
                actionLabel="Try again"
                onAction={ready ? retryCompare : undefined}
              >
                {compareError}
              </ErrorNotice>
            ) : null}

            {comparing ? (
              <Card className="p-10">
                <div className="flex flex-col items-center gap-3" role="status">
                  <Spinner className="h-6 w-6 text-sky-600" />
                  <p className="text-[15px] text-slate-800">
                    Running both pipelines on the same question…
                  </p>
                </div>
              </Card>
            ) : null}

            {comparison && !comparing ? (
              <>
                <p className="text-[13px] text-slate-600">
                  Question: <span className="text-slate-900">{comparison.question}</span>
                </p>

                <WhySemanticRag
                  path={primaryPath}
                  basicSources={comparison.basic?.sources ?? null}
                  semanticSources={comparison.semantic?.sources ?? []}
                />

                <div className="grid gap-4 lg:grid-cols-2">
                  {comparison.basic ? (
                    <BasicColumn result={comparison.basic} />
                  ) : (
                    <FailedColumn
                      title="Basic RAG"
                      error={comparison.errors.basic ?? ''}
                      onRetry={retryCompare}
                    />
                  )}
                  {comparison.semantic ? (
                    <SemanticColumn result={comparison.semantic} />
                  ) : (
                    <FailedColumn
                      title="Semantic RAG"
                      error={comparison.errors.semantic ?? ''}
                      onRetry={retryCompare}
                    />
                  )}
                </div>

                {graph && comparison.semantic ? (
                  <Card className="p-5">
                    <div className="mb-3 flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-[13px] font-semibold uppercase tracking-[0.13em] text-slate-600">
                        <Network className="h-3.5 w-3.5" />
                        Knowledge graph — highlighted candidate path
                      </div>
                      <button
                        onClick={() => setTab('graph')}
                        className="shrink-0 text-[13px] text-sky-700 hover:text-sky-800"
                      >
                        open full view →
                      </button>
                    </div>
                    <KnowledgeGraphView payload={graph} path={primaryPath} height={430} />
                  </Card>
                ) : null}

                <ContextInspector
                  basic={comparison.basic}
                  semantic={comparison.semantic}
                  shared={comparison.shared}
                />
              </>
            ) : null}

            {!comparison && !comparing && !compareError ? (
              <EmptyState
                title={ready ? 'Ask a question to begin' : 'Waiting for the engine…'}
                body="Both pipelines use the same corpus, models and instructions. What differs is retrieval, including how much context each side sends."
              />
            ) : null}
          </div>
        ) : null}

        {/* Graph --------------------------------------------------- */}
        {tab === 'graph' ? (
          <Card className="p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-[15px] font-semibold text-slate-900">Knowledge Graph</h2>
                <p className="text-[13px] text-slate-600">
                  Entities and relationships extracted from the corpus
                  {stats.fallback_documents?.length
                    ? `, ${stats.fallback_documents.length} document(s) by the regex fallback`
                    : ''}
                  .
                  {graph
                    ? ` ${stats.entities ?? 0} entities · ${stats.relationships ?? 0} relationships.`
                    : ''}
                  {primaryPath
                    ? ' Highlighted: the candidate path whose entities your last answer named most.'
                    : ''}
                </p>
              </div>
              {primaryPath ? (
                <span className="break-all rounded-lg border border-emerald-400/25 bg-emerald-500/8 px-2.5 py-1 font-mono text-[13px] text-emerald-700">
                  {primaryPath.chain}
                </span>
              ) : null}
            </div>
            {graphError ? (
              <ErrorNotice
                title="Could not load the graph"
                actionLabel="Try again"
                onAction={() => setGraphAttempt((value) => value + 1)}
              >
                {graphError}
              </ErrorNotice>
            ) : graph && graph.nodes.length ? (
              <KnowledgeGraphView payload={graph} path={primaryPath} height={680} />
            ) : (
              <EmptyState
                title={graph ? 'The graph is empty' : 'Graph not built yet'}
                body={
                  graph
                    ? 'Extraction produced no entities. Check the extraction model, then rebuild.'
                    : 'The knowledge graph appears once extraction finishes.'
                }
              />
            )}
          </Card>
        ) : null}

        {/* Benchmark ----------------------------------------------- */}
        {tab === 'benchmark' ? (
          <BenchmarkView
            result={benchmark.result}
            loading={benchmark.running}
            onRun={benchmark.run}
            disabled={!ready}
            questions={questions}
            progress={benchmark.job?.status === 'running' ? benchmark.job.progress : undefined}
            cancelRequested={benchmark.job?.cancelRequested}
            onCancel={benchmark.cancel}
            onRetry={benchmark.retry}
            error={benchmark.error}
          />
        ) : null}

        {/* Dataset ------------------------------------------------- */}
        {tab === 'dataset' ? (
          <DatasetView
            key={builtAt ?? 'unbuilt'}
            onRebuild={() => requestBuild(true)}
            rebuildDisabled={!ready || status.rebuilding || benchmark.running}
          />
        ) : null}
      </main>
    </div>
  )
}

/* ------------------------------------------------------------------ */
function Chip({ label, value }: { label: string; value: string }) {
  return (
    <span className="hidden items-center gap-1 rounded-md border border-slate-200 bg-slate-100 px-2 py-1 text-[12px] text-slate-600 md:inline-flex">
      {label}
      <span className="font-mono text-slate-800">{value}</span>
    </span>
  )
}

function StatusPill({
  status,
  unreachable,
}: {
  status: EngineStatus | null
  unreachable: boolean
}) {
  const state = unreachable
    ? 'offline'
    : status
      ? status.rebuilding
        ? 'building'
        : status.state
      : 'connecting'
  const map = {
    ready: { color: 'bg-emerald-400', label: 'text-emerald-700' },
    building: { color: 'bg-amber-400', label: 'text-amber-700' },
    error: { color: 'bg-rose-400', label: 'text-rose-700' },
    offline: { color: 'bg-rose-400', label: 'text-rose-700' },
    idle: { color: 'bg-slate-400', label: 'text-slate-600' },
    connecting: { color: 'bg-slate-400', label: 'text-slate-600' },
  }[state]

  return (
    <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-100 px-2 py-1 text-[12px]">
      <span className={`h-1.5 w-1.5 rounded-full ${map.color} ${state === 'building' ? 'animate-pulse' : ''}`} />
      <span className={map.label}>{state}</span>
    </span>
  )
}
