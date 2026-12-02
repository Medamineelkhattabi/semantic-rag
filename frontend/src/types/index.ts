export interface Latency {
  total_ms: number
  retrieval_ms: number
  generation_ms: number
  entity_linking_ms?: number
  traversal_ms?: number
  context_expansion_ms?: number
}

export interface RetrievedChunk {
  chunkId: string
  docId: string
  docTitle: string
  text: string
  score: number
  rank: number
}

export interface BasicResult {
  answer: string
  chunks: RetrievedChunk[]
  sources: string[]
  rankedDocs: string[]
  context: string
  latency: Latency
  stats: Record<string, unknown>
}

export interface SeedEntity {
  id: string
  label: string
  type: string
  score: number
  method: 'identifier' | 'alias' | 'embedding'
}

export interface Relationship {
  source: string
  relation: string
  target: string
  docIds: string[]
  evidence: string
  onPath: boolean
  sentence: string
}

export interface PathNode {
  id: string
  label: string
  type: string
}

export interface PathStep {
  source: string
  relation: string
  target: string
  direction: 'forward' | 'reverse'
  docIds: string[]
  evidence: string
  phrase: string
}

export interface GraphPath {
  nodes: PathNode[]
  steps: PathStep[]
  hops: number
  chain: string
}

export interface Passage {
  docId: string
  docTitle: string
  heading: string
  text: string
  matchedEntities: string[]
}

export interface SemanticResult {
  answer: string
  entities: SeedEntity[]
  targetTypes: string[]
  relationships: Relationship[]
  paths: GraphPath[]
  primaryPath: GraphPath | null
  passages: Passage[]
  subgraphNodes: string[]
  sources: string[]
  rankedDocs: string[]
  context: string
  latency: Latency
  stats: Record<string, unknown>
}

export interface CompareResponse {
  question: string
  /** ``null`` when that pipeline failed; see ``errors``. */
  basic: BasicResult | null
  semantic: SemanticResult | null
  errors: { basic?: string; semantic?: string }
  warnings: string[]
  shared: {
    llmModel: string
    embeddingModel: string
    documents: number
    temperature: number
    systemPrompt: string
    instruction: string
  }
}

export interface GraphNodePayload {
  id: string
  label: string
  type: string
  docIds: string[]
  attributes: Record<string, unknown>
}

export interface GraphEdgePayload {
  id: string
  source: string
  target: string
  type: string
  docIds: string[]
}

export interface GraphPayload {
  nodes: GraphNodePayload[]
  edges: GraphEdgePayload[]
  stats: Record<string, unknown>
}

export interface BenchmarkQuestion {
  id: string
  question: string
  hops: number
  difficulty: 'easy' | 'medium' | 'hard'
  relevantDocs: string[]
  goldPath: string[]
  note: string
}

export interface QuestionScore {
  question_id: string
  question: string
  pipeline: string
  hops: number
  difficulty: string
  /** Every metric is ``null`` when the run failed. */
  precision: number | null
  recall: number | null
  f1: number | null
  mrr: number | null
  context_coverage: number | null
  answer_correctness: number | null
  latency_ms: number | null
  retrieval_ms: number | null
  generation_ms: number | null
  context_chars: number | null
  retrieved_docs: string[]
  relevant_docs: string[]
  missed_keypoints: string[]
  answer: string
  error: string
  /** The model stopped at its token limit. */
  truncated: boolean
}

export interface MetricSummary {
  /** Every mean is ``null`` when no question could be compared. */
  precision: number | null
  recall: number | null
  f1: number | null
  mrr: number | null
  context_coverage: number | null
  answer_correctness: number | null
  latency_ms: number | null
  retrieval_ms: number | null
  generation_ms: number | null
  context_chars: number | null
  /** Questions averaged: those both pipelines produced a result for. */
  questions: number
  /** Questions this pipeline failed on (e.g. gateway 503). */
  errored: number
  /** Questions left out of both pipelines' means because either one failed. */
  excluded: number
}

/** The settings a benchmark ran under. */
export interface RunDescription {
  startedAt: string
  appVersion: string
  llmModel: string
  extractionModel: string
  embeddingModel: string
  temperature: number
  maxTokens: number
  chunkSize: number
  chunkOverlap: number
  topK: number
  graphMaxHops: number
  corpus: { documents: number; characters: number; sha256: string }
  extractionMethods: string[]
}

export interface BenchmarkResponse {
  questions: {
    id: string
    question: string
    hops: number
    difficulty: string
    relevantDocs: string[]
    basic: QuestionScore
    semantic: QuestionScore
  }[]
  summary: { basic: MetricSummary; semantic: MetricSummary }
  byDifficulty: Record<string, Record<string, MetricSummary>>
  byHops: Record<string, Record<string, MetricSummary>>
  meta: {
    questionCount: number
    /** The questions behind every average, for both pipelines. */
    comparedQuestionIds: string[]
    /** Questions left out, with the pipelines that produced no result. */
    excluded: { id: string; failed: string[] }[]
    cancelled: boolean
    /** Why the run stopped early, or an empty string. */
    stopped: string
    /** Results carried over from the run this one retried. */
    reused: { id: string; pipeline: string }[]
    wallClockMs: number
    errors: string[]
    warnings?: string[]
    retryOf?: string | null
    run?: RunDescription
  }
}

export interface BenchmarkJob {
  id: string
  status: 'running' | 'completed' | 'cancelled' | 'failed'
  questionIds: string[]
  retryOf: string | null
  progress: { done: number; total: number; current: string }
  cancelRequested: boolean
  createdAt: string
  finishedAt: string
  error: string
  /** Present on a single job once it has finished. */
  result?: BenchmarkResponse | null
}

export interface EngineStatus {
  state: 'idle' | 'building' | 'ready' | 'error'
  stage: string
  error: string
  builtAt: number | null
  rebuilding: boolean
  warnings: string[]
  basic: Record<string, unknown>
  semantic: Record<string, unknown>
}

export interface DatasetDocument {
  docId: string
  title: string
  path: string
  chars: number
  metadata: Record<string, string>
}

export interface AppConfig {
  llmModel: string
  extractionModel: string
  embeddingModel: string
  embeddingProvider: string
  temperature: number
  maxTokens: number
  chunkSize: number
  chunkOverlap: number
  topK: number
  graphMaxHops: number
  baseUrl: string
}
