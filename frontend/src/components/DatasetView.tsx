import { useEffect, useState } from 'react'
import { FileText, Library } from 'lucide-react'
import { api } from '../lib/api'
import type { DatasetDocument } from '../types'
import { Card, ErrorNotice, SectionTitle, Spinner } from './ui'

export function DatasetView({
  onRebuild,
  rebuildDisabled,
}: {
  onRebuild?: () => void
  rebuildDisabled?: boolean
}) {
  const [documents, setDocuments] = useState<DatasetDocument[] | null>(null)
  const [listError, setListError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [selected, setSelected] = useState<string | null>(null)
  const [text, setText] = useState('')
  const [textError, setTextError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let cancelled = false
    setListError('')
    api
      .dataset()
      .then((payload) => {
        if (cancelled) return
        setDocuments(payload.documents)
        setSelected((current) => current ?? payload.documents[0]?.docId ?? null)
      })
      .catch((error: Error) => !cancelled && setListError(error.message))
    return () => {
      cancelled = true
    }
  }, [attempt])

  useEffect(() => {
    if (!selected) return
    // A slower reply for a document selected earlier must not overwrite this one.
    let cancelled = false
    setLoading(true)
    setText('')
    setTextError('')
    api
      .document(selected)
      .then((payload) => !cancelled && setText(payload.text))
      .catch((error: Error) => !cancelled && setTextError(error.message))
      .finally(() => !cancelled && setLoading(false))
    return () => {
      cancelled = true
    }
  }, [selected, attempt])

  if (listError) {
    return (
      <ErrorNotice
        title="Could not load the corpus"
        actionLabel="Try again"
        onAction={() => setAttempt((value) => value + 1)}
      >
        {listError}
      </ErrorNotice>
    )
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)]">
      <Card className="p-4">
        <SectionTitle icon={<Library className="h-3.5 w-3.5" />}>
          Corpus {documents ? `(${documents.length})` : ''}
        </SectionTitle>
        {documents === null ? <Spinner className="h-5 w-5 text-sky-600" /> : null}
        <div className="flex max-h-[640px] flex-col gap-1 overflow-y-auto">
          {(documents ?? []).map((doc) => (
            <button
              key={doc.docId}
              onClick={() => setSelected(doc.docId)}
              aria-pressed={selected === doc.docId}
              className={`rounded-lg border px-2.5 py-2 text-left transition ${
                selected === doc.docId
                  ? 'border-sky-300 bg-sky-50'
                  : 'border-transparent hover:bg-slate-100'
              }`}
            >
              <div className="truncate text-[13px] font-medium text-slate-800">{doc.title}</div>
              <div className="mt-0.5 flex items-center gap-2 text-[11px] text-slate-600">
                <span className="font-mono">{doc.docId}</span>
                <span>{(doc.chars / 1000).toFixed(1)}k chars</span>
              </div>
            </button>
          ))}
        </div>
        <p className="mt-3 border-t border-slate-200 pt-3 text-[12px] leading-relaxed text-slate-600">
          Both pipelines ingest these documents. Rebuild after editing the files. To use
          another folder, set DOCUMENTS_DIR and restart the backend; the benchmark
          questions only apply to the bundled corpus.
        </p>
        {onRebuild ? (
          <button
            onClick={onRebuild}
            disabled={rebuildDisabled}
            className="mt-2 rounded border border-slate-300 bg-white px-2 py-1 text-[13px] text-slate-800 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            Rebuild from documents
          </button>
        ) : null}
      </Card>

      <Card className="flex min-h-[400px] min-w-0 flex-col p-4">
        <SectionTitle icon={<FileText className="h-3.5 w-3.5" />}>
          {selected ?? 'Select a document'}
        </SectionTitle>
        {textError ? (
          <ErrorNotice
            title="Could not load this document"
            actionLabel="Try again"
            onAction={() => setAttempt((value) => value + 1)}
          >
            {textError}
          </ErrorNotice>
        ) : loading ? (
          <div className="flex flex-1 items-center justify-center">
            <Spinner className="h-5 w-5 text-sky-600" />
          </div>
        ) : (
          <pre className="max-h-[640px] flex-1 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-slate-50 px-4 py-3 font-mono text-[13px] leading-relaxed text-slate-600">
            {text}
          </pre>
        )}
      </Card>
    </div>
  )
}
