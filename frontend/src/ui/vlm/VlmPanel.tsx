import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { apiVlm, apiVlmDeleteGuardReference, apiVlmGuardReferenceImage, apiVlmListGuardReferences, type ServerVideo } from '../../api/client'
import type { EventsConfig } from '../../api/contracts'
import { useT } from '../../i18n'
import { useConsoleStore } from '../../store/useConsoleStore'
import { vlmCues, vlmIntegrity, vlmPois, type VlmRun, type VlmTask } from '../../utils/vlm'
import { ServerVideoDialog } from '../viewer/widgets/ServerVideoDialog'
import styles from './VlmPanel.module.css'
import { EventRulesEditor, type RulesEditorHandle, type RulesEditorState } from './EventRulesEditor'
import { CueSettings } from './CueSettings'
import { IntegritySettings } from './IntegritySettings'
import { RuleSnapshotView } from './RuleSnapshotView'
import type { RuleSnapshot } from '../../utils/eventRules'
import { AnalysisParameters, ParameterSnapshot } from './AnalysisParameters'
import type { VlmParameters } from '../../utils/vlmParameters'
import { openReviewWindow } from '../../utils/reviewWindow'
import { TaskQueue } from './TaskQueue'

const fileKey = (file: ServerVideo) => `${file.name}:${file.size}:${file.videoId}`

function GuardThumb({ id, label }: { id: string; label: string }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    let alive = true
    void apiVlmGuardReferenceImage(id).then(value => { if (alive) setUrl(value) }).catch(() => {})
    return () => { alive = false }
  }, [id])
  return url ? <img className={styles.guardThumb} src={url} alt={label} /> : null
}

export function VlmPanel({ video, eventsConfig, basicRunning, onBusyChange, onSelectVideo }: {
  video: ServerVideo | null; eventsConfig: EventsConfig; basicRunning: boolean
  onBusyChange: (busy: boolean) => void; onSelectVideo?: (video: ServerVideo) => void
}) {
  const t = useT()
  const rulesRef = useRef<RulesEditorHandle>(null)
  const [rulesState, setRulesState] = useState<RulesEditorState>({ dirty: false, enabled: 0, ready: false, busy: false })
  const [snapshot, setSnapshot] = useState<RuleSnapshot | null>(null)
  const [batch, setBatch] = useState<ServerVideo[]>([])
  const [browserOpen, setBrowserOpen] = useState(false)
  const [browserMode, setBrowserMode] = useState<'files' | 'folder'>('files')
  const [submissions, setSubmissions] = useState<VlmTask[]>([])
  const [queueVersion, setQueueVersion] = useState(0)
  const [queueBusy, setQueueBusy] = useState(false)
  const [runId, setRunId] = useState('')
  const [runs, setRuns] = useState<VlmRun[]>([])
  const [run, setRun] = useState<VlmRun | null>(null)
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [submitLock, setSubmitLock] = useState(false)
  const [activeVideoIds, setActiveVideoIds] = useState<Set<string>>(new Set())
  const [parameters, setParameters] = useState<VlmParameters | null>(null)
  const submittingRef = useRef(false)
  const submitLockRef = useRef(false)
  const submitLockTimer = useRef<number | undefined>(undefined)
  const activeVideoIdsRef = useRef<Set<string>>(new Set())
  const queueBusyRef = useRef(false)
  const runIdRef = useRef('')
  const isBusy = submitting || queueBusy

  useEffect(() => { submittingRef.current = submitting }, [submitting])
  useEffect(() => { runIdRef.current = runId }, [runId])
  useEffect(() => () => window.clearTimeout(submitLockTimer.current), [])

  const handleActiveChange = useCallback((ids: Set<string>) => {
    activeVideoIdsRef.current = ids
    setActiveVideoIds(previous => {
      if (previous.size === ids.size && [...ids].every(id => previous.has(id))) return previous
      return ids
    })
  }, [])

  const guardReferences = useMemo(() => eventsConfig.guardReferences || [], [eventsConfig.guardReferences])

  // Drawn exemplars live on the server, so a reload re-attaches to them.
  useEffect(() => {
    let alive = true
    void apiVlmListGuardReferences().then(list => {
      if (!alive) return
      const store = useConsoleStore.getState()
      const existing = store.eventsConfig.guardReferences || []
      const known = new Set(existing.map(item => item.id))
      const added = list.filter(item => !known.has(item.id)).map(item => ({
        id: item.id, label: item.label, videoId: item.videoId, timeSec: item.timeSec,
        polygon: item.points.map(([x, y]) => ({ x, y })), imageUrl: item.imageUrl,
        width: item.width, height: item.height, createdAt: item.createdAt,
      }))
      if (added.length) store.setEventsConfig({ guardReferences: [...existing, ...added] })
    }).catch(() => { /* The console stays usable without the server list. */ })
    return () => { alive = false }
  }, [])

  async function removeGuardReference(id: string) {
    try {
      await apiVlmDeleteGuardReference(id)
      const store = useConsoleStore.getState()
      store.setEventsConfig({ guardReferences: (store.eventsConfig.guardReferences || []).filter(item => item.id !== id) })
    } catch (e) {
      setError(String(e))
    }
  }

  const files = useMemo(() => {
    const list = video ? [video] : []
    for (const extra of batch) {
      if (!list.some(item => fileKey(item) === fileKey(extra))) list.push(extra)
    }
    return list
  }, [video, batch])

  const handleBusy = useCallback((busy: boolean) => {
    queueBusyRef.current = busy
    setQueueBusy(busy)
    onBusyChange(busy || submittingRef.current)
  }, [onBusyChange])

  // Completed records only; unfinished runs are followed in the task queue.
  useEffect(() => {
    const controller = new AbortController()
    const load = () => void apiVlm<VlmRun[]>('/runs?limit=20&state=completed', { signal: controller.signal })
      .then(list => { if (!controller.signal.aborted) setRuns(list) }).catch(() => {})
    load()
    const timer = window.setInterval(load, 15000)
    return () => { controller.abort(); window.clearInterval(timer) }
  }, [queueVersion])

  useEffect(() => {
    if (!runId) { setRun(null); setSnapshot(null); return }
    const controller = new AbortController()
    void Promise.all([
      apiVlm<VlmRun>(`/runs/${runId}`, { signal: controller.signal }),
      apiVlm<RuleSnapshot>(`/runs/${runId}/rules`, { signal: controller.signal }),
    ]).then(([current, rules]) => {
      if (controller.signal.aborted) return
      setRun(current)
      setSnapshot(rules)
    }).catch(e => { if (!controller.signal.aborted) setError(String(e)) })
    return () => controller.abort()
  }, [runId])

  const handleRunUpdate = useCallback((current: VlmRun) => {
    if (current.runId === runIdRef.current) setRun(current)
  }, [])

  function addVideos(picked: ServerVideo[]) {
    setBatch(previous => {
      const next = [...previous]
      for (const candidate of picked) {
        if (video && fileKey(candidate) === fileKey(video)) continue
        if (!next.some(item => fileKey(item) === fileKey(candidate))) next.push(candidate)
      }
      return next
    })
  }

  function addFolder(picked: ServerVideo[]) {
    setBrowserOpen(false)
    addVideos(picked)
    // Drawing happens on the console video. When a batch folder is imported,
    // load its first recording unless the current video already belongs to it.
    if (picked.length && onSelectVideo && (!video || !picked.some(item => fileKey(item) === fileKey(video)))) {
      onSelectVideo(picked[0])
    }
  }

  function removeFile(target: ServerVideo) {
    setBatch(previous => previous.filter(item => fileKey(item) !== fileKey(target)))
  }

  function openRecord(id: string) {
    // Detail pages live in their own browser window; reviewing a task never makes
    // it a saved record and never replaces the console view.
    if (!openReviewWindow({ kind: 'vlm', id })) setError(t('review.popupBlocked'))
  }

  async function start() {
    // State updates are asynchronous: a rapid double click can enter this
    // function twice before the button re-renders as disabled. Keep a
    // synchronous lock plus a short settle window for the queue poll.
    if (!files.length || !parameters || submittingRef.current || submitLockRef.current) return
    // The same video may already be queued/running, e.g. the first POST has
    // returned but the queue poll has not refreshed the UI yet.
    if (files.some(file => activeVideoIdsRef.current.has(file.videoId))) return
    setError('')
    submitLockRef.current = true
    setSubmitLock(true)
    window.clearTimeout(submitLockTimer.current)
    submitLockTimer.current = window.setTimeout(() => {
      submitLockRef.current = false
      setSubmitLock(false)
    }, 2500)
    submittingRef.current = true
    setSubmitting(true)
    onBusyChange(true)
    try {
      if (!rulesRef.current) throw new Error(t('eventRules.loading'))
      const selection = await rulesRef.current.prepare()
      for (const [index, target] of files.entries()) {
        const key = `${fileKey(target)}#${Date.now()}-${index}`
        setSubmissions(previous => [...previous, { key, name: target.name }])
        try {
          // Videos are already on the server (selected or imported by the file
          // browser), so starting a task never transfers bytes again.
          const created = await apiVlm<{ runId: string }>('/runs/from-rules', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ videoId: target.videoId, pois: vlmPois(eventsConfig), cues: vlmCues(eventsConfig), integrityZones: vlmIntegrity(eventsConfig), guardReferenceIds: guardReferences.map(item => item.id), ...selection, ...parameters }),
          })
          setSubmissions(previous => previous.map(task => task.key === key
            ? { ...task, runId: created.runId, upload: undefined } : task))
          setQueueVersion(value => value + 1)
        } catch (e) {
          setSubmissions(previous => previous.map(task => task.key === key
            ? { ...task, upload: undefined, error: String(e) } : task))
        }
      }
    } catch (e) {
      setError(String(e))
    } finally {
      submittingRef.current = false
      setSubmitting(false)
      setQueueVersion(value => value + 1)
      onBusyChange(queueBusyRef.current)
    }
  }

  const pois = vlmPois(eventsConfig)
  const cues = vlmCues(eventsConfig).map(c => ({ id: c.id, label: c.label, kind: 'cue', pairIndex: c.pairIndex }))
  const integrity = vlmIntegrity(eventsConfig).map(z => ({ id: z.id, label: z.label, kind: 'integrity' }))
  const duplicateSubmission = files.some(file => activeVideoIds.has(file.videoId))
  return <section className={styles.panel} aria-label={t('vlm.title')}>
    <strong>{t('vlm.title')}</strong>
    <div className={styles.hint}>{t('vlm.hint')}</div>
    <EventRulesEditor ref={rulesRef} pois={pois} cues={cues} integrity={integrity} guardReferenceCount={guardReferences.length} onStateChange={setRulesState} />
    <CueSettings />
    <IntegritySettings />
    <AnalysisParameters disabled={isBusy} onChange={setParameters} />
    <div className={styles.files}>
      <div className={styles.toolbar}>
        <strong>{t('vlm.guardTitle')}</strong>
        <span className={styles.hint}>{t('vlm.guardHint')}</span>
      </div>
      {!guardReferences.length && <div className={styles.hint}>{t('vlm.guardEmpty')}</div>}
      <ul className={styles.guardList}>
        {guardReferences.map(item => <li key={item.id} className={styles.guardRow}>
          <GuardThumb id={item.id} label={item.label || item.id} />
          <span className={styles.fileName} title={item.id}>{item.label || item.id}</span>
          <button type="button" disabled={submitting} onClick={() => void removeGuardReference(item.id)}>{t('vlm.guardRemove')}</button>
        </li>)}
      </ul>
    </div>
    <div className={styles.files}>
      <div className={styles.toolbar}>
        <strong>{t('vlm.batchTitle')}</strong>
        <button type="button" disabled={submitting} onClick={() => { setBrowserMode('files'); setBrowserOpen(true) }}>
          {t('vlm.batchAdd')}
        </button>
        <button type="button" disabled={submitting} onClick={() => { setBrowserMode('folder'); setBrowserOpen(true) }}>
          {t('vlm.batchFolder')}
        </button>
        <span className={styles.hint}>{t('vlm.batchCount', { count: files.length })}</span>
      </div>
      <div className={styles.hint}>{t('vlm.batchHint')}</div>
      <ul className={styles.fileList}>
        {files.map(item => <li key={fileKey(item)} className={styles.fileRow}>
          {/* Folder imports can hold the same file name in several subfolders. */}
          <span className={styles.fileName} title={item.relativePath || item.name}>{item.relativePath || item.name}</span>
          {video && fileKey(item) === fileKey(video)
            ? <span className={styles.hint}>{t('vlm.taskCurrent')}</span>
            : <button type="button" disabled={submitting} onClick={() => removeFile(item)}>{t('vlm.batchRemove')}</button>}
        </li>)}
      </ul>
    </div>
    <div className={styles.toolbar}>
      <button disabled={!files.length || !parameters || (!pois.length && !integrity.length && !guardReferences.length) || basicRunning || submitting || submitLock || duplicateSubmission || rulesState.busy || !rulesState.ready} onClick={() => void start()}>
        {submitting ? t('vlm.uploading') : files.length > 1 ? t('vlm.batchStart', { count: files.length })
          : rulesState.dirty ? t('eventRules.saveAndStart') : t('vlm.start')}
      </button>
      {duplicateSubmission && <span className={styles.hint}>{t('vlm.alreadyQueued')}</span>}
      <span className={styles.hint}>{pois.length} POI{integrity.length ? ` · ${t('vlm.integrityCount', { count: integrity.length })}` : ''}{guardReferences.length ? ` · ${t('vlm.guardCount', { count: guardReferences.length })}` : ''} · {files.length ? files[0].name : t('vlm.chooseVideo')}</span>
    </div>
    <TaskQueue submissions={submissions} version={queueVersion} selectedRunId={runId}
      onBusyChange={handleBusy} onRunUpdate={handleRunUpdate} onActiveChange={handleActiveChange} />
    <div className={styles.toolbar}>
      <label>{t('vlm.history')} <select value={runId} onChange={e => {
        setRunId(e.target.value); setSnapshot(null); setRun(null); setError('')
      }}><option value="">—</option>{runs.map(item => <option key={item.runId} value={item.runId}>{item.displayName || item.fileName || item.runId} · {t(`vlm.${item.state}`)}</option>)}</select></label>
    </div>
    {run && <div role="status">
      {t(`vlm.${run.state}`)} · {run.progress?.sampledFrames ?? 0} {t('vlm.frames')} · {run.progress?.candidateCount ?? 0} {t('vlm.candidates')} · {run.progress?.completedRequests ?? 0}/{run.progress?.totalRequests ?? 0} {t('vlm.judgments')}
      {run.summary?.resultCount != null && <span> · {t('vlm.eventCount')} {run.summary.resultCount}</span>}
      {(run.progress?.segmentCount ?? 0) > 1 && <span className={styles.hint}>{' '}{t('vlm.segment')} {(run.progress?.currentSegment ?? 0) + 1}/{run.progress?.segmentCount}</span>}
      {run.summary?.reason === 'no_candidates' && <p>{t('vlm.noCandidates')}</p>}
      {run.summary?.dryRun && <p>{t('vlm.dryRun')}</p>}
    </div>}
    {(error || run?.error) && <div role="alert" className={styles.error}>{error || run?.error}</div>}
    {run && snapshot && <RuleSnapshotView snapshot={snapshot} />}
    {run?.parameters && <ParameterSnapshot value={run.parameters} />}
    <div className={styles.toolbar}>
      <button disabled={!runId} onClick={() => openRecord(runId)}>{t('review.open')}</button>
      <span className={styles.hint}>{run?.summary?.resultCount != null ? t('library.resultCount', { count: run.summary.resultCount }) : t('review.hint')}</span>
    </div>
    {browserOpen && <ServerVideoDialog
      multiple={browserMode === 'files'}
      folderImport={browserMode === 'folder'}
      onClose={() => setBrowserOpen(false)}
      onPicked={picked => {
        if (browserMode === 'folder') addFolder(picked)
        else { setBrowserOpen(false); addVideos(picked) }
      }}
    />}
  </section>
}
