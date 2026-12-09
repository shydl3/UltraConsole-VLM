import type { VlmResult } from './vlm'

export type ReviewSort = 'time' | 'track'
export type ReviewOrder = 'asc' | 'desc'

export type ReviewFilter = {
  decision?: string
  inferenceStatus?: string
  flagged?: boolean
  eventId?: string
  trackId?: number
  q?: string
  sort: ReviewSort
  order: ReviewOrder
}

export type ReviewMarker = {
  resultId: string
  triggerSec: number
  decision: string
  trackId: number | null
  poiId?: string
  poiLabel?: string
  poiKind?: string
  cueId?: string
  cueLabel?: string
  pairIndex?: number | null
  triggerKind?: string
  inferenceStatus?: string
}

/** One rule the run judged, as reported by the backend regardless of result rows. */
export type ReviewRule = {
  id: string
  name: string
  category?: string
  triggerKinds?: string[]
  enabled?: boolean
}

export type ReviewFacets = {
  decision: Record<string, number>
  inferenceStatus: Record<string, number>
  eventDefinitionId: Record<string, number>
  trackId: Record<string, number>
  byEvent: Record<string, { match: number; no_match: number; uncertain: number }>
  /** Every rule this run judged, including the ones that produced no record. */
  rules: ReviewRule[]
  flagged: number
  total: number
}

export type RuleCoverageRow = {
  id: string
  name: string
  category?: string
  triggerKinds: string[]
  counts: { match: number; no_match: number; uncertain: number }
  /** Verdicts recorded for this rule. */
  total: number
  /** Result rows of any kind, including legacy rows without a verdict. */
  records: number
  /** False when the rule took part in the run but produced no record at all. */
  detected: boolean
  /** True when the rule is only known from result rows (definitions unavailable). */
  unknown: boolean
}

export type ReviewPage = {
  items: VlmResult[]
  total: number
  offset: number
  limit: number
  facets: ReviewFacets
  markers: ReviewMarker[]
}

export const REVIEW_DECISIONS = ['match', 'no_match', 'uncertain'] as const
export const PRE_ROLL_OPTIONS = [0, 1, 2, 3, 5] as const
export const REVIEW_PAGE_SIZE = 50

export const EMPTY_FILTER: ReviewFilter = { sort: 'time', order: 'asc' }
export const EMPTY_FACETS: ReviewFacets = {
  decision: {}, inferenceStatus: {}, eventDefinitionId: {}, trackId: {}, byEvent: {}, rules: [], flagged: 0, total: 0,
}

/**
 * Every rule the run judged, with the verdicts it produced.
 *
 * Rules that never triggered stay in the list with `detected: false`, so the review
 * window can say "not detected for this rule" instead of silently hiding them. Rules
 * that only appear in result rows (definitions unavailable) are appended as unknown.
 */
export function ruleCoverageRows(
  rules: ReviewRule[],
  facets: Pick<ReviewFacets, 'byEvent' | 'eventDefinitionId'>,
): RuleCoverageRow[] {
  const rows = new Map<string, RuleCoverageRow>()
  const add = (id: string, name: string, category: string | undefined, triggerKinds: string[], unknown: boolean) => {
    if (!id || rows.has(id)) return
    rows.set(id, {
      id, name: name || id, category, triggerKinds, unknown,
      counts: { match: 0, no_match: 0, uncertain: 0 }, total: 0, records: 0, detected: false,
    })
  }
  for (const rule of rules) {
    if (rule.enabled !== false) add(rule.id, rule.name, rule.category, rule.triggerKinds ?? [], false)
  }
  for (const id of Object.keys(facets.eventDefinitionId)) add(id, '', undefined, [], true)
  for (const [id, row] of rows) {
    const counts = facets.byEvent[id]
    if (counts) {
      row.counts = { match: counts.match ?? 0, no_match: counts.no_match ?? 0, uncertain: counts.uncertain ?? 0 }
      row.total = row.counts.match + row.counts.no_match + row.counts.uncertain
    }
    row.records = facets.eventDefinitionId[id] ?? row.total
    row.detected = row.total > 0 || row.records > 0
  }
  return [...rows.values()]
}

/** Serialize the review filters; empty values are omitted so the URL stays readable. */
export function reviewQuery(filter: ReviewFilter, offset: number, limit: number): string {
  const params = new URLSearchParams({
    offset: String(offset), limit: String(limit), sort: filter.sort, order: filter.order,
  })
  if (filter.decision) params.set('decision', filter.decision)
  if (filter.inferenceStatus) params.set('inferenceStatus', filter.inferenceStatus)
  if (filter.flagged) params.set('flagged', 'true')
  if (filter.eventId) params.set('eventId', filter.eventId)
  if (filter.trackId != null) params.set('trackId', String(filter.trackId))
  const query = filter.q?.trim()
  if (query) params.set('q', query)
  return params.toString()
}

/** Jump a little before the trigger time so the event is visible on arrival. */
export function seekTarget(triggerSec: number, preRoll: number): number {
  return Math.max(0, triggerSec - Math.max(0, preRoll))
}

/** Failed/dry-run judgments keep a fallback decision, so label them by status first. */
export function decisionKey(result: { decision: string; inferenceStatus?: string }): string {
  return result.inferenceStatus === 'failed' ? 'vlm.failed'
    : result.inferenceStatus === 'dry_run' ? 'vlm.dryRun'
      : `vlm.${result.decision}`
}

export function decisionTone(result: { decision: string; inferenceStatus?: string }): string {
  return result.inferenceStatus === 'failed' ? 'failed'
    : result.inferenceStatus === 'dry_run' ? 'dry_run'
      : result.decision
}

export function isFlagged(result: Pick<VlmResult, 'downgradeReasons' | 'qualityWarnings'>): boolean {
  return Boolean(result.downgradeReasons?.length || result.qualityWarnings?.length)
}

/** Last event at or before the playhead; used by the follow-playback highlight. */
export function nearestMarker(markers: ReviewMarker[], time: number): ReviewMarker | undefined {
  let found: ReviewMarker | undefined
  for (const marker of markers) {
    if (marker.triggerSec <= time + 0.001) found = marker
  }
  return found
}

export function markerOffset(index: number, size: number): number {
  return Math.max(0, Math.floor(index / Math.max(1, size)) * Math.max(1, size))
}

/** Stable localStorage preference parsing; invalid values fall back silently. */
export function savedPreRoll(value: string | null): number {
  if (!value) return 2
  const parsed = Number(value)
  return Number.isFinite(parsed) && parsed >= 0 && parsed <= 30 ? parsed : 2
}

export function savedPageSize(value: string | null): number {
  const parsed = Number(value)
  return [20, 50, 100].includes(parsed) ? parsed : REVIEW_PAGE_SIZE
}
