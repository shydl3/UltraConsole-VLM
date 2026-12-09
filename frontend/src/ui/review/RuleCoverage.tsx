import { useT } from '../../i18n'
import { PRESET_RULE_ID } from '../../utils/eventRules'
import type { RuleCoverageRow } from '../../utils/review'
import styles from './ReviewDialog.module.css'

/**
 * Per-rule coverage for one run: every rule the analysis involved stays visible.
 *
 * A rule that never triggered is not hidden — it is listed with an explicit
 * "not detected for this rule" note, so a reviewer can tell "the rule ran and found
 * nothing" apart from "the rule was never part of this run".
 */
export function RuleCoverage({ rows, pending, onSelect }: {
  rows: RuleCoverageRow[]
  /** The run has not finished yet, so an empty rule is not a verdict. */
  pending: boolean
  onSelect: (eventId: string) => void
}) {
  const t = useT()
  if (!rows.length) return null
  const missing = rows.filter(row => !row.detected)
  return <section className={styles.coverage} aria-label={t('review.coverage')}>
    <strong>{t('review.coverage')}</strong>
    <p className={styles.coverageSummary}>
      {t('review.coverageSummary', { rules: rows.length, detected: rows.length - missing.length, missing: missing.length })}
    </p>
    <ul>{rows.map(row => {
      const integrity = row.triggerKinds.includes('integrity.change')
      return <li key={row.id} className={styles.coverageRow}>
        <div className={styles.coverageRule}>
          <button type="button" className={styles.coverageName} onClick={() => onSelect(row.id)} title={row.name}>
            {row.name}{row.id === PRESET_RULE_ID && <span className={styles.presetChip}>{t('eventRules.preset')}</span>}
          </button>
          <span className={styles.coverageMeta}>
            {row.category && <span>{t(`eventRules.category.${row.category}`)}</span>}
            {row.triggerKinds.map(kind => <span key={kind}>{t(`eventRules.${kind}`)}</span>)}
          </span>
        </div>
        <span className={styles.coverageCounts}>
          {!row.detected && <span className={styles.coverageNone} title={t('review.notDetectedHint')}>
            {pending ? t('review.rulePending') : t('review.notDetected')}
          </span>}
          {!!row.counts.match && <span className={[styles.badge, styles.match].join(' ')}>{integrity ? t('vlm.integrityPositiveShort') : t('vlm.match')} {row.counts.match}</span>}
          {!!row.counts.no_match && <span className={[styles.badge, styles.no_match].join(' ')}>{integrity ? t('vlm.integrityNegativeShort') : t('vlm.no_match')} {row.counts.no_match}</span>}
          {!!row.counts.uncertain && <span className={[styles.badge, styles.uncertain].join(' ')}>{t('vlm.uncertain')} {row.counts.uncertain}</span>}
        </span>
      </li>
    })}</ul>
  </section>
}
