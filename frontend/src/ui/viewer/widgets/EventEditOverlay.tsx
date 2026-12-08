import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react'
import { useConsoleStore, type CountingLine, type CountingZone, type IntegrityRegion, type RoiPointXY } from '../../../store/useConsoleStore'
import { drawRegionMagnifier, fitContain } from '../../../utils/draw'
import styles from './EventEditOverlay.module.css'

type Mode = 'line' | 'zone' | 'cue' | 'integrity' | 'guard'

export type EventEditOverlayHandle = {
  /** Commit the open draft (polygon with >=3 vertices); returns true when committed. */
  finish: () => boolean
}

function genId(prefix: string) {
  return `${prefix}_${Math.random().toString(36).slice(2, 8)}`
}

/** Smallest positive channel number not used yet (deleted numbers are not reused). */
function nextPairIndex(items: { pairIndex?: number }[]) {
  const used = new Set(items.map(item => item.pairIndex).filter((value): value is number => typeof value === 'number'))
  let index = 1
  while (used.has(index)) index++
  return index
}

function getSourceSize(el: HTMLElement | null): { w: number; h: number } | null {
  if (!el) return null
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const anyEl = el as any
  const w = Number(anyEl.naturalWidth ?? anyEl.videoWidth ?? 0)
  const h = Number(anyEl.naturalHeight ?? anyEl.videoHeight ?? 0)
  if (!w || !h) return null
  return { w, h }
}

function displayToSrcNorm(x: number, y: number, rectW: number, rectH: number, srcW: number, srcH: number): RoiPointXY | null {
  const fc = fitContain(rectW, rectH, srcW, srcH)
  if (x < fc.offX || y < fc.offY || x > fc.offX + fc.drawW || y > fc.offY + fc.drawH) return null
  return {
    x: Math.max(0, Math.min(1, (x - fc.offX) / fc.scale / srcW)),
    y: Math.max(0, Math.min(1, (y - fc.offY) / fc.scale / srcH)),
  }
}

export const EventEditOverlay = forwardRef<EventEditOverlayHandle, {
  anchorRef: React.RefObject<HTMLElement | null>
  enabled: boolean
  mode: Mode
  onClose?: () => void
  /** Guard outlines are cropped server-side, so the parent uploads them. */
  onGuardReference?: (polygon: RoiPointXY[]) => void
}>(function EventEditOverlay(props, ref) {
  const eventsConfig = useConsoleStore((s) => s.eventsConfig)
  const setEventsConfig = useConsoleStore((s) => s.setEventsConfig)
  const roiEnabled = useConsoleStore((s) => s.roi.enabled)
  const { onGuardReference } = props

  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [previewLine, setPreviewLine] = useState<{ a: RoiPointXY; b?: RoiPointXY } | null>(null)
  const [zoneDraft, setZoneDraft] = useState<RoiPointXY[]>([])
  const [cueDraft, setCueDraft] = useState<RoiPointXY[]>([])
  const [integrityDraft, setIntegrityDraft] = useState<RoiPointXY[]>([])
  const [guardDraft, setGuardDraft] = useState<RoiPointXY[]>([])
  const [hoverPt, setHoverPt] = useState<RoiPointXY | null>(null)
  const lensRef = useRef<{ x: number; y: number; ctrl: boolean } | null>(null)
  const ctrlRef = useRef(false)
  const [lensTick, setLensTick] = useState(0)

  // The magnifier follows the last pointer position; key events trigger a redraw
  // so pressing/releasing Ctrl works even when the mouse is still.
  useEffect(() => {
    if (!props.enabled) return
    const update = (held: boolean) => {
      if (ctrlRef.current === held) return
      ctrlRef.current = held
      if (lensRef.current) lensRef.current.ctrl = held
      setLensTick((value) => value + 1)
    }
    const down = (e: KeyboardEvent) => { if (e.key === 'Control') update(true) }
    const up = (e: KeyboardEvent) => { if (e.key === 'Control') update(false) }
    const blur = () => update(false)
    window.addEventListener('keydown', down)
    window.addEventListener('keyup', up)
    window.addEventListener('blur', blur)
    return () => {
      window.removeEventListener('keydown', down)
      window.removeEventListener('keyup', up)
      window.removeEventListener('blur', blur)
    }
  }, [props.enabled])

  // 单一提交入口：起点闭合、双击、工具栏“完成绘制”按钮共用。
  const commitDraft = useCallback((): boolean => {
    if (props.mode === 'zone' && zoneDraft.length >= 3) {
      // Numbering is per region type: L1 / Z1 / C1 all form channel 1.
      const pairIndex = nextPairIndex(eventsConfig.zones)
      const newZone: CountingZone = { id: genId('zone'), name: `Z${pairIndex}`, pairIndex, polygon: zoneDraft }
      setEventsConfig({ zones: [...eventsConfig.zones, newZone] })
      setZoneDraft([])
      return true
    }
    if (props.mode === 'cue' && cueDraft.length >= 3) {
      const pairIndex = nextPairIndex(eventsConfig.cues || [])
      const newCue: CountingZone = { id: genId('cue'), name: `C${pairIndex}`, pairIndex, polygon: cueDraft }
      setEventsConfig({ cues: [...(eventsConfig.cues || []), newCue] })
      setCueDraft([])
      return true
    }
    if (props.mode === 'integrity' && integrityDraft.length >= 3) {
      const newZone: IntegrityRegion = { id: genId('integrity'), name: `I${(eventsConfig.integrity?.length ?? 0) + 1}`, polygon: integrityDraft }
      setEventsConfig({ integrity: [...(eventsConfig.integrity || []), newZone] })
      setIntegrityDraft([])
      return true
    }
    if (props.mode === 'guard' && guardDraft.length >= 3) {
      onGuardReference?.(guardDraft)
      setGuardDraft([])
      return true
    }
    return false
  }, [props.mode, onGuardReference, zoneDraft, cueDraft, integrityDraft, guardDraft, eventsConfig, setEventsConfig])
  useImperativeHandle(ref, () => ({ finish: commitDraft }), [commitDraft])

  // Esc 取消当前模式下已绘制但未闭合的草稿，不退出绘制模式。
  useEffect(() => {
    if (!props.enabled) return
    function onKey(e: KeyboardEvent) {
      if (e.key !== 'Escape') return
      if (props.mode === 'line') setPreviewLine(null)
      else if (props.mode === 'zone') setZoneDraft([])
      else if (props.mode === 'cue') setCueDraft([])
      else if (props.mode === 'guard') setGuardDraft([])
      else setIntegrityDraft([])
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [props.enabled, props.mode])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const anchor = props.anchorRef.current
    if (!anchor) return

    const draw = () => {
      const r = anchor.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      canvas.style.width = `${r.width}px`
      canvas.style.height = `${r.height}px`
      canvas.width = Math.max(1, Math.floor(r.width * dpr))
      canvas.height = Math.max(1, Math.floor(r.height * dpr))
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, r.width, r.height)
      const src = getSourceSize(anchor)
      if (!src) return
      const fc = fitContain(r.width, r.height, src.w, src.h)
      const toDx = (p: RoiPointXY) => fc.offX + p.x * src.w * fc.scale
      const toDy = (p: RoiPointXY) => fc.offY + p.y * src.h * fc.scale

      // 已有 lines / zones（半透明显示）
      ctx.lineWidth = 2
      ctx.strokeStyle = 'rgba(255, 215, 0, 0.55)'
      for (const l of eventsConfig.lines) {
        ctx.beginPath()
        ctx.moveTo(toDx(l.a), toDy(l.a))
        ctx.lineTo(toDx(l.b), toDy(l.b))
        ctx.stroke()
        if (l.pairIndex) {
          ctx.font = '12px sans-serif'
          ctx.fillStyle = 'rgba(255, 255, 255, 0.9)'
          ctx.fillText(`#${l.pairIndex}`, toDx({ x: (l.a.x + l.b.x) / 2, y: (l.a.y + l.b.y) / 2 }) + 4,
            toDy({ x: (l.a.x + l.b.x) / 2, y: (l.a.y + l.b.y) / 2 }) - 4)
        }
      }

      // 最新一条线的进入方向箭头
      if (props.mode === 'line' && eventsConfig.lines.length) {
        const l = eventsConfig.lines[eventsConfig.lines.length - 1]
        if (l.entryDirection) {
          const dx = l.b.x - l.a.x
          const dy = l.b.y - l.a.y
          const len = Math.hypot(dx, dy) || 1
          let nx = -dy / len
          let ny = dx / len
          if (l.entryDirection === 'positive_to_negative') { nx = -nx; ny = -ny }
          const mx = (l.a.x + l.b.x) / 2
          const my = (l.a.y + l.b.y) / 2
          const tip = { x: mx + nx * 0.12, y: my + ny * 0.12 }
          const bx = toDx({ x: mx, y: my })
          const by = toDy({ x: mx, y: my })
          const tx = toDx(tip)
          const ty = toDy(tip)
          ctx.strokeStyle = 'rgba(0, 200, 255, 0.95)'
          ctx.fillStyle = 'rgba(0, 200, 255, 0.95)'
          ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(tx, ty); ctx.stroke()
          const ang = Math.atan2(ty - by, tx - bx)
          const head = 8
          ctx.beginPath()
          ctx.moveTo(tx, ty)
          ctx.lineTo(tx - head * Math.cos(ang - 0.4), ty - head * Math.sin(ang - 0.4))
          ctx.lineTo(tx - head * Math.cos(ang + 0.4), ty - head * Math.sin(ang + 0.4))
          ctx.closePath()
          ctx.fill()
        }
      }

      ctx.strokeStyle = 'rgba(255, 99, 132, 0.55)'
      ctx.fillStyle = 'rgba(255, 99, 132, 0.08)'
      for (const z of eventsConfig.zones) {
        if (z.polygon.length < 3) continue
        ctx.beginPath()
        ctx.moveTo(toDx(z.polygon[0]), toDy(z.polygon[0]))
        for (let i = 1; i < z.polygon.length; i++) {
          ctx.lineTo(toDx(z.polygon[i]), toDy(z.polygon[i]))
        }
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
        if (z.pairIndex) {
          ctx.font = '12px sans-serif'
          ctx.fillStyle = 'rgba(255, 255, 255, 0.9)'
          ctx.fillText(`#${z.pairIndex}`, toDx(z.polygon[0]) + 4, toDy(z.polygon[0]) - 4)
          ctx.fillStyle = 'rgba(255, 99, 132, 0.08)'
        }
      }

      ctx.strokeStyle = 'rgba(34, 221, 255, 0.6)'
      ctx.fillStyle = 'rgba(34, 221, 255, 0.08)'
      for (const c of eventsConfig.cues || []) {
        if (c.polygon.length < 3) continue
        ctx.beginPath()
        ctx.moveTo(toDx(c.polygon[0]), toDy(c.polygon[0]))
        for (let i = 1; i < c.polygon.length; i++) {
          ctx.lineTo(toDx(c.polygon[i]), toDy(c.polygon[i]))
        }
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
        if (c.pairIndex) {
          ctx.font = '12px sans-serif'
          ctx.fillStyle = 'rgba(255, 255, 255, 0.9)'
          ctx.fillText(`#${c.pairIndex}`, toDx(c.polygon[0]) + 4, toDy(c.polygon[0]) - 4)
          ctx.fillStyle = 'rgba(34, 221, 255, 0.08)'
        }
      }

      // 完整性检测区（琥珀色，静态监控区域）
      ctx.strokeStyle = 'rgba(255, 193, 7, 0.65)'
      ctx.fillStyle = 'rgba(255, 193, 7, 0.08)'
      for (const z of eventsConfig.integrity || []) {
        if (z.polygon.length < 3) continue
        ctx.beginPath()
        ctx.moveTo(toDx(z.polygon[0]), toDy(z.polygon[0]))
        for (let i = 1; i < z.polygon.length; i++) {
          ctx.lineTo(toDx(z.polygon[i]), toDy(z.polygon[i]))
        }
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
      }

      // 安保人员参考轮廓（紫色；实际样例图由服务端裁剪保存）
      ctx.strokeStyle = 'rgba(178, 102, 255, 0.7)'
      ctx.fillStyle = 'rgba(178, 102, 255, 0.08)'
      for (const reference of eventsConfig.guardReferences || []) {
        if (reference.polygon.length < 3) continue
        ctx.beginPath()
        ctx.moveTo(toDx(reference.polygon[0]), toDy(reference.polygon[0]))
        for (let i = 1; i < reference.polygon.length; i++) {
          ctx.lineTo(toDx(reference.polygon[i]), toDy(reference.polygon[i]))
        }
        ctx.closePath()
        ctx.fill()
        ctx.stroke()
      }

      // 草稿 line
      if (props.mode === 'line' && previewLine?.a) {
        ctx.lineWidth = 3
        ctx.strokeStyle = 'rgba(255, 215, 0, 0.95)'
        const ax = toDx(previewLine.a)
        const ay = toDy(previewLine.a)
        ctx.beginPath()
        ctx.arc(ax, ay, 5, 0, Math.PI * 2)
        ctx.fillStyle = 'rgba(255, 215, 0, 0.95)'
        ctx.fill()
        const end = previewLine.b ?? hoverPt ?? previewLine.a
        ctx.beginPath()
        ctx.moveTo(ax, ay)
        ctx.lineTo(toDx(end), toDy(end))
        ctx.stroke()
      }

      // 草稿 zone
      if (props.mode === 'zone' && (zoneDraft.length > 0 || hoverPt)) {
        ctx.lineWidth = 2
        ctx.strokeStyle = 'rgba(255, 99, 132, 0.95)'
        ctx.fillStyle = 'rgba(255, 99, 132, 0.12)'
        const pts = hoverPt ? [...zoneDraft, hoverPt] : zoneDraft
        if (pts.length >= 1) {
          ctx.beginPath()
          ctx.moveTo(toDx(pts[0]), toDy(pts[0]))
          for (let i = 1; i < pts.length; i++) ctx.lineTo(toDx(pts[i]), toDy(pts[i]))
          if (zoneDraft.length >= 3) ctx.closePath()
          ctx.stroke()
          if (zoneDraft.length >= 3) ctx.fill()
        }
        for (let i = 0; i < zoneDraft.length; i++) {
          const p = zoneDraft[i]
          ctx.beginPath()
          ctx.arc(toDx(p), toDy(p), i === 0 ? 6 : 5, 0, Math.PI * 2)
          ctx.fillStyle = i === 0 ? 'rgba(255,255,255,0.95)' : 'rgba(255, 99, 132, 0.95)'
          ctx.fill()
        }
      }

      // 草稿 cue（信号区域）
      if (props.mode === 'cue' && (cueDraft.length > 0 || hoverPt)) {
        ctx.lineWidth = 2
        ctx.strokeStyle = 'rgba(34, 221, 255, 0.95)'
        ctx.fillStyle = 'rgba(34, 221, 255, 0.12)'
        const pts = hoverPt ? [...cueDraft, hoverPt] : cueDraft
        if (pts.length >= 1) {
          ctx.beginPath()
          ctx.moveTo(toDx(pts[0]), toDy(pts[0]))
          for (let i = 1; i < pts.length; i++) ctx.lineTo(toDx(pts[i]), toDy(pts[i]))
          if (cueDraft.length >= 3) ctx.closePath()
          ctx.stroke()
          if (cueDraft.length >= 3) ctx.fill()
        }
        for (let i = 0; i < cueDraft.length; i++) {
          const p = cueDraft[i]
          ctx.beginPath()
          ctx.arc(toDx(p), toDy(p), i === 0 ? 6 : 5, 0, Math.PI * 2)
          ctx.fillStyle = i === 0 ? 'rgba(255,255,255,0.95)' : 'rgba(34, 221, 255, 0.95)'
          ctx.fill()
        }
      }

      // 草稿 integrity（完整性检测区）
      if (props.mode === 'integrity' && (integrityDraft.length > 0 || hoverPt)) {
        ctx.lineWidth = 2
        ctx.strokeStyle = 'rgba(255, 193, 7, 0.95)'
        ctx.fillStyle = 'rgba(255, 193, 7, 0.12)'
        const pts = hoverPt ? [...integrityDraft, hoverPt] : integrityDraft
        if (pts.length >= 1) {
          ctx.beginPath()
          ctx.moveTo(toDx(pts[0]), toDy(pts[0]))
          for (let i = 1; i < pts.length; i++) ctx.lineTo(toDx(pts[i]), toDy(pts[i]))
          if (integrityDraft.length >= 3) ctx.closePath()
          ctx.stroke()
          if (integrityDraft.length >= 3) ctx.fill()
        }
        for (let i = 0; i < integrityDraft.length; i++) {
          const p = integrityDraft[i]
          ctx.beginPath()
          ctx.arc(toDx(p), toDy(p), i === 0 ? 6 : 5, 0, Math.PI * 2)
          ctx.fillStyle = i === 0 ? 'rgba(255,255,255,0.95)' : 'rgba(255, 193, 7, 0.95)'
          ctx.fill()
        }
      }

      // 草稿 guard（安保人员参考轮廓）
      if (props.mode === 'guard' && (guardDraft.length > 0 || hoverPt)) {
        ctx.lineWidth = 2
        ctx.strokeStyle = 'rgba(178, 102, 255, 0.95)'
        ctx.fillStyle = 'rgba(178, 102, 255, 0.12)'
        const pts = hoverPt ? [...guardDraft, hoverPt] : guardDraft
        if (pts.length >= 1) {
          ctx.beginPath()
          ctx.moveTo(toDx(pts[0]), toDy(pts[0]))
          for (let i = 1; i < pts.length; i++) ctx.lineTo(toDx(pts[i]), toDy(pts[i]))
          if (guardDraft.length >= 3) ctx.closePath()
          ctx.stroke()
          if (guardDraft.length >= 3) ctx.fill()
        }
        for (let i = 0; i < guardDraft.length; i++) {
          const p = guardDraft[i]
          ctx.beginPath()
          ctx.arc(toDx(p), toDy(p), i === 0 ? 6 : 5, 0, Math.PI * 2)
          ctx.fillStyle = i === 0 ? 'rgba(255,255,255,0.95)' : 'rgba(178, 102, 255, 0.95)'
          ctx.fill()
        }
      }

      const lens = lensRef.current
      if (lens?.ctrl && (anchor.tagName === 'VIDEO' || anchor.tagName === 'IMG')) {
        const color = props.mode === 'line' ? 'rgba(255, 215, 0, 0.95)'
          : props.mode === 'zone' ? 'rgba(255, 99, 132, 0.95)'
            : props.mode === 'cue' ? 'rgba(34, 221, 255, 0.95)'
              : props.mode === 'guard' ? 'rgba(178, 102, 255, 0.95)' : 'rgba(255, 193, 7, 0.95)'
        drawRegionMagnifier(ctx, anchor as HTMLVideoElement | HTMLImageElement, canvas, lens,
          r.width, r.height, src.w, src.h, { color })
      }
    }

    draw()
    const ro = new ResizeObserver(draw)
    ro.observe(anchor)
    window.addEventListener('resize', draw, { passive: true })
    return () => {
      ro.disconnect()
      window.removeEventListener('resize', draw)
    }
  }, [eventsConfig, previewLine, zoneDraft, cueDraft, integrityDraft, guardDraft, hoverPt, lensTick, props.mode, props.anchorRef])

  if (!props.enabled) return null

  return (
    <canvas
      ref={canvasRef}
      className={`${styles.canvas} ${roiEnabled ? '' : styles.active}`}
      onPointerMove={(e) => {
        const rect = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect()
        const x = e.clientX - rect.left
        const y = e.clientY - rect.top
        const ctrl = e.ctrlKey || ctrlRef.current
        lensRef.current = { x, y, ctrl }
        if (ctrl) setLensTick((value) => value + 1)
        const src = getSourceSize(props.anchorRef.current)
        if (!src) return
        const p = displayToSrcNorm(x, y, rect.width, rect.height, src.w, src.h)
        setHoverPt(p)
      }}
      onPointerLeave={() => {
        lensRef.current = null
        setHoverPt(null)
        setLensTick((value) => value + 1)
      }}
      onPointerDown={(e) => {
        if (e.pointerType === 'mouse' && e.button !== 0) return
        const rect = (e.currentTarget as HTMLCanvasElement).getBoundingClientRect()
        const src = getSourceSize(props.anchorRef.current)
        if (!src) return
        const p = displayToSrcNorm(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height, src.w, src.h)
        if (!p) return
        if (props.mode === 'line') {
          if (!previewLine?.a) {
            setPreviewLine({ a: p })
          } else {
            const pairIndex = nextPairIndex(eventsConfig.lines)
            const newLine: CountingLine = {
              id: genId('line'),
              name: `L${pairIndex}`,
              pairIndex,
              a: previewLine.a,
              b: p,
            }
            setEventsConfig({ lines: [...eventsConfig.lines, newLine] })
            setPreviewLine(null)
          }
        } else {
          // zone / cue / integrity / guard 共用多边形草稿逻辑
          const draft = props.mode === 'cue' ? cueDraft : props.mode === 'integrity' ? integrityDraft : props.mode === 'guard' ? guardDraft : zoneDraft
          const setDraft = props.mode === 'cue' ? setCueDraft : props.mode === 'integrity' ? setIntegrityDraft : props.mode === 'guard' ? setGuardDraft : setZoneDraft
          if (draft.length >= 3) {
            const first = draft[0]
            const fc = fitContain(rect.width, rect.height, src.w, src.h)
            const fdx = fc.offX + first.x * src.w * fc.scale
            const fdy = fc.offY + first.y * src.h * fc.scale
            const cdx = e.clientX - rect.left
            const cdy = e.clientY - rect.top
            if ((fdx - cdx) ** 2 + (fdy - cdy) ** 2 <= 14 * 14) {
              commitDraft()
              return
            }
          }
          setDraft([...draft, p])
        }
      }}
      onDoubleClick={() => { commitDraft() }}
    />
  )
})
