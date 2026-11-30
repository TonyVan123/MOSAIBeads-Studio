import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import { Focus, Grid2X2, Image, Minus, Plus, ScanLine, SquareDashed } from 'lucide-react'
import { contrastInk, strokeCells } from '../editorUtils'
import type { BeadCode, BeadColor, BeadGrid, Cell, EditorTool } from '../types'

const BASE_CELL = 24
const MAX_CELL = 120

interface Point { x: number; y: number }
interface Size { width: number; height: number; dpr: number }
interface View extends Point { cell: number }
interface Hover { point: Point; cell: Cell }
type Gesture =
  | { id: number; kind: 'pan'; origin: Point; view: View }
  | { id: number; kind: 'stroke'; last: Cell | null; code: BeadCode }

export interface CanvasOptions {
  grid: boolean
  codes: boolean
  divider: 0 | 10 | 29
}

interface Props {
  grid: BeadGrid
  colors: ReadonlyMap<string, BeadColor>
  tool: EditorTool
  spaceDown: boolean
  brush: string | null
  highlighted: string | null
  options: CanvasOptions
  source: HTMLImageElement | null
  split: boolean
  opacity: number
  onHover: (col: number | null, row: number | null, code: BeadCode, name: string | null) => void
  onPick: (code: string) => void
  onFill: (cell: Cell, code: string) => void
  onReplace: (target: BeadCode, code: string) => void
  onStrokeStart: () => void
  onStroke: (cells: Cell[], code: BeadCode) => void
  onStrokeEnd: () => void
}

function fitView(size: Size, cols: number, rows: number): View {
  const padding = Math.min(32, size.width / 12, size.height / 12)
  const cell = Math.max(0.001, Math.min(40, (size.width - 2 * padding) / cols, (size.height - 2 * padding) / rows))
  return { cell, x: (size.width - cols * cell) / 2, y: (size.height - rows * cell) / 2 }
}

function renderBoard(canvas: HTMLCanvasElement, size: Size, view: View, props: Props, hover: Cell | undefined) {
  const { grid, colors, highlighted, options, source, opacity } = props
  const { x, y, cell } = view
  const { width, height, dpr } = size
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, width, height)
  const cols = grid[0].length
  const rows = grid.length
  const startCol = Math.max(0, Math.floor(-x / cell))
  const endCol = Math.min(cols, Math.ceil((width - x) / cell))
  const startRow = Math.max(0, Math.floor(-y / cell))
  const endRow = Math.min(rows, Math.ceil((height - y) / cell))
  const boardW = cols * cell
  const boardH = rows * cell
  const snap = (value: number) => Math.round(value * dpr) / dpr
  const sharp = (value: number, weight: number) => (Math.round(value * dpr) + (weight % 2) / 2) / dpr
  const cells = (draw: (code: BeadCode, color: BeadColor | undefined, left: number, top: number, w: number, h: number, col: number, row: number) => void) => {
    for (let row = startRow; row < endRow; row++) {
      const top = snap(y + row * cell)
      const h = snap(y + (row + 1) * cell) - top
      for (let col = startCol; col < endCol; col++) {
        const left = snap(x + col * cell)
        const w = snap(x + (col + 1) * cell) - left
        const code = grid[row][col]
        draw(code, code === null ? undefined : colors.get(code), left, top, w, h, col, row)
      }
    }
  }

  ctx.fillStyle = '#f8fafc'
  ctx.fillRect(x, y, boardW, boardH)
  cells((code, color, left, top, w, h, col, row) => {
    if (code === null && (col + row) % 2 === 0) return
    ctx.fillStyle = color?.hex ?? (code === null ? '#dce3eb' : '#94a3b8')
    ctx.fillRect(left, top, w, h)
  })

  if (source && opacity > 0) {
    ctx.globalAlpha = opacity / 100
    ctx.drawImage(source, x, y, boardW, boardH)
    ctx.globalAlpha = 1
  }

  if (highlighted !== null) {
    ctx.fillStyle = 'rgba(11, 18, 32, 0.78)'
    cells((code, _color, left, top, w, h) => {
      if (code !== highlighted) ctx.fillRect(left, top, w, h)
    })
  }

  const drawLines = (interval: number, ink: string, weight: number) => {
    ctx.beginPath()
    for (let col = Math.max(interval, Math.ceil(startCol / interval) * interval); col <= endCol && col < cols; col += interval) {
      const p = sharp(x + col * cell, weight)
      ctx.moveTo(p, Math.max(0, y))
      ctx.lineTo(p, Math.min(height, y + boardH))
    }
    for (let row = Math.max(interval, Math.ceil(startRow / interval) * interval); row <= endRow && row < rows; row += interval) {
      const p = sharp(y + row * cell, weight)
      ctx.moveTo(Math.max(0, x), p)
      ctx.lineTo(Math.min(width, x + boardW), p)
    }
    ctx.lineWidth = weight / dpr
    ctx.strokeStyle = ink
    ctx.stroke()
  }

  if (options.grid && cell >= 4) drawLines(1, 'rgba(30, 41, 59, 0.28)', 1)
  if (options.divider && cell * options.divider >= 5) {
    drawLines(options.divider, options.divider === 29 ? 'rgba(245, 158, 11, .9)' : 'rgba(19, 28, 46, .75)', Math.max(1, Math.round(1.5 * dpr)))
  }

  if (options.codes && cell >= 18) {
    ctx.font = `600 ${Math.min(20, Math.max(8, cell * 0.31))}px ui-monospace, Consolas, monospace`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    cells((code, color, left, top, w, h) => {
      if (code === null) return
      ctx.globalAlpha = highlighted !== null && code !== highlighted ? 0.22 : 1
      ctx.fillStyle = color ? contrastInk(color.rgb) : '#000000'
      ctx.fillText(code, left + w / 2, top + h / 2, Math.max(1, w - 3))
    })
    ctx.globalAlpha = 1
  }

  if (highlighted !== null) {
    ctx.lineWidth = Math.min(2, cell / 3)
    ctx.strokeStyle = '#facc15'
    const inset = ctx.lineWidth / 2
    cells((code, _color, left, top, w, h) => {
      if (code === highlighted && w > 2 * inset && h > 2 * inset) ctx.strokeRect(left + inset, top + inset, w - 2 * inset, h - 2 * inset)
    })
  }

  ctx.lineWidth = 1 / dpr
  ctx.strokeStyle = '#94a3b8'
  ctx.strokeRect(x, y, boardW, boardH)
  if (hover && cell >= 4) {
    ctx.strokeStyle = '#0b1220'
    ctx.lineWidth = 3
    ctx.strokeRect(x + hover.col * cell, y + hover.row * cell, cell, cell)
    ctx.strokeStyle = '#38bdf8'
    ctx.lineWidth = 1.5
    ctx.strokeRect(x + hover.col * cell, y + hover.row * cell, cell, cell)
  }
}

export default function BeadCanvas(props: Props) {
  const { grid, colors, source, split, tool, spaceDown, brush, onHover, onPick, onFill, onReplace, onStrokeStart, onStroke, onStrokeEnd } = props
  const canvas = useRef<HTMLCanvasElement>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const gesture = useRef<Gesture | null>(null)
  const lastPoint = useRef<Point | null>(null)
  const [size, setSize] = useState<Size>({ width: 0, height: 0, dpr: 1 })
  const [manualView, setManualView] = useState<View | null>(null)
  const [hover, setHover] = useState<Hover | null>(null)
  const [dragKind, setDragKind] = useState<Gesture['kind'] | null>(null)
  const cols = grid[0].length
  const rows = grid.length
  const fitted = fitView(size, cols, rows)
  const view = manualView ?? fitted

  function cellAt(point: Point, position: View): Cell | null {
    const col = Math.floor((point.x - position.x) / position.cell)
    const row = Math.floor((point.y - position.y) / position.cell)
    return col >= 0 && col < cols && row >= 0 && row < rows ? { col, row } : null
  }

  // The same pointer location maps to a different cell after panning or zooming.
  const hoverCell = hover && cellAt(hover.point, view)
  const hoverCode = hoverCell ? grid[hoverCell.row][hoverCell.col] : null
  const hoverColor = hoverCode === null ? undefined : colors.get(hoverCode)
  const hoverCol = hoverCell?.col ?? null
  const hoverRow = hoverCell?.row ?? null
  const hoverName = hoverColor?.name ?? null
  useEffect(() => { onHover(hoverCol, hoverRow, hoverCode, hoverName) }, [onHover, hoverCol, hoverRow, hoverCode, hoverName])

  useLayoutEffect(() => {
    const target = viewport.current!
    const measure = () => {
      const { width, height } = target.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      setSize((old) => old.width === width && old.height === height && old.dpr === dpr ? old : { width, height, dpr })
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(target)
    window.addEventListener('resize', measure)
    return () => { observer.disconnect(); window.removeEventListener('resize', measure) }
  }, [])

  useLayoutEffect(() => {
    if (canvas.current && size.width && size.height) renderBoard(canvas.current, size, view, props, dragKind === 'pan' ? undefined : hoverCell ?? undefined)
  })

  useEffect(() => {
    const target = canvas.current!
    const handleWheel = (event: WheelEvent) => {
      event.preventDefault()
      if (gesture.current) return
      const rect = target.getBoundingClientRect()
      const anchor = { x: event.clientX - rect.left, y: event.clientY - rect.top }
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1)
      const factor = Math.exp(-Math.max(-600, Math.min(delta, 600)) * 0.0018)
      lastPoint.current = anchor
      setHover((previous) => previous && { ...previous, point: anchor })
      setManualView((previous) => zoomView(previous ?? fitted, factor, anchor, fitted.cell))
    }
    target.addEventListener('wheel', handleWheel, { passive: false })
    return () => target.removeEventListener('wheel', handleWheel)
  }, [fitted.cell, fitted.x, fitted.y])

  function updateHover(point: Point) {
    lastPoint.current = point
    const cell = cellAt(point, view)
    setHover(cell ? { point, cell } : null)
    return cell
  }

  function pointerPosition(event: PointerEvent<HTMLCanvasElement>): Point {
    const rect = event.currentTarget.getBoundingClientRect()
    return { x: event.clientX - rect.left, y: event.clientY - rect.top }
  }

  function startPointer(event: PointerEvent<HTMLCanvasElement>) {
    if (gesture.current || !event.isPrimary || (event.button !== 0 && event.button !== 1)) return
    event.preventDefault()
    event.currentTarget.focus({ preventScroll: true })
    const point = pointerPosition(event)
    const cell = updateHover(point)
    if (event.button === 1 || spaceDown || tool === 'pan') {
      gesture.current = { id: event.pointerId, kind: 'pan', origin: point, view }
      setDragKind('pan')
      setHover(null)
    } else if (cell) {
      const code = grid[cell.row][cell.col]
      if (tool === 'eyedropper' && code !== null) onPick(code)
      if (tool === 'fill' && brush !== null) onFill(cell, brush)
      if (tool === 'replace' && brush !== null) onReplace(code, brush)
      if (tool === 'eraser' || (tool === 'brush' && brush !== null)) {
        const strokeCode = tool === 'eraser' ? null : brush
        gesture.current = { id: event.pointerId, kind: 'stroke', last: cell, code: strokeCode }
        setDragKind('stroke')
        onStrokeStart()
        onStroke([cell], strokeCode)
      }
    }
    if (gesture.current) event.currentTarget.setPointerCapture(event.pointerId)
  }

  function movePointer(event: PointerEvent<HTMLCanvasElement>) {
    if (!event.isPrimary) return
    const point = pointerPosition(event)
    const current = gesture.current
    if (current?.id === event.pointerId && current.kind === 'pan') {
      setManualView({ cell: current.view.cell, x: current.view.x + point.x - current.origin.x, y: current.view.y + point.y - current.origin.y })
      return
    }
    const cell = updateHover(point)
    if (current?.id !== event.pointerId || current.kind !== 'stroke') return
    if (cell && (cell.col !== current.last?.col || cell.row !== current.last?.row)) onStroke(strokeCells(current.last ?? cell, cell), current.code)
    current.last = cell
  }

  function endPointer(event: PointerEvent<HTMLCanvasElement>) {
    const current = gesture.current
    if (current?.id !== event.pointerId) return
    gesture.current = null
    setDragKind(null)
    if (current.kind === 'stroke') onStrokeEnd()
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
    if (event.type === 'pointerup' && event.pointerType !== 'touch') updateHover(pointerPosition(event))
    else setHover(null)
  }

  function zoomBy(factor: number) {
    setManualView((old) => zoomView(old ?? fitted, factor, { x: size.width / 2, y: size.height / 2 }, fitted.cell))
  }

  return <div className={`comparison${split ? ' split' : ''}`}>
    {split && <figure className="original-pane">
      <figcaption><Image size={14} /> 原图</figcaption>
      {source && <img src={source.src} alt="生成当前图纸的原图" />}
    </figure>}
    <div ref={viewport} className="board-viewport">
      <canvas ref={canvas} width={Math.round(size.width * size.dpr)} height={Math.round(size.height * size.dpr)}
        className={dragKind === 'pan' ? 'panning' : tool === 'pan' || spaceDown ? 'pan-ready' : 'editing'}
        tabIndex={0} aria-label="拼豆图纸编辑画布"
        onAuxClick={(event) => event.preventDefault()}
        onPointerDown={startPointer} onPointerMove={movePointer} onPointerUp={endPointer}
        onPointerCancel={endPointer} onLostPointerCapture={endPointer}
        onPointerLeave={() => { lastPoint.current = null; setHover(null) }} />
      {split && <span className="pane-label"><Grid2X2 size={14} /> 图纸</span>}
      {hover && hoverCell && !dragKind && <div role="tooltip" className="canvas-tooltip" style={{
        left: Math.min(hover.point.x + 14, Math.max(4, size.width - 176)),
        top: hover.point.y + 54 < size.height ? hover.point.y + 16 : Math.max(4, hover.point.y - 46),
      }}>
        <span className="mono">({hoverCell.col + 1}, {hoverCell.row + 1})</span>
        <strong>{hoverCode ?? '空格'}</strong>{hoverName && <span>{hoverName}</span>}
      </div>}
      <div className="zoom-dock" role="group" aria-label="画布缩放">
        <button className="icon-button" type="button" title="缩小" aria-label="缩小" onClick={() => zoomBy(1 / 1.25)}><Minus size={15} /></button>
        <span className="zoom-value mono">{view.cell >= 2.4 ? Math.round(100 * view.cell / BASE_CELL) : (100 * view.cell / BASE_CELL).toFixed(1)}%</span>
        <button className="icon-button" type="button" title="放大" aria-label="放大" onClick={() => zoomBy(1.25)}><Plus size={15} /></button>
        <span className="dock-separator" />
        <button className="icon-button" type="button" title="适应画布" aria-label="适应画布" onClick={() => setManualView(null)}><Focus size={16} /></button>
      </div>
      <div className="board-label mono"><SquareDashed size={14} /> {cols} × {rows}</div>
    </div>
  </div>
}

function zoomView(view: View, factor: number, anchor: Point, fit: number): View {
  const cell = Math.max(Math.min(2, fit / 2), Math.min(MAX_CELL, view.cell * factor))
  const ratio = cell / view.cell
  return { cell, x: anchor.x - (anchor.x - view.x) * ratio, y: anchor.y - (anchor.y - view.y) * ratio }
}

export function EmptyCanvas({ busy }: { busy: boolean }) {
  return <div className="board-viewport empty-board">
    <div className="empty-state">
      <div className="empty-symbol"><ScanLine size={35} strokeWidth={1.4} /></div>
      <h2>{busy ? '正在生成图纸' : '开始制作拼豆图纸'}</h2>
      <p>{busy ? '正在将源图像映射为拼豆色号。' : '上传一张图片，或从左侧选择示例。'}</p>
    </div>
  </div>
}
