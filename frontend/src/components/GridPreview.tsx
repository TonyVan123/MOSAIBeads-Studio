import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import { Focus, Minus, Plus } from 'lucide-react'
import type { GridGeometry } from '../types'

interface View {
  zoom: number
  centerX: number
  centerY: number
}

interface Size { width: number; height: number; dpr: number }
interface Point { x: number; y: number }

const FIT: View = { zoom: 1, centerX: 0.5, centerY: 0.5 }
const MAX_ZOOM = 8

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value))
}

function clampCenter(center: number, imageSize: number, available: number) {
  if (imageSize <= available) return 0.5
  const margin = available / (2 * imageSize)
  return clamp(center, margin, 1 - margin)
}

function renderPreview(canvas: HTMLCanvasElement, size: Size, image: HTMLImageElement,
  grid: GridGeometry | null, x: number, y: number, scale: number) {
  const context = canvas.getContext('2d')
  if (!context || !scale) return
  const { width, height, dpr } = size
  const imageWidth = image.naturalWidth * scale
  const imageHeight = image.naturalHeight * scale
  context.setTransform(dpr, 0, 0, dpr, 0, 0)
  context.clearRect(0, 0, width, height)
  context.drawImage(image, x, y, imageWidth, imageHeight)
  if (!grid) return

  context.save()
  context.beginPath()
  context.rect(x, y, imageWidth, imageHeight)
  context.clip()
  const x0 = x + grid.offset_x * scale
  const y0 = y + grid.offset_y * scale
  const dx = grid.pitch_x * scale
  const dy = grid.pitch_y * scale
  const x1 = x0 + dx * grid.cols
  const y1 = y0 + dy * grid.rows
  context.beginPath()
  for (let col = 0; col <= grid.cols; col++) {
    const line = x0 + col * dx
    context.moveTo(line, y0)
    context.lineTo(line, y1)
  }
  for (let row = 0; row <= grid.rows; row++) {
    const line = y0 + row * dy
    context.moveTo(x0, line)
    context.lineTo(x1, line)
  }
  context.strokeStyle = 'rgba(19, 25, 39, .55)'
  context.lineWidth = 1.5
  context.stroke()
  context.strokeStyle = 'rgba(123, 255, 206, .76)'
  context.lineWidth = 0.75
  context.stroke()
  context.strokeStyle = '#26d99b'
  context.lineWidth = 1.5
  context.strokeRect(x0, y0, x1 - x0, y1 - y0)
  context.restore()
}

export default function GridPreview({ image, grid }: { image: HTMLImageElement; grid: GridGeometry | null }) {
  const viewport = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const gesture = useRef<{ id: number; point: Point } | null>(null)
  const [size, setSize] = useState<Size>({ width: 0, height: 0, dpr: 1 })
  const [view, setView] = useState(FIT)
  const [dragging, setDragging] = useState(false)
  const { width, height, dpr } = size
  const { naturalWidth, naturalHeight } = image
  const padding = Math.min(12, width / 10, height / 10)
  const fit = Math.min(1, (width - 2 * padding) / naturalWidth, (height - 2 * padding) / naturalHeight)
  const scale = view.zoom * fit
  const imageWidth = naturalWidth * scale
  const imageHeight = naturalHeight * scale
  const x = width / 2 - clampCenter(view.centerX, imageWidth, width) * imageWidth
  const y = height / 2 - clampCenter(view.centerY, imageHeight, height) * imageHeight

  useLayoutEffect(() => {
    const target = viewport.current
    if (!target) return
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
    if (canvas.current) renderPreview(canvas.current, size, image, grid, x, y, scale)
  }, [size, image, grid, x, y, scale])

  useEffect(() => {
    const target = canvas.current
    if (!target || !fit) return
    const handleWheel = (event: WheelEvent) => {
      event.preventDefault()
      if (gesture.current) return
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? height : 1
      if (event.shiftKey || event.deltaY === 0) {
        setView((old) => pan(old, -event.deltaX * unit, -event.deltaY * unit))
        return
      }
      const rect = target.getBoundingClientRect()
      const anchor = { x: event.clientX - rect.left, y: event.clientY - rect.top }
      const factor = Math.exp(-clamp(event.deltaY * unit, -600, 600) * 0.0018)
      setView((old) => zoom(old, factor, anchor))
    }
    target.addEventListener('wheel', handleWheel, { passive: false })
    return () => target.removeEventListener('wheel', handleWheel)
  }, [fit, width, height, naturalWidth, naturalHeight])

  function pan(old: View, moveX: number, moveY: number): View {
    const fw = naturalWidth * fit * old.zoom
    const fh = naturalHeight * fit * old.zoom
    return {
      zoom: old.zoom,
      centerX: clampCenter(clampCenter(old.centerX, fw, width) - moveX / fw, fw, width),
      centerY: clampCenter(clampCenter(old.centerY, fh, height) - moveY / fh, fh, height),
    }
  }

  function zoom(old: View, factor: number, anchor: Point): View {
    const next = clamp(old.zoom * factor, 1, MAX_ZOOM)
    if (next === old.zoom) return old
    if (next === 1) return FIT
    const fw = naturalWidth * fit
    const fh = naturalHeight * fit
    const delta = 1 / old.zoom - 1 / next
    return {
      zoom: next,
      centerX: clampCenter(clampCenter(old.centerX, fw * old.zoom, width) + (anchor.x - width / 2) * delta / fw, fw * next, width),
      centerY: clampCenter(clampCenter(old.centerY, fh * old.zoom, height) + (anchor.y - height / 2) * delta / fh, fh * next, height),
    }
  }

  function startDrag(event: PointerEvent<HTMLCanvasElement>) {
    if (!fit || !event.isPrimary || gesture.current || (event.button !== 0 && event.button !== 1)) return
    event.preventDefault()
    gesture.current = { id: event.pointerId, point: { x: event.clientX, y: event.clientY } }
    event.currentTarget.setPointerCapture(event.pointerId)
    setDragging(true)
  }

  function drag(event: PointerEvent<HTMLCanvasElement>) {
    const current = gesture.current
    if (current?.id !== event.pointerId) return
    const point = { x: event.clientX, y: event.clientY }
    const dx = point.x - current.point.x
    const dy = point.y - current.point.y
    current.point = point
    if (fit) setView((old) => pan(old, dx, dy))
  }

  function endDrag(event: PointerEvent<HTMLCanvasElement>) {
    if (gesture.current?.id !== event.pointerId) return
    gesture.current = null
    setDragging(false)
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }

  const zoomBy = (factor: number) => setView((old) => zoom(old, factor, { x: width / 2, y: height / 2 }))

  return <>
    <div ref={viewport} className="grid-preview-viewport">
      <canvas ref={canvas} role="img" aria-label="原图与解析网格叠层"
        width={Math.round(width * dpr)} height={Math.round(height * dpr)}
        className={dragging ? 'panning' : 'pan-ready'}
        onAuxClick={(event) => event.preventDefault()}
        onPointerDown={startDrag} onPointerMove={drag} onPointerUp={endDrag} onPointerCancel={endDrag}
        onLostPointerCapture={endDrag} />
    </div>
    <div className="grid-preview-controls">
      <div role="group" aria-label="预览缩放">
        <button className="icon-button" type="button" title="缩小预览" aria-label="缩小预览"
          disabled={!fit || view.zoom === 1} onClick={() => zoomBy(1 / 1.25)}><Minus size={15} /></button>
        <span className="zoom-value mono">{Math.round(scale * 100)}%</span>
        <button className="icon-button" type="button" title="放大预览" aria-label="放大预览"
          disabled={!fit || view.zoom === MAX_ZOOM} onClick={() => zoomBy(1.25)}><Plus size={15} /></button>
        <button className="icon-button" type="button" title="适应窗口" aria-label="适应窗口" onClick={() => setView(FIT)}><Focus size={16} /></button>
      </div>
      <span>滚轮缩放 · 拖动平移 · Shift + 滚轮平移</span>
    </div>
  </>
}
