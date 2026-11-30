import { useEffect, useRef, useState } from 'react'
import { Crosshair, Grid2X2, ImagePlus, LoaderCircle, ScanLine } from 'lucide-react'
import { detectGrid, getGridSamples, parseGrid } from '../api'
import { useOriginalImage } from '../useOriginalImage'
import type { ConvertConfig, GridDetection, GridGeometry, GridMode, ImageSource, PaletteList, PatternData, Sample } from '../types'

interface Props {
  catalog: PaletteList | null
  config: ConvertConfig
  onImport: (pattern: PatternData, source: ImageSource, config: ConvertConfig, grid: GridGeometry, signal: AbortSignal) => Promise<void>
}

const geometryFields: { field: keyof GridGeometry; label: string; min?: number; step: number }[] = [
  { field: 'cols', label: '列数', min: 1, step: 1 },
  { field: 'rows', label: '行数', min: 1, step: 1 },
  { field: 'pitch_x', label: '横向格距 (px)', min: 1, step: 0.1 },
  { field: 'pitch_y', label: '纵向格距 (px)', min: 1, step: 0.1 },
  { field: 'offset_x', label: '横向偏移 (px)', step: 0.1 },
  { field: 'offset_y', label: '纵向偏移 (px)', step: 0.1 },
]

function validGeometry(grid: GridGeometry | null, width?: number, height?: number): grid is GridGeometry {
  if (!grid || !Object.values(grid).every(Number.isFinite)) return false
  return [
    [grid.cols, grid.pitch_x, grid.offset_x, width],
    [grid.rows, grid.pitch_y, grid.offset_y, height],
  ].every(([count, pitch, offset, limit]) => count !== undefined && pitch !== undefined && offset !== undefined &&
    Number.isInteger(count) && count >= 1 && count <= 256 && pitch >= 1 &&
    offset + pitch / 2 >= -0.01 && (limit === undefined || (pitch <= limit && offset + (count - 0.5) * pitch <= limit + 0.01)))
}

function seedGeometry(width: number, height: number): GridGeometry {
  const pitch = Math.max(1, Math.min(width, height) / 32)
  const cols = Math.min(256, Math.max(1, Math.round(width / pitch)))
  const rows = Math.min(256, Math.max(1, Math.round(height / pitch)))
  return {
    cols, rows, offset_x: 0, offset_y: 0,
    pitch_x: Math.round(width / cols * 1000) / 1000,
    pitch_y: Math.round(height / rows * 1000) / 1000,
  }
}

function GridOverlay({ image, grid }: { image: HTMLImageElement; grid: GridGeometry | null }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const scale = Math.min(1, 1600 / Math.max(image.naturalWidth, image.naturalHeight))
  const width = Math.max(1, Math.round(image.naturalWidth * scale))
  const height = Math.max(1, Math.round(image.naturalHeight * scale))

  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    context.clearRect(0, 0, width, height)
    context.drawImage(image, 0, 0, width, height)
    if (!validGeometry(grid)) return
    const sx = width / image.naturalWidth
    const sy = height / image.naturalHeight
    const x0 = grid.offset_x * sx
    const y0 = grid.offset_y * sy
    const x1 = x0 + grid.pitch_x * sx * grid.cols
    const y1 = y0 + grid.pitch_y * sy * grid.rows
    context.beginPath()
    for (let col = 0; col <= grid.cols; col++) {
      const x = x0 + col * grid.pitch_x * sx
      context.moveTo(x, y0)
      context.lineTo(x, y1)
    }
    for (let row = 0; row <= grid.rows; row++) {
      const y = y0 + row * grid.pitch_y * sy
      context.moveTo(x0, y)
      context.lineTo(x1, y)
    }
    context.strokeStyle = 'rgba(19, 25, 39, .55)'
    context.lineWidth = Math.max(1, width / 625)
    context.stroke()
    context.strokeStyle = 'rgba(123, 255, 206, .76)'
    context.lineWidth *= 0.48
    context.stroke()
    context.strokeStyle = '#26d99b'
    context.lineWidth = Math.max(2, width / 330)
    context.strokeRect(x0, y0, x1 - x0, y1 - y0)
  }, [image, grid, width, height])

  return <canvas ref={canvas} role="img" aria-label="原图与解析网格叠层" width={width} height={height} />
}

export default function GridWorkspace({ catalog, config, onImport }: Props) {
  const [source, setSource] = useState<ImageSource>()
  const [mode, setMode] = useState<GridMode>('flat')
  const [palette, setPalette] = useState(config.palette_id)
  const [samples, setSamples] = useState<Sample[]>([])
  const [detected, setDetected] = useState<GridDetection | null>(null)
  const [geometry, setGeometry] = useState<GridGeometry | null>(null)
  const [busy, setBusy] = useState<'detect' | 'parse' | null>(null)
  const [problem, setProblem] = useState('')
  const [showGrid, setShowGrid] = useState(true)
  const input = useRef<HTMLInputElement>(null)
  const request = useRef<AbortController | null>(null)
  const { image, unavailable } = useOriginalImage(source)
  const width = detected?.source_width ?? image?.naturalWidth
  const height = detected?.source_height ?? image?.naturalHeight
  const manual = geometry ?? detected?.grid ?? (width && height ? seedGeometry(width, height) : null)
  const ready = validGeometry(manual, width, height)

  useEffect(() => {
    const controller = new AbortController()
    void getGridSamples(controller.signal).then(setSamples).catch(() => {
      if (!controller.signal.aborted) setSamples([])
    })
    return () => { controller.abort(); request.current?.abort() }
  }, [])

  async function inspect(next: ImageSource, nextMode: GridMode) {
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    setDetected(null)
    setGeometry(null)
    setBusy('detect')
    setProblem('')
    try {
      const result = await detectGrid(next, nextMode, controller.signal)
      if (!controller.signal.aborted) setDetected(result)
    } catch (error) {
      if (!controller.signal.aborted) {
        const detail = error instanceof Error ? error.message : ''
        setProblem(detail.startsWith('No clear regular grid') ? '未检测到规则网格。可在右侧手动对齐。' : detail || '无法估测网格。')
      }
    } finally {
      if (!controller.signal.aborted) setBusy(null)
    }
  }

  function choose(next: ImageSource, nextMode = mode) {
    setSource(next)
    setMode(nextMode)
    void inspect(next, nextMode)
  }

  async function importPattern() {
    if (!source || !ready || busy) return
    const controller = new AbortController()
    request.current = controller
    setBusy('parse')
    setProblem('')
    const settings = {
      ...config, palette_id: palette, mard_kit_size: null, include_codes: null, exclude_codes: [],
      target_width: Math.min(128, Math.max(16, manual.cols)), target_height: null, image_type: 'auto',
    } as const satisfies ConvertConfig
    try {
      const pattern = await parseGrid(source, mode, manual, settings, controller.signal)
      if (!controller.signal.aborted) await onImport(pattern, source, settings, manual, controller.signal)
    } catch (error) {
      if (!controller.signal.aborted) setProblem(error instanceof Error ? error.message : '无法导入图纸。')
    } finally {
      if (!controller.signal.aborted) setBusy(null)
    }
  }

  return <div className="grid-workspace">
    <aside className="sidebar grid-source" aria-label="解析设置">
      <div className="sidebar-heading"><ScanLine size={17} /><h2>解析设置</h2></div>
      <div className="sidebar-scroll control-scroll">
        <section className="panel-section">
          <h3>源图像</h3>
          <input ref={input} type="file" className="visually-hidden" tabIndex={-1} accept="image/*" aria-label="上传拼豆风格图"
            onChange={(event) => {
              const file = event.currentTarget.files?.[0]
              if (file) choose({ file })
              event.currentTarget.value = ''
            }} />
          <button className="upload-zone" type="button" onClick={() => input.current?.click()}
            onDragOver={(event) => event.preventDefault()} onDrop={(event) => {
              event.preventDefault()
              const file = event.dataTransfer.files[0]
              if (file) choose({ file })
            }}>
            <ImagePlus size={22} /><strong>上传或拖入拼豆风格图</strong>
            <span>{source && ('file' in source ? source.file.name : source.sample.label)}</span>
          </button>
          {samples.length > 0 && <div className="sample-picker"><div className="sub-label">试用示例</div>
            <div className="sample-pills">{samples.map((sample) => <button type="button" key={sample.filename}
              aria-pressed={!!source && 'sample' in source && source.sample === sample}
              onClick={() => choose({ sample }, sample.parser_mode)}>{sample.label}</button>)}</div>
          </div>}
        </section>
        <section className="panel-section fields">
          <label>图像模式
            <select value={mode} disabled={busy === 'parse'} onChange={(event) => {
              const next = event.currentTarget.value as GridMode
              setMode(next)
              if (source) void inspect(source, next)
            }}>
              <option value="flat">扁平像素格</option><option value="beads">拟真立体珠粒</option>
            </select>
          </label>
          <label>目标色板
            <select value={palette} disabled={busy === 'parse'} onChange={(event) => setPalette(event.currentTarget.value)}>
              {catalog ? catalog.palettes.map((item) => <option key={item.id} value={item.id}>{item.brand} · {item.product}</option>)
                : <option value={palette}>{palette}</option>}
            </select>
          </label>
          <button type="button" className="button" disabled={!source || !!busy} onClick={() => { if (source) void inspect(source, mode) }}>
            <Crosshair size={15} />重新估测网格
          </button>
        </section>
      </div>
    </aside>
    <section className="workbench grid-image" aria-label="解析网格预览">
      <div className="workbench-heading"><div className="workbench-title"><Grid2X2 size={17} /><h2>网格预览</h2></div>
        <label className="check-field"><input type="checkbox" checked={showGrid} onChange={(event) => setShowGrid(event.currentTarget.checked)} />叠加网格</label>
      </div>
      {problem && <p role="alert" className="notice">{problem}</p>}
      {busy === 'detect' && <p role="status" className="stage3-status"><LoaderCircle size={15} className="spin" /> 正在估测网格…</p>}
      <div className="grid-preview-stage">
        {image ? <GridOverlay image={image} grid={showGrid ? manual : null} />
          : <p>{unavailable ? '浏览器无法预览此图像格式' : source ? '正在加载原图…' : '从左侧上传图片或选择样图。'}</p>}
      </div>
    </section>
    <aside className="sidebar grid-adjust" aria-label="网格微调">
      <div className="sidebar-heading"><Crosshair size={17} /><h2>网格微调</h2></div>
      <div className="sidebar-scroll control-scroll">
        <div className="panel-section fields">
          {detected && <p className="stage3-status">自动估测 {detected.grid.cols} 列 × {detected.grid.rows} 行 · 规则度 {Math.round(detected.confidence * 100)}%</p>}
          {geometryFields.map(({ field, label, min, step }) => <label key={field}>{label}
            <input type="number" value={manual && Number.isFinite(manual[field]) ? manual[field] : ''} min={min} step={step}
              max={step === 1 ? 256 : undefined} disabled={!manual || !!busy} onChange={(event) => {
                if (manual) setGeometry({ ...manual, [field]: event.currentTarget.valueAsNumber })
              }} />
          </label>)}
          {manual && !ready && <p className="stage3-status">请检查行列数、格距与偏移，确保每格中心都在源图内。</p>}
          <button type="button" className="button" disabled={!geometry || !!busy} onClick={() => setGeometry(null)}>重置微调</button>
        </div>
      </div>
      <div className="generate-footer">
        <button className="button primary generate-button" disabled={!source || !ready || !!busy} type="button"
          onClick={() => void importPattern()}>
          {busy === 'parse' ? <LoaderCircle size={16} className="spin" /> : <Grid2X2 size={16} />}
          {busy === 'parse' ? '正在匹配色号…' : '解析并载入编辑器'}
        </button>
      </div>
    </aside>
  </div>
}
