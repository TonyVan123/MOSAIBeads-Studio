import { useCallback, useDeferredValue, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { Download, Eraser, FileSpreadsheet, FlaskConical, Grid2X2, Hand, Image, Layers, LoaderCircle, MousePointer2, PaintBucket, Pencil, Pipette, Redo2, Repeat2, ScanLine, Undo2, X } from 'lucide-react'
import { convertImage, downloadBlob, exportPreview, getHealth, getPalette, getPalettes, getSamples, tuneImage } from './api'
import BeadCanvas, { EmptyCanvas } from './components/BeadCanvas'
import type { CanvasOptions } from './components/BeadCanvas'
import ControlSidebar from './components/ControlSidebar'
import GridWorkspace from './components/GridWorkspace'
import PaletteSidebar from './components/PaletteSidebar'
import TransferWorkspace from './components/TransferWorkspace'
import TunePanel, { scoringLabel } from './components/TunePanel'
import type { TuningRun } from './components/TunePanel'
import { countBeads, floodFill, paintCells, replaceColor } from './editorUtils'
import { measureCraft, measureImage, readReference } from './liveMetrics'
import { useOriginalImage } from './useOriginalImage'
import type { BeadCode, BeadGrid, Cell, ConvertConfig, EditorTool, GridGeometry, Health, HoveredBead, ImageSource, ImportedPattern, Palette, PaletteList, PatternData, Sample, TuningCandidate, VisionEngine, VisionStatus } from './types'

const DEFAULT_CONFIG: ConvertConfig = {
  palette_id: 'mard-221', mard_kit_size: null, target_width: 48, max_colors: 28, image_type: 'auto',
  bg_mode: 'keep', bg_tolerance: 24, saturation: 1, contrast: 1, gamma: 1,
}
const TOOLS = [
  { id: 'brush', label: '画笔', key: 'B', icon: Pencil },
  { id: 'eraser', label: '橡皮擦', key: 'E', icon: Eraser },
  { id: 'eyedropper', label: '吸管', key: 'I', icon: Pipette },
  { id: 'fill', label: '区域填充', key: 'G', icon: PaintBucket },
  { id: 'replace', label: '全图替换', key: 'R', icon: Repeat2 },
  { id: 'pan', label: '平移', key: 'H', icon: Hand },
] as const

interface Document {
  id: number
  pattern: PatternData | ImportedPattern
  palette: Palette
  source: ImageSource | null
  config: ConvertConfig
  crop?: GridGeometry
  scoring?: VisionStatus
}

type Workspace = 'edit' | 'tune' | 'parse' | 'files'

interface History {
  grid: BeadGrid | null
  past: BeadGrid[]
  future: BeadGrid[]
  stroke: 'idle' | 'started' | 'changed'
}
type HistoryAction =
  | { type: 'load'; grid: BeadGrid }
  | { type: 'paint'; cells: Cell[]; code: BeadCode }
  | { type: 'fill'; cell: Cell; code: string }
  | { type: 'replace'; target: BeadCode; code: string }
  | { type: 'undo' | 'redo' | 'start' | 'end' }

const EMPTY_HISTORY: History = { grid: null, past: [], future: [], stroke: 'idle' }
const HISTORY_LIMIT = 100

function editHistory(state: History, action: HistoryAction): History {
  if (action.type === 'load') return { ...EMPTY_HISTORY, grid: action.grid }
  if (action.type === 'start') return { ...state, stroke: 'started' }
  if (action.type === 'end') return { ...state, stroke: 'idle' }
  const { grid, past, future, stroke } = state
  if (!grid || (stroke !== 'idle' && action.type !== 'paint')) return state
  if (action.type === 'undo') {
    return past.length ? { ...state, grid: past[past.length - 1], past: past.slice(0, -1), future: [grid, ...future] } : state
  }
  if (action.type === 'redo') {
    return future.length ? { ...state, grid: future[0], past: [...past, grid], future: future.slice(1) } : state
  }

  let next = grid
  if (action.type === 'paint') next = paintCells(grid, action.cells, action.code)
  if (action.type === 'fill') next = floodFill(grid, action.cell, action.code)
  if (action.type === 'replace') next = replaceColor(grid, action.target, action.code)
  if (next === grid) return state
  if (action.type === 'paint' && stroke === 'changed') return { ...state, grid: next }
  return { grid: next, past: [...past.slice(1 - HISTORY_LIMIT), grid], future: [], stroke: stroke === 'started' ? 'changed' : 'idle' }
}

function message(error: unknown) {
  if (error instanceof TypeError) return '无法连接后端服务，请确认服务已启动。'
  return error instanceof Error ? error.message : '请求失败，请重试。'
}

export default function App() {
  const [workspace, setWorkspace] = useState<Workspace>('edit')
  const [config, setConfig] = useState(DEFAULT_CONFIG)
  const [catalog, setCatalog] = useState<PaletteList | null>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const [samples, setSamples] = useState<Sample[]>([])
  const [idlePalette, setIdlePalette] = useState<Palette | null>(null)
  const [source, setSource] = useState<ImageSource | null>(null)
  const [document, setDocument] = useState<Document | null>(null)
  const [history, dispatch] = useReducer(editHistory, EMPTY_HISTORY)
  const [busy, setBusy] = useState(false)
  const [tuningBusy, setTuningBusy] = useState(false)
  const [applying, setApplying] = useState(false)
  const [locks, setLocks] = useState<(keyof ConvertConfig)[]>([])
  const [engine, setEngine] = useState<VisionEngine>('math')
  const [run, setRun] = useState<TuningRun | null>(null)
  const [exporting, setExporting] = useState(false)
  const [problem, setProblem] = useState('')
  const [offline, setOffline] = useState(false)
  const [startupAttempt, setStartupAttempt] = useState(0)
  const [tool, setTool] = useState<EditorTool>('brush')
  const [brush, setBrush] = useState<string | null>(null)
  const [highlighted, setHighlighted] = useState<string | null>(null)
  const [hovered, setHovered] = useState<HoveredBead | null>(null)
  const [spaceDown, setSpaceDown] = useState(false)
  const [canvasOptions, setCanvasOptions] = useState<CanvasOptions>({ grid: true, codes: true, divider: 10 })
  const [split, setSplit] = useState(false)
  const [opacity, setOpacity] = useState(0)
  const convertRequest = useRef<AbortController | null>(null)
  const tuneRequest = useRef<AbortController | null>(null)
  const nextDocument = useRef(0)

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    const reportStartupFailure = (error: unknown) => {
      if (signal.aborted) return
      setOffline(true)
      setProblem(message(error))
    }
    void getHealth(signal).then(setHealth).catch(reportStartupFailure)
    void getPalettes(signal).then(setCatalog).catch(reportStartupFailure)
    void getSamples(signal).then(setSamples).catch(reportStartupFailure)
    return () => controller.abort()
  }, [startupAttempt])

  useEffect(() => {
    if (!catalog || document) return
    const controller = new AbortController()
    void getPalette(config.palette_id, null, controller.signal).then(setIdlePalette).catch((error) => {
      if (!controller.signal.aborted) setProblem(message(error))
    })
    return () => controller.abort()
  }, [catalog, config.palette_id, document, startupAttempt])

  useEffect(() => () => { convertRequest.current?.abort(); tuneRequest.current?.abort() }, [])

  useEffect(() => {
    function handleKey(event: KeyboardEvent) {
      if (workspace !== 'edit') return
      if (event.target instanceof Element && event.target.closest('input, select, textarea, [contenteditable]:not([contenteditable="false"])')) return
      if (event.code === 'Space') {
        if (event.target instanceof Element && event.target.closest('button, summary, a')) return
        event.preventDefault()
        setSpaceDown(true)
        return
      }
      const key = event.key.toLowerCase()
      if (event.ctrlKey || event.metaKey) {
        if (key === 'z' || key === 'y') {
          event.preventDefault()
          dispatch({ type: key === 'y' || event.shiftKey ? 'redo' : 'undo' })
        }
      } else if (!event.altKey) {
        const shortcut = TOOLS.find((item) => item.key.toLowerCase() === key)
        if (shortcut) { event.preventDefault(); setTool(shortcut.id) }
        if (event.key === 'Escape') setHighlighted(null)
      }
    }
    const releaseSpace = (event: KeyboardEvent) => { if (event.code === 'Space') setSpaceDown(false) }
    const blur = () => setSpaceDown(false)
    window.addEventListener('keydown', handleKey)
    window.addEventListener('keyup', releaseSpace)
    window.addEventListener('blur', blur)
    return () => {
      window.removeEventListener('keydown', handleKey)
      window.removeEventListener('keyup', releaseSpace)
      window.removeEventListener('blur', blur)
    }
  }, [workspace])

  const palette = document?.palette ?? (idlePalette?.id === config.palette_id ? idlePalette : null)
  const colors = useMemo(() => new Map(palette?.colors.map((color) => [color.code, color])), [palette])
  const active = (brush ? colors.get(brush) : undefined) ?? palette?.colors[0]
  const grid = history.grid
  const stats = useMemo(() => grid ? countBeads(grid, colors) : null, [grid, colors])
  const { image, unavailable } = useOriginalImage(document?.source ?? undefined, document?.crop)
  const reference = useMemo(() => image && document ? readReference(image, document.config.bg_color) : null, [image, document])
  const deferredGrid = useDeferredValue(grid)
  const deferredStats = useDeferredValue(stats)
  const metricInput = useMemo(() => grid && stats ? { grid, stats } : null, [grid, stats])
  // Keep the grid and its counts together when React defers evaluation during a stroke.
  const metricSnapshot = useDeferredValue(metricInput)
  const metrics = useMemo(() => {
    if (!document || !metricSnapshot || metricSnapshot.grid.length !== document.pattern.height || metricSnapshot.grid[0]?.length !== document.pattern.width) return null
    if (metricSnapshot.grid === document.pattern.grid_codes && document.pattern.metrics) return document.pattern.metrics
    const { grid, stats } = metricSnapshot
    const craft = measureCraft(grid, stats)
    return { ...craft, ...(reference ? measureImage(grid, colors, reference, craft.craftability_score) : null) }
  }, [document, metricSnapshot, reference, colors])
  const manuallyEdited = !!document && grid !== document.pattern.grid_codes
  const evaluated = deferredGrid === grid && deferredStats === stats && metricSnapshot === metricInput
  const pendingSettings = !!document && (document.config !== config || document.source !== source)
  const staleTuning = !!run && (run.source !== source || run.config !== config || run.locks !== locks || run.engine !== engine)

  const updateHover = useCallback((col: number | null, row: number | null, code: BeadCode, name: string | null) => {
    setHovered(col === null || row === null ? null : { col, row, code, name })
  }, [])

  async function installPattern(pattern: PatternData | ImportedPattern, input: ImageSource | null, options: ConvertConfig, signal: AbortSignal,
    crop?: GridGeometry, scoring?: VisionStatus) {
    const currentPalette = palette?.id === pattern.palette_id ? palette : await getPalette(pattern.palette_id, null, signal)
    if (signal.aborted) return
    setDocument({ id: ++nextDocument.current, pattern, palette: currentPalette, source: input, config: options, crop, scoring })
    dispatch({ type: 'load', grid: pattern.grid_codes })
    setBrush((old) => old && currentPalette.colors.some((color) => color.code === old) && palette?.id === currentPalette.id
      ? old : pattern.used_colors[0]?.code ?? null)
    setHovered(null)
    setHighlighted(null)
  }

  async function generate(input: ImageSource, options: ConvertConfig) {
    convertRequest.current?.abort()
    const controller = new AbortController()
    convertRequest.current = controller
    const { signal } = controller
    setBusy(true)
    setProblem('')
    try {
      const pattern = await convertImage(input, options, signal)
      await installPattern(pattern, input, options, signal, undefined, pattern.metadata.scoring as VisionStatus | undefined)
    } catch (error) {
      if (!signal.aborted) setProblem(message(error))
    } finally {
      if (!signal.aborted) setBusy(false)
    }
  }

  function selectFile(file: File) {
    const input = { file }
    setSource(input)
    if (workspace === 'edit') void generate(input, config)
  }

  function selectSample(sample: Sample) {
    const input = { sample }
    const options = { ...config, image_type: sample.recommended_type }
    setSource(input)
    setConfig(options)
    if (workspace === 'edit') void generate(input, options)
  }

  async function searchSettings() {
    if (!source || tuningBusy) return
    const controller = new AbortController()
    tuneRequest.current = controller
    setTuningBusy(true)
    setProblem('')
    try {
      const result = await tuneImage(source, config, locks, engine, controller.signal)
      if (!controller.signal.aborted) setRun({ source, config, locks, engine, result })
    } catch (error) {
      if (!controller.signal.aborted) setProblem(message(error))
    } finally {
      if (!controller.signal.aborted) setTuningBusy(false)
    }
  }

  async function loadCandidate(candidate: TuningCandidate) {
    if (!run) return
    convertRequest.current?.abort()
    const controller = new AbortController()
    convertRequest.current = controller
    setApplying(true)
    setBusy(false)
    setProblem('')
    try {
      await installPattern(candidate.pattern, run.source, candidate.config, controller.signal, undefined, run.result.scoring)
      if (!controller.signal.aborted) {
        setConfig(candidate.config)
        setSource(run.source)
        setWorkspace('edit')
      }
    } catch (error) {
      if (!controller.signal.aborted) setProblem(message(error))
    } finally {
      setApplying(false)
    }
  }

  async function importGrid(pattern: PatternData, input: ImageSource, options: ConvertConfig, crop: GridGeometry, signal: AbortSignal) {
    convertRequest.current?.abort()
    setBusy(false)
    await installPattern(pattern, input, options, signal, crop)
    if (!signal.aborted) {
      setConfig(options)
      setSource(input)
      setProblem('')
      setWorkspace('edit')
    }
  }

  async function importExcel(pattern: ImportedPattern, signal: AbortSignal) {
    convertRequest.current?.abort()
    setBusy(false)
    const options = {
      ...config, palette_id: pattern.palette_id, mard_kit_size: null, include_codes: null, exclude_codes: [],
      target_width: Math.min(128, Math.max(16, pattern.width)), target_height: null,
    }
    await installPattern(pattern, null, options, signal)
    if (!signal.aborted) {
      setConfig(options)
      setSource(null)
      setSplit(false)
      setOpacity(0)
      setProblem('')
      setWorkspace('edit')
    }
  }

  async function downloadPng() {
    if (!document || !grid || exporting) return
    const { width, height, palette_id } = document.pattern
    setExporting(true)
    setProblem('')
    try {
      const blob = await exportPreview({ width, height, palette_id, grid_codes: grid,
        cell_size: Math.max(1, Math.min(24, Math.floor(8192 / Math.max(width, height)))),
        draw_grid: canvasOptions.grid, draw_codes: canvasOptions.codes, bg_rgb: [248, 250, 252] })
      downloadBlob(blob, `mosaibeads-${width}x${height}.png`)
    } catch (error) {
      setProblem(message(error))
    } finally {
      setExporting(false)
    }
  }

  return <div className="studio">
    <header className="topbar">
      <div className="brand"><span className="brand-mark" aria-hidden="true">{Array.from({ length: 9 }, (_, index) => <i key={index} />)}</span>
        <div><h1>MOSAI<span>Beads</span></h1><span className="brand-description">拼豆图纸工作台</span></div>
      </div>
      <nav className="mode-tabs" aria-label="工作台模式">
        <button type="button" aria-pressed={workspace === 'edit'} onClick={() => setWorkspace('edit')}><Image size={16} /> 图像转图纸</button>
        <button type="button" aria-pressed={workspace === 'tune'} onClick={() => setWorkspace('tune')}><FlaskConical size={15} /> 智能调参</button>
        <button type="button" aria-pressed={workspace === 'parse'} onClick={() => setWorkspace('parse')}><ScanLine size={15} /> AI 图纸解析</button>
        <button type="button" aria-pressed={workspace === 'files'} onClick={() => setWorkspace('files')}><FileSpreadsheet size={15} /> 导出与 Excel</button>
      </nav>
      <button className="button export-button" type="button" disabled={workspace !== 'edit' || !grid || exporting} onClick={() => void downloadPng()}>
        {exporting ? <LoaderCircle size={17} className="spin" /> : <Download size={16} />}
        {exporting ? '正在导出…' : '导出预览 PNG'}
      </button>
    </header>

    <main className={`studio-main workspace-${workspace}`}>
      {workspace === 'files' ? <TransferWorkspace catalog={catalog} onImport={importExcel} current={document && grid && stats ? {
        width: document.pattern.width, height: document.pattern.height, palette_id: document.pattern.palette_id, grid_codes: grid,
        brand: document.pattern.palette_brand, colors: stats.used_color_count, beads: stats.total_beads,
      } : null} /> : workspace === 'parse' ? <GridWorkspace config={config} catalog={catalog} onImport={importGrid} /> : <>
      <ControlSidebar config={config} catalog={catalog} samples={samples} source={source} busy={workspace === 'tune' ? tuningBusy : busy}
        pendingSettings={workspace === 'edit' && pendingSettings} generateLabel={workspace === 'tune' ? '开始智能调参' : undefined}
        busyLabel={workspace === 'tune' ? '正在智能调参…' : undefined}
        onConfig={(change) => setConfig((current) => ({ ...current, ...change }))} onFile={selectFile} onSample={selectSample}
        onGenerate={() => { if (workspace === 'tune') void searchSettings(); else if (source) void generate(source, config) }} />

      {workspace === 'tune' ? <TunePanel locks={locks}
        onLock={(field) => setLocks((old) => old.includes(field) ? old.filter((item) => item !== field) : [...old, field])}
        run={run} engine={engine} onEngine={setEngine} stale={staleTuning} busy={tuningBusy} loading={applying}
        problem={problem} onApply={(candidate) => void loadCandidate(candidate)} /> : <>
      <section className="workbench" aria-label="图纸编辑">
        <div className="workbench-heading">
          <div className="workbench-title"><Grid2X2 size={17} /><h2>图纸编辑</h2></div>
          <div className="canvas-controls">
            <button type="button" className="icon-button" aria-label="网格线" title="网格线" aria-pressed={canvasOptions.grid}
              onClick={() => setCanvasOptions((old) => ({ ...old, grid: !old.grid }))}><Grid2X2 size={15} /></button>
            <button type="button" className="icon-button code-toggle" aria-label="显示色号" title="显示色号 · 格宽达到 18 px" aria-pressed={canvasOptions.codes}
              onClick={() => setCanvasOptions((old) => ({ ...old, codes: !old.codes }))}>Aa</button>
            <select aria-label="拼豆板分隔线" title="拼豆板分隔线" value={canvasOptions.divider}
              onChange={(event) => setCanvasOptions((old) => ({ ...old, divider: Number(event.target.value) as CanvasOptions['divider'] }))}>
              <option value={0}>无分隔线</option><option value={10}>10 格分隔</option><option value={29}>29 × 29 拼豆板</option>
            </select>
            <span className="dock-separator" />
            <button type="button" className="icon-button" disabled={!image} aria-pressed={split} aria-label="左右对比原图"
              title={unavailable ? '浏览器无法预览该原图格式' : '左右对比原图'} onClick={() => setSplit(!split)}><ScanLine size={16} /></button>
            <label className="opacity-field" title={unavailable ? '浏览器无法预览该原图格式' : '原图叠加透明度'}>
              <Layers size={15} /><input type="range" aria-label="原图叠加透明度" min={0} max={80} value={opacity} disabled={!image}
                onChange={(event) => setOpacity(event.target.valueAsNumber)} /><output className="mono">{opacity}%</output>
            </label>
          </div>
        </div>
        {(problem || offline) && <div className="notice" role="alert">
          <span>{problem || '连接后端失败'}</span>
          {offline && <button type="button" className="button" onClick={() => { setOffline(false); setProblem(''); setStartupAttempt((value) => value + 1) }}>重试连接</button>}
          {!offline && <button type="button" className="icon-button" title="关闭消息" aria-label="关闭消息" onClick={() => setProblem('')}><X size={15} /></button>}
        </div>}
        <div className="workbench-body">
          <div className="tool-rail" role="toolbar" aria-label="手动编辑工具">
            {TOOLS.map(({ id, key, label, icon: Icon }) => <button type="button" key={id} className="tool-button" aria-pressed={tool === id}
              aria-label={`${label} (${key})`} title={`${label} (${key})`} onClick={() => setTool(id)}>
              <Icon size={17} /><kbd>{key}</kbd>
            </button>)}
            <div className="rail-rule" />
            <button type="button" className="icon-button" aria-label="撤销" title="撤销 (Ctrl+Z)" disabled={!history.past.length || history.stroke !== 'idle'}
              onClick={() => dispatch({ type: 'undo' })}><Undo2 size={18} /></button>
            <button type="button" className="icon-button" aria-label="重做" title="重做 (Ctrl+Y / Ctrl+Shift+Z)" disabled={!history.future.length || history.stroke !== 'idle'}
              onClick={() => dispatch({ type: 'redo' })}><Redo2 size={18} /></button>
          </div>
          {document && grid ? <BeadCanvas key={document.id} grid={grid} colors={colors} tool={tool} spaceDown={spaceDown}
            brush={active?.code ?? null} highlighted={highlighted} options={canvasOptions} source={image} split={split && !!image} opacity={opacity}
            onHover={updateHover} onPick={(code) => { setBrush(code); setTool('brush') }}
            onFill={(cell, code) => dispatch({ type: 'fill', cell, code })} onReplace={(target, code) => dispatch({ type: 'replace', target, code })}
            onStrokeStart={() => dispatch({ type: 'start' })} onStroke={(cells, code) => dispatch({ type: 'paint', cells, code })}
            onStrokeEnd={() => dispatch({ type: 'end' })} /> : <EmptyCanvas busy={busy} />}
        </div>
        <div className="workbench-hint"><span>滚轮缩放</span><span><kbd>Space</kbd> + 拖动平移</span>{unavailable && <span>浏览器无法预览该原图格式</span>}</div>
      </section>

      <PaletteSidebar palette={palette} active={active} highlighted={highlighted} stats={stats} onPick={setBrush}
        onHighlight={setHighlighted} onReplace={(target) => { if (active) dispatch({ type: 'replace', target, code: active.code }) }} />
      </>}
      </>}
    </main>

    <footer className="statusbar" aria-label="画布状态与图纸指标">
      {workspace === 'edit' ? <><div className="cursor-status" title={hovered?.name ?? undefined}><MousePointer2 size={14} /><span>列, 行</span>
        <strong className="mono">{hovered ? `(${hovered.col + 1}, ${hovered.row + 1})` : '—'}</strong>
        {hovered && <span className="hover-color" title={hovered.name ?? undefined}>{hovered.code ?? '空格'} {hovered.name}</span>}
      </div>
      <div className="status-metrics">
        <Metric label="总豆数" value={stats?.total_beads.toLocaleString()} />
        <Metric label="用色数" value={stats?.used_color_count} />
        <Metric label="SSIM" value={evaluated && metrics && 'ssim' in metrics ? metrics.ssim?.toFixed(3) : undefined} estimate={manuallyEdited} />
        <Metric label="Salient ΔE" value={evaluated && metrics && 'salient_delta_e' in metrics ? metrics.salient_delta_e?.toFixed(2) : undefined} estimate={manuallyEdited} />
        <Metric label="杂豆率" value={evaluated && metrics ? `${(metrics.orphan_ratio * 100).toFixed(1)}%` : undefined} />
        <Metric label="可拼性" value={evaluated ? metrics?.craftability_score.toFixed(1) : undefined} />
        <Metric label="综合分" value={evaluated && metrics && 'balanced_score' in metrics ? metrics.balanced_score?.toFixed(1) : undefined} estimate={manuallyEdited} />
      </div></> : <span className="workspace-status">{workspace === 'tune' && run ? scoringLabel(run.result.scoring) : null}</span>}
      {workspace === 'edit' && document && <span className="score-status">
        {document.crop ? 'AI 图纸解析' : !document.source ? '来自 Excel' : scoringLabel(manuallyEdited ? undefined : document.scoring)}
      </span>}
      <div className="connection" title={health ? `API v${health.version}` : '等待后端连接'}>
        <span className={health?.status === 'ok' && !offline ? 'online' : ''} />{offline ? '连接失败' : health?.status === 'ok' ? '服务已连接' : '连接中'}
      </div>
    </footer>
  </div>
}

function Metric({ label, value, estimate }: { label: string; value?: string | number; estimate?: boolean }) {
  return <span className="metric" title={estimate ? '编辑后由浏览器估算' : undefined}>
    {label}<strong className="mono">{estimate && value !== undefined ? '≈' : ''}{value ?? '—'}</strong>
  </span>
}
