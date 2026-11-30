import { useEffect, useRef, useState } from 'react'
import { Download, FileSpreadsheet, FileText, Image, List, LoaderCircle, Upload } from 'lucide-react'
import { downloadBlob, exportPattern, importWorkbook } from '../api'
import type { ExportFormat, ExportGrid, ImportedPattern, MajorInterval, PaletteList, PrintLayout } from '../types'

const formats = [
  { id: 'png', icon: Image, label: '高清图纸 PNG', detail: '外圈坐标、色号和底部图例' },
  { id: 'pdf', icon: FileText, label: '可打印 PDF', detail: '分页图纸与采购清单' },
  { id: 'csv', icon: List, label: '豆量统计 CSV', detail: '可直接用 Excel 打开' },
  { id: 'xlsx', icon: FileSpreadsheet, label: '多工作表 Excel', detail: '总图纸和每个已用色号分表' },
] as const

interface Props {
  current: (ExportGrid & { brand: string; colors: number; beads: number }) | null
  catalog: PaletteList | null
  onImport: (pattern: ImportedPattern, signal: AbortSignal) => Promise<void>
}

export default function TransferWorkspace({ current, catalog, onImport }: Props) {
  const [layout, setLayout] = useState<PrintLayout>('a4')
  const [major, setMajor] = useState<MajorInterval>(10)
  const [boardGuides, setBoardGuides] = useState(true)
  const [file, setFile] = useState<File | null>(null)
  const [fallback, setFallback] = useState('')
  const [operation, setOperation] = useState<ExportFormat | 'import' | null>(null)
  const [feedback, setFeedback] = useState<{ where: 'import' | 'export'; message: string; error: boolean } | null>(null)
  const request = useRef<AbortController | null>(null)
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => () => request.current?.abort(), [])

  function chooseFile(next: File) {
    if (operation) return
    if (!next.name.toLowerCase().endsWith('.xlsx')) {
      setFile(null)
      setFeedback({ where: 'import', message: '请选择 .xlsx 工作簿。', error: true })
      return
    }
    setFile(next)
    setFeedback(null)
  }

  async function run(kind: ExportFormat | 'import') {
    if (operation || (kind === 'import' ? !file : !current)) return
    const controller = new AbortController()
    request.current = controller
    const { signal } = controller
    const where = kind === 'import' ? 'import' : 'export'
    setOperation(kind)
    setFeedback(null)
    try {
      if (kind === 'import' && file) {
        const pattern = await importWorkbook(file, fallback, signal)
        if (!signal.aborted) await onImport(pattern, signal)
      } else if (kind !== 'import' && current) {
        const { width, height, palette_id, grid_codes } = current
        const { blob, filename } = await exportPattern(kind, {
          width, height, palette_id, grid_codes, major_every: major, board_guides: boardGuides, pdf_layout: layout,
        }, signal)
        if (!signal.aborted) {
          downloadBlob(blob, filename)
          setFeedback({ where, message: `已下载 ${filename}`, error: false })
        }
      }
    } catch (error) {
      if (!signal.aborted) setFeedback({ where, message: error instanceof Error ? error.message : '文件处理失败。', error: true })
    } finally {
      if (!signal.aborted) setOperation(null)
    }
  }

  const exportable = !!current && current.width <= 512 && current.height <= 512
  function output(where: 'import' | 'export') {
    return feedback?.where === where && <p role={feedback.error ? 'alert' : 'status'}
      className={feedback.error ? 'notice' : 'stage3-status'}>{feedback.message}</p>
  }

  return <div className="transfer-workspace">
    <section className="workbench transfer-panel" aria-label="导出当前图纸">
      <div className="workbench-heading"><div className="workbench-title"><Download size={17} /><h2>导出当前图纸</h2></div></div>
      <div className="transfer-content">
        {current ? <p className="transfer-facts">
          <strong>{current.width} × {current.height}</strong>
          <span>{current.brand}</span><span>{current.beads.toLocaleString()} 颗</span><span>{current.colors} 色</span>
        </p> : <p className="stage3-status">生成、解析或导入图纸后可下载。</p>}
        {current && !exportable && <p className="notice">这些格式支持每边最多 512 格。</p>}
        <div className="transfer-formats">
          {formats.map(({ id, icon: Icon, label, detail }) => <button type="button" key={id} className="transfer-format"
            aria-label={label} disabled={!exportable || !!operation} onClick={() => void run(id)}>
            {operation === id ? <LoaderCircle size={18} className="spin" /> : <Icon size={18} />}
            <span><strong>{label}</strong><small>{detail}</small></span>
          </button>)}
        </div>
        <div className="fields transfer-fields">
          <label>PDF 分页
            <select value={layout} onChange={(event) => setLayout(event.currentTarget.value as PrintLayout)}>
              <option value="a4">A4 适合纸张</option><option value="boards">29 × 29 拼豆板分块</option>
            </select>
          </label>
          <label>加粗参考线
            <select value={major} onChange={(event) => setMajor(Number(event.currentTarget.value) as MajorInterval)}>
              <option value={0}>仅细网格</option><option value={5}>每 5 格</option><option value={10}>每 10 格</option>
            </select>
          </label>
          <label className="check-field">
            <input type="checkbox" checked={boardGuides} onChange={(event) => setBoardGuides(event.currentTarget.checked)} />
            标出 29 × 29 拼豆板边界
          </label>
        </div>
        {layout === 'boards' && <p className="stage3-status">按实际大小（100%）打印时，格距为 5 mm。</p>}
        {output('export')}
      </div>
    </section>
    <section className="workbench transfer-panel" aria-label="导入 Excel 图纸">
      <div className="workbench-heading"><div className="workbench-title"><FileSpreadsheet size={17} /><h2>导入 Excel 图纸</h2></div></div>
      <div className="transfer-content">
        <input type="file" ref={input} className="visually-hidden" tabIndex={-1} accept=".xlsx" aria-label="选择 Excel 工作簿"
          onChange={(event) => {
            const next = event.currentTarget.files?.[0]
            if (next) chooseFile(next)
            event.currentTarget.value = ''
          }} />
        <button type="button" className="upload-zone" disabled={!!operation} onClick={() => input.current?.click()}
          onDragOver={(event) => event.preventDefault()} onDrop={(event) => {
            event.preventDefault()
            const next = event.dataTransfer.files[0]
            if (next) chooseFile(next)
          }}>
          <Upload size={22} /><strong>选择或拖入 .xlsx</strong><span title={file?.name}>{file?.name ?? 'Excel 工作簿'}</span>
        </button>
        <p className="stage3-status">在第一张表修改色号，清空格子可删豆。</p>
        <div className="fields transfer-fields">
          <label>缺少元数据时使用的色板
            <select value={fallback} onChange={(event) => setFallback(event.currentTarget.value)}>
              <option value="">从工作簿识别</option>
              {catalog?.palettes.map((item) => <option key={item.id} value={item.id}>{item.brand} · {item.product}</option>)}
            </select>
          </label>
        </div>
        <button className="button primary" type="button" disabled={!file || !!operation} onClick={() => void run('import')}>
          {operation === 'import' ? <LoaderCircle size={16} className="spin" /> : <FileSpreadsheet size={16} />}
          {operation === 'import' ? '正在导入…' : '导入并载入编辑器'}
        </button>
        {output('import')}
      </div>
    </section>
  </div>
}
