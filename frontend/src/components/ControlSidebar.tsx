import { useRef, useState } from 'react'
import { ChevronDown, ImagePlus, Images, LoaderCircle, RotateCcw, Settings2, SlidersHorizontal } from 'lucide-react'
import type { ConvertConfig, ImageSource, ImageType, PaletteList, Sample } from '../types'

const imageTypes: Record<ImageType, string> = {
  auto: '自动识别', portrait: '人像', pet: '宠物', anime: '动漫', landscape: '风景', logo: '标志',
}

const tuningDefaults: Record<ImageType, readonly [number, number, number]> = {
  auto: [0.45, 0.4, 0.45], portrait: [0.45, 0.25, 0.45], pet: [0.45, 0.25, 0.45],
  anime: [0.55, 0.85, 0.45], landscape: [0.35, 0.15, 0.35], logo: [0.45, 0.95, 0.5],
}

interface Props {
  config: ConvertConfig
  catalog: PaletteList | null
  samples: Sample[]
  source: ImageSource | null
  busy: boolean
  pendingSettings: boolean
  generateLabel?: string
  busyLabel?: string
  onConfig: (change: Partial<ConvertConfig>) => void
  onFile: (file: File) => void
  onSample: (sample: Sample) => void
  onGenerate: () => void
}

function Range({ label, value, min, max, step = 1, onChange }: {
  label: string; value: number; min: number; max: number; step?: number; onChange: (value: number) => void
}) {
  return <label className="range-field">
    <span className="field-label"><span>{label}</span><output>{Number(value.toFixed(2))}</output></span>
    <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(event.target.valueAsNumber)} />
  </label>
}

export default function ControlSidebar({
  config, catalog, samples, source, busy, pendingSettings, generateLabel = '重新生成图纸',
  busyLabel = '正在生成图纸…', onConfig, onFile, onSample, onGenerate,
}: Props) {
  const fileInput = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [widthDraft, setWidthDraft] = useState<string | null>(null)
  const isMard = catalog?.palettes.find((palette) => palette.id === config.palette_id)?.brand.toLowerCase() === 'mard'
  const sourceName = source && ('file' in source ? source.file.name : source.sample.label)
  const [lambda, edge, cleanup] = tuningDefaults[config.image_type]
  const dithering = config.dithering ?? (config.image_type === 'landscape' ? 'bayer' : 'none')

  return <aside className="sidebar control-sidebar" aria-label="生成设置">
    <div className="sidebar-heading"><Settings2 size={17} /><h2>生成设置</h2></div>
    <div className="sidebar-scroll control-scroll">
      <section className="panel-section">
        <h3>源图像</h3>
        <input ref={fileInput} className="visually-hidden" tabIndex={-1} type="file" accept="image/*,.tif,.tiff" onChange={(event) => {
          const file = event.target.files?.[0]
          if (file) onFile(file)
          event.target.value = ''
        }} />
        <button className={`upload-zone${dragging ? ' dragging' : ''}`} type="button" onClick={() => fileInput.current?.click()}
          onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = 'copy'; setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault()
            setDragging(false)
            const file = event.dataTransfer.files[0]
            if (file) onFile(file)
          }}>
          <ImagePlus size={22} aria-hidden="true" />
          <strong>{sourceName ? '更换图片' : '点击上传或拖入图片'}</strong>
          <span title={sourceName ?? undefined}>{sourceName || 'PNG、JPG、WebP 等'}</span>
        </button>
        {samples.length > 0 && <div className="sample-picker">
          <div className="sub-label"><Images size={14} /> 试用示例</div>
          <div className="sample-pills">{samples.map((sample) => <button type="button" key={sample.filename}
            title={`${sample.label} · ${imageTypes[sample.recommended_type]}`}
            aria-pressed={!!source && 'sample' in source && source.sample.filename === sample.filename}
            onClick={() => onSample(sample)}>{sample.label}</button>)}</div>
        </div>}
      </section>

      <section className="panel-section fields">
        <h3>图纸参数</h3>
        <label>品牌色板
          <select value={config.palette_id} onChange={(event) => onConfig({ palette_id: event.target.value, mard_kit_size: null })}>
            {catalog ? catalog.palettes.map((palette) => <option key={palette.id} value={palette.id}>{palette.brand} · {palette.product} ({palette.count})</option>)
              : <option value={config.palette_id}>MARD</option>}
          </select>
        </label>
        {isMard && <label>MARD 零售套装
          <select value={config.mard_kit_size ?? ''} onChange={(event) => onConfig({ mard_kit_size: event.target.value ? Number(event.target.value) : null })}>
            <option value="">完整品牌色板</option>
            {catalog?.mard_kits.map((size) => <option key={size} value={size}>{size} 色套装</option>)}
          </select>
        </label>}
        <div className="width-field">
          <div className="field-label"><label htmlFor="pattern-width-slider">图纸宽度 <span className="unit">/ 颗</span></label>
            <input aria-label="图纸宽度数值" type="number" min={16} max={128} step={1} value={widthDraft ?? config.target_width}
              onChange={(event) => {
                const width = event.target.valueAsNumber
                setWidthDraft(event.target.value)
                if (Number.isInteger(width) && width >= 16 && width <= 128) onConfig({ target_width: width })
              }} onBlur={() => {
                if (widthDraft && Number.isFinite(Number(widthDraft))) {
                  onConfig({ target_width: Math.min(128, Math.max(16, Math.round(Number(widthDraft)))) })
                }
                setWidthDraft(null)
              }} onKeyDown={(event) => { if (event.key === 'Enter') event.currentTarget.blur() }} />
          </div>
          <input id="pattern-width-slider" type="range" min={16} max={128} value={config.target_width} onChange={(event) => {
            setWidthDraft(null)
            onConfig({ target_width: event.target.valueAsNumber })
          }} />
        </div>
        <label className="check-field">
          <input type="checkbox" checked={config.max_colors === null} onChange={(event) => onConfig({ max_colors: event.target.checked ? null : 28 })} />
          不限制用色数
        </label>
        {config.max_colors !== null && <Range label="最多用色" value={config.max_colors} min={4} max={64}
          onChange={(max_colors) => onConfig({ max_colors })} />}
        <label>图像类型
          <select value={config.image_type} onChange={(event) => onConfig({ image_type: event.target.value as ImageType })}>
            {Object.entries(imageTypes).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
        <label>背景处理
          <select value={config.bg_mode} onChange={(event) => onConfig({ bg_mode: event.target.value as ConvertConfig['bg_mode'] })}>
            <option value="keep">保留背景</option><option value="floodfill">边缘漫水去背景</option><option value="remove_bg">自动抠图</option>
          </select>
        </label>
        {config.bg_mode !== 'keep' && <Range label="背景容差" value={config.bg_tolerance} min={0} max={128}
          onChange={(bg_tolerance) => onConfig({ bg_tolerance })} />}
        <label className="check-field">
          <input type="checkbox" checked={config.face_protect ?? ['portrait', 'auto'].includes(config.image_type)}
            onChange={(event) => onConfig({ face_protect: event.target.checked })} />
          人脸细节保护
        </label>
      </section>

      <details className="algorithm panel-section">
        <summary><SlidersHorizontal size={15} /> 高级算法参数 <ChevronDown size={15} className="chevron" /></summary>
        <div className="fields">
          <Range label="饱和度" value={config.saturation} min={0} max={2} step={0.05} onChange={(saturation) => onConfig({ saturation })} />
          <Range label="对比度" value={config.contrast} min={0} max={2} step={0.05} onChange={(contrast) => onConfig({ contrast })} />
          <Range label="伽马" value={config.gamma} min={0.2} max={3} step={0.05} onChange={(gamma) => onConfig({ gamma })} />
          <Range label="DPID 指数 (λ)" value={config.lambda_dpid ?? lambda} min={0} max={2} step={0.05} onChange={(lambda_dpid) => onConfig({ lambda_dpid })} />
          <Range label="边缘锐度" value={config.edge_crispness ?? edge} min={0} max={1} step={0.05} onChange={(edge_crispness) => onConfig({ edge_crispness })} />
          <Range label="杂豆清理强度" value={config.cleanup_strength ?? cleanup} min={0} max={1} step={0.05} onChange={(cleanup_strength) => onConfig({ cleanup_strength })} />
          <label>抖动算法
            <select value={dithering} onChange={(event) => onConfig({ dithering: event.target.value as ConvertConfig['dithering'] })}>
              <option value="none">无</option><option value="bayer">Bayer</option><option value="floyd_steinberg">Floyd–Steinberg</option>
            </select>
          </label>
          {dithering !== 'none' && <Range label="抖动强度" value={config.dither_strength ?? (config.image_type === 'landscape' ? 0.12 : 0)}
            min={0} max={1} step={0.01} onChange={(dither_strength) => onConfig({ dither_strength })} />}
        </div>
      </details>
    </div>
    <div className="generate-footer">
      {pendingSettings && !busy && <small>参数已更改，重新生成后应用</small>}
      <button className="button primary generate-button" type="button" disabled={!source || busy} onClick={onGenerate}>
        {busy ? <LoaderCircle size={17} className="spin" /> : <RotateCcw size={16} />}
        {busy ? busyLabel : generateLabel}
      </button>
    </div>
  </aside>
}
