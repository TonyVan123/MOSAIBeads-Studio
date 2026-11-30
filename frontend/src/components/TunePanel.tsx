import { useEffect, useRef, useState } from 'react'
import { Check, FlaskConical, LoaderCircle, SlidersHorizontal } from 'lucide-react'
import { useOriginalImage } from '../useOriginalImage'
import type { ConvertConfig, ImageSource, PatternData, Recommendation, TuningCandidate, TuningResult, VisionEngine, VisionStatus } from '../types'

const fields: [keyof ConvertConfig, string][] = [
  ['palette_id', '品牌色板'], ['target_width', '图纸宽度'], ['max_colors', '用色上限'],
  ['image_type', '图像类型'], ['bg_mode', '背景处理'], ['face_protect', '人脸保护'],
  ['lambda_dpid', 'DPID 指数'], ['edge_crispness', '边缘锐度'], ['cleanup_strength', '杂豆清理'],
  ['saturation', '饱和度'], ['contrast', '对比度'], ['dithering', '抖动算法'], ['dither_strength', '抖动强度'],
]
const goalLabels: Record<Recommendation, string> = {
  fidelity: '最传神', balanced: '综合平衡', craftability: '最易制作',
}
const engineLabels: Record<VisionEngine, string> = {
  math: '数学评分', auto: '自动选择本地模型', lpips: 'SqueezeNet-LPIPS', dinov2: 'DINOv2-small', openclip: 'OpenCLIP ViT-B/32',
}
const fallbackReasons: Record<string, string> = {
  not_installed: '缺少可选依赖', weights_unavailable: '缺少本地模型权重',
  inference_failed: '模型推理失败', initialization_failed: '模型初始化失败',
}

export function scoringLabel(status?: VisionStatus) {
  if (!status) return 'CPU 数学评分'
  if (status.reason) return `CPU 数学评分 · ${fallbackReasons[status.reason] ?? '模型不可用'}`
  return `${status.device.toUpperCase()} ${engineLabels[status.engine]}`
}

export interface TuningRun {
  source: ImageSource
  config: ConvertConfig
  result: TuningResult
  locks: (keyof ConvertConfig)[]
  engine: VisionEngine
}

interface Props {
  locks: (keyof ConvertConfig)[]
  onLock: (field: keyof ConvertConfig) => void
  engine: VisionEngine
  onEngine: (engine: VisionEngine) => void
  run: TuningRun | null
  stale: boolean
  busy: boolean
  loading: boolean
  problem: string
  onApply: (candidate: TuningCandidate) => void
}

function PatternImage({ pattern, label }: { pattern: PatternData; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const rgb = new Map(pattern.used_colors.map((color) => [color.code, color.rgb]))
    const pixels = context.createImageData(pattern.width, pattern.height)
    pattern.grid_codes.forEach((row, y) => {
      row.forEach((code, x) => {
        const color = code === null ? undefined : rgb.get(code)
        if (color) pixels.data.set([...color, 255], (y * pattern.width + x) * 4)
      })
    })
    context.putImageData(pixels, 0, 0)
  }, [pattern])
  return <canvas ref={canvas} aria-label={label} role="img" width={pattern.width} height={pattern.height} className="tune-preview" />
}

type DisplayKey = Recommendation | 'baseline'

export default function TunePanel({ locks, onLock, engine, onEngine, run, stale, busy, loading, problem, onApply }: Props) {
  const [selected, setSelected] = useState<DisplayKey>('balanced')
  const { image } = useOriginalImage(run?.source)
  const result = run?.result
  const choices = result && ([
    ['baseline', result.baseline], ['fidelity', result.recommendations.fidelity],
    ['balanced', result.recommendations.balanced], ['craftability', result.recommendations.craftability],
  ] as const)
  const candidate = result && (selected === 'baseline' ? result.baseline : result.recommendations[selected])

  return <section className="workbench tune-workbench" aria-label="智能调参">
    <div className="workbench-heading"><div className="workbench-title"><FlaskConical size={17} /><h2>智能调参</h2></div>
      <label className="engine-select">评分引擎
        <select value={engine} onChange={(event) => onEngine(event.currentTarget.value as VisionEngine)}>
          {Object.entries(engineLabels).map(([value, label]) => <option value={value} key={value}>{label}</option>)}
        </select>
      </label>
    </div>
    {problem && <p role="alert" className="notice">{problem}</p>}
    <div className="stage3-scroll">
      <fieldset className="tuning-locks">
        <legend><SlidersHorizontal size={15} /> 锁定参数</legend>
        <div>{fields.map(([field, label]) => <label key={field} className="check-field">
          <input type="checkbox" checked={locks.includes(field)} onChange={() => onLock(field)} />{label}
        </label>)}</div>
      </fieldset>
      {busy && <p className="stage3-status" role="status"><LoaderCircle size={16} className="spin" /> 正在筛选参数和复评方案…</p>}
      {!result && !busy && <p className="stage3-status">在左侧选择图片和基准参数，点击「开始智能调参」。</p>}
      {result && choices && candidate && <>
        <p className="stage3-status" role="status">
          {scoringLabel(result.scoring)} · 初筛 {result.coarse_count} 项 · 复评 {result.final_count} 项 · 帕累托方案 {result.frontier_size} 个
        </p>
        {stale && <p className="stage3-status">设置已更改，以下为上次搜索结果。</p>}
        <div className="tune-choices">
          {choices.map(([key, item]) => <button type="button" key={key} aria-pressed={selected === key} className="tune-choice"
            onClick={() => setSelected(key)}>
            <strong>{key === 'baseline' ? '原参数' : goalLabels[key]}</strong>
            <PatternImage pattern={item.pattern} label="方案缩略图" />
            <span>{item.pattern.width} × {item.pattern.height} · {item.pattern.used_color_count} 色</span>
            <span>传神 {item.pattern.metrics.fidelity_score.toFixed(1)}</span>
            <span title="制作分同时考虑杂豆、用色和总豆数">制作 {item.craft_score.toFixed(1)}</span>
            <span>综合 {item.balance_score.toFixed(1)}</span>
          </button>)}
        </div>
        <div className="tune-detail">
          <figure><figcaption>原图</figcaption>{image && <img alt="用于方案比较的原图" src={image.src} />}</figure>
          <figure><figcaption>{selected === 'baseline' ? '原参数' : goalLabels[selected]}</figcaption>
            <PatternImage pattern={candidate.pattern} label="选定方案图纸" />
          </figure>
        </div>
        <p className="tune-setting-summary">{
          [
            candidate.pattern.palette_product,
            `${candidate.pattern.total_beads.toLocaleString()} 颗`,
            `SSIM ${candidate.pattern.metrics.ssim.toFixed(3)}`,
            `显著色差 ${candidate.pattern.metrics.salient_delta_e.toFixed(2)}`,
            candidate.pattern.metrics.ai_score === null ? '' : `AI ${candidate.pattern.metrics.ai_score.toFixed(1)}`,
          ].filter(Boolean).join(' · ')
        }</p>
        <details className="tune-parameter-details">
          <summary>查看方案参数</summary>
          <dl>{fields.map(([field, label]) => {
            const resolved = candidate.pattern.metadata.resolved_params as Record<string, unknown> | undefined
            const value = candidate.config[field] ?? resolved?.[field] ?? (field === 'face_protect'
              ? ['auto', 'portrait'].includes(candidate.config.image_type) : null)
            const display = value === true ? '开启' : value === false ? '关闭'
              : value == null ? (field === 'max_colors' ? '不限' : '自动') : String(value)
            return <div key={field}><dt>{label}</dt><dd>{display}</dd></div>
          })}</dl>
        </details>
        <button type="button" className="button primary stage3-apply" disabled={loading || busy} onClick={() => onApply(candidate)}>
          {loading ? <LoaderCircle size={15} className="spin" /> : <Check size={15} />}载入编辑器
        </button>
      </>}
    </div>
  </section>
}
