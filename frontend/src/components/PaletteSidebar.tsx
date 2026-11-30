import { useMemo, useState } from 'react'
import { ArrowLeftRight, Crosshair, Eye, Palette as PaletteIcon, Search, X } from 'lucide-react'
import { compareCodes } from '../editorUtils'
import type { BeadColor, Palette, PatternStats } from '../types'

const hueLabels: Record<string, string> = {
  Neutral: '灰', Red: '红', Orange: '橙', Yellow: '黄', Green: '绿', Cyan: '青', Blue: '蓝', Purple: '紫', Pink: '粉',
}

interface Props {
  palette: Palette | null
  active: BeadColor | undefined
  highlighted: string | null
  stats: PatternStats | null
  onPick: (code: string) => void
  onHighlight: (code: string | null) => void
  onReplace: (code: string) => void
}

export default function PaletteSidebar({ palette, active, highlighted, stats, onPick, onHighlight, onReplace }: Props) {
  const [sort, setSort] = useState<'count' | 'code'>('count')
  const [mode, setMode] = useState<'hue' | 'prefix'>('hue')
  const [search, setSearch] = useState('')
  const used = useMemo(() => {
    if (!stats) return []
    return sort === 'count' ? stats.used_colors : [...stats.used_colors].sort((a, b) => compareCodes(a.code, b.code))
  }, [sort, stats])
  const groups = useMemo(() => {
    if (!palette) return []
    const query = search.trim().toLowerCase()
    const matches = new Map(palette.colors.filter(({ code, name }) => `${code} ${name}`.toLowerCase().includes(query)).map((color) => [color.code, color]))
    const entries = Object.entries(mode === 'hue' ? palette.groups_by_hue : palette.groups_by_prefix)
    return entries.map(([group, codes]) => {
      const ordered = mode === 'hue' ? codes : [...codes].sort(compareCodes)
      const colors = ordered.flatMap((code) => matches.get(code) ?? [])
      return { group, colors }
    }).filter(({ colors }) => colors.length > 0)
  }, [mode, palette, search])

  return <aside className="sidebar palette-sidebar" aria-label="色板与用色">
    <div className="sidebar-heading"><PaletteIcon size={17} /><h2>色板与用色</h2></div>
    <div className="sidebar-scroll palette-scroll">
      <div className="brush-card">
        <span className="brush-swatch" style={{ backgroundColor: active?.hex }} />
        <div className="brush-details">
          <div className="sub-label">当前画笔</div>
          <strong>{active?.code ?? '—'} <span title={active?.name}>{active?.name}</span></strong>
          {active && <span className="mono brush-hex">{active.hex.toUpperCase()}</span>}
        </div>
        {highlighted && <button className="icon-button clear-highlight" type="button" title={`清除高亮 ${highlighted}`}
          aria-label={`清除高亮 ${highlighted}`} onClick={() => onHighlight(null)}><X size={15} /></button>}
      </div>
      {highlighted && <div className="spotlight-caption"><Crosshair size={13} /> 正在高亮 <strong>{highlighted}</strong></div>}

      <section className="panel-section used-section">
        <div className="section-heading"><h3>当前已用色号统计</h3><span className="number-chip">{used.length}</span></div>
        <div className="segmented" role="group" aria-label="用色排序">
          <button type="button" aria-pressed={sort === 'count'} onClick={() => setSort('count')}>按颗数</button>
          <button type="button" aria-pressed={sort === 'code'} onClick={() => setSort('code')}>按色号</button>
        </div>
        {used.length ? <ul className="used-list">{used.map((color) => <li key={color.code} className={active?.code === color.code ? 'selected' : undefined}>
          <button type="button" className="used-color" aria-pressed={active?.code === color.code}
            title={`${color.code} · ${color.name} · ${color.hex}`} onClick={() => onPick(color.code)}>
            <span className="used-swatch" style={{ backgroundColor: color.hex }} />
            <span className="mono used-code">{color.code}</span>
            <span className="used-count mono">{color.count.toLocaleString()}<small>{(color.ratio * 100).toFixed(1)}%</small></span>
          </button>
          <button className="icon-button" type="button" aria-pressed={highlighted === color.code} title={`高亮 ${color.code}`}
            aria-label={`高亮 ${color.code}`} onClick={() => onHighlight(highlighted === color.code ? null : color.code)}><Eye size={14} /></button>
          <button className="icon-button" type="button" disabled={!active || active.code === color.code}
            title={`将 ${color.code} 全图替换为当前画笔色`} aria-label={`将 ${color.code} 全图替换为当前画笔色`}
            onClick={() => onReplace(color.code)}><ArrowLeftRight size={13} /></button>
        </li>)}</ul> : <p className="empty-note">{stats ? '图纸中暂无拼豆' : '生成图纸后显示用色统计'}</p>}
      </section>

      <section className="panel-section palette-section">
        <div className="section-heading"><h3>全部品牌色板</h3>{palette && <span className="number-chip">{palette.count}</span>}</div>
        {palette && <p className="palette-product">{palette.brand} · {palette.product}</p>}
        <label className="search-field"><Search size={15} /><input type="search" aria-label="搜索色号或名称"
          placeholder="搜索色号或名称" value={search} onChange={(event) => setSearch(event.target.value)} /></label>
        <div className="segmented palette-modes" role="group" aria-label="色板分组">
          <button type="button" title="色系矩阵 (Excel 风格)" aria-label="色系矩阵 (Excel 风格)" aria-pressed={mode === 'hue'} onClick={() => setMode('hue')}>色系矩阵</button>
          <button type="button" title="编号分组 (A/B/C...)" aria-label="编号分组 (A/B/C...)" aria-pressed={mode === 'prefix'} onClick={() => setMode('prefix')}>编号分组</button>
        </div>
        <div className={mode === 'hue' ? 'hue-matrix' : 'prefix-groups'}>{groups.map(({ group, colors }) => <div className="color-group" key={group}>
          <span className="group-label" title={group}>{mode === 'hue' ? hueLabels[group] ?? group : group}</span>
          <div className="group-tiles">{colors.map((color) => <button type="button" className="color-tile" key={color.code}
            style={{ backgroundColor: color.hex }} title={`${color.code} · ${color.name} · ${color.hex}`}
            aria-label={`${color.code} · ${color.name} · ${color.hex}`} aria-pressed={active?.code === color.code}
            onClick={() => onPick(color.code)}>{!!stats?.counts[color.code] && <span className="used-dot" />}</button>)}</div>
        </div>)}</div>
        {!groups.length && <p className="empty-note">{palette ? '没有匹配的颜色' : '等待加载色板'}</p>}
      </section>
    </div>
  </aside>
}
