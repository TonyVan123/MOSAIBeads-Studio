import type { BeadCode, BeadColor, BeadGrid, Cell, PatternStats, RGB } from './types'

export const cloneGrid = (grid: BeadGrid): BeadGrid => grid.map((row) => [...row])

export function strokeCells(from: Cell, to: Cell): Cell[] {
  let { col, row } = from
  const dx = Math.abs(to.col - col)
  const dy = -Math.abs(to.row - row)
  const stepX = col < to.col ? 1 : -1
  const stepY = row < to.row ? 1 : -1
  let error = dx + dy
  const cells: Cell[] = []

  for (;;) {
    cells.push({ col, row })
    if (col === to.col && row === to.row) return cells
    const doubled = 2 * error
    if (doubled >= dy) { error += dy; col += stepX }
    if (doubled <= dx) { error += dx; row += stepY }
  }
}

export function paintCells(grid: BeadGrid, cells: readonly Cell[], code: BeadCode): BeadGrid {
  let next = grid
  for (const { col, row } of cells) {
    if (grid[row]?.[col] === undefined || grid[row][col] === code) continue
    if (next === grid) next = [...grid]
    if (next[row] === grid[row]) next[row] = [...grid[row]]
    next[row][col] = code
  }
  return next
}

export function neighbors4({ col, row }: Cell): Cell[] {
  return [{ col: col - 1, row }, { col: col + 1, row }, { col, row: row - 1 }, { col, row: row + 1 }]
}

export function floodFill(grid: BeadGrid, start: Cell, code: BeadCode): BeadGrid {
  const target = grid[start.row]?.[start.col]
  if (target === undefined || target === code) return grid
  const next = cloneGrid(grid)
  const queue = [start]
  next[start.row][start.col] = code
  for (let head = 0; head < queue.length; head++) {
    for (const { col, row } of neighbors4(queue[head])) {
      if (next[row]?.[col] !== target) continue
      next[row][col] = code
      queue.push({ col, row })
    }
  }
  return next
}

export function replaceColor(grid: BeadGrid, target: BeadCode, code: BeadCode): BeadGrid {
  if (target === code || !grid.some((row) => row.includes(target))) return grid
  return grid.map((row) => row.includes(target) ? row.map((cell) => cell === target ? code : cell) : row)
}

export function countBeads(grid: BeadGrid, colors: ReadonlyMap<string, BeadColor>): PatternStats {
  const counts: Record<string, number> = Object.create(null)
  let total = 0
  for (const row of grid) {
    for (const code of row) {
      if (code === null) continue
      counts[code] = (counts[code] ?? 0) + 1
      total++
    }
  }

  const used = Object.entries(counts).map(([code, count]) => ({
    ...(colors.get(code) ?? { code, name: code, hex: '#94a3b8', rgb: [148, 163, 184] as const }),
    count,
    ratio: count / total,
  }))
  used.sort((a, b) => b.count - a.count || compareCodes(a.code, b.code))
  return { counts, total_beads: total, used_color_count: used.length, used_colors: used }
}

const codeOrder = new Intl.Collator('zh-CN', { numeric: true })
export const compareCodes = (a: string, b: string) => codeOrder.compare(a, b)

export function linearChannel(channel: number): number {
  const value = channel / 255
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4
}

export function contrastInk([r, g, b]: RGB): '#000000' | '#ffffff' {
  const luminance = 0.2126 * linearChannel(r) + 0.7152 * linearChannel(g) + 0.0722 * linearChannel(b)
  return luminance > 0.179 ? '#000000' : '#ffffff'
}
