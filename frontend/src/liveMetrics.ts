import { linearChannel, neighbors4 } from './editorUtils'
import type { BeadColor, BeadGrid, PatternStats, RGB } from './types'

type Lab = readonly [number, number, number]
const radians = Math.PI / 180
const white: RGB = [255, 255, 255]

export function measureCraft(grid: BeadGrid, stats: PatternStats) {
  const width = grid[0].length
  const height = grid.length
  const visited = new Uint8Array(width * height)
  const region: number[] = []
  let regions = 0
  let orphans = 0

  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const code = grid[row][col]
      const index = row * width + col
      if (code === null || visited[index]) continue
      region.length = 0
      region.push(index)
      visited[index] = 1
      for (let head = 0; head < region.length; head++) {
        const current = region[head]
        for (const cell of neighbors4({ col: current % width, row: Math.floor(current / width) })) {
          const neighbor = cell.row * width + cell.col
          if (grid[cell.row]?.[cell.col] !== code || visited[neighbor]) continue
          visited[neighbor] = 1
          region.push(neighbor)
        }
      }
      regions++
      if (region.length === 1) orphans++
    }
  }

  const orphan_ratio = orphans / Math.max(1, stats.total_beads)
  const fragmentation = regions / Math.max(1, stats.total_beads)
  const paletteScore = 1 / (1 + Math.max(0, stats.used_color_count - 1) / 27)
  const craftability_score = 100 * (0.5 * (1 - orphan_ratio) + 0.35 * (1 - fragmentation) + 0.15 * paletteScore)
  return { orphan_ratio, craftability_score }
}

function rgbToLab([r, g, b]: RGB): Lab {
  const red = linearChannel(r)
  const green = linearChannel(g)
  const blue = linearChannel(b)
  const labCurve = (value: number) => value > 216 / 24389 ? Math.cbrt(value) : (841 / 108) * value + 4 / 29
  const x = labCurve((0.4124564 * red + 0.3575761 * green + 0.1804375 * blue) / 0.95047)
  const y = labCurve(0.2126729 * red + 0.7151522 * green + 0.0721750 * blue)
  const z = labCurve((0.0193339 * red + 0.1191920 * green + 0.9503041 * blue) / 1.08883)
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)]
}

function deltaE00([l1, a1, b1]: Lab, [l2, a2, b2]: Lab) {
  const chromaTerm = (chroma: number) => Math.sqrt(chroma ** 7 / (chroma ** 7 + 25 ** 7))
  const correction = 1.5 - 0.5 * chromaTerm((Math.hypot(a1, b1) + Math.hypot(a2, b2)) / 2)
  const c1 = Math.hypot(a1 * correction, b1)
  const c2 = Math.hypot(a2 * correction, b2)
  const hue = (a: number, b: number) => (Math.atan2(b, a * correction) / radians + 360) % 360
  const h1 = hue(a1, b1)
  const h2 = hue(a2, b2)
  const pair = c1 * c2
  const hDiff = h2 - h1
  const deltaHue = pair === 0 ? 0 : hDiff > 180 ? hDiff - 360 : hDiff < -180 ? hDiff + 360 : hDiff
  const hSum = h1 + h2
  const hMean = pair === 0 ? hSum : Math.abs(hDiff) <= 180 ? hSum / 2 : ((hSum + 360) % 720 - (hSum >= 360 ? 0 : 0)) / 2
  const cMean = (c1 + c2) / 2
  const lShift = (l1 + l2) / 2 - 50
  const cos = (angle: number) => Math.cos(angle * radians)
  const hueScale = 1 - 0.17 * cos(hMean - 30) + 0.24 * cos(2 * hMean) + 0.32 * cos(3 * hMean + 6) - 0.2 * cos(4 * hMean - 63)
  const l = (l2 - l1) / (1 + 0.015 * lShift ** 2 / Math.sqrt(20 + lShift ** 2))
  const c = (c2 - c1) / (1 + 0.045 * cMean)
  const h = 2 * Math.sqrt(pair) * Math.sin(deltaHue * radians / 2) / (1 + 0.015 * cMean * hueScale)
  const rotation = -2 * chromaTerm(cMean) * Math.sin(60 * radians * Math.exp(-(((hMean - 275) / 25) ** 2)))
  return Math.sqrt(Math.max(0, l * l + c * c + h * h + rotation * c * h))
}

function gradients(pixels: Uint8ClampedArray, width: number, height: number) {
  const gray = new Float32Array(width * height)
  const magnitude = new Float32Array(gray.length)
  for (let i = 0; i < gray.length; i++) gray[i] = (0.299 * pixels[4 * i] + 0.587 * pixels[4 * i + 1] + 0.114 * pixels[4 * i + 2]) / 255
  const sample = (x: number, y: number) => gray[Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))]
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dx = sample(x + 1, y - 1) + 2 * sample(x + 1, y) + sample(x + 1, y + 1)
        - sample(x - 1, y - 1) - 2 * sample(x - 1, y) - sample(x - 1, y + 1)
      const dy = sample(x - 1, y + 1) + 2 * sample(x, y + 1) + sample(x + 1, y + 1)
        - sample(x - 1, y - 1) - 2 * sample(x, y - 1) - sample(x + 1, y - 1)
      magnitude[y * width + x] = Math.hypot(dx, dy) / 4
    }
  }
  return magnitude
}

export function readReference(image: HTMLImageElement, background: RGB = white) {
  try {
    const scale = 112 / Math.max(image.naturalWidth, image.naturalHeight)
    const width = Math.max(3, Math.round(image.naturalWidth * scale))
    const height = Math.max(3, Math.round(image.naturalHeight * scale))
    const canvas = window.document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    if (!ctx) return null
    ctx.fillStyle = `rgb(${background.join(',')})`
    ctx.fillRect(0, 0, width, height)
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(image, 0, 0, width, height)
    const pixels = ctx.getImageData(0, 0, width, height).data
    const lab = Array.from({ length: width * height }, (_, i) => rgbToLab([pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2]]))
    const edges = gradients(pixels, width, height)
    return { width, height, pixels, lab, edges, background }
  } catch {
    return null
  }
}

function structuralSimilarity(first: Uint8ClampedArray, second: Uint8ClampedArray, width: number, height: number) {
  const radius = Math.min(3, Math.floor((Math.min(width, height) - 1) / 2))
  const area = (2 * radius + 1) ** 2
  const stride = width + 1
  const sums = Array.from({ length: 5 }, () => new Float64Array(stride * (height + 1)))
  let score = 0
  for (let channel = 0; channel < 3; channel++) {
    for (let y = 1; y <= height; y++) {
      for (let x = 1; x <= width; x++) {
        const i = (y * stride) + x
        const pixel = ((y - 1) * width + x - 1) * 4 + channel
        const a = first[pixel]
        const b = second[pixel]
        const values = [a, b, a * a, b * b, a * b]
        for (let term = 0; term < sums.length; term++) {
          const sum = sums[term]
          sum[i] = values[term] + sum[i - 1] + sum[i - stride] - sum[i - stride - 1]
        }
      }
    }
    for (let y = 0; y < height - radius * 2; y++) {
      for (let x = 0; x < width - radius * 2; x++) {
        const top = y * stride
        const bottom = (y + 2 * radius + 1) * stride
        const right = x + 2 * radius + 1
        const [a, b, a2, b2, ab] = sums.map((s) => (s[bottom + right] - s[bottom + x] - s[top + right] + s[top + x]) / area)
        const sampleCorrection = area / (area - 1)
        const c1 = (0.01 * 255) ** 2
        const c2 = (0.03 * 255) ** 2
        score += (2 * a * b + c1) * (2 * (ab - a * b) * sampleCorrection + c2)
          / ((a * a + b * b + c1) * ((a2 - a * a + b2 - b * b) * sampleCorrection + c2))
      }
    }
  }
  return score / (3 * (width - 2 * radius) * (height - 2 * radius))
}

export function measureImage(grid: BeadGrid, colors: ReadonlyMap<string, BeadColor>, reference: NonNullable<ReturnType<typeof readReference>>, craftability: number) {
  const { width, height, pixels, lab, edges, background } = reference
  const preview = new Uint8ClampedArray(pixels.length)
  const palette = new Map<string, { rgb: RGB; lab: Lab }>()
  let colorError = 0
  let colorWeight = 0
  for (let y = 0; y < height; y++) {
    const row = grid[Math.floor(y * grid.length / height)]
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      const code = row[Math.floor(x * row.length / width)]
      let color = code === null ? undefined : palette.get(code)
      if (!color && code !== null) {
        const rgb = colors.get(code)?.rgb ?? background
        color = { rgb, lab: rgbToLab(rgb) }
        palette.set(code, color)
      }
      preview.set(color?.rgb ?? background, i * 4)
      if (color) {
        // Local luminance contrast gives more weight to visually prominent edges.
        const weight = 0.1 + edges[i]
        colorError += weight * deltaE00(lab[i], color.lab)
        colorWeight += weight
      }
    }
  }
  const ssim = structuralSimilarity(pixels, preview, width, height)
  const salient_delta_e = colorWeight ? colorError / colorWeight : 0
  const previewEdges = gradients(preview, width, height)
  let dot = 0
  let firstEnergy = 0
  let secondEnergy = 0
  let sum = 0
  let squaredSum = 0
  for (let i = 0; i < edges.length; i++) {
    const a = edges[i]
    const b = previewEdges[i]
    dot += a * b
    firstEnergy += a * a
    secondEnergy += b * b
    const similarity = (2 * a * b + 0.0026) / (a * a + b * b + 0.0026)
    sum += similarity
    squaredSum += similarity * similarity
  }
  const edgeSimilarity = firstEnergy && secondEnergy ? dot / Math.sqrt(firstEnergy * secondEnergy) : Number(firstEnergy === secondEnergy)
  const gmsd = Math.sqrt(Math.max(0, squaredSum / edges.length - (sum / edges.length) ** 2))
  const fidelity = 100 * (0.35 * (ssim + 1) / 2 + 0.2 * edgeSimilarity + 0.2 * (1 - gmsd) + 0.25 * Math.exp(-salient_delta_e / 20))
  const balanced_score = 2 * fidelity * craftability / (fidelity + craftability)
  return { ssim, salient_delta_e, balanced_score }
}
