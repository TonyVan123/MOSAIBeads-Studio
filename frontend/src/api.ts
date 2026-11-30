import type { ConvertConfig, ExportFormat, ExportOptions, GridDetection, GridGeometry, GridMode, Health, ImageSource, ImportedPattern, Palette, PaletteList, PatternData, PreviewRequest, Sample, TuningResult, VisionEngine } from './types'

async function request(path: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(`/api/${path}`, options)
  if (response.ok) return response

  const body = await response.json().catch(() => null)
  const detail: unknown = body?.detail
  if (typeof detail === 'string') throw new Error(detail)
  if (Array.isArray(detail)) {
    throw new Error(detail.map((item) => `${item.loc?.join('.') ?? ''} ${item.msg ?? ''}`.trim()).join(' · '))
  }
  throw new Error(`请求失败（HTTP ${response.status}）`)
}

async function json<T>(path: string, options?: RequestInit): Promise<T> {
  return (await request(path, options)).json()
}

export const getHealth = (signal?: AbortSignal) => json<Health>('health', { signal })
export const getPalettes = (signal?: AbortSignal) => json<PaletteList>('palettes', { signal })
export const getSamples = (signal?: AbortSignal) => json<Sample[]>('samples', { signal })
export const getGridSamples = (signal?: AbortSignal) => json<Sample[]>('grid/samples', { signal })

export function getPalette(id: string, kitSize?: number | null, signal?: AbortSignal) {
  const query = kitSize == null ? '' : `?kit_size=${encodeURIComponent(kitSize)}`
  return json<Palette>(`palettes/${encodeURIComponent(id)}${query}`, { signal })
}

export async function getSampleImage(sample: Sample, signal?: AbortSignal): Promise<Blob> {
  const collection = sample.parser_mode ? 'grid/samples' : 'samples'
  return (await request(`${collection}/${encodeURIComponent(sample.filename)}`, { signal })).blob()
}

function imageForm(source: ImageSource, config?: ConvertConfig) {
  const body = new FormData()
  if ('file' in source) body.set('file', source.file)
  else body.set('sample_name', source.sample.filename)
  if (config) body.set('config_json', JSON.stringify(config))
  return body
}

export function convertImage(source: ImageSource, config: ConvertConfig, signal?: AbortSignal) {
  const body = imageForm(source, config)
  return json<PatternData>('convert', { method: 'POST', body, signal })
}

export function tuneImage(source: ImageSource, config: ConvertConfig, locks: (keyof ConvertConfig)[], engine: VisionEngine, signal?: AbortSignal) {
  const body = imageForm(source, config)
  body.set('locked_fields', JSON.stringify(locks))
  body.set('vision_engine', engine)
  return json<TuningResult>('tune', { method: 'POST', body, signal })
}

export function detectGrid(source: ImageSource, mode: GridMode, signal?: AbortSignal) {
  const body = imageForm(source)
  body.set('mode', mode)
  return json<GridDetection>('grid/detect', { method: 'POST', body, signal })
}

export function parseGrid(source: ImageSource, mode: GridMode, grid: GridGeometry, config: ConvertConfig, signal?: AbortSignal) {
  const body = imageForm(source, config)
  body.set('mode', mode)
  body.set('grid_json', JSON.stringify(grid))
  return json<PatternData>('grid/parse', { method: 'POST', body, signal })
}

export async function exportPreview(preview: PreviewRequest): Promise<Blob> {
  const response = await request('preview/png', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(preview),
  })
  return response.blob()
}

export async function exportPattern(format: ExportFormat, options: ExportOptions, signal: AbortSignal) {
  const response = await request(`export/${format}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(options), signal,
  })
  const filename = response.headers.get('content-disposition')?.match(/filename="([^"]+)"/)?.[1]
  return { blob: await response.blob(), filename: filename ?? `mosaibeads.${format}` }
}

export function importWorkbook(file: File, fallbackPalette: string, signal: AbortSignal) {
  const body = new FormData()
  body.set('file', file)
  if (fallbackPalette) body.set('fallback_palette_id', fallbackPalette)
  return json<ImportedPattern>('import/xlsx', { method: 'POST', body, signal })
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
