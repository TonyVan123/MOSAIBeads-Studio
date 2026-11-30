import type { ConvertConfig, Health, ImageSource, Palette, PaletteList, PatternData, PreviewRequest, Sample } from './types'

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

export function getPalette(id: string, kitSize?: number | null, signal?: AbortSignal) {
  const query = kitSize == null ? '' : `?kit_size=${encodeURIComponent(kitSize)}`
  return json<Palette>(`palettes/${encodeURIComponent(id)}${query}`, { signal })
}

export async function getSampleImage(filename: string, signal?: AbortSignal): Promise<Blob> {
  return (await request(`samples/${encodeURIComponent(filename)}`, { signal })).blob()
}

export function convertImage(source: ImageSource, config: ConvertConfig, signal?: AbortSignal) {
  const body = new FormData()
  if ('file' in source) body.set('file', source.file)
  else body.set('sample_name', source.sample.filename)
  body.set('config_json', JSON.stringify(config))
  return json<PatternData>('convert', { method: 'POST', body, signal })
}

export async function exportPreview(preview: PreviewRequest): Promise<Blob> {
  const response = await request('preview/png', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(preview),
  })
  return response.blob()
}
