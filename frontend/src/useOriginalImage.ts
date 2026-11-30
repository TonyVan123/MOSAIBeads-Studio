import { useEffect, useState } from 'react'
import { getSampleImage } from './api'
import type { GridGeometry, ImageSource } from './types'

async function decode(url: string) {
  const image = new Image()
  image.src = url
  await image.decode()
  return image
}

export function useOriginalImage(source: ImageSource | undefined, crop?: GridGeometry) {
  const [result, setResult] = useState<{ source: ImageSource; crop?: GridGeometry; image: HTMLImageElement | null } | null>(null)
  useEffect(() => {
    if (!source) return
    const controller = new AbortController()
    const { signal } = controller
    const urls: string[] = []
    const load = async () => {
      const blob = 'file' in source ? source.file : await getSampleImage(source.sample, signal)
      if (signal.aborted) return
      urls.push(URL.createObjectURL(blob))
      let image = await decode(urls[0])
      if (crop && !signal.aborted) {
        const width = crop.cols * crop.pitch_x
        const height = crop.rows * crop.pitch_y
        const scale = Math.min(1, 1600 / Math.max(width, height))
        const canvas = document.createElement('canvas')
        canvas.width = Math.max(1, Math.round(width * scale))
        canvas.height = Math.max(1, Math.round(height * scale))
        const context = canvas.getContext('2d')
        if (!context) throw new Error('无法对齐原图')
        context.drawImage(image, crop.offset_x, crop.offset_y, width, height, 0, 0, canvas.width, canvas.height)
        const aligned = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve))
        if (!aligned || signal.aborted) return
        urls.push(URL.createObjectURL(aligned))
        image = await decode(urls[1])
      }
      if (!signal.aborted) setResult({ source, crop, image })
    }
    void load().catch(() => { if (!signal.aborted) setResult({ source, crop, image: null }) })
    return () => { controller.abort(); urls.forEach((url) => URL.revokeObjectURL(url)) }
  }, [source, crop])
  return result && result.source === source && result.crop === crop
    ? { image: result.image, unavailable: !result.image }
    : { image: null, unavailable: false }
}
