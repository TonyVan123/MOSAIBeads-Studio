export type RGB = readonly [number, number, number]
export type BeadCode = string | null
export type BeadGrid = BeadCode[][]
export type EditorTool = 'brush' | 'eraser' | 'eyedropper' | 'fill' | 'replace' | 'pan'
export type ImageType = 'auto' | 'portrait' | 'pet' | 'anime' | 'landscape' | 'logo'
export type BackgroundMode = 'keep' | 'floodfill' | 'remove_bg'
export type Dithering = 'none' | 'bayer' | 'floyd_steinberg'
export type GridMode = 'flat' | 'beads'
export type VisionEngine = 'math' | 'auto' | 'lpips' | 'dinov2' | 'openclip'
export type Recommendation = 'fidelity' | 'balanced' | 'craftability'

export interface Cell { col: number; row: number }

export interface BeadColor {
  code: string
  name: string
  hex: string
  rgb: RGB
}

export interface UsedColor extends BeadColor {
  count: number
  ratio: number
}

export interface PaletteSummary {
  id: string
  brand: string
  product: string
  count: number
}

export interface Palette extends PaletteSummary {
  colors: BeadColor[]
  groups_by_hue: Record<string, string[]>
  groups_by_prefix: Record<string, string[]>
}

export interface PaletteList {
  palettes: PaletteSummary[]
  mard_kits: number[]
}

export interface Health {
  status: string
  version: string
  capabilities: Record<string, boolean>
}

export interface Sample {
  filename: string
  label: string
  recommended_type: ImageType
  parser_mode?: GridMode
}

export type ImageSource = { file: File } | { sample: Sample }

export interface ConvertConfig {
  palette_id: string
  target_width: number
  max_colors: number | null
  image_type: ImageType
  bg_mode: BackgroundMode
  bg_tolerance: number
  saturation: number
  contrast: number
  gamma: number
  mard_kit_size?: number | null
  include_codes?: string[] | null
  exclude_codes?: string[]
  target_height?: number | null
  bg_color?: RGB
  lambda_dpid?: number | null
  alpha_sal?: number | null
  alpha_edge?: number | null
  alpha_line?: number | null
  slic_strength?: number | null
  edge_crispness?: number | null
  cleanup_strength?: number | null
  dithering?: Dithering | null
  dither_strength?: number | null
  face_protect?: boolean | null
}

export interface PatternMetrics {
  ssim: number
  edge_similarity: number
  gmsd: number
  mean_delta_e: number
  salient_delta_e: number
  color_count: number
  total_beads: number
  orphan_ratio: number
  fragmentation: number
  fidelity_score: number
  craftability_score: number
  balanced_score: number
  ai_score: number | null
}

export interface PatternStats {
  counts: Record<string, number>
  total_beads: number
  used_color_count: number
  used_colors: UsedColor[]
}

export interface PatternData extends PatternStats {
  width: number
  height: number
  palette_id: string
  palette_brand: string
  palette_product: string
  grid_codes: BeadGrid
  metrics: PatternMetrics
  metadata: Record<string, unknown>
}

export type ImportedPattern = Omit<PatternData, 'metrics'> & { metrics: null }
export type ExportFormat = 'png' | 'pdf' | 'csv' | 'xlsx'
export type PrintLayout = 'a4' | 'boards'
export type MajorInterval = 0 | 5 | 10

export interface ExportGrid {
  width: number
  height: number
  palette_id: string
  grid_codes: BeadGrid
}

export interface ExportOptions extends ExportGrid {
  major_every: MajorInterval
  board_guides: boolean
  pdf_layout: PrintLayout
}

export interface VisionStatus {
  requested: VisionEngine
  engine: Exclude<VisionEngine, 'auto'>
  device: 'cpu' | 'cuda'
  reason: string | null
}

export interface TuningCandidate {
  config: ConvertConfig
  pattern: PatternData
  craft_score: number
  balance_score: number
}

export interface TuningResult {
  baseline: TuningCandidate
  recommendations: Record<Recommendation, TuningCandidate>
  coarse_count: number
  final_count: number
  frontier_size: number
  scoring: VisionStatus
}

export interface GridGeometry {
  cols: number
  rows: number
  offset_x: number
  offset_y: number
  pitch_x: number
  pitch_y: number
}

export interface GridDetection {
  grid: GridGeometry
  confidence: number
  source_width: number
  source_height: number
}

export interface PreviewRequest {
  width: number
  height: number
  palette_id: string
  grid_codes: BeadGrid
  cell_size: number
  draw_grid: boolean
  draw_codes: boolean
  bg_rgb: RGB
}

export interface HoveredBead extends Cell {
  code: BeadCode
  name: string | null
}
