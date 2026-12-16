import type { QuantizationType, SiteModelSpec, TaskType } from './models';

export const BYTES_PER_PARAM: Record<QuantizationType, number> = {
  fp32: 4.0,
  fp16: 2.0,
  bf16: 2.0,
  fp8: 1.0,
  'awq-4bit': 0.55,
  q4: 0.55,
};

export interface AcceleratorSpec {
  name: 'T4' | 'L4' | 'A100' | 'G4' | 'H100';
  vramGb: number;
  cuPerHour: number;
  supportsFp8: boolean;
  supportsBf16: boolean;
  archNote: string;
}

export const ACCELERATOR_SPECS: AcceleratorSpec[] = [
  { name: 'T4', vramGb: 16, cuPerHour: 1.96, supportsFp8: false, supportsBf16: false, archNote: 'Turing SM75' },
  { name: 'L4', vramGb: 24, cuPerHour: 4.82, supportsFp8: true, supportsBf16: true, archNote: 'Ada SM89' },
  { name: 'A100', vramGb: 40, cuPerHour: 11.77, supportsFp8: false, supportsBf16: true, archNote: 'Ampere SM80' },
  { name: 'G4', vramGb: 96, cuPerHour: 10.5, supportsFp8: true, supportsBf16: true, archNote: 'Blackwell SM120' },
  { name: 'H100', vramGb: 80, cuPerHour: 22.0, supportsFp8: true, supportsBf16: true, archNote: 'Hopper SM90' },
];

export const GPU_CU_PER_HOUR: Record<string, number> = {
  CPU: 0.1,
  T4: 1.96,
  L4: 4.82,
  G4: 10.5,
  A100: 11.77,
  H100: 22.0,
};

export function formatEst15MinCu(gpu: string): string {
  const rate = GPU_CU_PER_HOUR[gpu] ?? 4.82;
  const cu15 = (rate * 15) / 60;
  return cu15 < 0.1 ? `~${cu15.toFixed(2)} CU/15m` : `~${cu15.toFixed(1)} CU/15m`;
}

export interface EstimateInput {
  model?: SiteModelSpec | null;
  paramsB: number;
  quantization: QuantizationType;
  taskType: TaskType;
  contextLength: number;
  batchSize: number;
  estimatedMinutes: number;
}

export interface AcceleratorFitResult {
  accelerator: AcceleratorSpec['name'];
  vramGb: number;
  cuPerHour: number;
  estimatedJobCu: number;
  runsPer100Cu: number;
  status: 'recommended' | 'fits' | 'incompatible_arch' | 'oom';
  reasonEn: string;
  reasonZh: string;
}

export interface EstimateFitResult {
  weightsGb: number;
  kvCacheGb: number;
  overheadGb: number;
  totalVramGb: number;
  tieredOffload: boolean;
  recommendedAccelerator: AcceleratorSpec['name'] | null;
  accelerators: AcceleratorFitResult[];
  suggestionEn: string | null;
  suggestionZh: string | null;
}

const round2 = (n: number) => Math.round(n * 100) / 100;
const round3 = (n: number) => Math.round(n * 1000) / 1000;

export function estimateModelFit(input: EstimateInput): EstimateFitResult {
  const quant = input.quantization;
  const bytesPerParam = BYTES_PER_PARAM[quant] ?? 0.55;
  const tieredMap = input.model?.tieredVramGb ?? {};
  const numLayers = input.model?.numLayers ?? 32;
  const numKvHeads = input.model?.numKvHeads ?? 8;
  const headDim = input.model?.headDim ?? 128;

  let weightsGb: number;
  let kvCacheGb: number;
  let totalVramGb: number;
  let tieredOffload = false;

  if (tieredMap && Object.prototype.hasOwnProperty.call(tieredMap, quant)) {
    tieredOffload = true;
    totalVramGb = tieredMap[quant];
    weightsGb = round2(Math.max(0.5, totalVramGb - 1.2));
    kvCacheGb = 0.6;
  } else {
    weightsGb = round2(input.paramsB * bytesPerParam);
    if (
      input.taskType === 'embedding' ||
      input.taskType === 'rerank' ||
      input.taskType === 'audio' ||
      input.taskType === 'ocr'
    ) {
      kvCacheGb = round2(0.15 * input.batchSize * (input.contextLength / 2048));
    } else {
      const kvBytes =
        2 * numLayers * numKvHeads * headDim * input.contextLength * 2 * input.batchSize;
      kvCacheGb = round2(kvBytes / 1024 ** 3);
    }
    const rawTotal = weightsGb + kvCacheGb + 1.2;
    totalVramGb = round2(rawTotal * 1.2);
  }

  const overheadGb = round2(Math.max(0, totalVramGb - weightsGb - kvCacheGb));
  const durationHours = input.estimatedMinutes / 60;
  const accelerators: AcceleratorFitResult[] = [];
  let recommended: AcceleratorSpec['name'] | null = null;

  for (const spec of ACCELERATOR_SPECS) {
    const estCu = round3(spec.cuPerHour * durationHours);
    const runsPer100 = estCu > 0 ? Math.floor(100 / estCu) : 999;

    if (quant === 'fp8' && !spec.supportsFp8) {
      accelerators.push({
        accelerator: spec.name,
        vramGb: spec.vramGb,
        cuPerHour: spec.cuPerHour,
        estimatedJobCu: estCu,
        runsPer100Cu: runsPer100,
        status: 'incompatible_arch',
        reasonEn: `${spec.name} lacks native FP8 Tensor Cores; switch to AWQ 4-bit or L4/G4/H100.`,
        reasonZh: `${spec.name} 不支持原生 FP8 Tensor Cores，请改用 AWQ 4-bit 或换 L4/G4/H100。`,
      });
      continue;
    }

    if (quant === 'bf16' && !spec.supportsBf16) {
      accelerators.push({
        accelerator: spec.name,
        vramGb: spec.vramGb,
        cuPerHour: spec.cuPerHour,
        estimatedJobCu: estCu,
        runsPer100Cu: runsPer100,
        status: 'incompatible_arch',
        reasonEn: `${spec.name} lacks native BF16 Tensor Cores; use FP16/AWQ 4-bit or L4/A100+.`,
        reasonZh: `${spec.name} 不支持原生 BF16，请改用 FP16/AWQ 4-bit 或升级 L4/A100+。`,
      });
      continue;
    }

    if (totalVramGb > spec.vramGb) {
      accelerators.push({
        accelerator: spec.name,
        vramGb: spec.vramGb,
        cuPerHour: spec.cuPerHour,
        estimatedJobCu: estCu,
        runsPer100Cu: runsPer100,
        status: 'oom',
        reasonEn: `Needs ~${totalVramGb} GB VRAM, exceeds ${spec.name} (${spec.vramGb} GB).`,
        reasonZh: `预计需要 ~${totalVramGb} GB 显存，超出 ${spec.name}（${spec.vramGb} GB）。`,
      });
      continue;
    }

    const status = recommended === null ? 'recommended' : 'fits';
    if (recommended === null) {
      recommended = spec.name;
    }
    const headroom = (spec.vramGb - totalVramGb).toFixed(1);
    accelerators.push({
      accelerator: spec.name,
      vramGb: spec.vramGb,
      cuPerHour: spec.cuPerHour,
      estimatedJobCu: estCu,
      runsPer100Cu: runsPer100,
      status,
      reasonEn:
        status === 'recommended'
          ? `Best CU value (${estCu} CU est. for ${input.estimatedMinutes}m, ${headroom} GB headroom).`
          : `Compatible (${headroom} GB headroom).`,
      reasonZh:
        status === 'recommended'
          ? `性价比最优（${input.estimatedMinutes} 分钟约 ${estCu} CU，余量 ${headroom} GB）。`
          : `兼容可运行（显存余量 ${headroom} GB）。`,
    });
  }

  let suggestionEn: string | null = null;
  let suggestionZh: string | null = null;
  if (recommended === null) {
    if (quant === 'fp32' || quant === 'fp16' || quant === 'bf16' || quant === 'fp8') {
      suggestionEn = 'Exceeds single-GPU VRAM at current precision. Try AWQ 4-bit or shorten context.';
      suggestionZh = '当前精度超出单卡显存，请切换 AWQ 4-bit 或缩短上下文长度。';
    } else {
      suggestionEn = 'Exceeds single-GPU VRAM even at 4-bit. Reduce context length or pick a smaller variant.';
      suggestionZh = '4-bit 量化下仍超出单卡显存，请降低上下文或选择更小参数版本。';
    }
  }

  return {
    weightsGb,
    kvCacheGb,
    overheadGb,
    totalVramGb,
    tieredOffload,
    recommendedAccelerator: recommended,
    accelerators,
    suggestionEn,
    suggestionZh,
  };
}
