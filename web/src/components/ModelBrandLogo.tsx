import React from 'react';
import ai2Logo from '../assets/logos/ai2-color.svg';
import baaiLogo from '../assets/logos/baai.svg';
import gemmaLogo from '../assets/logos/gemma-color.svg';
import huggingfaceLogo from '../assets/logos/huggingface-color.svg';
import hunyuanLogo from '../assets/logos/hunyuan-color.svg';
import ibmLogo from '../assets/logos/ibm.svg';
import jinaLogo from '../assets/logos/jina-color.svg';
import lingLogo from '../assets/logos/ling-color.svg';
import liquidLogo from '../assets/logos/liquid.svg';
import microsoftLogo from '../assets/logos/microsoft-color.svg';
import mistralLogo from '../assets/logos/mistral-color.svg';
import openaiLogo from '../assets/logos/openai.svg';
import openbmbLogo from '../assets/logos/openbmb-color.svg';
import perplexityLogo from '../assets/logos/perplexity-color.svg';
import qwenLogo from '../assets/logos/qwen-color.svg';
import sensenovaLogo from '../assets/logos/sensenova-color.svg';
import smollmLogo from '../assets/logos/smollm.webp';

export type ModelLogoKey =
  | 'gemma'
  | 'qwen'
  | 'hunyuan'
  | 'liquid'
  | 'sensenova'
  | 'openbmb'
  | 'ibm'
  | 'smollm'
  | 'microsoft'
  | 'mistral'
  | 'perplexity'
  | 'baai'
  | 'jina'
  | 'ai2'
  | 'ling'
  | 'openai'
  | 'huggingface';

interface LogoSpec {
  src: string;
  alt: string;
  mono?: boolean;
  blueLift?: boolean;
  fullBleed?: boolean;
}

const LOGO_MAP: Record<ModelLogoKey, LogoSpec> = {
  gemma: { src: gemmaLogo, alt: 'Google Gemma' },
  qwen: { src: qwenLogo, alt: 'Alibaba Qwen', blueLift: true },
  hunyuan: { src: hunyuanLogo, alt: 'Tencent Hunyuan' },
  liquid: { src: liquidLogo, alt: 'Liquid AI', mono: true },
  sensenova: { src: sensenovaLogo, alt: 'SenseNova' },
  openbmb: { src: openbmbLogo, alt: 'OpenBMB MiniCPM' },
  ibm: { src: ibmLogo, alt: 'IBM Granite', mono: true },
  smollm: { src: smollmLogo, alt: 'HuggingFaceTB SmolLM', fullBleed: true },
  microsoft: { src: microsoftLogo, alt: 'Microsoft Phi' },
  mistral: { src: mistralLogo, alt: 'Mistral AI' },
  perplexity: { src: perplexityLogo, alt: 'Perplexity AI' },
  baai: { src: baaiLogo, alt: 'BAAI BGE', mono: true },
  jina: { src: jinaLogo, alt: 'Jina AI' },
  ai2: { src: ai2Logo, alt: 'AllenAI Molmo' },
  ling: { src: lingLogo, alt: 'Ant inclusionAI Ming', blueLift: true },
  openai: { src: openaiLogo, alt: 'OpenAI Whisper', mono: true },
  huggingface: { src: huggingfaceLogo, alt: 'Hugging Face' },
};

export function resolveLogoKeyForModelId(modelId: string): ModelLogoKey {
  const lower = modelId.trim().toLowerCase();
  if (lower.includes('gemma')) return 'gemma';
  if (lower.includes('qwen')) return 'qwen';
  if (lower.includes('hy-mt') || lower.includes('hunyuan') || lower.startsWith('tencent/')) {
    return 'hunyuan';
  }
  if (lower.includes('lfm') || lower.startsWith('liquidai/')) return 'liquid';
  if (lower.includes('sensenova')) return 'sensenova';
  if (lower.includes('minicpm') || lower.startsWith('openbmb/')) return 'openbmb';
  if (lower.includes('granite') || lower.startsWith('ibm-')) return 'ibm';
  if (lower.includes('smollm') || lower.startsWith('huggingfacetb/')) return 'smollm';
  if (lower.includes('phi-') || lower.startsWith('microsoft/')) return 'microsoft';
  if (lower.includes('mistral') || lower.includes('ministral')) return 'mistral';
  if (lower.includes('pplx') || lower.startsWith('perplexity')) return 'perplexity';
  if (lower.startsWith('baai/') || lower.includes('bge-')) return 'baai';
  if (lower.startsWith('jinaai/') || lower.includes('jina-')) return 'jina';
  if (lower.includes('molmo') || lower.startsWith('allenai/')) return 'ai2';
  if (lower.includes('ming-') || lower.startsWith('inclusionai/')) return 'ling';
  if (lower.includes('whisper')) return 'openai';
  return 'huggingface';
}

interface ModelBrandLogoProps {
  logoKey: ModelLogoKey;
  size?: 'xs' | 'sm' | 'md';
  active?: boolean;
  className?: string;
}

const BOX_SIZE = {
  xs: 'h-5 w-5 rounded',
  sm: 'h-7 w-7 rounded-md',
  md: 'h-8 w-8 rounded-md',
};

const IMG_SIZE = {
  xs: 'h-3.5 w-3.5',
  sm: 'h-4 w-4',
  md: 'h-5 w-5',
};

export const ModelBrandLogo: React.FC<ModelBrandLogoProps> = ({
  logoKey,
  size = 'sm',
  active = false,
  className = '',
}) => {
  const spec = LOGO_MAP[logoKey] ?? LOGO_MAP.huggingface;
  const filterClass = spec.mono
    ? 'logo-mono-invert'
    : spec.blueLift
      ? 'logo-blue-lift'
      : '';

  return (
    <span
      className={`inline-flex shrink-0 items-center justify-center overflow-hidden border transition-colors ${BOX_SIZE[size]} ${
        active
          ? 'border-brand-border bg-brand-soft/60'
          : 'border-hairline bg-subtle'
      } ${className}`}
    >
      <img
        src={spec.src}
        alt={spec.alt}
        loading="lazy"
        decoding="async"
        className={
          spec.fullBleed
            ? 'h-full w-full object-cover'
            : `${IMG_SIZE[size]} object-contain ${filterClass}`
        }
      />
    </span>
  );
};
