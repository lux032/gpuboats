import React from 'react';
import acemusicLogo from '../assets/logos/acemusic.webp';
import ai2Logo from '../assets/logos/ai2-color.svg';
import baaiLogo from '../assets/logos/baai.svg';
import baiduLogo from '../assets/logos/baidu-color.svg';
import cohereLogo from '../assets/logos/cohere-color.svg';
import deepseekLogo from '../assets/logos/deepseek-color.svg';
import fluxLogo from '../assets/logos/flux.svg';
import ganderLogo from '../assets/logos/gander-color.svg';
import gemmaLogo from '../assets/logos/gemma-color.svg';
import hidreamLogo from '../assets/logos/hidream.webp';
import huggingfaceLogo from '../assets/logos/huggingface-color.svg';
import hunyuanLogo from '../assets/logos/hunyuan-color.svg';
import ibmLogo from '../assets/logos/ibm.svg';
import ideogramLogo from '../assets/logos/ideogram.svg';
import jinaLogo from '../assets/logos/jina-color.svg';
import joyaiLogo from '../assets/logos/joyai.webp';
import kokoroLogo from '../assets/logos/kokoro.webp';
import kreaLogo from '../assets/logos/krea.svg';
import lingLogo from '../assets/logos/ling-color.svg';
import liquidLogo from '../assets/logos/liquid.svg';
import microsoftLogo from '../assets/logos/microsoft-color.svg';
import minimaxLogo from '../assets/logos/minimax-color.svg';
import mistralLogo from '../assets/logos/mistral-color.svg';
import nanbeigeLogo from '../assets/logos/nanbeige.webp';
import openaiLogo from '../assets/logos/openai.svg';
import openbmbLogo from '../assets/logos/openbmb-color.svg';
import openmossLogo from '../assets/logos/openmoss.webp';
import perplexityLogo from '../assets/logos/perplexity-color.svg';
import qwenLogo from '../assets/logos/qwen-color.svg';
import sensenovaLogo from '../assets/logos/sensenova-color.svg';
import smollmLogo from '../assets/logos/smollm.webp';
import thinkingMachinesLogo from '../assets/logos/thinkingmachines.webp';
import wanaiLogo from '../assets/logos/wanai.webp';
import zhipuLogo from '../assets/logos/zhipu-color.svg';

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
  | 'flux'
  | 'zhipu'
  | 'deepseek'
  | 'cohere'
  | 'baidu'
  | 'hidream'
  | 'nanbeige'
  | 'thinkingmachines'
  | 'kokoro'
  | 'minimax'
  | 'ideogram'
  | 'krea'
  | 'acemusic'
  | 'wanai'
  | 'joyai'
  | 'openmoss'
  | 'gander'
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
  flux: { src: fluxLogo, alt: 'Black Forest Labs FLUX', mono: true },
  zhipu: { src: zhipuLogo, alt: 'Zhipu AI GLM', blueLift: true },
  deepseek: { src: deepseekLogo, alt: 'DeepSeek' },
  cohere: { src: cohereLogo, alt: 'Cohere' },
  baidu: { src: baiduLogo, alt: 'Baidu', blueLift: true },
  hidream: { src: hidreamLogo, alt: 'HiDream-ai', fullBleed: true },
  nanbeige: { src: nanbeigeLogo, alt: 'Nanbeige', fullBleed: true },
  thinkingmachines: {
    src: thinkingMachinesLogo,
    alt: 'Thinking Machines',
    fullBleed: true,
    mono: true,
  },
  kokoro: { src: kokoroLogo, alt: 'hexgrad Kokoro', fullBleed: true },
  minimax: { src: minimaxLogo, alt: 'MiniMax' },
  ideogram: { src: ideogramLogo, alt: 'Ideogram', mono: true },
  krea: { src: kreaLogo, alt: 'Krea', mono: true },
  acemusic: { src: acemusicLogo, alt: 'ACE-Music', fullBleed: true },
  wanai: { src: wanaiLogo, alt: 'Wan-AI' },
  joyai: { src: joyaiLogo, alt: 'JD JoyAI', fullBleed: true },
  openmoss: { src: openmossLogo, alt: 'OpenMOSS' },
  gander: { src: ganderLogo, alt: 'Gander Omni', fullBleed: true },
  huggingface: { src: huggingfaceLogo, alt: 'Hugging Face' },
};

export function resolveLogoKeyForModelId(modelId: string): ModelLogoKey {
  const lower = modelId.trim().toLowerCase();
  if (lower.includes('gemma')) return 'gemma';
  if (lower.includes('qwen') || lower.startsWith('tongyi-mai/') || lower.includes('z-image')) {
    return 'qwen';
  }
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
  if (lower.includes('whisper') || lower.startsWith('openai/') || lower.includes('gpt-oss')) {
    return 'openai';
  }
  if (lower.includes('flux') || lower.startsWith('black-forest-labs/')) return 'flux';
  if (lower.startsWith('zai-org/') || lower.includes('glm-')) return 'zhipu';
  if (lower.includes('deepseek')) return 'deepseek';
  if (lower.includes('cohere')) return 'cohere';
  if (lower.startsWith('baidu/') || lower.includes('unlimited-svg')) return 'baidu';
  if (lower.includes('hidream')) return 'hidream';
  if (lower.includes('nanbeige')) return 'nanbeige';
  if (lower.startsWith('thinkingmachines/') || lower.includes('inkling')) return 'thinkingmachines';
  if (lower.includes('kokoro') || lower.startsWith('hexgrad/')) return 'kokoro';
  if (lower.startsWith('minimaxai/') || lower.includes('minimax')) return 'minimax';
  if (lower.startsWith('ideogram-ai/') || lower.includes('ideogram')) return 'ideogram';
  if (lower.startsWith('krea/') || lower.includes('krea-')) return 'krea';
  if (lower.startsWith('ace-music/') || lower.includes('ace-step')) return 'acemusic';
  if (lower.startsWith('wan-ai/') || lower.includes('wan2.')) return 'wanai';
  if (lower.startsWith('jdopensource/') || lower.includes('joyai')) return 'joyai';
  if (
    lower.startsWith('openmoss-team/') ||
    lower.startsWith('openmoss/') ||
    lower.includes('moss-vl') ||
    lower.includes('moss-image') ||
    lower.includes('moss_image')
  ) {
    return 'openmoss';
  }
  if (lower.startsWith('gander-omni/') || lower.includes('gander')) return 'gander';
  return 'huggingface';
}

interface ModelBrandLogoProps {
  logoKey: ModelLogoKey;
  size?: 'xs' | 'sm' | 'md' | 'lg';
  active?: boolean;
  className?: string;
}

const BOX_SIZE = {
  xs: 'h-5 w-5 rounded',
  sm: 'h-7 w-7 rounded-lg',
  md: 'h-8 w-8 rounded-lg',
  lg: 'h-11 w-11 rounded-xl',
};

const IMG_SIZE = {
  xs: 'h-3.5 w-3.5',
  sm: 'h-4 w-4',
  md: 'h-5 w-5',
  lg: 'h-6 w-6',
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
        decoding="async"
        className={
          spec.fullBleed
            ? `h-full w-full object-cover ${filterClass}`
            : `${IMG_SIZE[size]} object-contain ${filterClass}`
        }
      />
    </span>
  );
};
