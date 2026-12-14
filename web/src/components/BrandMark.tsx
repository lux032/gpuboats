import React from 'react';

interface BrandMarkProps {
  /** SVG size class, e.g. "h-4 w-4" or "h-4.5 w-4.5" */
  className?: string;
  /** Tailwind fill class for the GPU core beacon dot */
  beaconClassName?: string;
}

/**
 * GPU.Boats minimalist geometric brand mark:
 * sleek architectural boat hull + angled compute sail + GPU core status beacon.
 */
export const BrandMark: React.FC<BrandMarkProps> = ({
  className = 'h-4 w-4',
  beaconClassName = 'fill-brand',
}) => (
  <svg viewBox="0 0 24 24" className={className} aria-hidden="true">
    {/* Architectural vessel hull */}
    <path
      d="M3.2 13.8H20.8L17.9 18.4H6.1L3.2 13.8Z"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.85"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="text-ink"
    />
    {/* Minimal compute sail / prow fin */}
    <path
      d="M12 13.8V5.2L18.3 10.8"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.85"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="text-ink"
    />
    {/* GPU compute core / navigation beacon */}
    <circle cx="7.4" cy="9.2" r="2.15" className={beaconClassName} />
  </svg>
);

interface BrandWordmarkProps {
  size?: 'sm' | 'md';
}

export const BrandWordmark: React.FC<BrandWordmarkProps> = ({ size = 'sm' }) => (
  <span
    className={
      size === 'md'
        ? 'text-[16px] font-semibold tracking-[-0.02em] text-ink'
        : 'text-[15.5px] font-semibold tracking-[-0.02em] text-ink'
    }
  >
    GPU<span className="text-muted font-normal">.Boats</span>
  </span>
);
