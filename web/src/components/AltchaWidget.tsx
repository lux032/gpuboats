import {
  ArrowsClockwise,
  CheckCircle,
  CircleNotch,
  ShieldCheck,
  WarningCircle,
} from '@phosphor-icons/react';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import type { AltchaChallengeResponse, ApiClient } from '../lib/api';
import type { Locale } from '../lib/i18n';

export type AltchaStatus = 'idle' | 'fetching' | 'solving' | 'verified' | 'expired' | 'error';

interface AltchaWidgetProps {
  client: ApiClient;
  locale: Locale;
  username?: string;
  autoStart?: boolean;
  resetKey?: number;
  onVerified: (payload: string | null) => void;
}

/**
 * Self-hosted ALTCHA SHA-256 Proof-of-Work worker source.
 * Uses hardware-accelerated Web Crypto (`crypto.subtle`) on HTTPS / localhost,
 * with a compact FIPS 180-4 pure-JS fallback for explicit opt-in private LAN HTTP mode.
 */
const ALTCHA_WORKER_SOURCE = `
const K = new Uint32Array([
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
  0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
  0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
  0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
  0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
  0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
]);
const W = new Uint32Array(64);
function sha256Pure(bytes) {
  const bitLen = bytes.length * 8;
  const paddedLen = ((bytes.length + 9 + 63) >> 6) << 6;
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);
  let h0=0x6a09e667,h1=0xbb67ae85,h2=0x3c6ef372,h3=0xa54ff53a,h4=0x510e527f,h5=0x9b05688c,h6=0x1f83d9ab,h7=0x5be0cd19;
  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) W[i] = view.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = ((W[i-15]>>>7)|(W[i-15]<<25)) ^ ((W[i-15]>>>18)|(W[i-15]<<14)) ^ (W[i-15]>>>3);
      const s1 = ((W[i-2]>>>17)|(W[i-2]<<15)) ^ ((W[i-2]>>>19)|(W[i-2]<<13)) ^ (W[i-2]>>>10);
      W[i] = (W[i-16] + s0 + W[i-7] + s1) >>> 0;
    }
    let a=h0,b=h1,c=h2,d=h3,e=h4,f=h5,g=h6,h=h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e>>>6)|(e<<26)) ^ ((e>>>11)|(e<<21)) ^ ((e>>>25)|(e<<7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + K[i] + W[i]) >>> 0;
      const S0 = ((a>>>2)|(a<<30)) ^ ((a>>>13)|(a<<19)) ^ ((a>>>22)|(a<<10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h=g; g=f; f=e; e=(d + t1)>>>0; d=c; c=b; b=a; a=(t1 + t2)>>>0;
    }
    h0=(h0+a)>>>0; h1=(h1+b)>>>0; h2=(h2+c)>>>0; h3=(h3+d)>>>0;
    h4=(h4+e)>>>0; h5=(h5+f)>>>0; h6=(h6+g)>>>0; h7=(h7+h)>>>0;
  }
  const out = [h0,h1,h2,h3,h4,h5,h6,h7];
  let hex = '';
  for (let i = 0; i < 8; i++) hex += out[i].toString(16).padStart(8, '0');
  return hex;
}
function bytesToHex(buf) {
  const arr = new Uint8Array(buf);
  let hex = '';
  for (let i = 0; i < arr.length; i++) hex += arr[i].toString(16).padStart(2, '0');
  return hex;
}
self.onmessage = async (ev) => {
  const { salt, challenge, maxnumber, algorithm, signature } = ev.data;
  const encoder = new TextEncoder();
  const hasSubtle = Boolean(self.crypto && self.crypto.subtle && self.crypto.subtle.digest);
  const start = performance.now();
  try {
    for (let n = 0; n <= maxnumber; n++) {
      const data = encoder.encode(salt + String(n));
      const digest = hasSubtle
        ? bytesToHex(await self.crypto.subtle.digest('SHA-256', data))
        : sha256Pure(data);
      if (digest === challenge) {
        const took = Math.max(1, Math.round(performance.now() - start));
        const payloadObj = { algorithm, challenge, number: n, salt, signature };
        const payloadB64 = btoa(JSON.stringify(payloadObj));
        self.postMessage({ ok: true, payload: payloadB64, took });
        return;
      }
    }
    self.postMessage({ ok: false, error: 'No solution found within maxnumber' });
  } catch (err) {
    self.postMessage({ ok: false, error: String(err) });
  }
};
`;

function parseSaltExpiryMs(salt: string): number | null {
  const qIdx = salt.indexOf('?');
  if (qIdx < 0) return null;
  const params = new URLSearchParams(salt.slice(qIdx + 1));
  const raw = params.get('expires');
  if (!raw) return null;
  const sec = Number(raw);
  return Number.isFinite(sec) ? sec * 1000 : null;
}

export const AltchaWidget: React.FC<AltchaWidgetProps> = ({
  client,
  locale,
  username,
  autoStart = true,
  resetKey = 0,
  onVerified,
}) => {
  const [status, setStatus] = useState<AltchaStatus>('idle');
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const workerUrlRef = useRef<string | null>(null);
  const expiryTimerRef = useRef<number | null>(null);
  const runIdRef = useRef(0);
  const lastFetchedRef = useRef<{ username: string | undefined; resetKey: number } | null>(null);
  const verifiedRef = useRef<{ payload: string; expiresAtMs: number | null; resetKey: number } | null>(
    null
  );
  const onVerifiedRef = useRef(onVerified);
  onVerifiedRef.current = onVerified;

  const cleanup = useCallback(() => {
    if (workerRef.current) {
      workerRef.current.terminate();
      workerRef.current = null;
    }
    if (workerUrlRef.current) {
      URL.revokeObjectURL(workerUrlRef.current);
      workerUrlRef.current = null;
    }
    if (expiryTimerRef.current !== null) {
      window.clearTimeout(expiryTimerRef.current);
      expiryTimerRef.current = null;
    }
  }, []);

  const startSolve = useCallback(
    async (force = false) => {
      const normalizedUser = username?.trim() || undefined;
      const curVerified = verifiedRef.current;
      // Reuse valid unexpired challenge when only resetKey did not change and not forced (P2-03)
      if (
        !force &&
        curVerified &&
        curVerified.resetKey === resetKey &&
        (curVerified.expiresAtMs === null || curVerified.expiresAtMs - Date.now() > 15_000) &&
        lastFetchedRef.current?.username === normalizedUser
      ) {
        const myReuseRun = ++runIdRef.current;
        if (expiryTimerRef.current !== null) {
          window.clearTimeout(expiryTimerRef.current);
          expiryTimerRef.current = null;
        }
        if (curVerified.expiresAtMs !== null) {
          const msLeft = Math.max(1000, curVerified.expiresAtMs - Date.now() - 3000);
          expiryTimerRef.current = window.setTimeout(() => {
            if (runIdRef.current !== myReuseRun) return;
            verifiedRef.current = null;
            setStatus('expired');
            onVerifiedRef.current(null);
          }, msLeft);
        }
        setStatus('verified');
        onVerifiedRef.current(curVerified.payload);
        return;
      }

      cleanup();
      const myRun = ++runIdRef.current;
      lastFetchedRef.current = { username: normalizedUser, resetKey };
      verifiedRef.current = null;
      setStatus('fetching');
      setErrMsg(null);
      setElapsedMs(null);
      onVerifiedRef.current(null);

      let challenge: AltchaChallengeResponse;
      try {
        challenge = await client.getAuthChallenge(normalizedUser);
      } catch (err) {
        if (runIdRef.current !== myRun) return;
        setStatus('error');
        setErrMsg(
          err instanceof Error
            ? err.message
            : locale === 'zh'
              ? '无法获取安全验证挑战'
              : 'Unable to fetch challenge'
        );
        return;
      }

      if (runIdRef.current !== myRun) return;
      setStatus('solving');

      const blob = new Blob([ALTCHA_WORKER_SOURCE], { type: 'application/javascript' });
      const url = URL.createObjectURL(blob);
      workerUrlRef.current = url;
      const worker = new Worker(url);
      workerRef.current = worker;

      worker.onmessage = (
        ev: MessageEvent<{ ok: boolean; payload?: string; took?: number; error?: string }>
      ) => {
        if (runIdRef.current !== myRun) return;
        cleanup();
        if (ev.data.ok && ev.data.payload) {
          const expMs = parseSaltExpiryMs(challenge.salt);
          verifiedRef.current = { payload: ev.data.payload, expiresAtMs: expMs, resetKey };
          setStatus('verified');
          setElapsedMs(ev.data.took ?? null);
          onVerifiedRef.current(ev.data.payload);

          if (expMs !== null) {
            const msLeft = Math.max(1000, expMs - Date.now() - 3000);
            expiryTimerRef.current = window.setTimeout(() => {
              if (runIdRef.current !== myRun) return;
              verifiedRef.current = null;
              setStatus('expired');
              onVerifiedRef.current(null);
            }, msLeft);
          }
        } else {
          verifiedRef.current = null;
          setStatus('error');
          setErrMsg(ev.data.error ?? 'Verification failed');
          onVerifiedRef.current(null);
        }
      };

      worker.onerror = (ev) => {
        if (runIdRef.current !== myRun) return;
        cleanup();
        verifiedRef.current = null;
        setStatus('error');
        setErrMsg(ev.message || 'Worker error');
        onVerifiedRef.current(null);
      };

      worker.postMessage(challenge);
    },
    [cleanup, client, locale, resetKey, username]
  );

  useEffect(() => {
    if (autoStart) {
      void startSolve(false);
    } else {
      cleanup();
      verifiedRef.current = null;
      setStatus('idle');
      onVerifiedRef.current(null);
    }
    return () => {
      runIdRef.current += 1;
      cleanup();
    };
  }, [autoStart, resetKey, startSolve, cleanup]);

  const interactive = status === 'idle' || status === 'expired' || status === 'error';

  return (
    <div
      data-testid="altcha-widget"
      data-altcha-state={status}
      className={`rounded-xl border px-3.5 py-2.5 transition-colors ${
        status === 'verified'
          ? 'border-ok/35 bg-ok-soft/45'
          : status === 'error' || status === 'expired'
            ? 'border-warn/40 bg-warn-soft/50'
            : 'border-hairline bg-subtle/50'
      }`}
    >
      <div className="flex items-center justify-between gap-3">
        <button
          type="button"
          disabled={!interactive}
          onClick={() => void startSolve(true)}
          className={`flex items-center gap-2.5 text-left min-w-0 flex-1 ${
            interactive ? 'cursor-pointer' : 'cursor-default'
          }`}
        >
          <span className="flex h-5 w-5 shrink-0 items-center justify-center">
            {status === 'fetching' || status === 'solving' ? (
              <CircleNotch className="h-4 w-4 animate-spin text-brand" />
            ) : status === 'verified' ? (
              <CheckCircle className="h-4.5 w-4.5 text-ok" weight="fill" />
            ) : status === 'error' || status === 'expired' ? (
              <WarningCircle className="h-4.5 w-4.5 text-warn" weight="fill" />
            ) : (
              <span className="h-4 w-4 rounded border border-border-strong bg-surface" />
            )}
          </span>
          <span className="min-w-0">
            <span className="block truncate text-[13.5px] font-medium text-ink">
              {status === 'fetching'
                ? locale === 'zh'
                  ? '正在获取自托管安全挑战...'
                  : 'Fetching ALTCHA challenge...'
                : status === 'solving'
                  ? locale === 'zh'
                    ? '正在完成本地 PoW 安全计算...'
                    : 'Solving local proof-of-work...'
                  : status === 'verified'
                    ? locale === 'zh'
                      ? `人机安全验证已通过${elapsedMs ? ` · ${elapsedMs}ms` : ''}`
                      : `Verified locally${elapsedMs ? ` · ${elapsedMs}ms` : ''}`
                    : status === 'expired'
                      ? locale === 'zh'
                        ? '安全验证已过期，点击刷新'
                        : 'Challenge expired — click to refresh'
                      : status === 'error'
                        ? locale === 'zh'
                          ? '验证未完成，点击重试'
                          : 'Verification failed — click to retry'
                        : locale === 'zh'
                          ? '点击完成自托管人机安全验证'
                          : 'Verify you are human'}
            </span>
            {status === 'error' && errMsg && (
              <span className="block truncate text-xs text-danger mt-0.5">{errMsg}</span>
            )}
          </span>
        </button>

        <div className="flex items-center gap-1.5 shrink-0">
          <span
            className="inline-flex items-center gap-1 rounded-md border border-hairline bg-surface px-1.5 py-0.5 font-mono text-[11px] text-muted"
            title={
              locale === 'zh'
                ? '纯自托管 ALTCHA SHA-256 工作量证明，零外部云依赖'
                : 'Self-hosted ALTCHA SHA-256 PoW, zero third-party requests'
            }
          >
            <ShieldCheck className="h-3 w-3 text-brand" weight="duotone" />
            ALTCHA
          </span>
          <button
            type="button"
            onClick={() => void startSolve(true)}
            aria-label={locale === 'zh' ? '刷新安全挑战' : 'Refresh challenge'}
            title={locale === 'zh' ? '刷新安全挑战' : 'Refresh challenge'}
            className="rounded-lg p-1 text-muted hover:bg-surface hover:text-ink transition-colors cursor-pointer"
          >
            <ArrowsClockwise
              className={`h-3.5 w-3.5 ${
                status === 'fetching' || status === 'solving' ? 'animate-spin text-brand' : ''
              }`}
            />
          </button>
        </div>
      </div>
    </div>
  );
};
