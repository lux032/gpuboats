import {
  Eye,
  EyeSlash,
  Key,
  LockKey,
  Moon,
  ShieldCheck,
  Sun,
  TerminalWindow,
  WarningCircle,
} from '@phosphor-icons/react';
import React, { useEffect, useState } from 'react';
import {
  type ApiClient,
  ApiError,
  type AuthMeResponse,
  type AuthStatusResponse,
} from '../lib/api';
import type { Locale } from '../lib/i18n';
import { AltchaWidget } from './AltchaWidget';
import { BrandMark, BrandWordmark } from './BrandMark';
import { Button, Card, ErrorNotice } from './ui/primitives';

interface AuthScreenProps {
  client: ApiClient;
  status: AuthStatusResponse;
  locale: Locale;
  dark: boolean;
  onToggleLocale: () => void;
  onToggleDark: () => void;
  onAuthenticated: (me: AuthMeResponse) => void;
}

export const AuthScreen: React.FC<AuthScreenProps> = ({
  client,
  status,
  locale,
  dark,
  onToggleLocale,
  onToggleDark,
  onAuthenticated,
}) => {
  const isSetup = status.needs_setup;
  const blockedByHttp = !status.transport_secure && !status.allow_insecure_http_auth;

  // Shared fields
  const [username, setUsername] = useState(isSetup ? 'admin' : '');
  const [settledUsername, setSettledUsername] = useState(isSetup ? 'admin' : '');
  const [displayName, setDisplayName] = useState(isSetup ? 'Administrator' : '');

  // Debounce username changes so ALTCHA never spams /api/v1/auth/challenge per keystroke (P2-03)
  useEffect(() => {
    if (isSetup) return;
    const timer = window.setTimeout(() => {
      setSettledUsername(username.trim());
    }, 600);
    return () => window.clearTimeout(timer);
  }, [username, isSetup]);
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [setupToken, setSetupToken] = useState('');
  const [rememberMe, setRememberMe] = useState(true);
  const [showPassword, setShowPassword] = useState(false);

  // ALTCHA & submit state
  const [altchaPayload, setAltchaPayload] = useState<string | null>(null);
  const [altchaResetKey, setAltchaResetKey] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const zh = locale === 'zh';

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (blockedByHttp) return;
    setErrorMsg(null);

    if (isSetup) {
      if (status.setup_requires_token && !setupToken.trim()) {
        setErrorMsg(
          zh
            ? '请先填入 $DATA_DIR/.setup_token 文件中的一次性初始化令牌'
            : 'Please enter the one-time Setup Token from $DATA_DIR/.setup_token'
        );
        return;
      }
      if (password.length < 10) {
        setErrorMsg(zh ? '管理员密码长度至少为 10 位' : 'Password must be at least 10 characters');
        return;
      }
      if (password !== confirmPassword) {
        setErrorMsg(zh ? '两次输入的密码不一致' : 'Passwords do not match');
        return;
      }
    }

    if (!isSetup && status.altcha_enabled && username.trim() !== settledUsername) {
      setSettledUsername(username.trim());
      setAltchaPayload(null);
      setErrorMsg(
        zh
          ? '正在按最新用户名同步安全验证，请稍候 1 秒后重试'
          : 'Syncing security challenge for updated username; please retry in a moment'
      );
      return;
    }

    if (status.altcha_enabled && !altchaPayload) {
      setErrorMsg(
        zh ? '请等待自托管 ALTCHA 安全验证完成' : 'Please wait for ALTCHA verification to finish'
      );
      return;
    }

    setSubmitting(true);
    try {
      const me = isSetup
        ? await client.setupAdmin({
            username: username.trim(),
            display_name: displayName.trim() || username.trim(),
            password,
            setup_token: setupToken.trim() || undefined,
            altcha_payload: altchaPayload ?? undefined,
          })
        : await client.login({
            username: username.trim(),
            password,
            remember_me: rememberMe,
            altcha_payload: altchaPayload ?? undefined,
          });
      onAuthenticated(me);
    } catch (err) {
      let friendly = err instanceof Error ? err.message : String(err);
      if (err instanceof ApiError) {
        switch (err.errorCode) {
          case 'INVALID_CREDENTIALS':
            friendly = zh ? '用户名或密码错误' : 'Invalid username or password';
            break;
          case 'AUTH_RATE_LIMITED':
            friendly = zh
              ? '尝试过于频繁，请稍后重试（已启用自适应防撞库保护）'
              : 'Too many attempts; temporarily locked by adaptive rate limiter';
            break;
          case 'CHALLENGE_EXPIRED':
          case 'CHALLENGE_REPLAYED':
          case 'CHALLENGE_DIFFICULTY_TOO_LOW':
            friendly = zh
              ? '安全验证已过期或需要刷新，已自动重新生成挑战，请再次提交'
              : 'Verification refreshed due to expiry or adaptive difficulty; please submit again';
            break;
          case 'SETUP_TOKEN_INVALID':
            friendly = zh
              ? '初始化 Setup Token 无效，请核对 $DATA_DIR/.setup_token 文件内容'
              : 'Invalid Setup Token; verify the contents of $DATA_DIR/.setup_token';
            break;
          case 'SETUP_ALREADY_COMPLETED':
            friendly = zh
              ? '管理员已初始化完成，请刷新页面直接登录'
              : 'Administrator already initialized; reload to sign in';
            break;
          default:
            break;
        }
      }
      setErrorMsg(friendly);
      setAltchaPayload(null);
      setAltchaResetKey((k) => k + 1);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      data-testid="auth-screen"
      className="min-h-screen bg-zen-canvas text-ink flex flex-col justify-between px-4 py-6"
    >
      {/* Top minimal utility strip */}
      <header className="w-full max-w-5xl mx-auto flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="relative flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-hairline bg-surface shadow-xs">
            <BrandMark className="h-[18px] w-[18px]" beaconClassName="fill-brand" />
          </span>
          <BrandWordmark size="md" />
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleLocale}
            className="h-9 rounded-full border border-transparent px-3 font-mono text-[13px] font-medium text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
          >
            {zh ? 'EN' : '中文'}
          </button>
          <button
            type="button"
            onClick={onToggleDark}
            aria-label="Toggle theme"
            className="flex h-9 w-9 items-center justify-center rounded-full border border-transparent text-muted hover:border-hairline hover:bg-surface hover:text-ink transition-colors cursor-pointer"
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      {/* Center Auth Card */}
      <main className={`w-full mx-auto my-4 ${isSetup ? 'max-w-[500px]' : 'max-w-[432px]'}`}>
        <Card className={`${isSetup ? 'p-5 sm:p-6 space-y-3.5' : 'p-6 sm:p-7 space-y-5'} animate-panel`}>
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-subtle/70 px-2.5 py-1 text-xs font-medium text-secondary">
              <LockKey className="h-3.5 w-3.5 text-brand" weight="duotone" />
              {isSetup
                ? zh
                  ? '首次安全初始化'
                  : 'Initial Setup'
                : zh
                  ? '控制平面认证'
                  : 'Control Plane Sign-In'}
            </div>
            <h1 className="text-[22px] font-semibold tracking-[-0.025em] text-ink">
              {isSetup
                ? zh
                  ? '创建首位管理员账号'
                  : 'Create Primary Administrator'
                : zh
                  ? '登录 GPU.Boats'
                  : 'Sign in to GPU.Boats'}
            </h1>
            <p className="text-sm text-muted leading-relaxed">
              {isSetup
                ? zh
                  ? '创建管理员账号后即可通过账号密码管理算力平台与团队成员。'
                  : 'Initialize the first administrator to manage compute platforms and team access.'
                : zh
                  ? '请输入管理员或团队成员账号密码，验证通过后将自动建立安全会话。'
                  : 'Sign in with your username and password to open a secure HttpOnly session.'}
            </p>
          </div>

          {/* Transport security warning/blocker */}
          {blockedByHttp && (
            <ErrorNotice
              title={zh ? '需要 HTTPS 安全连接' : 'HTTPS Required'}
              message={
                zh
                  ? '出于凭证安全策略，非本机回环地址禁止通过明文 HTTP 登录。请通过 Caddy HTTPS（TLS 1.3）或 SSH 本地隧道（127.0.0.1）访问；内网测试如需临时放行，请显式配置 GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=true。'
                  : 'Non-loopback plain HTTP password authentication is disabled by default. Access via Caddy HTTPS (TLS 1.3) or localhost SSH tunnel, or set GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=true for private LAN testing.'
              }
            />
          )}

          {!status.transport_secure && status.allow_insecure_http_auth && (
            <div className="flex items-start gap-2.5 rounded-xl border border-warn/35 bg-warn-soft/50 px-3.5 py-2.5 text-[13px] text-secondary">
              <WarningCircle className="h-4 w-4 text-warn shrink-0 mt-0.5" weight="fill" />
              <span>
                {zh
                  ? '当前处于明文 HTTP 内网测试模式，生产公网部署请务必通过 Caddy HTTPS 访问。'
                  : 'Plain HTTP LAN testing mode is enabled. Use Caddy HTTPS for production deployments.'}
              </span>
            </div>
          )}

          {isSetup && status.setup_requires_token && (
            <div className="rounded-xl border border-hairline bg-subtle/60 px-3.5 py-3 text-[13px] text-secondary space-y-1">
              <div className="flex items-center gap-1.5 font-medium text-ink">
                <TerminalWindow className="h-3.5 w-3.5 text-brand" weight="duotone" />
                <span>{zh ? '如何获取一次性 Setup Token？' : 'Where to find the Setup Token?'}</span>
              </div>
              <p className="leading-relaxed">
                {zh
                  ? '为防止公网抢注管理员，首次启动已在宿主机/容器内生成 0600 权限文件 $DATA_DIR/.setup_token（不会输出到日志），初始化完成后将自动销毁。'
                  : 'Saved with 0600 permissions at $DATA_DIR/.setup_token (never printed to logs). Automatically destroyed after setup completes.'}
              </p>
            </div>
          )}

          {errorMsg && (
            <ErrorNotice
              title={isSetup ? (zh ? '初始化未完成' : 'Setup Failed') : zh ? '登录失败' : 'Sign-In Failed'}
              message={errorMsg}
              onDismiss={() => setErrorMsg(null)}
            />
          )}

          <form onSubmit={(e) => void handleSubmit(e)} className={isSetup ? 'space-y-3' : 'space-y-4'}>
            {isSetup && status.setup_requires_token && (
              <div className="space-y-1">
                <label
                  htmlFor="setup-token"
                  className="block text-[13px] font-medium text-secondary"
                >
                  {zh ? '一次性 Setup Token' : 'One-Time Setup Token'}
                </label>
                <div className="relative">
                  <Key className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted" />
                  <input
                    id="setup-token"
                    data-testid="setup-token-input"
                    type="text"
                    required
                    disabled={blockedByHttp || submitting}
                    value={setupToken}
                    onChange={(e) => setSetupToken(e.target.value)}
                    placeholder="gb_setup_..."
                    autoComplete="off"
                    className="w-full rounded-xl border border-hairline bg-canvas pl-9 pr-3 py-2 font-mono text-sm text-ink placeholder:text-muted/70 focus:border-brand focus:outline-none"
                  />
                </div>
              </div>
            )}

            <div className={isSetup ? 'grid grid-cols-1 sm:grid-cols-2 gap-3' : 'space-y-1.5'}>
              <div className="space-y-1">
                <label
                  htmlFor="auth-username"
                  className="block text-[13px] font-medium text-secondary"
                >
                  {zh ? '用户名' : 'Username'}
                </label>
                <input
                  id="auth-username"
                  data-testid={isSetup ? 'setup-username-input' : 'login-username-input'}
                  type="text"
                  required
                  disabled={blockedByHttp || submitting}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  onBlur={() => {
                    if (!isSetup) setSettledUsername(username.trim());
                  }}
                  placeholder={isSetup ? 'admin' : zh ? '输入用户名' : 'Enter username'}
                  autoComplete="username"
                  className="w-full rounded-xl border border-hairline bg-canvas px-3.5 py-2 text-sm text-ink placeholder:text-muted/70 focus:border-brand focus:outline-none"
                />
              </div>

              {isSetup && (
                <div className="space-y-1">
                  <label
                    htmlFor="setup-display-name"
                    className="block text-[13px] font-medium text-secondary"
                  >
                    {zh ? '显示名称' : 'Display Name'}
                  </label>
                  <input
                    id="setup-display-name"
                    data-testid="setup-display-input"
                    type="text"
                    required
                    disabled={blockedByHttp || submitting}
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                    placeholder={zh ? '如：系统管理员' : 'e.g. Workspace Admin'}
                    className="w-full rounded-xl border border-hairline bg-canvas px-3.5 py-2 text-sm text-ink placeholder:text-muted/70 focus:border-brand focus:outline-none"
                  />
                </div>
              )}
            </div>

            <div className={isSetup ? 'grid grid-cols-1 sm:grid-cols-2 gap-3' : 'space-y-1.5'}>
              <div className="space-y-1">
                <label
                  htmlFor="auth-password"
                  className="block text-[13px] font-medium text-secondary"
                >
                  {zh ? '密码' : 'Password'}
                  {isSetup && (
                    <span className="ml-1 font-normal text-muted">
                      ({zh ? '≥10位' : '≥10'})
                    </span>
                  )}
                </label>
                <div className="relative">
                  <input
                    id="auth-password"
                    data-testid={isSetup ? 'setup-password-input' : 'login-password-input'}
                    type={showPassword ? 'text' : 'password'}
                    required
                    minLength={isSetup ? 10 : 1}
                    maxLength={128}
                    disabled={blockedByHttp || submitting}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={zh ? '输入密码' : 'Enter password'}
                    autoComplete={isSetup ? 'new-password' : 'current-password'}
                    className="w-full rounded-xl border border-hairline bg-canvas pl-3.5 pr-10 py-2 text-sm text-ink placeholder:text-muted/70 focus:border-brand focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword((v) => !v)}
                    aria-label={showPassword ? 'Hide password' : 'Show password'}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-lg p-1 text-muted hover:text-ink cursor-pointer"
                  >
                    {showPassword ? <EyeSlash className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              {isSetup && (
                <div className="space-y-1">
                  <label
                    htmlFor="setup-confirm-password"
                    className="block text-[13px] font-medium text-secondary"
                  >
                    {zh ? '确认密码' : 'Confirm Password'}
                  </label>
                  <input
                    id="setup-confirm-password"
                    data-testid="setup-confirm-password-input"
                    type={showPassword ? 'text' : 'password'}
                    required
                    minLength={10}
                    maxLength={128}
                    disabled={blockedByHttp || submitting}
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder={zh ? '再次输入密码' : 'Re-enter password'}
                    autoComplete="new-password"
                    className="w-full rounded-xl border border-hairline bg-canvas px-3.5 py-2 text-sm text-ink placeholder:text-muted/70 focus:border-brand focus:outline-none"
                  />
                </div>
              )}
            </div>

            {!isSetup && (
              <label className="flex items-center gap-2 text-[13.5px] text-secondary cursor-pointer select-none">
                <input
                  type="checkbox"
                  data-testid="login-remember-checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="h-4 w-4 rounded border-hairline accent-brand cursor-pointer"
                />
                <span>{zh ? '记住此设备（7 天免重复登录）' : 'Remember this device (7 days)'}</span>
              </label>
            )}

            {status.altcha_enabled && !blockedByHttp && (
              <AltchaWidget
                client={client}
                locale={locale}
                username={!isSetup ? settledUsername || undefined : undefined}
                resetKey={altchaResetKey}
                onVerified={setAltchaPayload}
              />
            )}

            <Button
              type="submit"
              variant="primary"
              data-testid={isSetup ? 'setup-submit-btn' : 'login-submit-btn'}
              disabled={
                blockedByHttp ||
                submitting ||
                (status.altcha_enabled && !altchaPayload)
              }
              className="w-full"
            >
              {submitting
                ? zh
                  ? '正在验证并登录...'
                  : 'Authenticating...'
                : isSetup
                  ? zh
                    ? '创建管理员并进入控制台'
                    : 'Create Administrator'
                  : zh
                    ? '登录控制台'
                    : 'Sign In'}
            </Button>
          </form>

          <div className="border-t border-hairline pt-3.5 flex items-start gap-2 text-xs text-muted leading-relaxed">
            <ShieldCheck className="h-4 w-4 shrink-0 text-muted mt-0.5" weight="duotone" />
            <span>
              {zh
                ? '本控制台采用 Argon2id 密码哈希、HttpOnly Session Cookie 与纯自托管 ALTCHA PoW 保护；CLI、FastMCP 与外部应用请使用登录后在「接入集成」签发的 Bearer API Key。'
                : 'Protected by Argon2id, HttpOnly session cookies, CSRF guards, and self-hosted ALTCHA PoW. CLI, FastMCP, and SDKs use scoped Bearer API keys issued under Integrations.'}
            </span>
          </div>
        </Card>
      </main>

      <footer className="w-full max-w-5xl mx-auto text-center text-xs text-muted">
        GPU.Boats · Self-Hosted AI Native GPU Control Plane
      </footer>
    </div>
  );
};
