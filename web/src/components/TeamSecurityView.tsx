import {
  CheckCircle,
  Key,
  LockKey,
  Plus,
  ShieldCheck,
  SignOut,
  UserCircle,
  UserMinus,
  UserPlus,
  Users,
  X,
} from '@phosphor-icons/react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { ApiClient, AuthMeResponse, UserRecord, UserRole } from '../lib/api';
import type { Locale } from '../lib/i18n';
import { useFocusTrap } from '../lib/useFocusTrap';
import { Pagination, TABLE_PAGE_SIZES, useClientPagination } from './ui/Pagination';
import { Badge, Button, Card, EmptyState } from './ui/primitives';

interface TeamSecurityViewProps {
  client: ApiClient;
  locale: Locale;
  currentUser: UserRecord;
  scopes: string[];
  hasAdminScope: boolean;
  onPasswordRotated: (me: AuthMeResponse) => void;
  onLogoutAll: () => Promise<void>;
  onNotify: (tone: 'ok' | 'danger', msg: string) => void;
}

function formatTs(ms: number | null, locale: Locale): string {
  if (!ms) return locale === 'zh' ? '尚未登录' : 'Never';
  try {
    return new Date(ms).toLocaleString(locale === 'zh' ? 'zh-CN' : 'en-US', {
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return String(ms);
  }
}

export const TeamSecurityView: React.FC<TeamSecurityViewProps> = ({
  client,
  locale,
  currentUser,
  scopes,
  hasAdminScope,
  onPasswordRotated,
  onLogoutAll,
  onNotify,
}) => {
  const qc = useQueryClient();
  const zh = locale === 'zh';

  // Change own password state
  const [curPassword, setCurPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmNewPassword, setConfirmNewPassword] = useState('');
  const [changingPw, setChangingPw] = useState(false);

  // Admin create member form state
  const [createOpen, setCreateOpen] = useState(false);
  const [newUsername, setNewUsername] = useState('');
  const [newDisplay, setNewDisplay] = useState('');
  const [newMemberPw, setNewMemberPw] = useState('');
  const [newRole, setNewRole] = useState<UserRole>('member');
  const [creatingMember, setCreatingMember] = useState(false);

  // Admin reset member password modal state
  const [resetTarget, setResetTarget] = useState<UserRecord | null>(null);
  const [resetPasswordVal, setResetPasswordVal] = useState('');
  const [resettingPw, setResettingPw] = useState(false);
  const [busyUserId, setBusyUserId] = useState<string | null>(null);
  const resetModalRef = useRef<HTMLDivElement | null>(null);
  useFocusTrap(resetModalRef, Boolean(resetTarget));

  useEffect(() => {
    if (!resetTarget) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setResetTarget(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [resetTarget]);

  const usersQ = useQuery({
    queryKey: ['team-users', currentUser.id],
    queryFn: () => client.listUsers(),
    enabled: hasAdminScope,
  });

  const users = usersQ.data ?? [];
  const activeAdminCount = useMemo(
    () => users.filter((u) => u.role === 'admin' && !u.disabled).length,
    [users]
  );
  const usersPagination = useClientPagination(users, 10, TABLE_PAGE_SIZES);

  const handleChangeOwnPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newPassword.length < 10) {
      onNotify('danger', zh ? '新密码长度至少为 10 位' : 'New password must be at least 10 characters');
      return;
    }
    if (newPassword !== confirmNewPassword) {
      onNotify('danger', zh ? '两次输入的新密码不一致' : 'New passwords do not match');
      return;
    }
    setChangingPw(true);
    try {
      const updatedMe = await client.changePassword(curPassword, newPassword);
      onPasswordRotated(updatedMe);
      setCurPassword('');
      setNewPassword('');
      setConfirmNewPassword('');
      onNotify(
        'ok',
        zh
          ? '密码已更新，其余所有设备会话已吊销并已自动轮换当前会话'
          : 'Password updated; all other sessions revoked and current session rotated'
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setChangingPw(false);
    }
  };

  const handleCreateMember = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newMemberPw.length < 10) {
      onNotify('danger', zh ? '初始密码长度至少为 10 位' : 'Password must be at least 10 characters');
      return;
    }
    setCreatingMember(true);
    try {
      const created = await client.createUser({
        username: newUsername.trim(),
        display_name: newDisplay.trim() || newUsername.trim(),
        password: newMemberPw,
        role: newRole,
      });
      setNewUsername('');
      setNewDisplay('');
      setNewMemberPw('');
      setNewRole('member');
      setCreateOpen(false);
      await qc.invalidateQueries({ queryKey: ['team-users'] });
      onNotify(
        'ok',
        zh ? `已创建团队账号 @${created.username}` : `Created team user @${created.username}`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingMember(false);
    }
  };

  const handleToggleDisable = async (u: UserRecord) => {
    setBusyUserId(u.id);
    try {
      const updated = await client.updateUser(u.id, { disabled: !u.disabled });
      await qc.invalidateQueries({ queryKey: ['team-users'] });
      onNotify(
        'ok',
        updated.disabled
          ? zh
            ? `已禁用 @${updated.username} 并立即踢出其所有登录会话`
            : `Disabled @${updated.username} and revoked all active sessions`
          : zh
            ? `已重新启用 @${updated.username}`
            : `Re-enabled @${updated.username}`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusyUserId(null);
    }
  };

  const handleChangeRole = async (u: UserRecord, nextRole: UserRole) => {
    if (u.role === nextRole) return;
    setBusyUserId(u.id);
    try {
      await client.updateUser(u.id, { role: nextRole });
      await qc.invalidateQueries({ queryKey: ['team-users'] });
      onNotify(
        'ok',
        zh
          ? `已将 @${u.username} 角色更新为 ${nextRole === 'admin' ? '管理员' : '普通成员'}`
          : `Updated @${u.username} role to ${nextRole}`
      );
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setBusyUserId(null);
    }
  };

  const handleAdminResetPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!resetTarget) return;
    if (resetPasswordVal.length < 10) {
      onNotify('danger', zh ? '新密码长度至少为 10 位' : 'Password must be at least 10 characters');
      return;
    }
    setResettingPw(true);
    try {
      await client.resetUserPassword(resetTarget.id, resetPasswordVal);
      onNotify(
        'ok',
        zh
          ? `已重置 @${resetTarget.username} 的密码并吊销其全部活跃会话`
          : `Reset password for @${resetTarget.username} and revoked all sessions`
      );
      setResetTarget(null);
      setResetPasswordVal('');
    } catch (err) {
      onNotify('danger', err instanceof Error ? err.message : String(err));
    } finally {
      setResettingPw(false);
    }
  };

  return (
    <div className="space-y-6 animate-panel" data-testid="team-security-view">
      {/* Page Title */}
      <div className="space-y-1">
        <h1 className="text-[22px] font-semibold tracking-[-0.02em] text-ink">
          {hasAdminScope
            ? zh
              ? '团队与安全'
              : 'Team & Security'
            : zh
              ? '账户安全'
              : 'Account Security'}
        </h1>
        <p className="text-sm text-muted">
          {hasAdminScope
            ? zh
              ? '管理个人密码、活跃会话与团队成员权限。所有网页操作均由 HttpOnly Session Cookie、CSRF 与自托管 ALTCHA 保护。'
              : 'Manage your password, active sessions, and team member permissions.'
            : zh
              ? '修改个人登录密码、管理当前登录设备会话并查看所属权限范围。'
              : 'Update your password, revoke sessions across devices, and inspect your active permissions.'}
        </p>
      </div>

      {/* Section 1: Current Account + Change Password */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <Card className="lg:col-span-5 p-5 space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-hairline bg-brand-soft text-brand font-semibold text-base uppercase">
                {(currentUser.display_name || currentUser.username).slice(0, 1)}
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="truncate font-semibold text-ink">
                    {currentUser.display_name}
                  </span>
                  <Badge tone={currentUser.role === 'admin' ? 'brand' : 'neutral'} mono={false}>
                    {currentUser.role === 'admin'
                      ? zh
                        ? '管理员'
                        : 'Admin'
                      : zh
                        ? '成员'
                        : 'Member'}
                  </Badge>
                </div>
                <div className="font-mono text-[13px] text-muted truncate">
                  @{currentUser.username}
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2 text-[13px]">
            <div className="flex items-center justify-between text-secondary">
              <span>{zh ? '最近登录' : 'Last sign-in'}</span>
              <span className="font-mono text-ink">
                {formatTs(currentUser.last_login_at, locale)}
              </span>
            </div>
            <div className="space-y-1.5 pt-1 border-t border-hairline/70">
              <div className="text-secondary">{zh ? '当前会话权限范围' : 'Session scopes'}</div>
              <div className="flex flex-wrap gap-1.5">
                {scopes.map((sc) => (
                  <Badge key={sc} tone={sc === 'admin' ? 'brand' : 'neutral'}>
                    {sc}
                  </Badge>
                ))}
              </div>
            </div>
          </div>

          <div className="pt-1 flex flex-wrap items-center justify-between gap-2 border-t border-hairline">
            <span className="text-xs text-muted">
              {zh ? '怀疑凭证泄露时可立即吊销所有设备登录态' : 'Revoke all active web sessions immediately'}
            </span>
            <Button
              variant="secondary"
              size="sm"
              data-testid="logout-all-btn"
              onClick={() => void onLogoutAll()}
            >
              <SignOut className="h-3.5 w-3.5" />
              {zh ? '全部设备下线' : 'Sign Out All Devices'}
            </Button>
          </div>
        </Card>

        <Card className="lg:col-span-7 p-5 space-y-4">
          <div className="flex items-center gap-2">
            <LockKey className="h-4.5 w-4.5 text-brand" weight="duotone" />
            <h2 className="text-[15px] font-semibold text-ink">
              {zh ? '修改登录密码' : 'Change Password'}
            </h2>
          </div>
          <p className="text-[13px] text-muted leading-relaxed">
            {zh
              ? '修改密码后将原子吊销所有旧会话，并自动为当前浏览器轮换新的安全会话 Cookie。'
              : 'Atomically revokes all prior sessions and rotates your current session cookie.'}
          </p>

          <form onSubmit={(e) => void handleChangeOwnPassword(e)} className="space-y-3.5">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="space-y-1">
                <label htmlFor="cur-pw" className="block text-xs font-medium text-secondary">
                  {zh ? '当前密码' : 'Current Password'}
                </label>
                <input
                  id="cur-pw"
                  data-testid="change-pw-current"
                  type="password"
                  required
                  value={curPassword}
                  onChange={(e) => setCurPassword(e.target.value)}
                  autoComplete="current-password"
                  className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-sm text-ink focus:border-brand focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="new-pw" className="block text-xs font-medium text-secondary">
                  {zh ? '新密码（≥10位）' : 'New Password (≥10)'}
                </label>
                <input
                  id="new-pw"
                  data-testid="change-pw-new"
                  type="password"
                  required
                  minLength={10}
                  maxLength={128}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  autoComplete="new-password"
                  className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-sm text-ink focus:border-brand focus:outline-none"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="confirm-pw" className="block text-xs font-medium text-secondary">
                  {zh ? '确认新密码' : 'Confirm New'}
                </label>
                <input
                  id="confirm-pw"
                  data-testid="change-pw-confirm"
                  type="password"
                  required
                  minLength={10}
                  maxLength={128}
                  value={confirmNewPassword}
                  onChange={(e) => setConfirmNewPassword(e.target.value)}
                  autoComplete="new-password"
                  className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-sm text-ink focus:border-brand focus:outline-none"
                />
              </div>
            </div>
            <div className="flex justify-end">
              <Button
                type="submit"
                variant="primary"
                size="sm"
                data-testid="change-pw-submit"
                disabled={changingPw}
              >
                <CheckCircle className="h-3.5 w-3.5" />
                {changingPw
                  ? zh
                    ? '正在更新...'
                    : 'Updating...'
                  : zh
                    ? '更新密码并轮换会话'
                    : 'Update Password'}
              </Button>
            </div>
          </form>
        </Card>
      </div>

      {/* Section 2: Admin Team Member Directory */}
      {hasAdminScope && (
        <Card className="overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-4">
            <div className="flex items-center gap-2.5">
              <Users className="h-4.5 w-4.5 text-brand" weight="duotone" />
              <div>
                <h2 className="text-[15px] font-semibold text-ink">
                  {zh ? '团队成员管理' : 'Team Members'}
                </h2>
                <p className="text-xs text-muted mt-0.5">
                  {zh
                    ? '普通成员（Member）仅可运行快速开始预设模板、调用已发布端点及查看/取消本人任务；不可提交原始脚本或管理平台凭证。'
                    : 'Members can run curated templates, invoke endpoints, and manage only their own jobs/artifacts.'}
                </p>
              </div>
            </div>
            <Button
              variant={createOpen ? 'secondary' : 'primary'}
              size="sm"
              data-testid="toggle-create-member-btn"
              onClick={() => setCreateOpen((v) => !v)}
            >
              {createOpen ? <X className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
              {createOpen
                ? zh
                  ? '收起表单'
                  : 'Cancel'
                : zh
                  ? '新增团队成员'
                  : 'Add Member'}
            </Button>
          </div>

          {createOpen && (
            <form
              onSubmit={(e) => void handleCreateMember(e)}
              data-testid="create-member-form"
              className="border-b border-hairline bg-subtle/40 px-5 py-4 space-y-3.5"
            >
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                <div className="space-y-1">
                  <label htmlFor="m-user" className="block text-xs font-medium text-secondary">
                    {zh ? '用户名（3-32位）' : 'Username'}
                  </label>
                  <input
                    id="m-user"
                    data-testid="create-member-username"
                    type="text"
                    required
                    minLength={3}
                    maxLength={32}
                    value={newUsername}
                    onChange={(e) => setNewUsername(e.target.value)}
                    placeholder="alice"
                    className="w-full rounded-xl border border-hairline bg-surface px-3 py-2 text-sm text-ink focus:border-brand focus:outline-none"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="m-display" className="block text-xs font-medium text-secondary">
                    {zh ? '显示名称' : 'Display Name'}
                  </label>
                  <input
                    id="m-display"
                    data-testid="create-member-display"
                    type="text"
                    required
                    value={newDisplay}
                    onChange={(e) => setNewDisplay(e.target.value)}
                    placeholder={zh ? '如：Alice 研发' : 'Alice Chen'}
                    className="w-full rounded-xl border border-hairline bg-surface px-3 py-2 text-sm text-ink focus:border-brand focus:outline-none"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="m-pw" className="block text-xs font-medium text-secondary">
                    {zh ? '初始密码（≥10位）' : 'Initial Password (≥10)'}
                  </label>
                  <input
                    id="m-pw"
                    data-testid="create-member-password"
                    type="password"
                    required
                    minLength={10}
                    maxLength={128}
                    value={newMemberPw}
                    onChange={(e) => setNewMemberPw(e.target.value)}
                    placeholder="••••••••••"
                    className="w-full rounded-xl border border-hairline bg-surface px-3 py-2 text-sm text-ink focus:border-brand focus:outline-none"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="m-role" className="block text-xs font-medium text-secondary">
                    {zh ? '角色' : 'Role'}
                  </label>
                  <select
                    id="m-role"
                    data-testid="create-member-role"
                    value={newRole}
                    onChange={(e) => setNewRole(e.target.value as UserRole)}
                    className="w-full rounded-xl border border-hairline bg-surface px-3 py-2 text-sm text-ink focus:border-brand focus:outline-none"
                  >
                    <option value="member">{zh ? '普通成员 (Member)' : 'Member'}</option>
                    <option value="admin">{zh ? '管理员 (Admin)' : 'Admin'}</option>
                  </select>
                </div>
              </div>
              <div className="flex justify-end">
                <Button
                  type="submit"
                  variant="primary"
                  size="sm"
                  data-testid="create-member-submit"
                  disabled={creatingMember}
                >
                  <UserPlus className="h-3.5 w-3.5" />
                  {creatingMember
                    ? zh
                      ? '正在创建...'
                      : 'Creating...'
                    : zh
                      ? '确认创建成员'
                      : 'Create Member'}
                </Button>
              </div>
            </form>
          )}

          {usersQ.isLoading ? (
            <div className="p-5 space-y-2.5">
              <div className="h-12 rounded-lg bg-subtle animate-pulse" />
              <div className="h-12 rounded-lg bg-subtle animate-pulse" />
            </div>
          ) : users.length === 0 ? (
            <EmptyState
              icon={<UserCircle className="h-5 w-5" />}
              title={zh ? '暂无成员记录' : 'No team users'}
              description={zh ? '点击右上角按钮添加团队成员。' : 'Add a team member above.'}
            />
          ) : (
            <>
              <div className="divide-y divide-hairline">
                {usersPagination.pageItems.map((u) => {
                  const isLastActiveAdmin =
                    u.role === 'admin' && !u.disabled && activeAdminCount <= 1;
                  const isBusy = busyUserId === u.id;
                  return (
                    <div
                      key={u.id}
                      data-testid={`user-row-${u.username}`}
                      className="px-5 py-3.5 flex flex-wrap items-center justify-between gap-3"
                    >
                      <div className="min-w-0 flex items-center gap-3">
                        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-hairline bg-subtle text-sm font-semibold text-ink uppercase">
                          {(u.display_name || u.username).slice(0, 1)}
                        </div>
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-medium text-ink truncate">{u.display_name}</span>
                            <span className="font-mono text-xs text-muted">@{u.username}</span>
                            {u.id === currentUser.id && (
                              <Badge tone="brand" mono={false}>
                                {zh ? '当前登录' : 'You'}
                              </Badge>
                            )}
                            <Badge tone={u.disabled ? 'danger' : 'ok'} mono={false}>
                              {u.disabled
                                ? zh
                                  ? '已禁用'
                                  : 'Disabled'
                                : zh
                                  ? '正常'
                                  : 'Active'}
                            </Badge>
                          </div>
                          <div className="mt-0.5 text-xs text-muted">
                            {zh ? '最近登录：' : 'Last login: '}
                            <span className="font-mono">{formatTs(u.last_login_at, locale)}</span>
                          </div>
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <select
                          aria-label={`Role for ${u.username}`}
                          data-testid={`user-role-${u.username}`}
                          disabled={isBusy || isLastActiveAdmin}
                          value={u.role}
                          onChange={(e) => void handleChangeRole(u, e.target.value as UserRole)}
                          title={
                            isLastActiveAdmin
                              ? zh
                                ? '系统最后 1 位活跃管理员受保护，不可降级'
                                : 'Last active admin cannot be demoted'
                              : undefined
                          }
                          className="rounded-lg border border-hairline bg-canvas px-2.5 py-1.5 text-xs font-medium text-ink disabled:opacity-50"
                        >
                          <option value="member">{zh ? '成员 (Member)' : 'Member'}</option>
                          <option value="admin">{zh ? '管理员 (Admin)' : 'Admin'}</option>
                        </select>

                        <Button
                          variant="secondary"
                          size="sm"
                          data-testid={`user-reset-pw-${u.username}`}
                          disabled={isBusy}
                          onClick={() => {
                            setResetTarget(u);
                            setResetPasswordVal('');
                          }}
                        >
                          <Key className="h-3.5 w-3.5" />
                          {zh ? '重置密码' : 'Reset Password'}
                        </Button>

                        <Button
                          variant={u.disabled ? 'secondary' : 'danger'}
                          size="sm"
                          data-testid={`user-toggle-disable-${u.username}`}
                          disabled={isBusy || isLastActiveAdmin}
                          title={
                            isLastActiveAdmin
                              ? zh
                                ? '不可禁用系统最后 1 位活跃管理员'
                                : 'Cannot disable the last active admin'
                              : undefined
                          }
                          onClick={() => void handleToggleDisable(u)}
                        >
                          <UserMinus className="h-3.5 w-3.5" />
                          {u.disabled ? (zh ? '重新启用' : 'Enable') : zh ? '禁用' : 'Disable'}
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
              <Pagination
                page={usersPagination.page}
                pageSize={usersPagination.pageSize}
                totalItems={usersPagination.totalItems}
                onPageChange={usersPagination.setPage}
                onPageSizeChange={usersPagination.setPageSize}
                pageSizeOptions={usersPagination.pageSizeOptions}
                locale={locale}
                variant="footer"
                testId="pagination-users"
              />
            </>
          )}
        </Card>
      )}

      {/* Admin Reset Member Password Modal */}
      {resetTarget && (
        <div
          ref={resetModalRef}
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 backdrop-blur-[2px] p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setResetTarget(null);
          }}
        >
          <Card className="w-full max-w-md p-5 space-y-4 animate-panel">
            <div className="flex items-center justify-between border-b border-hairline pb-3">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4.5 w-4.5 text-brand" weight="duotone" />
                <h3 className="text-[15px] font-semibold text-ink">
                  {zh
                    ? `重置 @${resetTarget.username} 的密码`
                    : `Reset password for @${resetTarget.username}`}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setResetTarget(null)}
                className="rounded-lg p-1 text-muted hover:bg-subtle hover:text-ink cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <p className="text-[13px] text-muted leading-relaxed">
              {zh
                ? '重置后将立即强制下线该成员在所有设备上的活跃登录会话。'
                : 'Resetting will immediately revoke all active sessions for this user.'}
            </p>

            <form onSubmit={(e) => void handleAdminResetPassword(e)} className="space-y-4">
              <div className="space-y-1.5">
                <label htmlFor="admin-reset-pw" className="block text-xs font-medium text-secondary">
                  {zh ? '新密码（至少 10 位）' : 'New Password (min 10 chars)'}
                </label>
                <input
                  id="admin-reset-pw"
                  data-testid="admin-reset-pw-input"
                  type="password"
                  required
                  minLength={10}
                  maxLength={128}
                  value={resetPasswordVal}
                  onChange={(e) => setResetPasswordVal(e.target.value)}
                  placeholder="••••••••••"
                  autoFocus
                  className="w-full rounded-xl border border-hairline bg-canvas px-3.5 py-2.5 text-sm text-ink focus:border-brand focus:outline-none"
                />
              </div>
              <div className="flex justify-end gap-2">
                <Button variant="secondary" size="sm" onClick={() => setResetTarget(null)}>
                  {zh ? '取消' : 'Cancel'}
                </Button>
                <Button
                  type="submit"
                  variant="primary"
                  size="sm"
                  data-testid="admin-reset-pw-confirm"
                  disabled={resettingPw}
                >
                  {resettingPw
                    ? zh
                      ? '正在重置...'
                      : 'Resetting...'
                    : zh
                      ? '确认重置并踢出旧会话'
                      : 'Reset & Revoke Sessions'}
                </Button>
              </div>
            </form>
          </Card>
        </div>
      )}
    </div>
  );
};
