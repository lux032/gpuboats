#!/usr/bin/env bash
# ==============================================================================
# GPU.Boats — Beginner-Friendly Self-Hosted VPS Installer & Lifecycle Helper
# Supports:
#   - Domain HTTPS mode (Caddy TLS 1.3 + X25519MLKEM768 PQC, ports 80 & 443)
#   - No-Domain Safe SSH Tunnel mode (loopback 127.0.0.1:8000 only; zero public HTTP)
#   - Interactive beginner mode (bilingual ZH/EN) & non-interactive AI Harness mode
#   - Safe upgrades with online SQLite WAL snapshot backup, status & uninstall
#
# Usage:
#   curl -fsSL https://gpu.boats/install.sh | bash
#   bash install.sh --domain gpu.example.com --mode colab --yes
#   bash install.sh --local-tunnel --mode mock --yes
#   bash install.sh --upgrade
# ==============================================================================

set -Eeuo pipefail
IFS=$'\n\t'

PRIMARY_REPO="https://github.com/web-casa/gpuboats.git"
FALLBACK_REPO="https://github.com/web-casa/colabcasa.git"
REPO_URL=""
BRANCH="main"
INSTALL_DIR=""
ACTION="install"
DOMAIN=""
ACCESS_MODE=""       # "domain" | "tunnel"
PROVIDER_MODE=""     # "colab" | "mock"
YES=0
DRY_RUN=0
INSTALL_DOCKER=0
PURGE_DATA=0
OVERWRITE_ENV=0
UI_LANG=""

# Auto-detect language unless overridden via --lang
detect_lang() {
  if [[ -n "$UI_LANG" ]]; then
    return
  fi
  local locale_hint="${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}"
  if [[ "${locale_hint,,}" == zh* ]]; then
    UI_LANG="zh"
  else
    UI_LANG="en"
  fi
}

# Colors (disabled if stdout is not a terminal)
if [[ -t 1 ]]; then
  C_RESET='\033[0m'
  C_BOLD='\033[1m'
  C_BLUE='\033[38;5;39m'
  C_GREEN='\033[38;5;36m'
  C_YELLOW='\033[38;5;214m'
  C_RED='\033[38;5;203m'
  C_DIM='\033[2m'
else
  C_RESET='' C_BOLD='' C_BLUE='' C_GREEN='' C_YELLOW='' C_RED='' C_DIM=''
fi

t() {
  local zh_text="$1"
  local en_text="$2"
  if [[ "$UI_LANG" == "zh" ]]; then
    printf '%s' "$zh_text"
  else
    printf '%s' "$en_text"
  fi
}

info()  { printf "%b[INFO]%b  %s\n" "$C_BLUE" "$C_RESET" "$(t "$1" "$2")"; }
ok()    { printf "%b[ OK ]%b  %s\n" "$C_GREEN" "$C_RESET" "$(t "$1" "$2")"; }
warn()  { printf "%b[WARN]%b  %s\n" "$C_YELLOW" "$C_RESET" "$(t "$1" "$2")" >&2; }
err()   { printf "%b[ERR ]%b  %s\n" "$C_RED" "$C_RESET" "$(t "$1" "$2")" >&2; }
die()   { err "$1" "$2"; exit 1; }

has_tty() {
  [[ -t 0 || -r /dev/tty ]]
}

prompt_read() {
  local prompt_msg="$1"
  local default_val="${2:-}"
  local reply=""
  if [[ -t 0 ]]; then
    read -r -p "$prompt_msg" reply || true
  elif [[ -r /dev/tty ]]; then
    read -r -p "$prompt_msg" reply </dev/tty || true
  else
    reply="$default_val"
  fi
  if [[ -z "$reply" ]]; then
    printf '%s' "$default_val"
  else
    printf '%s' "$reply"
  fi
}

prompt_confirm() {
  local zh_q="$1"
  local en_q="$2"
  local default_yn="${3:-N}" # Y or N
  if [[ "$YES" -eq 1 ]]; then
    [[ "$default_yn" == "Y" ]]
    return
  fi
  if ! has_tty; then
    [[ "$default_yn" == "Y" ]]
    return
  fi
  local suffix="[y/N]"
  [[ "$default_yn" == "Y" ]] && suffix="[Y/n]"
  local ans
  ans="$(prompt_read "$(t "$zh_q" "$en_q") ${suffix}: " "$default_yn")"
  case "${ans,,}" in
    y|yes) return 0 ;;
    *)     return 1 ;;
  esac
}

usage() {
  detect_lang
  if [[ "$UI_LANG" == "zh" ]]; then
    cat <<'EOF'
GPU.Boats VPS 一键安装与运维脚本

用法:
  bash install.sh [选项]

主要模式:
  (默认)                  交互式引导安装（适合新手，一步步确认）
  --upgrade               先在线快照备份 SQLite WAL，再拉取最新代码重建升级
  --status                查看容器运行状态、健康检查与访问入口
  --uninstall             停止并移除容器（默认保留 /data 数据卷与 master.key）

常用参数（适合 AI Harness / 自动化调用）:
  --domain <域名>         域名 HTTPS 模式（自动配置 Caddy TLS 1.3 + X25519MLKEM768）
  --local-tunnel          无域名安全 SSH 隧道模式（仅监听 127.0.0.1:8000）
  --mode <colab|mock>     运行模式：colab（真实云端算力，默认）或 mock（0 CU 演练）
  --dir <目录>            安装目录（默认 /opt/gpu-boats 或 ~/gpu-boats）
  --repo <Git URL>        指定自定义 Git 仓库（默认优先 gpuboats，404 自动回退 colabcasa）
  --branch <分支>         指定分支或 Tag（默认 main）
  --install-docker        未检测到 Docker 时自动安装，不再二次询问
  --lang <zh|en>          强制指定界面语言（默认按系统 LANG 自动识别）
  --dry-run               仅执行预检并预览计划与 .env 配置，不写入文件、不启动容器
  --overwrite-env         强制重建已有 .env（覆盖前自动 0600 备份为 .env.bak.<时间>）
  -y, --yes               非交互模式（若已存在 .env 默认保留配置并转入安全升级）
  --purge-data            仅与 --uninstall 同用：彻底删除 /data 卷（危险操作）
  -h, --help              显示此帮助信息
EOF
  else
    cat <<'EOF'
GPU.Boats — Self-Hosted VPS Installer & Lifecycle Helper

Usage:
  bash install.sh [options]

Actions:
  (default)               Interactive guided install
  --upgrade               Online SQLite WAL snapshot backup + git pull + rebuild
  --status                Show container status, /healthz, and console access info
  --uninstall             Stop & remove containers (preserves /data & master.key by default)

Options (also ideal for AI Harnesses / automation):
  --domain <fqdn>         Domain HTTPS mode (Caddy TLS 1.3 + X25519MLKEM768)
  --local-tunnel          No-domain safe SSH tunnel mode (binds 127.0.0.1:8000 only)
  --mode <colab|mock>     Provider mode: colab (live GPUs, default) or mock (0-CU demo)
  --dir <path>            Install directory (default: /opt/gpu-boats or ~/gpu-boats)
  --repo <git-url>        Custom Git repo (defaults to gpuboats, auto-falls back to colabcasa)
  --branch <ref>          Git branch or tag (default: main)
  --install-docker        Automatically install Docker Engine if missing
  --lang <zh|en>          Force output language (auto-detected from LANG by default)
  --dry-run               Run preflight checks and preview plan/.env without making changes
  --overwrite-env         Force regenerating an existing .env (backs up to 0600 .env.bak.<ts> first)
  -y, --yes               Non-interactive mode (preserves existing .env & safely upgrades by default)
  --purge-data            Use with --uninstall only: permanently delete /data volume
  -h, --help              Show this help
EOF
  fi
}

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --domain)
      [[ $# -ge 2 ]] || die "--domain 需要提供域名参数" "--domain requires a hostname"
      DOMAIN="$2"
      ACCESS_MODE="domain"
      shift 2
      ;;
    --local-tunnel)
      ACCESS_MODE="tunnel"
      shift
      ;;
    --mode)
      [[ $# -ge 2 ]] || die "--mode 需要参数 colab 或 mock" "--mode requires colab or mock"
      PROVIDER_MODE="$2"
      shift 2
      ;;
    --dir)
      [[ $# -ge 2 ]] || die "--dir 需要提供目录路径" "--dir requires a path"
      INSTALL_DIR="$2"
      shift 2
      ;;
    --repo)
      [[ $# -ge 2 ]] || die "--repo 需要提供 Git URL" "--repo requires a Git URL"
      REPO_URL="$2"
      shift 2
      ;;
    --branch)
      [[ $# -ge 2 ]] || die "--branch 需要提供分支名" "--branch requires a branch name"
      BRANCH="$2"
      shift 2
      ;;
    --lang)
      [[ $# -ge 2 ]] || die "--lang 需要参数 zh 或 en" "--lang requires zh or en"
      case "${2,,}" in
        zh|en) UI_LANG="${2,,}" ;;
        *) die "不支持的语言: $2（仅支持 zh 或 en）" "Unsupported language: $2 (use zh or en)" ;;
      esac
      shift 2
      ;;
    --install-docker) INSTALL_DOCKER=1; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    --overwrite-env)  OVERWRITE_ENV=1; shift ;;
    -y|--yes)         YES=1; shift ;;
    --upgrade)        ACTION="upgrade"; shift ;;
    --status)         ACTION="status"; shift ;;
    --uninstall)      ACTION="uninstall"; shift ;;
    --purge-data)     PURGE_DATA=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    *)
      detect_lang
      die "未知参数: $1（运行 --help 查看用法）" "Unknown option: $1 (run with --help)"
      ;;
  esac
done

detect_lang

# Sudo helper
SUDO=""
if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
fi

run_priv() {
  if [[ -n "$SUDO" ]]; then
    sudo "$@"
  else
    "$@"
  fi
}

docker_cmd() {
  if docker info >/dev/null 2>&1; then
    docker "$@"
  elif [[ -n "$SUDO" ]]; then
    sudo docker "$@"
  else
    docker "$@"
  fi
}

# Default install directory
if [[ -z "$INSTALL_DIR" ]]; then
  if [[ "${EUID:-$(id -u)}" -eq 0 ]] || [[ -n "$SUDO" ]]; then
    INSTALL_DIR="/opt/gpu-boats"
  else
    INSTALL_DIR="${HOME}/gpu-boats"
  fi
fi

# Clean & validate domain
normalize_domain() {
  local raw="$1"
  raw="${raw#https://}"
  raw="${raw#http://}"
  raw="${raw%%/*}"
  raw="${raw%%:*}"
  raw="${raw// /}"
  printf '%s' "$raw"
}

is_valid_domain() {
  local d="$1"
  [[ ${#d} -le 253 ]] && [[ "$d" =~ ^[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?(\.[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$ ]]
}

detect_public_ip() {
  local ip=""
  for url in "https://api.ipify.org" "https://ifconfig.me/ip" "https://icanhazip.com"; do
    ip="$(curl -4fsS --max-time 4 "$url" 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      printf '%s' "$ip"
      return 0
    fi
  done
  printf ''
}

check_port_busy() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -tlnp 2>/dev/null | awk -v p=":${port}" '$4 ~ p"$" {print $0}' || true
  elif command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null || true
  fi
}

check_system_resources() {
  if [[ "$(uname -s)" != "Linux" ]]; then
    warn "当前系统不是 Linux（检测到 $(uname -s)）。本脚本面向 Linux VPS，macOS/本机推荐使用 Zero-Docker uv 启动。" \
         "Non-Linux OS detected ($(uname -s)). This script targets Linux VPS hosts; for macOS use Zero-Docker uv launch."
  fi

  local mem_mb=0 disk_gb=0 swap_mb=0
  if [[ -r /proc/meminfo ]]; then
    mem_mb="$(awk '/MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo)"
    swap_mb="$(awk '/SwapTotal:/ {printf "%d", $2/1024}' /proc/meminfo)"
  fi
  if command -v df >/dev/null 2>&1; then
    local target_fs
    target_fs="$(dirname "$INSTALL_DIR")"
    [[ -d "$target_fs" ]] || target_fs="/"
    disk_gb="$(df -BG "$target_fs" 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || echo 0)"
  fi

  info "系统资源检测：内存 ${mem_mb} MB（Swap ${swap_mb} MB），可用磁盘约 ${disk_gb} GB" \
       "Host resources: ${mem_mb} MB RAM (${swap_mb} MB swap), ~${disk_gb} GB free disk"

  if [[ "$mem_mb" -gt 0 && "$mem_mb" -lt 1800 && "$swap_mb" -lt 1024 ]]; then
    warn "检测到内存低于 2 GB 且未开启足够 Swap，Docker 构建前端时可能因 OOM 中断。" \
         "Less than 2 GB RAM with minimal swap detected; Docker frontend builds may OOM."
    warn "建议先添加 2 GB Swap：sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile" \
         "Tip: add 2 GB swap first: sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile"
  fi
  if [[ "$disk_gb" -gt 0 && "$disk_gb" -lt 10 ]]; then
    warn "可用磁盘不足 10 GB（当前约 ${disk_gb} GB），建议至少预留 15-20 GB 供镜像构建与产物缓存。" \
         "Less than 10 GB free disk (~${disk_gb} GB available); 15-20 GB is recommended for image builds."
  fi
}

ensure_base_tools() {
  local missing=()
  for bin in git curl openssl; do
    command -v "$bin" >/dev/null 2>&1 || missing+=("$bin")
  done
  if [[ ${#missing[@]} -eq 0 ]]; then
    ok "基础依赖已就绪：git / curl / openssl" "Base tools ready: git / curl / openssl"
    return
  fi

  warn "缺少基础工具: ${missing[*]}" "Missing base tools: ${missing[*]}"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    info "[dry-run] 将自动安装缺失工具: ${missing[*]}" "[dry-run] Would install missing tools: ${missing[*]}"
    return
  fi
  if command -v apt-get >/dev/null 2>&1; then
    run_priv apt-get update -qq
    run_priv apt-get install -y -qq "${missing[@]}" ca-certificates
  elif command -v dnf >/dev/null 2>&1; then
    run_priv dnf install -y -q "${missing[@]}" ca-certificates
  elif command -v yum >/dev/null 2>&1; then
    run_priv yum install -y -q "${missing[@]}" ca-certificates
  else
    die "无法自动安装 ${missing[*]}，请手动安装后重试。" \
        "Cannot auto-install ${missing[*]}; please install them and re-run."
  fi
  ok "已安装缺失的基础工具" "Installed missing base tools"
}

ensure_docker() {
  local has_docker=0 has_compose=0
  command -v docker >/dev/null 2>&1 && has_docker=1
  if [[ "$has_docker" -eq 1 ]] && docker_cmd compose version >/dev/null 2>&1; then
    has_compose=1
  fi

  if [[ "$has_docker" -eq 1 && "$has_compose" -eq 1 ]]; then
    ok "Docker 与 Docker Compose 已就绪 ($(docker_cmd compose version --short 2>/dev/null || echo 'v2'))" \
       "Docker and Docker Compose are ready ($(docker_cmd compose version --short 2>/dev/null || echo 'v2'))"
    return
  fi

  warn "未检测到可用的 Docker Engine / Docker Compose v2。" \
       "Docker Engine and/or Docker Compose v2 not found."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    info "[dry-run] 将通过官方脚本 https://get.docker.com 安装 Docker Engine 与 Compose 插件" \
         "[dry-run] Would install Docker Engine & Compose plugin via https://get.docker.com"
    return
  fi

  if [[ "$INSTALL_DOCKER" -ne 1 ]]; then
    if ! prompt_confirm "是否现在自动安装官方 Docker Engine 与 Compose 插件？" \
                        "Install official Docker Engine & Compose plugin now?" "Y"; then
      die "已取消安装。请先手动安装 Docker Engine 27+ 与 Docker Compose v2 后再运行本脚本。" \
          "Aborted. Please install Docker Engine 27+ and Docker Compose v2, then re-run."
    fi
  fi

  info "正在通过 Docker 官方安装脚本安装 Docker Engine..." \
       "Installing Docker Engine via official get.docker.com script..."
  local tmp_script
  tmp_script="$(mktemp)"
  curl -fsSL https://get.docker.com -o "$tmp_script"
  run_priv sh "$tmp_script"
  rm -f "$tmp_script"

  if command -v systemctl >/dev/null 2>&1; then
    run_priv systemctl enable --now docker || true
  fi
  docker_cmd compose version >/dev/null 2>&1 || \
    die "Docker 安装完成但 docker compose 不可用，请检查 docker-compose-plugin。" \
        "Docker installed but 'docker compose' is unavailable; check docker-compose-plugin."
  ok "Docker 与 Compose 插件安装完成" "Docker Engine & Compose plugin installed"
}

clone_or_update_repo() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    info "[dry-run] 将准备仓库到 ${INSTALL_DIR}（优先 ${REPO_URL:-$PRIMARY_REPO}，失败自动回退 ${FALLBACK_REPO}）" \
         "[dry-run] Would clone/update repository into ${INSTALL_DIR} (primary ${REPO_URL:-$PRIMARY_REPO}, fallback ${FALLBACK_REPO})"
    return
  fi

  if [[ -d "${INSTALL_DIR}/.git" ]]; then
    info "检测到已有仓库目录 ${INSTALL_DIR}，正在拉取最新代码（分支 ${BRANCH}）..." \
         "Existing repository found at ${INSTALL_DIR}; pulling latest changes (${BRANCH})..."
    git -C "$INSTALL_DIR" fetch --tags origin "$BRANCH"
    git -C "$INSTALL_DIR" checkout "$BRANCH"
    git -C "$INSTALL_DIR" pull --ff-only origin "$BRANCH"
    ok "代码已更新至 $(git -C "$INSTALL_DIR" rev-parse --short HEAD)" \
       "Repository updated to $(git -C "$INSTALL_DIR" rev-parse --short HEAD)"
    return
  fi

  if [[ -d "$INSTALL_DIR" ]] && [[ -n "$(ls -A "$INSTALL_DIR" 2>/dev/null || true)" ]]; then
    die "目标目录 ${INSTALL_DIR} 已存在且非空（且不是 Git 仓库），请使用 --dir 指定空目录。" \
        "Target directory ${INSTALL_DIR} already exists and is not empty; pass --dir to choose another path."
  fi

  local parent_dir
  parent_dir="$(dirname "$INSTALL_DIR")"
  if [[ ! -w "$parent_dir" && -n "$SUDO" ]]; then
    run_priv mkdir -p "$INSTALL_DIR"
    run_priv chown "$(id -u):$(id -g)" "$INSTALL_DIR"
  else
    mkdir -p "$INSTALL_DIR"
  fi

  local candidates=()
  if [[ -n "$REPO_URL" ]]; then
    candidates=("$REPO_URL")
  else
    candidates=("$PRIMARY_REPO" "$FALLBACK_REPO")
  fi

  local cloned=0
  for url in "${candidates[@]}"; do
    info "正在克隆仓库: ${url} ..." "Cloning repository: ${url} ..."
    if git clone --branch "$BRANCH" --depth 1 "$url" "$INSTALL_DIR" 2>/dev/null; then
      ok "已从 ${url} 克隆完成" "Cloned from ${url}"
      cloned=1
      break
    else
      warn "从 ${url} 克隆失败，尝试下一候选仓库..." \
           "Clone from ${url} failed; trying next fallback..."
      rm -rf "${INSTALL_DIR:?}"/* "${INSTALL_DIR:?}"/.[!.]* 2>/dev/null || true
    fi
  done

  if [[ "$cloned" -ne 1 ]]; then
    die "无法克隆 GPU.Boats 仓库，请检查 VPS 网络连通性或通过 --repo 指定镜像地址。" \
        "Failed to clone GPU.Boats repository; verify network access or pass --repo <url>."
  fi
}

write_env_and_override() {
  local domain_val="$1"
  local mode_val="$2"
  local access_val="$3"

  local allowed_origin cookie_secure allow_insecure trust_proxy
  if [[ "$access_val" == "domain" ]]; then
    allowed_origin="https://${domain_val}"
    cookie_secure="always"
    allow_insecure="false"
    trust_proxy="true"
  else
    domain_val="localhost"
    allowed_origin="http://127.0.0.1:8000"
    cookie_secure="never"
    allow_insecure="true"
    trust_proxy="false"
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf "\n%b--- [dry-run] .env preview (%s/.env) ---%b\n" "$C_DIM" "$INSTALL_DIR" "$C_RESET"
    cat <<EOF
GPU_BOATS_DOMAIN=${domain_val}
GPU_BOATS_PROVIDER_MODE=${mode_val}
GPU_BOATS_ALTCHA_ENABLED=true
GPU_BOATS_SESSION_TTL_HOURS=168
GPU_BOATS_COOKIE_SECURE=${cookie_secure}
GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=${allow_insecure}
GPU_BOATS_TRUST_PROXY_HEADERS=${trust_proxy}
GPU_BOATS_TRUSTED_PROXY_CIDRS=172.30.99.2/32
GPU_BOATS_ALLOWED_ORIGINS=${allowed_origin}
GPU_BOATS_ARTIFACT_BACKEND=local
EOF
    if [[ "$access_val" == "tunnel" ]]; then
      printf "%b--- [dry-run] compose.override.yaml (127.0.0.1:8000 only) ---%b\n" "$C_DIM" "$C_RESET"
      printf 'services:\n  gpu-boats:\n    ports:\n      - "127.0.0.1:8000:8000"\n'
    fi
    return
  fi

  # Write .env atomically with 0600 permissions (preserve a 0600 backup if overwriting)
  local env_file="${INSTALL_DIR}/.env"
  if [[ -f "$env_file" ]]; then
    local env_bak
    env_bak="${INSTALL_DIR}/.env.bak.$(date -u +%Y%m%d-%H%M%S)"
    (
      umask 077
      cp "$env_file" "$env_bak"
    )
    chmod 600 "$env_bak"
    info "已备份现有配置至 ${env_bak} (0600)" "Backed up existing .env to ${env_bak} (0600)"
  fi
  local env_tmp="${INSTALL_DIR}/.env.tmp.$$"
  (
    umask 077
    cat > "$env_tmp" <<EOF
# Generated by GPU.Boats install.sh on $(date -u +"%Y-%m-%dT%H:%M:%SZ")
GPU_BOATS_DOMAIN=${domain_val}
GPU_BOATS_PROVIDER_MODE=${mode_val}
GPU_BOATS_BOOTSTRAP_API_KEY=

# Web authentication, self-hosted ALTCHA PoW & narrow reverse-proxy trust boundary
GPU_BOATS_ALTCHA_ENABLED=true
GPU_BOATS_SESSION_TTL_HOURS=168
GPU_BOATS_COOKIE_SECURE=${cookie_secure}
GPU_BOATS_ALLOW_INSECURE_HTTP_AUTH=${allow_insecure}
GPU_BOATS_TRUST_PROXY_HEADERS=${trust_proxy}
GPU_BOATS_TRUSTED_PROXY_CIDRS=172.30.99.2/32
GPU_BOATS_ALLOWED_ORIGINS=${allowed_origin}

# Safety guardrails & Scale-to-Zero endpoint limits
GPU_BOATS_GPU_KILL_SWITCH=false
GPU_BOATS_ALLOW_PRIVATE_WEBHOOKS=false
GPU_BOATS_WEBHOOK_TIMEOUT_SECONDS=10.0
GPU_BOATS_MAX_WARM_ENDPOINTS_PER_ACCOUNT=1
GPU_BOATS_MAX_TOTAL_WARM_ENDPOINTS=2
GPU_BOATS_MAX_ARTIFACT_BYTES=52428800

# Artifact storage backend: local (/data/artifacts) or s3 (AWS S3 / Cloudflare R2 / MinIO)
GPU_BOATS_ARTIFACT_BACKEND=local
EOF
  )
  mv "$env_tmp" "$env_file"
  chmod 600 "$env_file"
  ok "已安全写入 ${env_file}（权限 0600）" "Wrote ${env_file} securely (mode 0600)"

  # Persist install mode metadata so --upgrade/--status know whether Caddy is active
  printf 'INSTALL_ACCESS_MODE=%s\n' "$access_val" > "${INSTALL_DIR}/.gpuboats-install.conf"
  chmod 600 "${INSTALL_DIR}/.gpuboats-install.conf"

  local override_file="${INSTALL_DIR}/compose.override.yaml"
  local marker="# Generated by GPU.Boats install.sh"
  if [[ "$access_val" == "tunnel" ]]; then
    cat > "$override_file" <<EOF
${marker} (local SSH tunnel mode - loopback only)
services:
  gpu-boats:
    ports:
      - "127.0.0.1:8000:8000"
EOF
    ok "已写入本地环回覆盖配置 ${override_file}（仅绑定 127.0.0.1:8000）" \
       "Wrote loopback override ${override_file} (bound strictly to 127.0.0.1:8000)"
  else
    if [[ -f "$override_file" ]] && head -n 1 "$override_file" | grep -qF "$marker"; then
      rm -f "$override_file"
    fi
  fi
}

read_install_mode() {
  local meta="${INSTALL_DIR}/.gpuboats-install.conf"
  if [[ -f "$meta" ]]; then
    awk -F= '/^INSTALL_ACCESS_MODE=/ {print $2; exit}' "$meta"
  elif [[ -f "${INSTALL_DIR}/compose.override.yaml" ]] && grep -q "127.0.0.1:8000:8000" "${INSTALL_DIR}/compose.override.yaml"; then
    printf 'tunnel'
  else
    printf 'domain'
  fi
}

start_stack_and_wait() {
  local access_val="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ "$access_val" == "tunnel" ]]; then
      info "[dry-run] 将执行: docker compose -f ${INSTALL_DIR}/compose.yaml -f ${INSTALL_DIR}/compose.override.yaml up -d --build gpu-boats" \
           "[dry-run] Would run: docker compose up -d --build gpu-boats (loopback-only)"
    else
      info "[dry-run] 将执行: docker compose -f ${INSTALL_DIR}/compose.yaml up -d --build" \
           "[dry-run] Would run: docker compose up -d --build (gpu-boats + caddy)"
    fi
    return
  fi

  info "正在构建并启动 GPU.Boats 容器（首次构建前端与 Python 3.15 环境约需 2-4 分钟）..." \
       "Building and starting GPU.Boats containers (first build takes ~2-4 minutes)..."

  if [[ "$access_val" == "tunnel" ]]; then
    (cd "$INSTALL_DIR" && docker_cmd compose up -d --build gpu-boats)
  else
    (cd "$INSTALL_DIR" && docker_cmd compose up -d --build)
  fi

  info "正在等待 gpu-boats 容器通过健康检查..." "Waiting for gpu-boats container to report healthy..."
  local waited=0 max_wait=180 health=""
  while [[ "$waited" -lt "$max_wait" ]]; do
    health="$(docker_cmd inspect -f '{{.State.Health.Status}}' gpu-boats 2>/dev/null || echo "starting")"
    if [[ "$health" == "healthy" ]]; then
      ok "gpu-boats 控制平面健康检查通过 (healthy)" "gpu-boats control plane is healthy"
      return
    fi
    if [[ "$health" == "unhealthy" ]]; then
      break
    fi
    sleep 3
    waited=$((waited + 3))
  done

  err "等待容器就绪超时或状态异常（当前状态: ${health}）。最近日志：" \
      "Container did not become healthy in time (status: ${health}). Recent logs:"
  (cd "$INSTALL_DIR" && docker_cmd compose logs --tail=40 gpu-boats) || true
  exit 1
}

action_status() {
  [[ -d "$INSTALL_DIR" ]] || die "未找到安装目录 ${INSTALL_DIR}" "Install directory not found: ${INSTALL_DIR}"
  info "安装目录: ${INSTALL_DIR}" "Install directory: ${INSTALL_DIR}"
  (cd "$INSTALL_DIR" && docker_cmd compose ps)
  local health
  health="$(docker_cmd inspect -f '{{.State.Health.Status}}' gpu-boats 2>/dev/null || echo "unknown")"
  info "控制平面健康状态: ${health}" "Control plane health: ${health}"
  if [[ -f "${INSTALL_DIR}/.env" ]]; then
    local origin
    origin="$(awk -F= '/^GPU_BOATS_ALLOWED_ORIGINS=/ {print $2; exit}' "${INSTALL_DIR}/.env")"
    info "控制台访问入口: ${origin}" "Console origin: ${origin}"
  fi
}

action_upgrade() {
  [[ -d "${INSTALL_DIR}/.git" ]] || die "未找到已安装的 Git 仓库目录 ${INSTALL_DIR}" "No GPU.Boats repository found at ${INSTALL_DIR}"
  ensure_docker
  local access_val
  access_val="$(read_install_mode)"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    info "[dry-run] 将在线快照备份 /data/gpu_boats.db → 拉取 ${BRANCH} → 重建模式=${access_val}" \
         "[dry-run] Would snapshot /data/gpu_boats.db online -> pull ${BRANCH} -> rebuild (${access_val} mode)"
    return
  fi

  local ts backup_path backup_script
  ts="$(date -u +%Y%m%d-%H%M%S)"
  backup_path="/data/pre-upgrade-${ts}.db"
  backup_script="import os, sqlite3, sys
src = '/data/gpu_boats.db'
dst = '${backup_path}'
if not os.path.exists(src):
    print('NO_DB_YET')
    sys.exit(0)
s = sqlite3.connect(src)
d = sqlite3.connect(dst)
try:
    s.backup(d)
finally:
    d.close()
    s.close()
os.chmod(dst, 0o600)
if not os.path.exists(dst) or os.path.getsize(dst) == 0:
    raise RuntimeError('SQLite backup file is empty or missing')
print('BACKUP_OK')
"
  local backup_out=""
  if docker_cmd ps --format '{{.Names}}' | grep -qx 'gpu-boats'; then
    info "升级前正在执行 SQLite WAL 一致性在线备份 (${backup_path})..." \
         "Taking online SQLite WAL snapshot (${backup_path}) before upgrade..."
    if ! backup_out="$(docker_cmd exec gpu-boats /app/.venv/bin/python -c "$backup_script")"; then
      die "升级前在线 SQLite 备份失败，已中止升级以保护 /data 数据。" \
          "Online SQLite backup failed; aborting upgrade to protect /data."
    fi
  else
    warn "未检测到运行中的 gpu-boats 容器，正在通过数据卷执行一致性离线 SQLite 备份 (${backup_path})..." \
         "Container gpu-boats is not running; running consistent offline SQLite backup (${backup_path})..."
    if ! backup_out="$(cd "$INSTALL_DIR" && docker_cmd compose run --rm --no-deps --entrypoint /app/.venv/bin/python gpu-boats -c "$backup_script")"; then
      die "容器停止状态下的离线 SQLite 备份失败，已中止升级。请先检查 /data 数据卷或手工备份后再重试。" \
          "Offline SQLite backup failed while container is stopped; aborting upgrade. Inspect /data volume or back up manually before retrying."
    fi
  fi
  if [[ "$backup_out" == *"NO_DB_YET"* ]]; then
    warn "未发现 /data/gpu_boats.db（尚未初始化数据库），跳过备份并继续升级。" \
         "No /data/gpu_boats.db found yet (uninitialized volume); continuing upgrade."
  else
    ok "SQLite 一致性备份已完成：${backup_path}" "Consistent SQLite backup saved: ${backup_path}"
  fi

  clone_or_update_repo
  start_stack_and_wait "$access_val"
  ok "GPU.Boats 升级完成！" "GPU.Boats upgrade complete!"
}

action_uninstall() {
  [[ -d "$INSTALL_DIR" ]] || die "未找到安装目录 ${INSTALL_DIR}" "Install directory not found: ${INSTALL_DIR}"
  ensure_docker
  if [[ "$DRY_RUN" -eq 1 ]]; then
    info "[dry-run] 将停止并移除容器（purge_data=${PURGE_DATA}）" \
         "[dry-run] Would stop & remove containers (purge_data=${PURGE_DATA})"
    return
  fi

  if [[ "$PURGE_DATA" -eq 1 ]]; then
    warn "警告：--purge-data 将永久删除 /data 数据卷（含数据库、Vault 密文与 master.key）！" \
         "WARNING: --purge-data permanently deletes /data volume (DB, Vault secrets, and master.key)!"
    if ! prompt_confirm "确认彻底删除全部持久化数据吗？（不可恢复）" \
                        "Permanently delete ALL persistent data? (Irreversible)" "N"; then
      die "已取消删除操作。" "Uninstall cancelled."
    fi
    (cd "$INSTALL_DIR" && docker_cmd compose down -v)
    ok "容器与数据卷已彻底移除。" "Containers and data volumes removed."
  else
    (cd "$INSTALL_DIR" && docker_cmd compose down)
    ok "容器已停止并移除，/data 持久化卷与 master.key 已安全保留。" \
       "Containers removed. Persistent /data volume and master.key were preserved."
  fi
}

action_install() {
  printf "\n%b============================================================%b\n" "$C_BLUE" "$C_RESET"
  printf "%b  GPU.Boats — %s%b\n" "$C_BOLD" "$(t 'VPS 一键自托管安装向导' 'Self-Hosted VPS Installer')" "$C_RESET"
  printf "%b============================================================%b\n\n" "$C_BLUE" "$C_RESET"

  check_system_resources
  ensure_base_tools
  ensure_docker

  # Check if already configured (idempotent protection for BOTH interactive & --yes modes)
  local reuse_env=0
  if [[ -f "${INSTALL_DIR}/.env" && "$OVERWRITE_ENV" -eq 0 ]]; then
    warn "检测到已有配置文件 ${INSTALL_DIR}/.env。" "Existing configuration detected at ${INSTALL_DIR}/.env."
    if [[ "$DRY_RUN" -eq 1 ]]; then
      info "[dry-run] 默认保留已有 .env 并走安全升级路径（如需重建 .env 请显式加 --overwrite-env）。" \
           "[dry-run] Existing .env will be preserved via safe upgrade path (pass --overwrite-env to regenerate .env)."
      action_upgrade
      return
    elif [[ "$YES" -eq 1 ]]; then
      info "非交互模式下默认保留已有 .env 并自动转入安全升级（含 SQLite 备份）；如需覆盖配置请显式传 --overwrite-env。" \
           "Preserving existing .env in --yes mode and routing to safe upgrade (with SQLite backup); pass --overwrite-env to regenerate .env."
      reuse_env=1
    elif prompt_confirm "是否保留现有 .env 并直接安全升级重建（推荐，不覆盖你的配置）？" \
                        "Keep existing .env and run a safe upgrade instead? (Recommended)" "Y"; then
      reuse_env=1
    fi
  fi

  if [[ "$reuse_env" -eq 1 ]]; then
    action_upgrade
    return
  fi

  # 1. Choose access mode (domain HTTPS vs no-domain SSH tunnel)
  if [[ -z "$ACCESS_MODE" ]]; then
    if [[ "$YES" -eq 1 ]]; then
      die "非交互模式 (-y) 必须显式指定 --domain <域名> 或 --local-tunnel。" \
          "Non-interactive mode (-y) requires either --domain <fqdn> or --local-tunnel."
    fi
    printf "\n%b%s%b\n" "$C_BOLD" "$(t '第 1 步：选择访问方式' 'Step 1: Choose Access Mode')" "$C_RESET"
    printf "  1) %s\n" "$(t '我有域名（推荐）— Caddy 自动申请 HTTPS 证书（TLS 1.3 + 抗量子 X25519MLKEM768）' \
                           'I have a domain (Recommended) — automatic Caddy HTTPS (TLS 1.3 + X25519MLKEM768 PQC)')"
    printf "  2) %s\n" "$(t '暂时没有域名 — 安全 SSH 隧道模式（仅监听 127.0.0.1:8000，绝不裸奔公网 HTTP）' \
                           'No domain yet — Safe SSH tunnel mode (binds 127.0.0.1:8000 only; zero public HTTP)')"
    local mode_choice
    mode_choice="$(prompt_read "$(t '请输入选项 [1/2] (默认 1): ' 'Choose [1/2] (default 1): ')" "1")"
    if [[ "$mode_choice" == "2" ]]; then
      ACCESS_MODE="tunnel"
    else
      ACCESS_MODE="domain"
    fi
  fi

  # 2. Validate domain + check DNS + check ports 80/443
  if [[ "$ACCESS_MODE" == "domain" ]]; then
    if [[ -z "$DOMAIN" ]]; then
      DOMAIN="$(prompt_read "$(t '请输入指向本 VPS 的域名（如 gpu.example.com）: ' 'Enter your domain pointing to this VPS (e.g. gpu.example.com): ')" "")"
    fi
    DOMAIN="$(normalize_domain "$DOMAIN")"
    is_valid_domain "$DOMAIN" || \
      die "域名格式无效: '${DOMAIN}'（请填写不含 http:// 的完整域名，如 gpu.example.com）" \
          "Invalid domain: '${DOMAIN}' (enter a hostname like gpu.example.com without http://)"

    # Port 80/443 conflict check (ignore our own gpu-boats-caddy container)
    local p80 p443
    p80="$(check_port_busy 80)"
    p443="$(check_port_busy 443)"
    if [[ -n "$p80" || -n "$p443" ]]; then
      if ! docker_cmd ps --format '{{.Names}}' 2>/dev/null | grep -qx 'gpu-boats-caddy'; then
        warn "检测到本机 80 或 443 端口已被其他进程占用：" "Ports 80 or 443 appear to be in use by another process:"
        [[ -n "$p80" ]] && printf "  [80]  %s\n" "$p80" >&2
        [[ -n "$p443" ]] && printf "  [443] %s\n" "$p443" >&2
        warn "Caddy 需要占用 80/443 自动申请 HTTPS 证书；若已有 Nginx/Apache，可先停掉或改用 --local-tunnel 模式。" \
             "Caddy needs ports 80/443 for automatic HTTPS; stop existing Nginx/Apache or use --local-tunnel."
        if [[ "$DRY_RUN" -eq 0 ]] && ! prompt_confirm "仍要继续启动吗？" "Continue anyway?" "N"; then
          exit 1
        fi
      fi
    fi

    # DNS A record sanity check
    local vps_ip resolved_ip
    vps_ip="$(detect_public_ip)"
    resolved_ip="$(getent ahostsv4 "$DOMAIN" 2>/dev/null | awk 'NR==1 {print $1}' || true)"
    if [[ -n "$vps_ip" && -n "$resolved_ip" && "$vps_ip" != "$resolved_ip" ]]; then
      warn "DNS 提示：${DOMAIN} 当前解析到 ${resolved_ip}，本机公网 IP 为 ${vps_ip}（若走了 Cloudflare 小黄云可忽略，否则请先修改 A 记录）。" \
           "DNS notice: ${DOMAIN} resolves to ${resolved_ip} while this VPS IP is ${vps_ip} (OK if Cloudflare proxied; otherwise update DNS A record)."
    elif [[ -z "$resolved_ip" ]]; then
      warn "暂未查询到 ${DOMAIN} 的 A 记录，请确保已在域名商添加 A 记录指向本机公网 IP (${vps_ip:-unknown})，否则 Caddy 无法签发证书。" \
           "No DNS A record resolved for ${DOMAIN} yet; point it to ${vps_ip:-this VPS IP} so Caddy can issue TLS certificates."
    else
      ok "DNS 校验通过：${DOMAIN} -> ${resolved_ip}" "DNS check passed: ${DOMAIN} -> ${resolved_ip}"
    fi
  fi

  # 3. Choose provider mode (colab vs mock)
  if [[ -z "$PROVIDER_MODE" ]]; then
    if [[ "$YES" -eq 1 ]]; then
      PROVIDER_MODE="colab"
    else
      printf "\n%b%s%b\n" "$C_BOLD" "$(t '第 2 步：选择初始运行模式' 'Step 2: Choose Provider Mode')" "$C_RESET"
      printf "  1) %s\n" "$(t 'colab — 生产模式（推荐，支持接入 Google Colab 等全部 7 大算力平台）' \
                             'colab — Production mode (Recommended; supports Google Colab + all 7 GPU clouds)')"
      printf "  2) %s\n" "$(t 'mock  — 零费用演练模式（虚拟 1000 CU，不消耗真实显卡额度）' \
                             'mock  — Zero-CU demo mode (virtual 1000 CU; spends zero real quota)')"
      local pm_choice
      pm_choice="$(prompt_read "$(t '请输入选项 [1/2] (默认 1): ' 'Choose [1/2] (default 1): ')" "1")"
      if [[ "$pm_choice" == "2" ]]; then
        PROVIDER_MODE="mock"
      else
        PROVIDER_MODE="colab"
      fi
    fi
  fi
  case "$PROVIDER_MODE" in
    colab|mock) ;;
    *) die "不支持的 --mode 值: ${PROVIDER_MODE}（仅支持 colab 或 mock）" \
           "Invalid --mode '${PROVIDER_MODE}' (expected colab or mock)" ;;
  esac

  info "安装计划摘要：目录=${INSTALL_DIR} | 模式=${ACCESS_MODE} | 域名=${DOMAIN:-127.0.0.1:8000} | 算力=${PROVIDER_MODE}" \
       "Install summary: dir=${INSTALL_DIR} | access=${ACCESS_MODE} | target=${DOMAIN:-127.0.0.1:8000} | mode=${PROVIDER_MODE}"

  clone_or_update_repo
  write_env_and_override "$DOMAIN" "$PROVIDER_MODE" "$ACCESS_MODE"
  start_stack_and_wait "$ACCESS_MODE"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    ok "[dry-run] 预检与配置预览完成，未对系统做任何写入修改。" \
       "[dry-run] Preflight & config preview complete; no changes were made."
    return
  fi

  # 4. Print clean, safe handover card
  local vps_ip_show
  vps_ip_show="$(detect_public_ip)"
  [[ -z "$vps_ip_show" ]] && vps_ip_show="<YOUR_VPS_IP>"

  printf "\n%b============================================================%b\n" "$C_GREEN" "$C_RESET"
  printf "%b  %s%b\n" "$C_BOLD" "$(t 'GPU.Boats 安装成功！接下来只需 2 步完成初始化：' 'GPU.Boats is up! Complete setup in 2 quick steps:')" "$C_RESET"
  printf "%b============================================================%b\n\n" "$C_GREEN" "$C_RESET"

  if [[ "$ACCESS_MODE" == "domain" ]]; then
    printf "  1) %s\n     %bhttps://%s%b\n\n" \
      "$(t '在浏览器打开控制台地址：' 'Open your console in a browser:')" "$C_BOLD" "$DOMAIN" "$C_RESET"
  else
    printf "  1) %s\n     %bssh -N -L 8000:127.0.0.1:8000 %s@%s%b\n     %s %bhttp://127.0.0.1:8000%b\n\n" \
      "$(t '在你自己的电脑终端建立安全 SSH 隧道：' 'Open an SSH tunnel from your local computer:')" \
      "$C_BOLD" "${USER:-root}" "$vps_ip_show" "$C_RESET" \
      "$(t '随后在本地浏览器访问：' 'Then open in your local browser:')" \
      "$C_BOLD" "$C_RESET"
  fi

  printf "  2) %s\n     %bdocker exec gpu-boats cat /data/.setup_token%b\n\n" \
    "$(t '读取一次性管理员初始化令牌（仅首次使用，创建管理员后自动销毁）：' 'Read your one-time admin Setup Token (auto-deleted after setup):')" \
    "$C_BOLD" "$C_RESET"

  printf "  %b%s%b\n" "$C_DIM" \
    "$(t "日常维护：升级运行 bash ${INSTALL_DIR}/install.sh --upgrade | 查看状态 --status" \
         "Maintenance: upgrade via 'bash ${INSTALL_DIR}/install.sh --upgrade' | status via '--status'")" \
    "$C_RESET"

  # Safe opt-in interactive display of setup token (never printed automatically in logs)
  if [[ "$YES" -eq 0 ]] && has_tty; then
    if docker_cmd exec gpu-boats test -f /data/.setup_token 2>/dev/null; then
      printf "\n"
      if prompt_confirm "是否现在在本终端显示一次性 Setup Token（确认当前未在录屏或公开共享终端）？" \
                        "Display the one-time Setup Token in this terminal now (ensure screen is private)?" "N"; then
        printf "\n  Setup Token: %b%s%b\n\n" "$C_BOLD" "$(docker_cmd exec gpu-boats cat /data/.setup_token)" "$C_RESET"
      fi
    fi
  fi
}

case "$ACTION" in
  install)   action_install ;;
  upgrade)   action_upgrade ;;
  status)    action_status ;;
  uninstall) action_uninstall ;;
  *)         die "未知动作: ${ACTION}" "Unknown action: ${ACTION}" ;;
esac
