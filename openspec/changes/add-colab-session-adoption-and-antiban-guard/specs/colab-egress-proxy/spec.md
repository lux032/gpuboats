# Spec Delta

## Purpose

Allows administrators to configure an optional per-account outbound proxy URL for Google Colab accounts, stored encrypted in the credential vault and injected exclusively into sanitized Colab CLI subprocesses so allocation requests can route through alternative regional egress endpoints.

## ADDED Requirements

### Requirement: Vault-encrypted per-account Colab egress proxy configuration
The system SHALL allow administrators to set, update, inspect masked status of, and clear an optional `assign_proxy_url` for a Colab account via `PATCH /api/v1/accounts/{account_id}/proxy` (requiring `admin` scope). Raw proxy URLs SHALL be encrypted at rest in the credential vault and SHALL NEVER be stored in plaintext SQLite, logged to disk, or returned in API responses.

#### Scenario: Configure a valid outbound proxy URL for a Colab account
- **WHEN** an administrator calls `PATCH /api/v1/accounts/{account_id}/proxy` with `{"assign_proxy_url": "socks5h://user:secret@eu-proxy.example.com:1080"}`
- **THEN** the system validates the proxy URL scheme (`http`, `https`, `socks5`, `socks5h`) and non-empty host, encrypts the full URL in the account's vault namespace, and returns HTTP `200` with `assign_proxy_configured=true` and a credential-free `assign_proxy_hint` (such as `socks5h://eu-proxy.example.com:1080`)

#### Scenario: Clear a previously configured egress proxy
- **WHEN** an administrator calls `PATCH /api/v1/accounts/{account_id}/proxy` with `{"assign_proxy_url": null}` or `{"assign_proxy_url": ""}`
- **THEN** the system deletes the encrypted proxy entry from the vault and returns `assign_proxy_configured=false` and `assign_proxy_hint=null`

#### Scenario: Reject invalid proxy URL schemes, control characters, or non-Colab accounts
- **WHEN** an administrator submits a proxy URL with an unsupported scheme (such as `file://` or `ftp://`), embedded newlines/null bytes, missing host, or targets a non-Colab account
- **THEN** the API returns HTTP `422` (or `400`) without modifying vault state

#### Scenario: Account listing exposes only masked proxy metadata
- **WHEN** a caller retrieves accounts via `GET /api/v1/accounts`
- **THEN** each account record includes only `assign_proxy_configured` and credential-free `assign_proxy_hint`, never raw proxy credentials or userinfo

### Requirement: Sanitized proxy injection into Colab CLI invocations
When an account has a configured `assign_proxy_url`, the Colab provider SHALL inject `HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY` (and lowercase equivalents) into the isolated `colab` subprocess environment while preserving TLS 1.3 certificate verification and redacting the raw proxy URL and any embedded credentials through the log sanitizer before any output is persisted.

#### Scenario: Colab CLI subprocess inherits encrypted proxy with log redaction
- **WHEN** `colab new` (or other Colab CLI calls) executes for an account with a configured egress proxy containing authentication credentials
- **THEN** the subprocess receives the proxy environment variables without `shell=True`, TLS verification remains strictly enabled, and any subprocess stderr/stdout containing the proxy URL or credentials is redacted to `[REDACTED]` before disk logging or error persistence

### Requirement: Console account settings for egress proxy management
The Web Console Accounts view SHALL allow administrators to view whether a Colab account has an egress proxy configured (showing only the masked host hint), save a new proxy URL, or clear an existing proxy URL without ever displaying the saved password/userinfo.

#### Scenario: Admin configures or clears Colab egress proxy from Accounts view
- **WHEN** an administrator edits a Colab account's egress proxy in the Accounts view and clicks Save or Clear
- **THEN** the Console calls `PATCH /api/v1/accounts/{account_id}/proxy` and refreshes the masked proxy badge (`直连` vs `代理出口: <scheme>://<host>:<port>`)
