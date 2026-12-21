param(
    [switch]$Fix
)

$ErrorActionPreference = "Stop"

if ($Fix) {
    Write-Host "==> [fix] two-pass fmt + clippy --fix + fmt" -ForegroundColor Yellow
    cargo fmt --all
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    cargo clippy --workspace --all-targets --fix --allow-dirty --allow-staged
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    cargo fmt --all
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "==> repo invariant checks" -ForegroundColor Cyan
$invariantsOk = $true

# 1. No GitHub Actions workflows
if (Test-Path ".github/workflows") {
    Write-Host "FAIL: .github/workflows is forbidden in this repository." -ForegroundColor Red
    $invariantsOk = $false
}

# 2. WARP performance rule: no unguarded ui.spinner() in harness-app
$spinnerHits = Select-String -Path "crates/harness-app/src/*.rs", "crates/harness-app/src/**/*.rs" `
    -Pattern "\.spinner\s*\(" -Context 5, 0 -ErrorAction SilentlyContinue |
    Where-Object {
        $_.Line -notmatch "allow-warp-spinner" -and
        $_.Line -notmatch "^\s*//" -and
        (($_.Context.PreContext -join "`n") -notmatch "software_render")
    }
if ($spinnerHits) {
    Write-Host "FAIL: unguarded .spinner() found in harness-app (violates WARP perf rule):" -ForegroundColor Red
    foreach ($hit in $spinnerHits) {
        Write-Host "  $($hit.Path):$($hit.LineNumber): $($hit.Line.Trim())" -ForegroundColor Red
    }
    $invariantsOk = $false
}

# 3. README local path integrity (scripts/*.ps1 and crates/* links)
if (Test-Path "README.md") {
    $readme = Get-Content "README.md" -Raw
    $pathMatches = [regex]::Matches($readme, '(?:\]\(|`|\.\\)(crates/[A-Za-z0-9_.\-/]+|scripts/[A-Za-z0-9_.\-]+\.ps1)')
    $checked = @{}
    foreach ($m in $pathMatches) {
        $rel = $m.Groups[1].Value.TrimEnd(')', '`', '.', ',', ';')
        if (-not $checked.ContainsKey($rel)) {
            $checked[$rel] = $true
            if (-not (Test-Path $rel)) {
                Write-Host "FAIL: README.md references missing path: $rel" -ForegroundColor Red
                $invariantsOk = $false
            }
        }
    }
}

if (-not $invariantsOk) { exit 1 }

Write-Host "==> cargo fmt --all -- --check" -ForegroundColor Cyan
cargo fmt --all -- --check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> cargo clippy --workspace --all-targets -- -D warnings" -ForegroundColor Cyan
cargo clippy --workspace --all-targets -- -D warnings
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Snapshot untracked files before tests to catch workspace leaks
$preUntracked = @()
if (Get-Command git -ErrorAction SilentlyContinue) {
    $preUntracked = @(git status --porcelain --untracked-files=all 2>$null | Where-Object { $_ -match '^\?\?' })
}

Write-Host "==> cargo test --workspace" -ForegroundColor Cyan
cargo test --workspace
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (Get-Command git -ErrorAction SilentlyContinue) {
    $postUntracked = @(git status --porcelain --untracked-files=all 2>$null | Where-Object { $_ -match '^\?\?' })
    $leaked = @($postUntracked | Where-Object { $preUntracked -notcontains $_ })
    if ($leaked.Count -gt 0) {
        Write-Host "FAIL: tests leaked untracked files into the workspace:" -ForegroundColor Red
        foreach ($line in $leaked) {
            Write-Host "  $line" -ForegroundColor Red
        }
        exit 1
    }
}

Write-Host "ALL CHECKS PASSED" -ForegroundColor Green
