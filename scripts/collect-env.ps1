$ErrorActionPreference = "SilentlyContinue"

function Redact-Path([string]$text) {
    if ([string]::IsNullOrEmpty($text)) { return $text }
    if ($env:USERPROFILE) {
        $text = $text -replace [regex]::Escape($env:USERPROFILE), "%USERPROFILE%"
    }
    return $text
}

function Try-Cmd([string]$exe, [string[]]$CmdArgs) {
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { return $null }
    $out = & $exe @CmdArgs 2>&1 | Select-Object -First 1
    if ($out) { return (Redact-Path ($out.ToString().Trim())) }
    return $null
}

$os = [System.Environment]::OSVersion.VersionString
$arch = $env:PROCESSOR_ARCHITECTURE
$rustc = Try-Cmd "rustc" @("--version")
$cargo = Try-Cmd "cargo" @("--version")
$gitBranch = Try-Cmd "git" @("branch", "--show-current")
$gitRev = Try-Cmd "git" @("rev-parse", "--short", "HEAD")

# GPU / VRAM detection (prefer nvidia-smi, fall back to WMI)
$gpus = @()
if (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue) {
    $smi = & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null
    foreach ($line in $smi) {
        if ($line -and $line.Trim()) { $gpus += $line.Trim() }
    }
}
if ($gpus.Count -eq 0) {
    $adapters = Get-CimInstance Win32_VideoController 2>$null
    foreach ($a in $adapters) {
        if ($a.Name) {
            $gpus += "$($a.Name) (driver $($a.DriverVersion))"
        }
    }
}
$gpuSummary = if ($gpus.Count -gt 0) { $gpus -join "; " } else { "Not detected" }

# Read configured inference executable from global config.toml if present
$cfgPath = Join-Path $env:APPDATA "rust-harness\rust-harness\config\config.toml"
$serverInfo = "Not configured"
if (Test-Path $cfgPath) {
    $cfgText = Get-Content $cfgPath -Raw
    if ($cfgText -match '(?m)^\s*executable\s*=\s*["'']([^"'']+)["'']') {
        $exePath = $Matches[1]
        if (Test-Path $exePath) {
            $ver = & $exePath --version 2>&1 | Select-Object -First 1
            $verStr = if ($ver) { $ver.ToString().Trim() } else { "present" }
            $serverInfo = "$(Split-Path $exePath -Leaf) ($verStr)"
        } else {
            $serverInfo = "$(Split-Path $exePath -Leaf) (missing on disk)"
        }
    }
}

Write-Output "### Environment Information ###"
Write-Output ""
Write-Output "- **OS**: $os ($arch)"
Write-Output "- **Rust**: $(if ($rustc) { $rustc } else { 'Not found' }) / $(if ($cargo) { $cargo } else { 'Not found' })"
Write-Output "- **Repo**: branch ``$(if ($gitBranch) { $gitBranch } else { '?' })`` @ ``$(if ($gitRev) { $gitRev } else { '?' })``"
Write-Output "- **GPU**: $gpuSummary"
Write-Output "- **Inference Server**: $serverInfo"
Write-Output "- **PowerShell**: $($PSVersionTable.PSVersion)"
