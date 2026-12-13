param(
    [switch]$Rebuild,
    [switch]$SetupOnly,
    [ValidateRange(1024, 65535)]
    [int]$Port = 8765
)

$ErrorActionPreference = 'Stop'
$labRoot = Split-Path -Parent $PSScriptRoot
$labPython = Join-Path $labRoot '.venv\Scripts\python.exe'
$labReady = Join-Path $labRoot '.venv\lab-ready'
$labFrontend = Join-Path $labRoot 'frontend'

function Assert-Success($step) {
    if ($LASTEXITCODE -ne 0) { throw "$step failed (exit $LASTEXITCODE)." }
}

Push-Location -LiteralPath $labRoot
try {
    $buildInputs = @('requirements.txt', 'frontend/package.json', 'frontend/pnpm-lock.yaml')
    $buildHasher = [System.Security.Cryptography.SHA256]::Create()
    try {
        $buildRevision = ($buildInputs | ForEach-Object {
            $inputPath = Join-Path $labRoot $_
            [Convert]::ToBase64String($buildHasher.ComputeHash([IO.File]::ReadAllBytes($inputPath)))
        }) -join ':'
    }
    finally { $buildHasher.Dispose() }
    [string]$lastBuild = if (Test-Path -LiteralPath $labReady) { Get-Content -LiteralPath $labReady -Raw }
    if ($Rebuild -or $SetupOnly -or $lastBuild.TrimEnd() -ne $buildRevision -or
        !(Test-Path -LiteralPath $labPython) -or !(Test-Path -LiteralPath "$labFrontend\dist\index.html")) {
        if (!(Get-Command pnpm.cmd -ErrorAction SilentlyContinue)) {
            throw 'Install Node.js and pnpm 11, then retry. See README.md.'
        }
        if (!(Test-Path -LiteralPath $labPython)) {
            python -m venv .venv
            Assert-Success 'Virtual environment creation'
        }
        & $labPython -m pip install -r requirements.txt
        Assert-Success 'Python dependency installation'
        Push-Location -LiteralPath $labFrontend
        try {
            pnpm.cmd install --frozen-lockfile
            Assert-Success 'Frontend dependency installation'
            pnpm.cmd run build
            Assert-Success 'Frontend build'
        }
        finally { Pop-Location }
        Set-Content -LiteralPath $labReady -Value $buildRevision -Encoding ascii
    }

    if (!$SetupOnly) {
        Write-Host "AI Trading Lab | http://127.0.0.1:$Port | Ctrl+C to stop"
        & $labPython -m uvicorn lab.main:app --host 127.0.0.1 --port $Port
        Assert-Success 'Local server'
    }
}
finally { Pop-Location }
