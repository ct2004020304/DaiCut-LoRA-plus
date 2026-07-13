param(
    [Parameter(Mandatory=$true)]
    [string]$RepoUrl
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is not installed or is not available in PATH."
}

if (-not (Test-Path ".git")) {
    git init -b main
}

git add .
$changes = git status --porcelain
if ($changes) {
    git commit -m "Initial release of DaiCut-LoRA++ research code"
}

$origin = git remote get-url origin 2>$null
if ($LASTEXITCODE -ne 0) {
    git remote add origin $RepoUrl
} elseif ($origin -ne $RepoUrl) {
    git remote set-url origin $RepoUrl
}

git remote -v
git push -u origin main
