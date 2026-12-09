param(
    [string]$ApiBaseUrl = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $ProjectRoot "frontend"
$AndroidDir = Join-Path $FrontendDir "android"
$DistApkDir = Join-Path $ProjectRoot "dist_apk"
$RootDebugApkDir = Join-Path $ProjectRoot "android\app\build\outputs\apk\debug"
$RootReleaseApkDir = Join-Path $ProjectRoot "android\app\build\outputs\apk\release"

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
if ($ApiBaseUrl) {
    [System.IO.File]::WriteAllText((Join-Path $FrontendDir ".env.production"), "VITE_API_BASE_URL=$ApiBaseUrl`n", $Utf8NoBom)
    Write-Host "Configured VITE_API_BASE_URL=$ApiBaseUrl"
}

Push-Location $FrontendDir
try {
    node ./node_modules/typescript/bin/tsc -b
    if ($LASTEXITCODE -ne 0) { throw "TypeScript check failed" }
    node ./node_modules/vite/bin/vite.js build
    if ($LASTEXITCODE -ne 0) { throw "Vite build failed" }
    node ./node_modules/@capacitor/cli/bin/capacitor sync android
    if ($LASTEXITCODE -ne 0) { throw "Capacitor sync failed" }
} finally {
    Pop-Location
}

$Jdk21 = "$env:LOCALAPPDATA\Android\jdk-21"
if (Test-Path $Jdk21) {
    $env:JAVA_HOME = $Jdk21
    $env:PATH = "$env:JAVA_HOME\bin;$env:PATH"
}
$Sdk = "$env:LOCALAPPDATA\Android\Sdk"
if (Test-Path $Sdk) {
    $env:ANDROID_HOME = $Sdk
}

$Keystore = Join-Path $AndroidDir "app\voxora-release.jks"
$ReleaseApk = Join-Path $AndroidDir "app\build\outputs\apk\release\app-release.apk"
$DebugApk = Join-Path $AndroidDir "app\build\outputs\apk\debug\app-debug.apk"

Push-Location $AndroidDir
try {
    if (Test-Path $Keystore) {
        .\gradlew.bat assembleRelease assembleDebug --no-daemon
        if ($LASTEXITCODE -ne 0) { throw "Gradle build failed" }
    } else {
        .\gradlew.bat assembleDebug --no-daemon
        if ($LASTEXITCODE -ne 0) { throw "Gradle assembleDebug failed" }
    }
} finally {
    Pop-Location
}

$SourceApk = $DebugApk
$BuildType = "debug"
if (Test-Path $ReleaseApk) {
    $SourceApk = $ReleaseApk
    $BuildType = "release"
}

New-Item -ItemType Directory -Force -Path $RootDebugApkDir | Out-Null
New-Item -ItemType Directory -Force -Path $RootReleaseApkDir | Out-Null
New-Item -ItemType Directory -Force -Path $DistApkDir | Out-Null

if (Test-Path $DebugApk) {
    Copy-Item $DebugApk (Join-Path $RootDebugApkDir "app-debug.apk") -Force
}
if (Test-Path $ReleaseApk) {
    Copy-Item $ReleaseApk (Join-Path $RootReleaseApkDir "app-release.apk") -Force
}

$TempTarget = Join-Path $DistApkDir "Voxora.apk.tmp"
$FinalTarget = Join-Path $DistApkDir "Voxora.apk"
Copy-Item $SourceApk $TempTarget -Force
Move-Item $TempTarget $FinalTarget -Force

$Hash = (Get-FileHash $FinalTarget -Algorithm SHA256).Hash.ToLowerInvariant()
$FileInfo = Get-Item $FinalTarget

$Metadata = @{
    filename = "Voxora.apk"
    version_name = "1.2"
    version_code = 3
    build_type = $BuildType
    size_bytes = $FileInfo.Length
    sha256 = $Hash
    built_at = (Get-Date).ToUniversalTime().ToString("o")
} | ConvertTo-Json -Depth 3

[System.IO.File]::WriteAllText((Join-Path $DistApkDir "apk_metadata.json"), $Metadata, $Utf8NoBom)

Write-Host "Published $FinalTarget ($BuildType, $($FileInfo.Length) bytes, sha256=$Hash)"
