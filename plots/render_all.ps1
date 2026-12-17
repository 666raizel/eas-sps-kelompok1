# plots/render_all.ps1 — Render all 12 vector PDF report figures with GNUplot
$ErrorActionPreference = "Stop"

$GnuplotExe = "C:\Program Files\gnuplot\bin\gnuplot.exe"
if (-not (Test-Path $GnuplotExe)) {
    $cmd = Get-Command gnuplot -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        $GnuplotExe = $cmd.Source
    } else {
        Write-Error "GNUplot executable not found at $GnuplotExe or on PATH."
        exit 1
    }
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    New-Item -ItemType Directory -Force -Path "report\figures" | Out-Null

    $Scripts = @(
        "plots\fig01_psd_100hz.gp",
        "plots\fig02_fir_antialias.gp",
        "plots\fig03_step_response.gp",
        "plots\fig04_uci308_spectrum.gp",
        "plots\fig05_part2_sim_vs_meas.gp",
        "plots\fig06_part3_heatmap.gp",
        "plots\fig07_part3_est_vs_true.gp",
        "plots\fig08_part4_u_and_fit.gp",
        "plots\fig09_part4_freq_val.gp",
        "plots\fig10_uci270_drift_overview.gp",
        "plots\fig11_uci270_reg_rmse.gp",
        "plots\fig12_uci270_ambiguity.gp"
    )

    Write-Host "Using GNUplot: $GnuplotExe"
    foreach ($script in $Scripts) {
        if (-not (Test-Path $script)) {
            Write-Error "Missing script: $script"
            exit 1
        }
        & $GnuplotExe $script
        if ($LASTEXITCODE -ne 0) {
            Write-Error "GNUplot failed on $script with exit code $LASTEXITCODE"
            exit $LASTEXITCODE
        }
        $pdfName = [System.IO.Path]::GetFileNameWithoutExtension($script) + ".pdf"
        $pdfPath = Join-Path "report\figures" $pdfName
        if (-not (Test-Path $pdfPath)) {
            Write-Error "Expected output PDF not created: $pdfPath"
            exit 1
        }
        $kb = [math]::Round((Get-Item $pdfPath).Length / 1KB, 2)
        if ($kb -le 0) {
            Write-Error "Output PDF is empty: $pdfPath"
            exit 1
        }
        Write-Host ("OK  {0,-36} {1,8:N2} KB" -f $pdfPath, $kb)
    }

    Write-Host ""
    Write-Host "All $($Scripts.Count) GNUplot figures rendered successfully."
}
finally {
    Pop-Location
}
