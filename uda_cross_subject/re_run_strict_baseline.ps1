# Strict source-only scaler rerun for the UDA paper.
# Run from the repository root:
#   .\uda_cross_subject\re_run_strict_baseline.ps1
# Optional: -SkipPilot, -SkipLimited, -SkipFinal
# All numbers are written to timestamped results_uda/run_* folders; nothing is overwritten.
param(
    [switch]$SkipPilot,
    [switch]$SkipLimited,
    [switch]$SkipFinal
)

$ErrorActionPreference = "Stop"

function Invoke-Uda {
    param([string[]]$ArgsList)
    $cmd = @("-m", "uda_cross_subject.run_uda") + $ArgsList
    & py @cmd
    if ($LASTEXITCODE -ne 0) {
        throw "UDA run failed: $($ArgsList -join ' ')"
    }
}

$common = @(
    "--mode", "dataset",
    "--feature-kind", "fbcsp",
    "--scaler-fit", "source_only",
    "--seed", "42",
    "--epochs", "60",
    "--target-split", "stratified"
)

# Step 1: expanded 100% target-adaptation runs (n = 4 to 10, cached downloads).
# Estimated wall clock: ~1 h 45 min.
$expanded = @(
    @{ ds = "physionet"; n = 10 },
    @{ ds = "bci2a";     n = 5  },
    @{ ds = "weibo2014"; n = 10 },
    @{ ds = "bci2b";     n = 10 },
    @{ ds = "bci4";      n = 9  },
    @{ ds = "zhou2016";  n = 4  },
    @{ ds = "cho2017";   n = 10 },
    @{ ds = "alexmi";    n = 8  }
)
foreach ($item in $expanded) {
    $subjects = @(1..$item.n)
    Write-Host "`n=== STRICT 100% | $($item.ds) | n=$($item.n) ==="
    Invoke-Uda (@("--dataset", $item.ds, "--subjects") + $subjects + @("--proportions", "1.0") + $common)
}

# Step 2: 3-subject pilot with 25/50/75/100% unlabelled target data.
# Kept strictly separate from the expanded 100% comparison. Estimated: ~45-50 min.
if (-not $SkipPilot) {
    $pilot = @("physionet", "bci2a", "openbmi", "weibo2014", "bci2b",
               "bci4", "ofner2017", "zhou2016", "cho2017", "alexmi")
    foreach ($ds in $pilot) {
        Write-Host "`n=== STRICT PILOT 25/50/75/100% | $ds | n=3 ==="
        Invoke-Uda (@("--dataset", $ds, "--subjects", "1", "2", "3",
                      "--proportions", "0.25", "0.5", "0.75", "1.0") + $common)
    }
}

# Step 3: 100%-only strict runs for the two download-limited datasets (n = 3).
# Skip with -SkipLimited if the MOABB/Zenodo/Wasabi downloads time out.
if (-not $SkipLimited) {
    foreach ($ds in @("openbmi", "ofner2017")) {
        Write-Host "`n=== STRICT 100% LIMITED | $ds | n=3 ==="
        Invoke-Uda (@("--dataset", $ds, "--subjects", "1", "2", "3",
                      "--proportions", "1.0") + $common)
    }
}

# Step 4: regenerate validated main aggregation and paired statistics/CI.
if (-not $SkipFinal) {
    Write-Host "`n=== AGGREGATION AND PAIRED STATISTICS ==="
    & py -m uda_cross_subject.aggregate_100pct
    if ($LASTEXITCODE -ne 0) { throw "aggregate_100pct failed" }
    & py -m uda_cross_subject.paper_analysis
    if ($LASTEXITCODE -ne 0) { throw "paper_analysis failed" }
}

Write-Host "`nStrict source-only scaler rerun complete."
