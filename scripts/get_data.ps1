# Downloads French national electricity demand since 2023 from the ODRE open data site.
$base = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
$data = Join-Path $PSScriptRoot "..\data"
New-Item -ItemType Directory -Force $data | Out-Null
foreach ($name in "cons-def", "tr") {
    curl.exe -sSf -G "$base/eco2mix-national-$name/exports/csv" `
        --data-urlencode "select=date_heure,consommation,prevision_j1" `
        --data-urlencode "where=consommation is not null and date_heure>='2023-01-01'" `
        -o "$data\$name.csv"
    if ($LASTEXITCODE -ne 0) { throw "download failed: $name" }
}
