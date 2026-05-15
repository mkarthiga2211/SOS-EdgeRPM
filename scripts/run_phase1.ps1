# SOS-EdgeRPM Phase 1: Data Pipeline
$env:PYTHONPATH = "src"
 
Write-Host "--- Starting Phase 1 Data Pipeline (Limited for Demo) ---" -ForegroundColor Cyan
 
# 1. Preprocessing
Write-Host "[1/4] Preprocessing PTB-XL (limit 1000) and MIT-BIH..." -ForegroundColor Green
python -m sosedgerpm.data.preprocessing --dataset ptbxl --raw-dir "D:/C_Research works/Tharsanee_Work 1_14.05.2026/SOS-EdgeRPM/Dataset" --out-path data/interim/ptbxl_preprocessed.h5 --limit 1000
python -m sosedgerpm.data.preprocessing --dataset mitbih --raw-dir "D:/C_Research works/Tharsanee_Work 1_14.05.2026/SOS-EdgeRPM/Dataset" --out-path data/interim/mitbih_preprocessed.h5
 
# 2. Feature Extraction
Write-Host "[2/4] Extracting Engineered and Deep Features..." -ForegroundColor Green
python -m sosedgerpm.data.features --signals data/interim/ptbxl_preprocessed.h5 --out data/interim/features_ptbxl.h5
 
# 3. Channel Traces Generation
Write-Host "[3/4] Generating Wireless Channel Traces (5G, WiFi, LoRa)..." -ForegroundColor Green
python -m sosedgerpm.channels --out data/interim/channel_traces.h5
 
# 4. Data Splitting and HDF5 Packing
Write-Host "[4/4] Stratifying Splits and Packing HDF5..." -ForegroundColor Green
python -m sosedgerpm.data.splits `
    --meta data/interim/ptbxl_meta.parquet `
    --signals data/interim/ptbxl_preprocessed.h5 `
    --feats data/interim/features_ptbxl.h5 `
    --out-dir data/processed `
    --use-official-folds
 
Write-Host "--- Phase 1 Complete ---" -ForegroundColor Cyan
