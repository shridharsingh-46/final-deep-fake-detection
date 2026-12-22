# Compressed Dataset Archives

All datasets used by this project are stored here in `< 90 MB` `.zip` archives (staying under GitHub's 100 MB per-file limit).

## Included Archives
- `df40_stargan.zip` (`34.36 MB`) — DF40 StarGAN subset (matched real + fake faces)
- `df40_starganv2.zip` (`38.59 MB`) — DF40 StarGAN-v2 subset (matched real + fake faces)
- `modern_ai_real_part1.zip` – `modern_ai_real_part4.zip` (`4,000` files total) — `Nano Banana 2.0 (Gemini-family)` synthetic images (`1,000`), diverse modern AI images (`1,000`), and real human-captured photos (`2,000`), already split into `train/`, `validation/`, and `test/`

## How to Extract

```powershell
# 1. Extract the 4,000 modern AI & real photos into dataset/
Expand-Archive -Path dataset_archives\modern_ai_real_part*.zip -DestinationPath dataset -Force

# 2. Extract and deduplicate DF40 subsets
mkdir -Force .df40_cache | Out-Null
Copy-Item dataset_archives\df40_stargan.zip .df40_cache\stargan.zip -Force
Copy-Item dataset_archives\df40_starganv2.zip .df40_cache\starganv2.zip -Force
python download_df40.py --methods stargan starganv2 --staging_dir .df40_cache --keep_existing
```
