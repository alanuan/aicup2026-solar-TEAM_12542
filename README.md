# 太陽能板瑕疵檢測與根因分析（TEAM_12542）

輸入配對的可見光（EO）與熱紅外線（IR）空拍照片，輸出比賽格式的 JSON：每片太陽能板模組的多邊形、類別（`solar_panel`、`crack`、`hotspot`）與瑕疵原因句。

## 流程

`run_all.py` 依序執行三步，全部自動：

| 步驟 | 做什麼 | 程式 |
| --- | --- | --- |
| 1. 主模型 | 找出每片模組、判斷裂痕與熱斑、選原因句 | `step1_v16.py`（官方測試集）、`predict.py`（其他照片） |
| 2. 小模組規則 | EO 裂痕的模組短邊小於 100 像素時，改為 `solar_panel` | `postprocess.py` |
| 3. 彩色熱影像亮點 | 在彩色 IR 照片中，把亮點最明顯的 100 片模組標為 `hotspot`，每張最多 2 片 | `postprocess.py` |

第 1 步處理官方測試集時，會讀取 `original/aicup/` 內已存的 v12 候選與各模型分數，再用照片重算邊界修正、模組裁圖、ResNet-18 特徵與近鄰複審。

## 安裝

需要 Python 3.12，Linux、macOS 或 Google Colab。

```bash
git clone https://github.com/alanuan/aicup2026-solar-TEAM_12542.git
cd aicup2026-solar-TEAM_12542
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python download_large_files.py   # 從 Hugging Face 下載 DINOv2 官方權重（約 1.6 GB）
python verify.py                 # 檢查檔案是否完整
```

在 Colab 上可以直接開 `TEAM_12542_colab.ipynb`，從上到下執行。

## 資料放置

```text
測試資料夾/
  test/EO/image/test_001.jpg ...
  test/IR/image/test_001.jpg ...
訓練資料夾/                        （重新訓練才需要）
  train/EO/image/*.jpg    train/EO/label/*.json
  train/IR/image/*.jpg    train/IR/label/*.json
```

同一場景的 EO 與 IR 照片檔名相同。

## 產生提交檔

```bash
python run_all.py --input 測試資料夾 --output submission.json --device cpu
```

輸出 `submission.json`。官方測試集共 1,392 張影像、65,027 個多邊形。程式最後會印出各類別數量，並與 `results/submitted_final_0.8241668.json`（最後一次提交的檔案）比對。

## 重新訓練

```bash
# 模組分割（U-Net）
python train.py panels --data 訓練資料夾 --device cuda --out runs/seg_full.pt

# EO、IR 瑕疵分類頭：先從官方照片裁出每片模組，再訓練，完成後接第 2、3 步
python make_crops.py --train 訓練資料夾 --test 測試資料夾
python train.py heads --model resnet18 --device cpu --work runs/resnet18
python run_all.py --input 測試資料夾 --v16 runs/resnet18/submission_v16_resnet18.json --output submission.json
```

比賽照片不在本專案內，請使用主辦單位提供的資料。`model_v3/` 各模型的訓練程式與順序見 `original/aicup/model_v3/run.sh`。

## Qwen2.5-VL 與偵測器 v2

`run_all.py` 直接讀取這兩個模型已算好的分數，產生提交檔時不需要執行以下步驟。

```bash
# 下載三份 LoRA 權重（Releases，共約 485 MB）
python download_qwen_lora.py

# Qwen2.5-VL-7B 重新評分（需 GPU、官方基座模型與模組裁圖；套件版本見 original/aicup/model_v3/vlm_results/results/env.txt）
python weights_addon/rescore_qwen.py --mode full --base 基座資料夾 --crops 裁圖資料夾 --out qwen_scores.jsonl

# 偵測器 v2（需 C++17 編譯器；官方測試集放在 original/aicup/9_30_test_set/test/）
cd original/aicup
python -m pip install -r baseline_v1/requirements.txt
python model_v2/run.py predict --workers 4
```

## 硬體與時間

- 產生提交檔：只用 CPU，4 執行緒的 Kaggle 主機約 8 分鐘。
- 訓練瑕疵分類頭：同一台 Kaggle 主機（只用 CPU）約 13 分鐘。
- 訓練模組分割：Apple M5 約 59 分鐘。

## 資料夾

| 位置 | 內容 |
| --- | --- |
| `run_all.py`、`step1_v16.py`、`postprocess.py` | 一行指令流程與後處理 |
| `predict.py`、`make_crops.py`、`train.py` | 主模型的推論、裁圖與訓練 |
| `original/aicup/model_v3/` | 模組分割、參考模板 CNN、特徵分類器、原因句規則 |
| `original/aicup/dual_defect_v12/`、`dual_defect_v13/`、`dual_defect_v16/` | 分數融合、跨圖佐證與邊界修正、外觀近鄰複審 |
| `original/aicup/model_v2/`、`original/aicup/baseline_v1/` | 偵測器 v2 的程式與權重 |
| `download_qwen_lora.py`、`weights_addon/` | 下載 Qwen2.5-VL LoRA 權重、重新評分 |
| `weights/`、`original/aicup/model_v3/output/`、`original/aicup/dual_defect_v16/reference/` | 模型權重 |
| `results/` | 驗證報告與提交檔 |
| `download_large_files.py`、`verify.py` | 下載大檔案、檢查檔案完整 |
