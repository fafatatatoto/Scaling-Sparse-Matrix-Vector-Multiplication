# 在 PACE 上跑 M5

本機（WSL、筆電）的計時會受其他程式影響，最多也只有 12 條執行緒。PACE 的計算節點是獨佔的伺服器，數字比較乾淨，也能跑到 16 個 rank。

## 1. 把程式碼搬上去

二選一：

```bash
# a. 先 commit、push 到 GitHub，在 PACE 上 clone
git clone <你的 repo URL> ~/spMV

# b. 不 commit，直接從本機同步（不帶 build/、data/）
rsync -av --exclude build --exclude data --exclude .git ~/projects/spMV/ <帳號>@login-ice.pace.gatech.edu:~/spMV/
```

登入節點的位址以你的課程或 PACE 文件為準（ICE / Phoenix 不同）。

## 2. 在登入節點準備一次

```bash
cd ~/spMV
module avail gcc openmpi cmake metis     # 看有哪些版本
bash scripts/pace/setup.sh               # 載入模組、下載矩陣、編譯、跑測試
```

模組名稱不對的話：`PACE_MODULES="gcc/12.3.0 openmpi/4.1.5 cmake" bash scripts/pace/setup.sh`。有 `metis` 模組會自動載入；沒有的話 `gp` 會被跳過，其他照跑。

## 3. 送出工作

先打開 `scripts/pace/m5.sbatch`，把課程給的 `#SBATCH -A / -q / -p` 那幾行補上（作業範本裡就有）。可以的話打開 `--exclusive`。

```bash
sbatch scripts/pace/m5.sbatch            # 印出 job id
squeue -u $USER                          # 看排隊狀態
tail -f logs/m5-<job id>.out             # 看進度
```

`setup.sh` 用的 `PACE_MODULES` 也要在送出時給一樣的：`PACE_MODULES="..." sbatch scripts/pace/m5.sbatch`。

預設：rank 數 `1 2 4 8 16`，7 種排法，3 次重複，上限 3 小時。要改就在 sbatch 前面加環境變數，例如 `RANKS="1 4 16" REPEATS=1 sbatch scripts/pace/m5.sbatch`。

## 4. 拿回結果

輸出是 `results/m5_pace.csv`、`results/m5_pace_env.txt`、`logs/m5-<job id>-node.txt`；PACE 上有 matplotlib 的話還有 `plots/m5_pace_*.png`。沒有的話拿回本機畫：

```bash
scp <帳號>@login-ice.pace.gatech.edu:~/spMV/results/m5_pace* results/
python3 scripts/plot_m5.py results/m5_pace.csv plots results/table_m5_pace.csv m5_pace
```
