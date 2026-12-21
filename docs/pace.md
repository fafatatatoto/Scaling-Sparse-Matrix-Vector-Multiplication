# 在 PACE 上跑實驗（M1–M5）

`<帳號>`、登入位址、account、QOS 以課程或 PACE 文件為準（ICE 和 Phoenix 不同）。

## 1. 從本機把程式碼傳上去

```bash
rsync -av --exclude build --exclude data --exclude .git --exclude resources --exclude results \
  ~/projects/spMV/ <帳號>@login-ice.pace.gatech.edu:~/spMV/
```

## 2. 在 PACE 登入節點，一個指令送出全部

```bash
cd ~/spMV
module avail gcc openmpi cmake metis     # 先看模組名稱
bash scripts/pace/submit_all.sh --exclusive
```

- 需要 account 或 QOS 就接在後面：`submit_all.sh -A <account> -q <qos> --exclusive`。
- 佇列不接受 `--exclusive` 就拿掉，但節點可能跟別人共用，計時會比較不準。
- 模組名稱不同：`PACE_MODULES="gcc/<版本> openmpi/<版本> cmake" bash scripts/pace/submit_all.sh ...`。
- 沒有 METIS 模組：`gp` 會自動跳過。若自己裝了，先 `export METIS_ROOT=<路徑>`。

只跑一部分：`JOBS=m1_m4 bash scripts/pace/submit_all.sh ...`，或 `JOBS=m5`。

它會下載矩陣、試編譯，再送出工作。`m1_m4` 是獨立的，M5 的三個依序執行：

| 工作 | 內容 | 時間上限 |
|---|---|---|
| `m1_m4` | M1 到 M4，含 M2 的 chunk 和 nnz 實驗 | 4 小時 |
| `pace_try` | 快速檢查；失敗的話後面兩個不會跑 | 30 分鐘 |
| `pace` | 8 個矩陣，1–16 個 rank，3 次重複 | 4 小時 |
| `pace_large` | M6、NLR、AS365（各超過 2000 萬個非零元），只跑 row_halo | 6 小時 |

每個工作都在自己的計算節點上重新編譯（`-march=native` 要配合那台的 CPU）並跑測試。每個 rank 都會讀整個矩陣，M6 一個 rank 約 1.3 GB，所以大矩陣申請 48 GB。

有工作在排隊或執行時，不要更新同一個資料夾裡的程式碼：每個工作開始時都會用當下的程式碼編譯。要跑新版本就 clone 到另一個資料夾。

## 3. 看進度

```bash
squeue -u $USER
tail -f logs/m5-<job id>.out
```

`pace_try` 失敗時，後面的工作會卡在 `DependencyNeverSatisfied`，用 `scancel <job id>` 取消，修好再重送。

## 4. 拿回結果

```bash
# PACE 上
tar czf m5_pace.tgz results/*pace* logs
# 本機
cd ~/projects/spMV && scp <帳號>@login-ice.pace.gatech.edu:~/spMV/m5_pace.tgz . && tar xzf m5_pace.tgz
```
