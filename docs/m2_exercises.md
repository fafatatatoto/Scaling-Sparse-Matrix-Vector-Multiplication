# M2 練習：能不能分得更好？

M2 的第一個問題「加 thread 為什麼不會一直變快」已經有答案：大矩陣在 4 個 thread 左右就碰到只讀頻寬上限（約 35 GB/s，見 `plots/m2_speedup.png`）。

這份練習回答第二個問題：**換一種分工方式，能不能更快？** 三個練習都要先寫下預測，再跑實驗，最後用結果回答問題。預測錯了沒關係，錯在哪裡才是重點。

接線已經做好了（CLI、CSV、腳本、畫圖、測試）。要你寫的地方都標了 `TODO(M2 exercise ...)`，或是在下面說明。

---

## 練習 A：dynamic 的 chunk 要多大？

### 先預測（跑之前寫下來）

1. `dynamic,1` 和 `static` 比，在 cant（50 MB）上誰快？在 bcsstk17（5.5 MB）上呢？
2. 固定 thread 數（例如 4），chunk 從 1 → 16 → 64 → 256 → 1024，SpMV 的速度（GFLOP/s；圖上畫成比 serial 快幾倍）會怎麼變？會有一個最好的值嗎？
3. 哪些矩陣「怎麼換都差不多」？為什麼？

### 跑

```bash
TAG=chunks THREADS="4 6 8" REPEATS=3 \
SCHEDULES="static dynamic,1 dynamic,16 dynamic,64 dynamic,256 dynamic,1024 guided" \
./scripts/run_m2.sh
python3 scripts/plot_m2_chunks.py results/m2_chunks.csv plots/m2_chunks.png
```

大約 20 分鐘。結果在 `results/m2_chunks.csv`，圖在 `plots/m2_chunks.png`。

### 回答

- `dynamic,1` 慢了多少？用「每一列要做的工作」和「搶一次號碼牌的成本」來解釋。提示：cant 一列平均約 64 個非零元，west0479 一列只有約 4 個。
- 門塞住的矩陣和放得進 cache 的矩陣，對 chunk 的敏感度一樣嗎？為什麼？
- 你會選哪個預設排程？理由是什麼？

---

## 練習 B：哪些 CPU 是大核？

i5-13420H 有 4 顆 P-core（每顆 2 個超執行緒）和 4 顆 E-core，共 12 個邏輯 CPU。WSL 回報成「6 核 × 2」，所以看不出誰是誰。

### 要你寫：`scripts/probe_cpus.sh`

對每一個邏輯 CPU `k = 0 .. 11`，只在那顆 CPU 上跑一次單執行緒量測，印出 `k`、FMA 峰值和頻寬。

提示：

- `taskset -c k <command>` 會把程式限制在 CPU `k` 上執行。
- `./build/spmv --machine --min-seconds 0.2` 會量單執行緒的 `peak_gflops`（純計算），以及 `stream_gbps`、`read_gbps`。哪一個最適合分辨大小核？為什麼？
- 整個掃描跑 2 到 3 次。同一個 `k` 每次都一樣快嗎？如果不一樣，代表什麼？（想想 WSL 的虛擬 CPU 是不是固定對應到同一顆實體核心。）
- 用 `awk` 從 `key: value` 格式的輸出裡取出你要的欄位。

### 再做：只用快的 CPU

假設你找到一組快的 CPU，例如 `F="0,2,4,6"`：

```bash
OMP_SCHEDULE=static     taskset -c $F ./build/spmv data/scircuit.mtx --omp --threads 4
OMP_SCHEDULE=dynamic,64 taskset -c $F ./build/spmv data/scircuit.mtx --omp --threads 4
```

再拿一組快慢混合的 CPU 做同樣的事，比較 static 和 dynamic 的差距。

### 回答

- 快和慢的 CPU 差幾倍？
- 混合時，static 是不是比 dynamic 掉得多？這跟 M2 圖上 6 個 thread 時 static 往下掉有關嗎？
- 如果 WSL 讓你分不出來，就把它寫下來，這也是一個結論。在原生 Linux 上會怎麼做？（提示：`lscpu -e`，以及 `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`。）

---

## 練習 C：照非零元個數切，不照列數切

`schedule(static)` 讓每個 thread 拿一樣多「列」。但每列的長度不同，所以每個 thread 拿到的「非零元」不一樣多。`static_imbalance` 量的就是這個差距。

### 要你寫：`csr_spmv_omp_nnz`（`src/spmv.cpp`）

目標：thread `i`（共 `T` 個）負責一段**連續**的列，這段列的非零元大約是 `nnz / T` 個。不使用 `omp for`。

提示：

- 用 `#pragma omp parallel`（不是 `parallel for`），在裡面用 `omp_get_thread_num()` 和 `omp_get_num_threads()` 取得自己的編號和總人數。要 `#include <omp.h>`。
- 第 `i` 個切點，是第一個滿足 `row_ptr[r] >= nnz * i / T` 的列 `r`。`row_ptr` 是遞增的，所以可以用二分搜尋（`std::lower_bound`）。
- 這一段是 `[切點(i), 切點(i+1))`，而且 `切點(0) = 0`、`切點(T) = nrows`。
- 每一列內的加總順序要跟 `csr_spmv` 一模一樣，否則結果不會逐位元相同，測試會失敗。
- `T` 可能比列數還多（測試會用 13 個 thread 跑 4 列的矩陣）。你的切法會不會切出空的段？空的段會出錯嗎？
- `nnz * i` 用 `int64_t` 算會溢位嗎？

### 檢查

```bash
cmake --build build -j && ./build/test_correctness
```

沒寫之前，測試會印出 `SKIP csr_spmv_omp_nnz`。寫對了就不會再出現 SKIP，最後印 `ok`。

### 先預測，再跑

這批矩陣的 `static_imbalance` 在 1.0 到 1.4 之間（見 `results/table_m2.csv`）。預測哪幾個矩陣會因為新的切法變快，會快多少。

```bash
TAG=nnz THREADS="1 2 4 6 8 10" REPEATS=3 KERNELS="omp omp_nnz" SCHEDULES="static" ./scripts/run_m2.sh
```

`plots/m2_nnz_speedup.png` 會多一條 `nnz-balanced` 的線。

### 回答

- 哪些矩陣變快了？跟 `static_imbalance` 的大小有關嗎？
- 門塞住的矩陣有變快嗎？用 roofline 解釋。
- 跟 `dynamic,64` 比呢？nnz 切法有什麼 dynamic 沒有的好處？（提示：x 和 y 的 cache 重複使用、每次結果是否一樣、有沒有搶號碼牌的開銷。）它又沒辦法處理什麼情況？（提示：練習 B。）

---

## 寫完之後

把三個練習的回答寫進 `docs/` 的 M2 結論。寫完可以請 Claude 幫你 review 程式碼和推論。
