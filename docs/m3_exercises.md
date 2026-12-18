# M3 練習：少讀一點資料會不會比較快？

M2 的結論：大矩陣在大約 4 個 thread 時就把只讀頻寬吃滿了，再加 thread 也沒用。M3 要問的是：**頻寬吃滿以後，如果每次乘法讀的 byte 變少，會不會變快？**

做法是 register blocking（BCSR）：把相鄰的非零元收進 `r×c` 的小方塊，每個方塊只存一個欄號。代價是方塊裡空著的格子要補 0。

接線都已經做好（`--bcsr`、`--fill`、CSV、`run_m3.sh`、畫圖、測試）。要你寫的只有 `src/bcsr.cpp` 裡標了 `TODO(M3 exercise ...)` 的三個地方。資料怎麼排列，寫在 `include/bcsr.hpp` 最上面。

符號：

- `r`、`c`：方塊的列數、欄數
- `nnz`：原本的非零元個數
- `nblocks`：存下來的方塊數
- `f`（fill ratio）= `nblocks·r·c / nnz`：每個真正的非零元，平均要存幾格（≥ 1）

---

## 練習 0：先預測（不用寫程式）

```bash
for m in west0479 bcsstk17 pdb1HYS consph cant scircuit mac_econ_fwd500 cage12; do
  echo "== $m"; ./build/spmv data/$m.mtx --fill
done
```

這個指令會印出每種方塊大小的 `nblocks` 和 `f`。它直接從 CSR 數格子，不需要你的程式。

每個非零元要讀的 byte（先不算 `x`、`y`、row pointer）：

```
CSR:   8 + 4              = 12
BCSR:  8·f + 4/(r·c)
```

寫下來：

1. 每個矩陣用哪一種方塊，讀的 byte 最少？跟 CSR 比，少了幾 %？
2. 哪些矩陣用了 BCSR 一定會變慢？為什麼？
3. 在 6 個 thread（頻寬吃滿）的時候，你預期加速比會接近「byte 減少的比例」嗎？1 個 thread 的時候呢？
4. cant、consph、pdb1HYS 的 `3x3` 填充率特別低。想想這些矩陣是什麼東西（結構力學：每個節點有 x、y、z 三個方向），為什麼會是 3？

---

## 練習 A：`csr_to_bcsr`

把 CSR 轉成 BCSR。規則都在 `include/bcsr.hpp`：

- 方塊對齊格線：方塊 `(bi, bj)` 涵蓋第 `bi·r .. bi·r+r-1` 列、第 `bj·c .. bj·c+c-1` 欄。
- `block_col` 存的是 `bj`，不是欄號；在同一個 block row 裡要由小到大。
- 第 `k` 個方塊的格子 `(i, j)` 放在 `values[k·r·c + i·c + j]`。
- 沒有值的格子是 0。

提示：

- 一次處理一個 block row，也就是連續 `r` 列。這 `r` 列碰到了哪些 `bj`？
- 先決定這個 block row 有哪些方塊，再把值填進去。
- 寫完以後跑 `./build/test_correctness`。測試會逐一檢查方塊數、`block_row_ptr`、`block_col`，以及每個值有沒有放在正確的格子。它也會拿 `nblocks` 跟 `block_stats` 的結果比對。

---

## 練習 B：`bcsr_spmv`（通用版）

計算 `y = A·x`，`r`、`c` 在執行時才知道。迴圈結構是：每個 block row → 每個方塊 → `i < r` → `j < c`。

- `x`、`y` 都已經補到 `nb_cols·c` 和 `nb_rows·r`，所以不用檢查邊界。
- 一個 block row 會寫 `r` 個 `y`。累加的暫存變數要放在哪裡？
- 外層加上 `#pragma omp parallel for schedule(runtime)`，跟 `csr_spmv_omp` 一樣。

測：`./build/test_correctness`。接著挑一個矩陣試試：

```bash
./build/spmv data/cant.mtx --bcsr 3x3
./build/spmv data/cant.mtx                  # CSR 對照
```

**先記下來**：通用版跟 CSR 比，是快還是慢？為什麼？想想 `i < r` 這個迴圈，編譯器在編譯時知不知道它要跑幾次。

---

## 練習 C：`bcsr_spmv_fixed<R, C>`（展開版）

跟練習 B 一樣的 kernel，但 `R`、`C` 是 template 參數，編譯時就已經知道。dispatch（`bcsr_spmv_unrolled` 依照 `A.r`、`A.c` 選出對應的 instance）已經寫好了。

- 迴圈寫法可以跟 B 一模一樣，只是把 `r`、`c` 換成 `R`、`C`。編譯器會自己展開，累加器也能放進 register。
- 想確認的話，可以看組語：`objdump -d build/libspmv_core.a | less`，找 `bcsr_spmv_fixed<2, 2>`。
- 測：`./build/test_correctness`，然後執行 `./build/spmv data/cant.mtx --bcsr 3x3 --unrolled`。

---

## 練習 D：跑完整的比較

```bash
./scripts/run_m3.sh          # THREADS="1 6"，6 種方塊，2 個 kernel，3 次重複
```

大約 15 分鐘。產出：

- `plots/m3_gflops.png`：每個矩陣一格，GFLOP/s 對方塊大小。虛線是 CSR，x 軸標籤上有 `f`。
- `plots/m3_model.png`：x 軸是模型預測「byte 少了幾倍」，y 軸是實際快了幾倍。點落在對角線上，代表「時間 = byte ÷ 頻寬」。
- `results/table_m3.csv`

回答：

1. 你在練習 0 的預測，對了幾個？錯的是哪幾個、錯在哪？
2. 在 `m3_model.png` 上，6 thread 的點和 1 thread 的點，哪一組比較靠近對角線？為什麼？（想想 M1、M2：1 個 thread 的時候，瓶頸真的是頻寬嗎？）
3. `1x1` 的 BCSR 跟 CSR 讀的 byte 一樣多，速度卻不一樣。差在哪裡？
4. 有沒有點在對角線上方很遠，也就是快得比 byte 少的還多？可能原因：working set 變小、放進了 cache，或 CSR 本身就不在 roof 上。
5. 如果要替每個矩陣自動選方塊大小，只看 `f` 夠嗎？你會用什麼規則？

把預測和答案寫在這份檔案下面。
