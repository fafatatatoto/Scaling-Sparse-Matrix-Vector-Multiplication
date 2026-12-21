# M4 練習：矩陣怎麼切，寄信（通信）差多少

**情境**：p 個 process，每個有**自己的記憶體**，看不到別人的資料。`x` 和 `y` 都切成 p 段，各自拿一段。算 `y = A·x` 時，缺什麼就要用 MPI 寄信去要。

你只要寫 `src/mpi_spmv.cpp` 裡的 6 個函式：每種切法各一個 `setup`（只做一次）和一個 `step`（每次 SpMV 都做）。誰拿哪一段，寫在 `include/mpi_spmv.hpp` 的表格裡。

可以用的工具：

- `extract_block(A, rows, cols)`：切出 A 的一塊
- `csr_spmv(local, x, y)`：M1 寫的 kernel
- `timed(t.comm_s, [&]{ ... })`：計時，寄信記到 `comm_s`，計算記到 `compute_s`

測試：`ctest --test-dir build --output-on-failure`，會用 1、2、3、4 個 process 跑。

---

## 練習 A：按列切（row）

```
        x（每人一段）
          ↓ 大家把自己那段寄給所有人（Allgatherv）
A: ┌──────────┐
   │ rank 0   │ → y 第 0 段
   │ rank 1   │ → y 第 1 段
   │ ...      │
   └──────────┘
```

每人拿 A 的**幾列**，但這些列會用到**整條 x**，所以要先把大家的 x 段湊成完整的 x。

- **setup**：`d.local = extract_block(A, d.y_owned, {0, A.ncols})`；`d.x_work` 開成完整 x 的長度；`d.counts`、`d.displs` 填好「每個 rank 的 x 段多長、從哪裡開始」（用 `block_range`）。
- **step**：`MPI_Allgatherv` 把 x 湊進 `d.x_work`（comm），再 `csr_spmv(d.local, d.x_work, y)`（compute）。

## 練習 B：按欄切（col）

每人拿 A 的**幾欄**，剛好對上自己手上那段 x，不用先要 x。但每人算出來的是**整條 y 的一部分和**，要把大家的加起來，每人再留自己那段。

- **setup**：`local` 拿哪幾欄？`d.y_work` 開成完整 y 的長度；`d.counts` 填好每個 rank 的 y 段多長。
- **step**：`csr_spmv` 算出 `d.y_work`（compute），再用 `MPI_Reduce_scatter` 加總並分段（comm）。

## 練習 C：二維格子（2d）

p 個 rank 排成 `pr × pc` 的格子（例如 4 = 2×2）。rank 在第 `my_row` 列、第 `my_col` 行，拿 A 對應的那一塊。

- x 只在格子的**第 0 列**有：沿著**同一行**往下廣播（`MPI_Bcast`）。
- 算完的部分 y 沿著**同一列**加總到**第 0 行**（`MPI_Reduce`）。

**setup**：

- 用 `MPI_Comm_split` 做出 `d.row_comm`（同一列的人）和 `d.col_comm`（同一行的人）。
- 切出 `local`（列段：`block_range(n, pr, my_row)`，欄段：`block_range(m, pc, my_col)`）。
- 開好 `x_work`、`y_work`。

**step**：

1. 第 0 列的人把 `x` 複製進 `x_work`。
2. 在 `col_comm` 上 `Bcast`。
3. 算。
4. 在 `row_comm` 上 `Reduce`，加總到第 0 行。

---

## 預測（跑之前寫）

每次 SpMV，每個 rank 大約要收或送多少個 double？用 n（列數）和 p 表示：

1. row：？
2. col：？
3. 2d：？

p 變大時，哪一種的寄信量長得最慢？

## 跑

```bash
./scripts/run_m4.sh        # RANKS="1 2 4 6 8"，3 種切法，3 次重複
```

圖：

- `plots/m4_time.png`：計算和寄信的時間，疊成長條
- `plots/m4_speedup.png`：相對於 1 個 rank 的加速比

注意：`comm_s` 也包含**等別人**的時間。算得快的 rank 會在下一次寄信時，等算得慢的 rank。
