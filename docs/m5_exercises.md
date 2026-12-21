# M5 練習：哪種排列最划算？

**問題**：哪種重新排列最能減少通訊、讓 x 更常被重用？花在排列上的時間值不值得？

兩個角度：

- **多個 rank**：讓每個 rank 需要的 x 大多在自己手上，向別人要的就變少。
- **1 個 rank**：沒有通訊，只看排列能不能讓 x 留在 cache 裡被重用。

參考：Islam, Xu, Dai, Buluç, *Improving SpGEMM Performance Through Matrix Reordering and Cluster-wise Computation*（SC '25, arXiv 2507.21253）。他們在 SpGEMM 上比了 10 種排列（Table 2）和排列的成本（Figure 10）。M5 在 SpMV 上問同樣的問題。

練習：

- A：RCM（降低 bandwidth）
- B：halo exchange（只要我用得到的 x）
- C：degree order（最便宜的對照組）
- D：graph partitioning，用 METIS（目標就是少切邊 = 少通訊）
- E（選做）：Gray order（把長得像的列排在一起）

M4 的 row 會把整條 x 都要過來，所以排列對它沒有效果。B 寫好以後，排列才會有效果。

---

## 練習 A：RCM（`src/reorder_rcm.cpp`）

把矩陣看成一張圖：第 i 列和第 j 欄有非零元，就代表 i 和 j 是朋友。**RCM 就是讓朋友的編號排得很近。**

演算法（BFS，逐層往外擴）：

1. 從**朋友最少**、還沒被拜訪過的點開始，放進佇列。
2. 從佇列取出一個點，把它還沒拜訪過的朋友，**按朋友數由少到多**加進佇列。
3. 佇列空了，但還有點沒拜訪過（圖不連通）→ 回到第 1 步。
4. 拜訪的順序**反過來**，就是答案。

工具（在 `include/reorder.hpp`）：

- `g.n`：點的數量
- `g.adj[g.ptr[v] .. g.ptr[v+1]-1]`：v 的朋友
- `g.degree(v)`：v 有幾個朋友

測試會把一個 12×12 的網格打亂，看你的 RCM 能不能把它排回來（bandwidth ≤ 24）。

## 練習 B：halo exchange（`src/mpi_spmv.cpp` 最下面）

**setup_row_halo**：

1. `local`、`x_work` 跟 `setup_row` 一樣。
2. 找出 `local` 用到、但**不在我的 `x_owned` 裡**的欄號，排序並去重 → `recv_idx`。
3. 用 `owner_of(j, A.ncols, d.size)` 算出每個欄號歸誰管，數一數 → `recv_counts`、`recv_displs`。
4. 告訴每個人「我要你的哪些」：
   - `MPI_Alltoall` 交換 counts → `send_counts`
   - `MPI_Alltoallv` 交換欄號 → `send_idx`
   - 再把 `send_idx` 減掉 `x_owned.begin`，變成「我手上 x 的第幾個」。
5. 開好 `send_buf`、`recv_buf`。

**step_row_halo**：

1. 打包：`send_buf[k] = x[send_idx[k]]`。
2. `MPI_Alltoallv` 寄出 `send_buf`，收進 `recv_buf`。
3. 拆包：`x_work[recv_idx[k]] = recv_buf[k]`，再把自己的 `x` 複製進 `x_work` 的對應位置。
4. `csr_spmv(d.local, d.x_work, y)`。

測試會檢查你要收的 x 數量，跟模型算出來的一樣多。

## 練習 C：degree order（`src/reorder_degree.cpp`）

**朋友多的排前面。**

1. 依 `g.degree(v)` 由大到小排。
2. 朋友數一樣的，原本編號小的在前（stable）。

測試：`tiny.mtx` 的 degree 是 2, 1, 2, 1，答案要是 `0 2 1 3`。

## 練習 D：graph partitioning（`src/reorder_gp.cpp`）

先裝 METIS，重跑 cmake：

```bash
sudo apt install libmetis-dev
cmake -S . -B build && cmake --build build -j
```

沒有 sudo 的話，解壓到家目錄也可以：

```bash
cd /tmp && apt download libmetis-dev libmetis5
for f in libmetis*.deb; do dpkg -x "$f" ~/.local/metis; done
cd ~/projects/spMV && cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/.local/metis/usr && cmake --build build -j
```

cmake 會印 `METIS found`。沒裝的話 gp 會被跳過，其他照常。

**把圖切成 nparts 塊，切斷的邊越少越好；再把同一塊的點排在一起。**

1. `nparts == 1` → 回傳 0, 1, ..., n-1。
2. 把 `g.ptr`、`g.adj` 轉成 METIS 要的 `idx_t` 陣列（`xadj`、`adjncy`）。`symmetric_graph` 已經去掉對角線、而且是對稱的，正是 METIS 要的格式。
3. 呼叫 `METIS_PartGraphKway`：`ncon = 1`，權重都給 `NULL`，結果在 `part[v]`（v 屬於哪一塊）。記得檢查回傳值是 `METIS_OK`。
4. 先列第 0 塊的點，再列第 1 塊……同一塊裡照原本編號的順序。

查 API：`/usr/include/metis.h`，或 METIS 手冊的 `METIS_PartGraphKway` 那一節。

測試：把 12×12 網格打亂，切 4 塊，區塊外的比例要 ≤ 0.2（打亂時大約是 0.6）。

想一想：METIS 切出來的每塊大小差不多，但不一定剛好等於 `block_range` 的切法。差一點點會怎樣？另外，METIS 平衡的是**點數**，可是每個 rank 的工作量是 **nnz**。

## 練習 E（選做）：Gray order（`src/reorder_gray.cpp`）

**非零元落在差不多欄位的列，排在一起。**

1. 把欄位切成 64 段：`segment(j) = j * 64 / ncols`（用 int64 算，免得溢位）。
2. 每一列做一個 64-bit 的簽名：碰到第 s 段，就把第 s 個 bit 設成 1。
3. 簽名在 Gray code 序列裡的位置（inverse Gray code）當作 key：`b = g; b ^= b >> 1; b ^= b >> 2; ...; b ^= b >> 32`。
4. 依 key 由小到大排，一樣的話原本編號小的在前。

這是論文 Gray ordering 的簡化版（原版還會把稀疏列和稠密列分開處理）。

測試：一個 6×6 的小矩陣，答案寫在 `test_gray` 的註解裡。

---

## 預測

1. cant 這類 FEM 矩陣原本就排得不錯。換成 RCM 以後，區塊外的比例會變很多嗎？
2. `random`（故意打亂）會讓區塊外的比例變成多少？提示：p 個 rank 時，隨機的一個非零元落在自己區塊裡的機率是多少？
3. `random_rcm` 能救回來嗎？
4. 原本的排列下，row_halo 的 comm 時間會比 row 少嗎？打亂以後呢？
5. degree order 會讓 cant 的區塊外比例變好還是變壞？為什麼？
6. gp 的區塊外比例會比 rcm 低嗎？rank 越多，差距會變大還是變小？
7. 1 個 rank 時，rcm、gp、gray 的 GFLOP/s 會比 none 高多少？論文說 SpMV 上的排列通常只快 10% 左右。random 會掉多少？
8. rcm 要跑幾次 SpMV，才能把排列的時間賺回來？跟論文 Figure 10（SpGEMM）比，SpMV 比較好還是比較難攤平？為什麼？

## 跑

```bash
./scripts/run_m5.sh
```

預設跑 `none rcm random random_rcm degree gp gray`，rank 數 `1 2 4 8`。還沒寫好的排列會讓 spmv_mpi 停下來，先用 `REORDERS="none rcm random"` 之類的只跑寫好的。1 個 rank 時 gp 切 64 塊（`SINGLE_PARTS`）；p 個 rank 時切 p 塊。

圖：

- `plots/m5_locality.png`：區塊外非零元的比例
- `plots/m5_comm.png`：寄信時間；虛線是 row，實線是 row_halo
- `plots/m5_single.png`：1 個 rank 的計算 GFLOP/s，只看 x 的重用

表 `results/table_m5.csv` 多兩欄：`reorder_ms`（算排列加上套用的時間），`breakeven_spmvs`（要跑幾次 SpMV 才能賺回來）。
