# AI Daily

## 2027-01-02｜RiffAttention：自迴歸影片擴散裡多數 head 的注意力「停在相對位置」，只有約 24% 會沿著 30 秒 rollout 漂向 sink chunk——用長 rollout 的穩定性把 head 分成 template-guided（讀離線 LUT）與 content-guided（線上按 query 預算選 tile），LongLive 30 秒影片擴散迴圈 1.74×、端到端 1.40×，PSNR 17.84 dB 為所有稀疏方法最高（Amap, Alibaba Group，Yihan Guo、Xin Liu、Yanqing Zhu、Mu Xu，arXiv:2612.46189v1）

> **今日一句話**：稀疏注意力的常見分法是「空間上鄰近」（STA、SVG）、「時間上鄰近」（Light Forcing）或「當下 QK 分數高」（SpargeAttn 類）。RiffAttention 換了一個軸：**時間上的穩定性**。在 LongLive 上以 1,000 個 prompt 追蹤 40 個 chunk，多數 head 在固定相對位置的 KV tile 上一直抓到大部分注意力質量（跨 prompt 的 P10–P90 帶寬只有約 10 個百分點），而另一小撮 head 會從「看當前 chunk」變成「看 sink chunk」——同一組固定位置在 chunk 4–8 的覆蓋是 94.8%，到 chunk 32–40 只剩 9.4%。於是作者只做兩件事：對穩定的 head 把 tile 選擇**搬到離線**（lookup table，LUT），對會漂移的 head 在**線上**只選位置、數量則由離線校準好的逐 query-tile 預算 $\kappa_q$ 決定。剩下的兩個細節——每個 query tile 自己的預算、以及用歷史 latent 之間的選取 IoU 剪掉舊 chunk——都是從觀測直接推出的。結果是兩個 AR 影片模型上保真度（對同 seed 全注意力輸出的 PSNR／SSIM／LPIPS）都是稀疏方法最佳。

![Fig. 6：方法總覽。template-guided head 在離線階段儲存每個 (phase, layer, head) 的 LUT（含 sink、older、latest 三類位置），推論時 chunk $t$ 與 $t+1$ 直接查表（剪枝後的格子顯示為斜線）；content-guided head 在離線階段只記每個 query tile $q_1,q_2,q_3$ 的預算 $\kappa_q$（2、4、3），推論時以 tile 平均的 QK 分數排名後只取前 $\kappa_q$ 個位置。](../../../../asset/2027-01-02-RiffAttention/fig6_overview.webp)

## 論文基本資料

- **題名**：*Classifying Heads by Stability over Long Rollouts: Training-Free Sparse Attention for Autoregressive Video Diffusion*。
- **作者／單位**：Yihan Guo\*、Xin Liu\*、Yanqing Zhu、Mu Xu（共同一作：Yihan Guo、Xin Liu），**Amap, Alibaba Group**（高德地圖 CV 團隊）。
- **venue**：arXiv:2612.46189v1（cs.CV，2026-12-29 上線），預印本，未標註會議。
- **程式碼**：https://github.com/amap-cvlab/RiffAttention （arXiv 摘要宣稱公開，GitHub repo 於 2026-12-30 更新；README 具體支援哪些 kernel 未在論文交代）。
- **LLM 使用聲明**：論文附有 LLM Usage Statement，說明用 OpenAI Codex 協助實作程式、繪圖與潤稿。
- **引用狀態**：上線 4 天，Semantic Scholar 尚無引用記錄；本篇「相關研究」以論文參考文獻與 repo 既有解析為主。

## 為何選它

本日先看 Hugging Face Papers 的 trending 與每日列表。當週熱門以 agent harness、computer-use agent（SkyCUA、Freehand、Harness²）為主，與生成模型距離較遠；因此改用搜尋工具以使用者偏重的六條線（energy-based、JEPA、visual autoregressive、training-free、attention modulation、zero-shot）交叉搜尋 2026-12-05 之後的 cs.CV 論文，候選包括 Coarse-to-Sparse Diffusion（2612.10446）、Inference-Time Self-Aligned Drift for Few-Step Flow Matching（2612.11580）、Rollout Endpoint Supervision for Flow Matching（2612.28260）、EMMA（2612.17680）、Sphere Encoders（2612.06311）。這些 arXiv ID 都拿去和 repo 既有 268 篇解析比對過，確認都未寫過；同時排除了 2610.31889 TEM、2612.17346 Code as Pixels、2612.10653 TRACE 等已收錄的論文。

本篇勝出的理由有三。第一，它落在使用者偏重的 **training-free + attention modulation** 線，而且是自迴歸（AR）串流影片，與 repo 裡的 DeepSink（next-scale AR 的 sink 是回讀通道）、EAAR（AR 投機解碼）、Custom Forcing（Persistent KV）剛好構成「AR 串流的 KV／注意力管理」一組。第二，核心觀測可以寫成乾淨的公式：tile 質量、覆蓋率、最短前綴長度、逐 query 預算與 IoU，整條推導不需要額外網路，改寫成免訓練的診斷器或能量閘門都很容易。第三，Observation 2 的「注意力沿 rollout 漂向 sink chunk」與 DeepSink 的「sink 是資訊通道」互相印證，是很適合延伸成新題目的缺口。

## 背景／相關研究

**雙向影片擴散的稀疏注意力。** STA（ICML 2025）用滑動 tile 的局部窗，Radial Attention 用 O(n log n) 的能量衰減稀疏圖樣，SVG／Sparse VideoGen2（ICML 2025）線上選空間或時間的圖樣並做語意排列，SpargeAttention 與 XAttention（ICML 2025）用兩階段過濾與反對角線分數選 block，其他方法則離線校準 mask 或跨去噪步重用稀疏決策。這些方法的共同前提是：**同一段 clip 的注意力在整段上大致平穩**，可以直接從當前 QK 判斷重要 tile。

**AR 影片擴散的稀疏注意力。** AR 模型有 rolling KV cache，當前面包永遠是 query，KV 則是 sink chunk＋歷史＋當前 chunk。Dummy Forcing（Guo et al., 2026）用 head 型態直接給不同上下文長度；Forcing-KV 混合結構化剪枝與相似度壓縮；HeadCast 依 head 型別分配 cache 政策；Focused Forcing 對每個 query frame 各自選歷史；Light Forcing（repo 2026-02 已解析）先選 frame 再選 block；DASA 依局部運動保留動態 token；可訓練版本有 Sparse Forcing（學習持久記憶）與 MonarchRT（Monarch 結構微調）。

**頭部分類的前例。** 語言模型這邊，StreamingLLM 發現 attention sink，DuoAttention（Xiao et al., ICLR 2025）把 head 分成「retrieval head（需要全 KV）」與「streaming head（只要 sink＋局部窗）」，H2O／SnapKV／PyramidKV 則依 token 重要性壓縮 KV。RiffAttention 的 template-guided／content-guided 分類在精神上接近 DuoAttention，但判準不同：DuoAttention 看的是**當下**的注意力分布，RiffAttention 看的是**離線 LUT 在整個長 rollout 上的最低覆蓋**——這正是 Observation 2 要防的「短 rollout 看起來穩定、長 rollout 才漂移」。

**為何不能直接搬。** 論文指出兩個 AR 特有的問題。第一，選錯 tile 會污染當前 chunk，而後續 chunk 以它為條件，錯誤會累積。第二，每個 chunk 只有 4 個去噪步，線上選 tile 或壓縮 KV 的成本攤不平。在 H100 上，LongLive 的注意力占了擴散執行時間的 49.55%，所以它確實是最大的單一成本項，但可回收的加速上限也受這個比例限制。

## 核心貢獻

1. **把「注意力穩定性」當成稀疏化的判準**：用離線 LUT 當探針，在 1,000 個未參與校準的 prompt 上追蹤 30 秒 rollout，把 head 分成穩定（固定相對位置持續覆蓋）與漂移（後段轉向 sink）兩類，並把可離線的工作全部離線。
2. **逐 query-tile 的稀疏預算**：同一個 head 內不同 query tile 需要的 KV tile 數差異極大（2 到 95），逐 query 預算在不降保真度的目標下少算 6.2%–7.6% 的 QK tile。
3. **重疊剪枝**：部分 head 在多個歷史 latent 上選到相似空間區域（IoU 0.81–0.93），因此在 IoU 超過門檻時剪掉較舊 chunk 的選取，不破壞 kernel 對齊（whole-tile 剪枝比 token-level masking 快 3.48%）。
4. **實證**：LongLive 30 秒擴散 1.74×／E2E 1.40×，Self Forcing 5 秒擴散 1.52×／E2E 1.29×，兩者 PSNR、SSIM、LPIPS 都是稀疏方法最佳；附錄給了四個門檻與 LUT 校準集大小的完整敏感度表。

## 技術方法

### 3.1 符號：tile 與 LUT

AR 生成中，query $Q$ 來自當前 chunk（3 個 latent frame，每 frame 1,560 token），被切成 37 個寬 128 的 query tile；key/value 由 sink、兩個近期歷史 chunk 與當前 chunk 組成，共 148 個 KV tile（$148=4\times37$）。$B_q=B_k=128$。Lookup table（Eq. 1）把每個 query tile $Q_q$ 對應到一組 KV tile 下標：

$$
\mathcal{L}_q=\{j\mid \text{QK tile }(q,j)\text{ 被選中}\}.
$$

LUT 儲存的是**相對位置**，所以視窗往前推時，同一個下標會指向不同的歷史 chunk。kernel 只拜訪 LUT 列出的 tile，其餘 QK tile 不算，仍用 FlashAttention 的 pipeline 累加。

![Fig. 1：QK tile 與 LUT 表示。左邊每格是一個 $128\times128$ 的 QK tile（淺藍＝計算、白＝跳過），右邊 LUT 為每個 query tile 列出選中的 KV tile 下標，例如 $\mathcal{L}_1=\{0,2,5\}$。](../../../../asset/2027-01-02-RiffAttention/fig1_lut.webp)

### 3.2 從 dense 注意力量出每個 tile 的質量（Eq. 2）

令 $A(u,v)$ 為 query token $u$ 到 key token $v$ 的 dense 注意力機率。每個 chunk 有四個去噪步加一次 cache 更新，論文稱為五個 **attention phase** $s$。對 prompt $p$、chunk $t$、phase $s$、layer–head $h$，從 query tile $Q_q$ 分配到 KV tile $K_j$ 的質量為

$$
a^{s,h}_{p,t}(q,j)=\frac{1}{n_q}\sum_{u\in Q_q}\sum_{v\in K_j}A(u,v),
$$

其中 $n_q$ 是有效 query 數。每一行 $\sum_j a^{s,h}_{p,t}(q,j)=1$。

### 3.3 離線 LUT：最短前綴（Eq. 3–4）

在 $t_0=4$（KV 視窗第一次填滿）對 10 個校準 prompt 平均：

$$
\bar a^{s,h}(q,j)=\frac{1}{|\mathcal P_{\mathrm{cal}}|}\sum_{p\in\mathcal P_{\mathrm{cal}}}a^{s,h}_{p,t_0}(q,j).
$$

把 $\bar a^{s,h}(q,\cdot)$ 由大到小排成 $\pi_1,\pi_2,\dots$，取累積質量達到 $\tau_{\mathrm{cal}}=0.9$ 的最短前綴：

$$
k_q^{s,h}=\min\Bigl\{m:\sum_{i=1}^{m}\bar a^{s,h}(q,\pi_i)\ge\tau_{\mathrm{cal}}\Bigr\},\qquad
\mathcal{L}_q^{s,h}=\{\pi_1,\dots,\pi_{k_q^{s,h}}\}.
$$

這一步本身就是一個「自由能閘門」：$-m$ 項數與 $\log(\text{殘餘質量})$ 之間的取捨。$k_q$ 平均 45.89 個（上限 148），大約是 dense 的 31%。

### 3.4 四個觀測

**觀測 1（穩定區域）。** 把 LUT 當固定探針凍結，在 1,000 個未參與校準的 prompt 上計算 head 級覆蓋（Eq. 5）：

$$
c^{s,h}_{p,t}=\frac{1}{N_Q}\sum_{q=0}^{N_Q-1}\sum_{j\in\mathcal L_q^{s,h}}a^{s,h}_{p,t}(q,j),\quad N_Q=37,
$$

再對 prompt 取「每個 prompt 在 chunk 4–40 的最低覆蓋」$w^{s,h}_p=\min_{t\in\mathcal T}c^{s,h}_{p,t}$，並看其分位數 $u_\alpha^{s,h}=\operatorname{Quantile}_\alpha(\{w^{s,h}_p\})$（Eq. 6）。多數 head 的 $w$ 很高，且 100 與 1,000 個 prompt 的 P50 只差 0.33–0.40 個百分點——在 10 個 prompt 上校準出來的 LUT 可以搬到上千個新 prompt。

![Fig. 2：(a) 360 個 head 的逐 prompt 最低覆蓋，依 1,000 prompt 的中位數排序，五個 phase 的 P10–P90 帶寬中位數約 10 個百分點；(b) layer 26、head 10、cache update 的固定區域覆蓋沿 chunk 變化，chunk 4–8 平均 94.8%，chunk 32–40 只剩 9.4%；(c) chunk 4／16／28／40 的 dense 熱圖，注意力從「當前 chunk」移向「sink chunk」。](../../../../asset/2027-01-02-RiffAttention/fig2_obs.webp)

**觀測 2（會漂移的 head）。** 部分 head 前段穩定、後段突然掉到 sink。論文因此主張：依**短 rollout** 行為給 head 固定分類的方法（Dummy Forcing、HeadCast、Forcing-KV 的 head 指派）在長片後段會失準。

**觀測 3（共享預算的浪費）。** 同一個 head 內，有些 query tile 只要 2 個 KV tile、有些要 95 個。若整個 head 共用 $K^{s,h}=\max_q k^{s,h}_q$，360 個 head 合計會多算 6.2%–7.6% 的有效 QK tile。

![Fig. 3：layer 2、head 4、第一個去噪步的 KV tile 需求差異（深藍＝最短的前綴，淺灰藍＝共享預算下多算的部分）。](../../../../asset/2027-01-02-RiffAttention/fig3_budget_tiles.webp)

![Fig. 4：五個 phase 中「已選有效 QK tile」占全部有效 QK tile 的百分比，共享 per-head 預算（灰）與逐 query-tile 預算（藍）都達到 90% 校準平均覆蓋；例如第一個去噪步由 42.0% 降到 34.4%。](../../../../asset/2027-01-02-RiffAttention/fig4_budget.webp)

**觀測 4（歷史重疊）。** 例如 layer 7、head 10，六個歷史 latent H1–H6 的選取區域高度重疊，H1–H5 與 H6 的空間對齊 IoU 為 0.81、0.86、0.93、0.82、0.87。

![Fig. 5：layer 7、head 10、第一個去噪步，藍色格為 90% 質量選取；下方數字為 H1–H5 與 H6 的選取 IoU。](../../../../asset/2027-01-02-RiffAttention/fig5_overlap.webp)

### 3.5 Head 分類（Eq. 7）

在另一組 $\mathcal P_{\mathrm{prof}}$（100 個 prompt）上用**全注意力**生成，量測原 LUT 的覆蓋。分類只看「每個 prompt 在各 chunk 的最低覆蓋」的中位數，以免早期高覆蓋掩蓋後期下滑：

$$
g=\begin{cases}1,&\operatorname{median}_{p\in\mathcal P_{\mathrm{prof}}}\bigl(\min_{t\in\mathcal T_{\mathrm{prof}}}c_{p,t}\bigr)\ge\tau_{\mathrm{reuse}}=0.80,\\[2pt] 0,&\text{否則}.\end{cases}
$$

$g=1$ 為 template-guided，$g=0$ 為 content-guided。分類在推論前固定：LongLive 的去噪步有 24.86%（358/1,440）、cache update 有 65/360 為 content-guided，共 423/1,800（約 23.5%）；Self Forcing 只有 0.21%——短片（7 個 chunk）內幾乎沒有漂移。

### 3.6 線上選取（Eq. 8）

content-guided head 對 tile 內的 Q 與 K 取平均，並把 pooled key 減去視窗內所有有效 key 的平均值（去除共享偏移），再算分數：

$$
\bar q_q=\operatorname{mean}(Q_q),\quad \bar k_j=\operatorname{mean}(K_j),\quad r_{p,t}(q,j)=\frac{\bar q_q^\top\bigl(\bar k_j-\bar k_{\mathrm{win}}\bigr)}{\sqrt d}.
$$

$$
\mathcal S_{p,t,q}=\begin{cases}\widetilde{\mathcal L}_q,&g=1\ \ (\widetilde{\mathcal L}_q\text{ 為剪枝後 LUT}),\\[2pt] \operatorname{TopK}_j\bigl(r_{p,t}(q,j),\kappa_q\bigr),&g=0.\end{cases}
$$

注意兩類 head 選好位置後都用**原始的** $Q,K,V$ 在選中的 tile 上算注意力；被跳過的 tile 的機率質量會被 softmax 重新分配給已選 tile，所以每個已選 tile 的權重被放大約 $1/c$ 倍（$c$ 為該 query 的覆蓋）。這是這類稀疏注意力「溫和版 attention modulation」的本質：保留相對排序，但整體調高溫度。

### 3.7 逐 query-tile 預算（Eq. 9）

令 $C_{t,q}(m)$ 為 chunk $t$、query tile $q$ 在 $\mathcal P_{\mathrm{prof}}$ 上、由**推論時同款 pooled 分數**排名後前 $m$ 個 KV tile 抓到的平均質量。預算取各 chunk 所需的最小 $m$ 的最大值：

$$
\kappa_q=\max_{t\in\mathcal T_{\mathrm{prof}}}\min\{m:C_{t,q}(m)\ge\tau_{\mathrm{dyn}}=0.90\}.
$$

預算張量形狀為 $5\times30\times12\times37$（phase、layer、head、query tile），平均 $\bar\kappa=59.44$。

### 3.8 重疊剪枝（Eq. 10）

對 template-guided head，把 LUT 選取展開成歷史 latent $f$（由舊到新）上的空間 token 集合 $\mathcal R_f$，與最新的 $\mathcal R_F$ 比較：

$$
J_f=\frac{|\mathcal R_f\cap\mathcal R_F|}{|\mathcal R_f\cup\mathcal R_F|},\qquad E=\{f\mid 1\le f<F,\ \mathcal R_f\ne\varnothing\}.
$$

若 $\min_{f\in E}J_f>\tau_{\mathrm{iou}}=0.70$，就把落在 $F$ 之前歷史 chunk 的 tile 從 LUT 移除（跨邊界的 tile 整塊保留，使所有 150 個 layer–phase 都用標準 kernel；token-level masking 版本要多 3.48% 擴散延遲）。KV cache 本身不動。作者明言：Eq. 7 是用原 LUT 判的，剪枝後覆蓋可以低於 $\tau_{\mathrm{reuse}}$。

![Algorithm 2：推論時，KV 視窗未滿則用 dense；之後 template-guided 直接查 $\widetilde{\mathcal L}_q$，content-guided 以 pooled 分數取 top-$\kappa_q$，再在選中的 tile 上算稀疏注意力。](../../../../asset/2027-01-02-RiffAttention/alg2.webp)

## 實驗結果

### 4.1 主表

測試兩個 AR 影片擴散模型：LongLive（30 秒，120 個 latent frame、40 個 chunk）與 Self Forcing（5 秒，21 個 latent frame、7 個 chunk），輸出 832×480、16 FPS，每 chunk 3 個 latent frame、4 個去噪步；單張 H100，batch 1。保真度與**同 prompt、同 seed 的全注意力輸出**配對計算，共 6,220 組影片對。

![Table 1：LongLive 30 秒上 Ours 擴散 37.44 FPS（1.74×）對 Light Forcing 29.66 FPS（1.38×），PSNR 17.84 dB（Light Forcing 16.21、DASA 13.44、Forcing-KV 13.05、Dummy Forcing 11.54），LPIPS 0.21；Self Forcing 5 秒上 PSNR 21.46 dB（Dummy Forcing 17.97），E2E 1.29×。VBench 上 Forcing-KV 在 Self Forcing 反而高 0.28 分。](../../../../asset/2027-01-02-RiffAttention/tab1_main.webp)

幾個數字值得記下。LongLive 上，相對於第二好的 Light Forcing，擴散吞吐高 26%（37.44 vs 29.66 FPS），PSNR 高 1.63 dB，LPIPS 由 0.27 降到 0.21。VBench-Long 幾乎不動（80.59→80.68），Self Forcing 的 VBench 甚至微降（82.36→82.30）——VBench 對稀疏造成的早期細節偏差不敏感，保真度（PSNR／SSIM／LPIPS）才是真正被拉開的指標。

![Fig. 7：30 秒 LongLive rollout 的可視比較（frame 1、239、477）。Ours 在 14.88 秒與 29.75 秒仍保留和服的綠金色花紋；DASA、Dummy Forcing、Forcing-KV 在最後一幀花色明顯改變。](../../../../asset/2027-01-02-RiffAttention/fig7_visual.webp)

### 4.2 消融（Table 2，LongLive 30 秒）

| 設定 | PSNR | LPIPS | VBench-Long | 擴散加速 | Diff. FPS |
|---|---|---|---|---|---|
| 全注意力 | – | – | 80.59 | 1.00× | 21.54 |
| 完整方法 | 17.84 | 0.21 | 80.68 | 1.74× | 37.44 |
| 全部 template-guided | 15.97 | 0.26 | 80.69 | 1.82× | 39.12 |
| 全部 content-guided | 18.67 | 0.20 | 80.97 | 1.63× | 35.02 |
| 共享 per-head 預算 | 18.05 | 0.21 | 80.62 | 1.71× | 36.93 |
| 不做 IoU 剪枝 | 17.14 | 0.23 | 80.99 | 1.71× | 36.74 |

全 template-guided 最快但保真度最差——漂移的 head 用固定表會漏掉後段才重要的區域；全 content-guided 保真度最好但慢 6.5%。混合策略在兩者之間。不做剪枝時 VBench 反而高 0.31 分但 PSNR 低 0.70 dB，作者推測：稀疏生成時，舊 chunk 快取的 K/V 已偏離全注意力的對應值（sink token 是用全注意力生成的），剪掉重疊的舊 tile 會降低這種偏差的影響。

### 4.3 敏感度（附錄）

- $\tau_{\mathrm{cal}}$ 由 0.75 掃到 0.95：保真度在 0.85 最佳（18.48 dB、1.69×），吞吐在 0.90 最高（37.44 FPS）。$0.75\to0.95$ 時 content-guided 數從 1,748 降到 153。
- $\tau_{\mathrm{reuse}}$：0.85 時 PSNR 最高（18.70 dB、1.68×），0.70 時最快（38.60 FPS）但 PSNR 掉到 16.92。
- $\tau_{\mathrm{dyn}}$ 0.80→0.95：$\bar\kappa$ 由 38.79 升到 77.49，PSNR 17.39→17.96，吞吐 38.06→36.43。
- $\tau_{\mathrm{iou}}$ 0.90→0.50：可剪枝的 TG 數由 1 升到 669，吞吐 36.69→38.17；保真度在 0.70 峰值。
- LUT 校準集 10／100／200 個 prompt：PSNR 17.84／17.94／18.12，VBench 無一致改善——10 個 prompt 已足夠。

### 4.4 為何只有 1.74× 而不是 3×

依 default 設定，template-guided 占 76.5%，剪枝前平均 45.89 個 tile、content-guided 平均 $\kappa_q=59.44$，粗估實際計算的 QK tile 約占 dense 的 33%——理論上注意力計算可以快 3 倍。但注意力只占擴散時間的 49.55%（Amdahl 上限約 2×），kernel 的 LUT 索引與 tile 收集也有固定開銷；元件剖析顯示 self-attention 由 16.81 秒降到 7.52 秒，總擴散時間 33.33→23.90 秒。到端到端時 VAE 解碼（10.96 秒）成為最大單項，所以 E2E 只有 1.40×。

## 批判與限制

1. **模型覆蓋窄**：只有 LongLive 與 Self Forcing，兩者同屬 Self Forcing 系的 DMD 串流生成、同樣 4 步去噪、832×480。新一代長片 AR 模型（14B 級、逐幀生成）或更多步去噪的設定都沒測；作者也承認 4 步時線上選取的成本最難攤平，步數更多時結論可能反轉。
2. **預設門檻不是保真度最優**：正文 default $(\tau_{\mathrm{cal}},\tau_{\mathrm{reuse}})=(0.90,0.80)$，但附錄顯示 0.85 的保真度更高，default 其實是吞吐權重的選擇；且門檻是在 6,220 組對照影片上網格搜尋，與報表用同一批資料。
3. **剪枝機制未解釋**：作者自承「不做剪枝時 VBench 更高、PSNR 更低」的原因不明，只能推測與 sink token 的相對注意力有關；這其實正是與 DeepSink 對話的位置，卻沒做量測。
4. **分類是靜態的**：head 在推論前固定，但觀測 2 顯示漂移是時間軸上的現象；只靠 $\min_t$ 的中位數做二元切分，等於把「何時漂移」這個資訊丟掉。
5. **pooled QK 分數很粗**：tile 平均會抹掉 query 之間的差異；對抗 SpargeAttn／XAttention 的抗對角線或兩階段過濾也沒比較，baseline 只挑了四個 AR 專用方法（含可訓練的 Sparse Forcing、MonarchRT 被排除在主要比較外）。
6. **保真度指標依賴全注意力參考**：稀疏 rollout 會提早分岔，後段位置／動作差異讓 PSNR 下降，但語意可能沒變；這種指標對「早段誤差」特別敏感。
7. **細節不足**：LUT 的 kernel 實作、GitHub repo 支援範圍、時間量測（20 個 prompt、seed 0）都只跑一次，沒有多 seed 變異數。

## 個人評價和意義

這篇的價值在於把「稀疏注意力的判準」從空間／內容換成**時間穩定性**，而且用很便宜的離線探針把這個性質量出來。它給出一個可直接引用的數字：在 30 秒 AR 影片中，約 76% 的 (layer, head, phase) 在固定相對位置上保持 ≥80% 的最低覆蓋，只有約 24% 會漂移，而漂移的方向幾乎一致——sink chunk。這與 repo 的 DeepSink 結論一致：sink 不是閒置排水口，而是模型回讀過去內容的通道，所以後段 head 轉向 sink 是資訊流動的改變，不只是數值緩衝。

它對使用者的意義在於，LUT 本質上是一個**從模型讀出來的相對位置先驗**。RigAttn（把相機標定寫進 RoPE）與 Image Key Steering（深層圖像 Key 幾乎只剩位置先驗）都指向同一個事實：多數 head 的注意力路由由相對位置決定，內容只在少數 head 起作用。RiffAttention 用覆蓋率把這條界線量出來，可以拿來檢驗這些假設。

## 延伸想法（可證偽線索）

1. **第三類「sink-guided」head**：漂移 head 的後段幾乎只看 sink chunk。預測：對 $g=0$ 的 head，在漂移偵測後只保留 sink＋當前 chunk（StreamingLLM 式），PSNR 應與內容導引持平但吞吐更高；DeepSink 指出 sink 承擔 60.2% 的可轉移效果，這條線與它直接相接。
2. **用 sink 質量做免訓練漂移偵測**：定義 $m_t=\frac{1}{|\mathcal H|}\sum_{h}\sum_{q\in\mathcal Q}a_{p,t}(q,\text{sink})$（sink tile 的質量占比），每 chunk 只需讀當前步的 sink 列。預測：$m_t$ 超過 $\tau_{\mathrm{reuse}}$ 的分界 chunk 與離線 $\min_t c_{p,t}$ 判出的漂移時間一致，於是 LUT 可以在 rollout 中**切換**（前段查表、後段切換到 sink 表），把靜態二元分類變成時間分段策略。
3. **把預算寫成自由能閘門**：Eq. 9 的 $\kappa_q=\max_t\min\{m:C_{t,q}(m)\ge\tau\}$ 與 repo 的 EAAR 用語同構——令 $F_q(m)=-\log(1-C_{t,q}(m))$，$\kappa_q$ 就是使 $F_q\le-\log(1-\tau)$ 的最小 $m$。預測：以能量 $E(q,j)=-\log\bar a(q,j)$ 的累積自由能取代固定 $\tau$，可得到逐 step 自適應的 $\kappa_q$，並與 EAAR 的 $M_j\ge\rho_j$ 閘門共用一個判據。
4. **VAR 逐尺度 LUT**：next-scale VAR 的注意力以「同尺度自身＋上一尺度」為主，query 數與尺度的關係是固定的金字塔。預測：在 Infinity 上按尺度 $k$ 建 LUT，粗尺度會出現大量 sink-like 的全域 token，細尺度幾乎只看上一尺度——逐尺度 $\tau_{\mathrm{cal},k}$ 應能讓最粗尺度保留全注意力、細尺度稀疏度提高。
5. **用 LUT 當 attention modulation 的 teacher**：content-guided head 的 top-$\kappa_q$ 是硬選；把它改成在 LUT 質量上加溫度偏置 $s_{ij}/\tau + \log\bar a(q,j)$，就是免訓練的注意力調製。預測：會比硬選更平滑，尤其在 $\tau_{\mathrm{cal}}$ 偏低的 head 上。
6. **JEPA 穩定性預測器**：目前要靠全注意力 rollout 校準。預測：凍結的 V-JEPA／DINO 特徵可以預測某個 head 的選取區域是否穩定，或以少量校準 prompt 外推到新骨幹。
7. **KV 壓縮的能量版**：與 repo 的 QuantWM（KV 壓縮是 Attention-Energy Fidelity 問題）結合——不變的是選哪些 tile，變的是被跳過的 tile 質量怎麼用 EBT／TEM 的自由能估計，讓 softmax 重分配時保留一小部分被跳過質量，降低 early-chunk 分岔。

### 與 repo 既有解析的關聯

- **DeepSink（2612.01437，2026-12-04）**：next-scale AR 的 sink 是模型回讀過去內容的通道；本篇觀測 2 的「漂移到 sink chunk」是同一現象在時間維度 AR 上的版本。
- **Light Forcing（2602.04789，repo 2026-02）**：AR 稀疏注意力的直接前作，本篇在 LongLive 上相對它多 1.26× 擴散吞吐、+1.63 dB PSNR。
- **EAAR（2612.09566）**：AR 投機解碼的熵—支持度二維接受閘門；與本篇的逐 query 預算同構，可共用自由能判據。
- **Custom Forcing（2610.02914）**：把主體身份寫進 Persistent KV——若身份 token 屬於「穩定區域」，LUT 可以保護它們不被剪枝。
- **QuantWM（2609.26425）**：KV 壓縮的注意力能量保真度；可補上本篇「被跳過質量」的處理。
- **RigAttn（2612.14551）、Image Key Steering（2612.36056）**：相對位置先驗與 Key 為先驗的兩篇，與本篇「LUT 是位置先驗」的讀法互相印證。

## 參考

- Guo, Liu, Zhu, Xu. *Classifying Heads by Stability over Long Rollouts: Training-Free Sparse Attention for Autoregressive Video Diffusion*. arXiv:2612.46189v1, 2026. https://arxiv.org/abs/2612.46189 ；程式碼：https://github.com/amap-cvlab/RiffAttention
- Yang et al. *LongLive: Real-time Interactive Long Video Generation*. 2025.
- Huang et al. *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. NeurIPS 2025.
- Lv et al. *Light Forcing: Accelerating Autoregressive Video Diffusion via Sparse Attention*. arXiv:2602.04789, 2026.
- Guo et al. *Efficient Autoregressive Video Diffusion with Dummy Head*（Dummy Forcing）, 2026；Ji et al. *Forcing-KV*, 2026；He et al. *Dynamics-aware Sparse Attention*（DASA）, 2026；Shen et al. *HeadCast*, 2026.
- Xiao et al. *DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads*. ICLR 2025；Xiao et al. *Efficient Streaming Language Models with Attention Sinks*（StreamingLLM）, 2023.
- Zhang et al. *SpargeAttention*. ICML 2025；Xu et al. *XAttention*. ICML 2025；Zhang et al. *Fast Video Generation with Sliding Tile Attention*（STA）. ICML 2025；Xi et al. *Sparse VideoGen*. ICML 2025.
