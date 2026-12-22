# AI Daily

## 2026-12-22｜SP-AR：把「全域 token 因果生成＋三級區域 token 平行預測」寫進同一個 1D 序列——ImageNet 256² 上 gFID 1.21，只需 19 個循序解碼步（平鋪 240-token 自回歸要 240 步），對自跑的同骨架平鋪基線吞吐 11.2×，對 VAR-d30 2.7×

> **今日一句話**：視覺自回歸的兩個設計（**token 怎麼排**、**聯合分布怎麼因式分解**）必須一起設計。SP-AR 把一張圖拆成一個「空間金字塔」：$1\times1$ 的全域 token（$N_1=16$ 個）＋ $2\times2/4\times4/8\times8$ 的區域 token（每格 $N_s$ 個，共 $240$ 個），排成**單一 1D 序列**；生成器先**因果**生成全域 token，再**每級一次前向、平行**預測所有區域 token（條件是「全域＋所有更粗的級」）。因為因式分解跟著金字塔走，循序深度從 $N$ 降到 $N_1+S-1=19$；因為 tokenizer 與生成器**端到端聯合訓練**（STE 讓 AR loss 反傳進 encoder），表徵會自己去適應這個因式分解，而不是被 reconstruction 目標綁死。（Jinhua Zhang、Shuhang Gu 等，UESTC／中科院／同濟，ICLR 2027 正會論文，arXiv:2612.30465）[1] [2]

![Fig. 1：空間金字塔 1D 表徵——encoder 產出 1 組全域 token（$N_1\times1\times1$）與三級區域 token（$N_2\times4$、$N_3\times16$、$N_4\times64$），排成一個 1D 序列；AR 先因果生成 $N_1$ 個全域 token，再每級 1 步平行補完（$N_1+3=19$ 步），decoder 用 $h\times w$ 個 mask token 重建。](../../../../asset/2026-12-22-SPAR/spear_fig1.png)

## 論文基本資料

- **題名**：*Learning Spatial-Pyramid Visual Representations for Autoregressive Image Generation*（專案頁縮寫 **SP-AR**）。[1] [2]
- **作者／單位**：Jinhua Zhang¹、Leheng Zhang¹、Wei Long¹、Zihong Zhang¹、Xinchun Ji²、Xun Jiang³、Shuhang Gu¹\*（¹ 電子科技大學 UESTC，² 中國科學院，³ 同濟大學；\* 通訊作者）。[1]
- **作者背景**：Shuhang Gu 是 UESTC CVL 實驗室負責人，BasicSR／DASR／Restormer 等經典復原工作的作者之一，近兩年團隊重心轉向「自回歸視覺生成」：**M-VAR**（*MVAR: Visual Autoregressive Modeling with Scale and Spatial Markovian Conditioning*，ICLR 2026，repo 內已收錄）、**FDPT-AR**（*Beyond Token-Level Cross-Entropy: Fréchet Distributional Post-Training for AR Image Generation*，AAAI 2027，SP-AR 的 post-training 正是用它）、*Differentiable VQ for Generative Image Compression*（arXiv:2604.10546）、*Guided Sparse Global Refinement* 像素擴散（arXiv:2609.00798，SP-AR 在 512² 上用的 **Internal Guidance** 也出自同組）。第一作者 Jinhua Zhang 是這條線的主力。SP-AR 可以看成 M-VAR「尺度＋空間馬可夫」思路在 **1D tokenizer** 上的延伸。[3] [4] [5]
- **正式 venue／審查狀態**：**ICLR 2027 正會論文**（arXiv 註記「Published as a conference paper at ICLR 2027」，OpenReview id `o6IsUtKlgQ`）。Paper Digest 把它列入 ICLR 2027「Generative models」類高分投稿（平均評分 3.33、5 則審稿）。[2] [6]
- **程式碼／權重**：已開源（Apache 2.0）——GitHub `CVL-UESTC/SP-AR` 含 joint training（`train.py`）、FDPT（`train_ar_fdpt.py`）、取樣與 FID 評測腳本；Hugging Face `CVLUESTC/SP-AR` 釋出三個模型（SP-AR-B-256、SP-AR-L-256、SP-AR-B-512）共 9 份權重。[2] [5]
- **引用狀態**：arXiv v1 於 2026-12-18 上傳、HF Daily Papers 於 12-21 收錄，發表 4 天，尚無後續引用；以下「相關研究」以論文參考文獻、ICLR 2027 同期投稿與 repo 既有文章為依據。

## 為何選它

本日從 arXiv cs.CV 近一週新投稿（12/17–12/18 的 300 筆最新清單，關鍵字：diffusion、flow、autoregressive、JEPA、world model、energy、training-free、tokeniz、attention），加上 Hugging Face Trending Papers，和 repo 既有 258 篇解析交叉篩選。候選包括：

- **SP-AR**（2612.30465，UESTC，ICLR 2027，12/18）——本日精選。
- **S$^2$-JEPA**（2612.29447，MBZUAI ORYX 的 Salman Khan／Fahad Khan 團隊，ICLR 2027）：在 Rectified LpJEPA 上發現「稀疏懸崖」多半是**優化代價**——稀疏目標讓梯度縮小（參數移動只剩 dense 的 $0.18\times$）、太早稀疏又限制特徵形成；於是用 loss 曲率決定「何時變稀疏」、用 code 密度修正更新幅度，$\sim96\%$ 稀疏下 encoder 準確率比固定稀疏高 14.4 點。JEPA 線值得單獨寫一篇。
- **Res-JEPA**（2612.30832）：Delta-JEPA 的續作，隱空間世界模型改為預測**動作誘發的殘差** $\hat z_{t+T}=\mathrm{sg}(z_t)+\widehat{\Delta z}_t$，再加上「雙殘差動作 grounding」與「視覺驅動雙層物理 grounding」，四個 goal-conditioned planning 基準平均成功率 92.20%（Cube 95.40%，比 Delta-JEPA 高 16.13 點）。也是很好的 JEPA 候選。
- **Generative Routing Networks for Image Tokenization and Generation**（2612.30152）、**PITA: Unified Multimodal Flow Modeling in Raw Pixel Space**（2612.30448）、**AutoFlow: Autoregressive Normalizing Flows for Next Vector Prediction**（2612.29152，repo 已收錄）：tokenizer／AR 線。
- **Spatial Intelligence 手冊**（2612.31362，662 頁）與 **WorldAtlas**（2612.29238）為大型綜述／基準，不適合日更。

選 SP-AR 有三個理由。第一，它是**頂會正會論文**（ICLR 2027），而且是圖像生成的核心問題（AR tokenizer × 因式分解），符合「會議論文優先」的篩選原則。第二，它跟你近期偏重的 **VAR** 直接同源——M-VAR（ICLR 2026）→ FDPT-AR（AAAI 2027）→ SP-AR（ICLR 2027）是同一條線；它把 VAR 的「next-scale」改寫成「全域因果＋區域平行」的 1D 版，正好可以拿 repo 內 SSG（VAR 免訓練尺度引導）、G-STAR、Saccades-AR、ReVARE、ResTok、GEAR、MVAR 的解析來對照。第三，它把「**哪些 token 要依賴、哪些可以獨立**」這個問題變成了可量測的因式分解設計（Table 8），這對 **JEPA 式平行預測**、**EBT 式驗證**、**training-free 的提早停止／平行後精修**都有直接的借鑑點。

## 背景／相關研究

**網格式 vs 序列式 tokenizer。** 網格 tokenizer（VQGAN、RQTrans、MaskGIT、MAGVIT-v2、LlamaGen）保留空間對應，但 token 數綁死解析度；序列式 1D tokenizer（TiTok、FlexTok、ReTok、Semanticist、GigaTok、VFMTok、Hita、EOSTok）用可學習 latent token 壓縮到 32–569 個 token，卻**沒有明確的空間或尺度組織**——全域與區域資訊混在一條平鋪序列裡。[1]

**階層化 AR。** VAR 的 next-scale prediction 讓第 $k$ 級整張 $s\times s$ token 圖一次預測、條件是先前所有級；ResTok 學 1D 殘差階層、短因果前綴後每級平行；Hi-MAR 用低解析度 hidden state 引導更細網格的 masked 預測；GtR 為 MAR 設計免訓練棋盤式排程；FlowAR 把 next-scale 擴到 flow matching；NFIG／FAR 走頻率排序。[1] [7]

**Generation-aware 端到端訓練。** 兩階段（先 reconstruction 訓練 tokenizer、再凍結訓 AR）讓 token 空間為重建而最佳化；端到端方法（BAR、EOSTok、GEAR、Prologue、NatiVeTok）讓生成梯度回傳 tokenizer。SP-AR 的立場是：端到端只解決「目標錯配」，**沒有解決「怎麼組織」**——沒有顯式階層時，token 空間會是弱結構的，生成器只能隱式去推全域／區域／跨級關係。[1]

**「平行」先前的嘗試。** PAR（Parallelized AR, CVPR 2025）把序列切成 chunk、chunk 內平行；RandAR（隨機順序）、DPAR（動態 patchify）、xAR（next-x）、RAR（隨機化 AR）、M-VAR（尺度＋空間馬可夫假設減少冗餘）。SP-AR 的預測群組由**嵌套的空間四分樹**定義，這是它跟「尺度級」（VAR）與「殘差級」（ResTok）的差別：群的定義本身就是空間位置。[1]

**Repo 內相近主題。** **MVAR（2505.12742）**：同組前作，以「尺度＋空間馬可夫」重寫 VAR；**ResTok（2601.03955）**：1D 殘差階層＋平行級；**G-STAR（2611.13004）**：群組尺度 token 容量；**Saccades-AR（2611.06838）**；**SSG（2602.05534）**：VAR 的免訓練尺度空間引導；**ReVARE（2612.18026）**：把「尺度新增了什麼」寫成殘差、只在概念進入的尺度擦除；**EAAR（2612.09566）**：AR 投機解碼的接受放寬；**GEAR（2606.32039）**：AR hidden state 承擔語義、重新分工離散 tokenizer 與生成器；**BitDance（2602.14041）**：二元 token 的 AR。這些都與 SP-AR 的「多步 AR 怎麼變少步」屬同一個問題。

## 核心貢獻

1. **空間金字塔 1D 表徵**：一個全域組＋三個區域級，在單一 1D 序列中給全域與區域 token 互補的角色（全域＝整張圖的內容，區域＝逐級變細的局部樣式），並以四分樹讓每個區域格都有唯一祖先。
2. **全域到局部的自回歸因式分解**：全域 token 因果生成（建立共享的全域上下文），每個區域級在**一次模型評估中平行**預測，條件為全域＋所有更粗級；循序深度 $N_1+S-1$ 而非 $N$。
3. **與因式分解匹配的端到端聯合訓練**：STE 讓 AR 交叉熵經由「可見前綴」反傳進 encoder；加上 decoder 端 DINOv2 語義對齊與 Fréchet 分布對齊的 post-training。
4. **結果與診斷**：ImageNet 256² 上 SP-AR-L 在 CFG 下 **gFID 1.21、IS 283.1**、19 步；512² 上 SP-AR-B gFID 1.71；配對實驗顯示金字塔結構（同 100K 步端到端訓練）讓 rFID 4.82→2.63、gFID 38.06→27.10、吞吐 4.43→49.57 samples/s；並以「逐組替換參考 token」的介入實驗（Fig. 5）證明全域組管**構圖**、區域組管**參考物件的結構與紋理**。[1]

## 技術方法

### 3.1 記號：平鋪 1D 基線（Vanilla）

patch 網格 $h\times w$、patch embedding $P$；encoder $E_\phi$ 吃 patch 與 $N$ 個可學習 latent 輸入，只取 latent 位置輸出 $\bm f^{\mathrm{flat}}\in\mathbb R^{N\times d}$；量化 $(u_i,\bm f_i^{q})=Q(\bm f_{h\times w,i})$，decoder 吃量化特徵＋$h\times w$ 個 mask token 重建。平鋪 AR 的因式分解是

$$
p_\theta(\bm u\mid y)=\prod_{i=1}^N p_\theta\!\left(u_i\mid\bm u_{<i},y\right),
$$

推論需要 $N$ 步。端到端訓練經由機率式 STE 讓 AR loss 能更新 encoder：

$$
\pi_{ik}=\operatorname{softmax}_k\!\left(\frac{\bar{\bm f}_i^\top\bar{\bm e}_k}{\tau}\right),\qquad
\tilde h_{ik}=h_{ik}^{\text{(hard)}}+\operatorname{sg}\!\left(\pi_{ik}-h_{ik}^{\text{(hard)}}\right)\ \ \text{等價於}\ \ \tilde{\bm h}_i=\bm\pi_i+\operatorname{sg}(\bm h_i-\bm\pi_i),
$$

$$
\bm v_i^{\mathrm{AR}}=\sum_{k=1}^{K}\tilde h_{ik}\bm v_k,\qquad
\mathcal L^{\mathrm{flat}}_{\mathrm{E2E}}=\underbrace{\lambda_2\mathcal L_2+\lambda_{\mathrm{perc}}\mathcal L_{\mathrm{LPIPS}}+\lambda_{\mathrm{VQ}}\mathcal L_{\mathrm{VQ}}+\lambda_G\mathcal L^G_{\mathrm{GAN}}}_{\mathcal L_{\mathrm{rec}}}+\lambda_{\mathrm{AR}}\mathcal L^{\mathrm{flat}}_{\mathrm{AR}} .
$$

前向時 $\tilde{\bm h}_i=\bm h_i$，所以上下文與 detached 目標用同一個硬 index；反向時梯度經 $\bm\pi_i$ 流回 encoder。**這裡的關鍵**是：AR loss 只能經由「前綴上下文」影響 tokenizer——被當作條件用的 token 會變得更「好預測後續」，而被預測的目標是 detached 的。[1]

![Fig. 2：端到端框架——AR 的交叉熵（黑箭頭）與 tokenizer 重建（紅箭頭）同時回傳 encoder；右上是 $N_1+3$ 步的取樣排程。](../../../../asset/2026-12-22-SPAR/spear_fig2.png)

### 3.2 空間金字塔表徵（4.1 節）

$256\times256$ 被切成四級嵌套網格：$1\times1$、$2\times2$、$4\times4$、$8\times8$ 格。第 $s$ 級有 $C_s=4^{s-1}$ 格，每格蓋 $h/2^{s-1}\times w/2^{s-1}$ 的區域，每格分到 $N_s$ 個可學習 latent 輸入，所以每級總 token 數是

$$
N_1,\quad 4N_2,\quad 16N_3,\quad 64N_4 \qquad\Longrightarrow\qquad |\bm z|=\sum_{s=1}^{4}C_sN_s .
$$

預設 $(N_1,N_2,N_3,N_4)=(16,8,4,2)$ 給 $16+32+64+128=240$ 個 token；512² 加一級 $16\times16$、分配 $(16,8,4,2,1)$，共 496 個 token。因為是四分樹，每格在每個更粗級都有唯一祖先。encoder 一次吃全部：

$$
[\bm p';\bm f^{(1)};\bm f^{(2)};\bm f^{(3)};\bm f^{(4)}]=E_\phi\!\left([\bm p;\bm L^{(1)};\bm L^{(2)};\bm L^{(3)};\bm L^{(4)}]\right).
$$

注意力遮罩（附錄 G、Fig. 8(a)）決定 encoder 的結構：**latent 只能看自己格子內的 patch**（全域 token 的格子是整張圖），latent-to-latent 是「全域因果＋區域只看同級或更粗級」（stage-causal）。decoder 的 mask token 只看「包含自己位置的那些格子的區域 token＋全部全域 token」（Fig. 8(b)），所以重建是「圖像級上下文＋逐位置區域特徵」的聯合解碼。[1]

序列順序：先級、後格（父級優先、parent-major）、再格內 query index $j$：

$$
\bm z=[\bm z^{(1)};\bm z^{(2)};\bm z^{(3)};\bm z^{(4)}],\qquad \bm z^{(<s)}=[\bm z^{(1)};\dots;\bm z^{(s-1)}].
$$

### 3.3 全域到局部的自回歸因式分解（4.2 節）

$$
p_\theta(\bm z\mid y)=\left[\prod_{j=1}^{N_1}p_\theta\!\left(z^{(1)}_j\mid\bm z^{(1)}_{<j},y\right)\right]\prod_{s=2}^{4}p_\theta\!\left(\bm z^{(s)}\mid\bm z^{(<s)},y\right),
$$

每個區域級的似然又是同一個更粗前綴下的逐 token 條件機率乘積：$p_\theta(\bm z^{(s)}\mid\bm z^{(<s)},y)=\prod_{i}p_\theta(z^{(s)}_i\mid\bm z^{(<s)},y)$。作者明說這是**建模選擇**——級內 token 在似然中條件獨立，但它們的預測 query 可以經由 self-attention 互相看。換句話說，**級內的總相關性 $\mathrm{TC}(\bm z^{(s)})=\sum_i H(z^{(s)}_i\mid\bm z^{(<s)})-H(\bm z^{(s)}\mid\bm z^{(<s)})$ 被結構性地設成 0**，只靠一次前向的「聯合表示」近似。這正是 VAR 對每個尺度做的事：VAR 每個尺度一次前向，尺度內所有 token 同條件；差別在 SP-AR 的「尺度」是**空間格數**（四分樹）而不是 VAR 的 $s\times s$ 網格，且前綴是 $N_1$ 個全域 token 的因果鏈而不是整張粗尺度圖。若令 $N_s=1\ \forall s$，SP-AR 的級總數 $1,4,16,64$ 就退化成 VAR 的尺度序列——**SP-AR 可以視為「1D latent tokenizer 上的 VAR＋全域因果前綴＋級內多 token」。**[1]

**Stage-wise teacher forcing**（Eq. 10）：全域級用 shifted 編碼 code；每個區域級用「編碼的粗前綴＋可學習預測 query $q_{\mathrm{AR}}$」：

$$
[y,z^{(1)}_1,\dots,z^{(1)}_{N_1-1}]\longrightarrow[z^{(1)}_1,\dots,z^{(1)}_{N_1}],\quad s=1;\qquad
[y,\bm z^{(<s)},\bm q^{(s)}_{\mathrm{AR}}]\longrightarrow\bm z^{(s)},\quad s\in\{2,3,4\}.
$$

前綴不能看 query；query 之間可互相看、但看不到同級目標。級內用 RoPE 區分 $C_sN_s$ 個預測槽位。一次訓練迭代做 4 個 AR 級別評估、共用同一份 encoder 輸出（Algorithm 1）。損失是所有 code 位置的交叉熵平均：

$$
\mathcal L^{\mathrm{hier}}_{\mathrm{AR}}=-\frac{1}{\sum_{s=1}^{4}C_sN_s}\ \mathbb E_{(x,y)\sim\mathcal D}\left[\sum_{j=1}^{N_1}\log p_\theta\!\left(z^{(1)}_j\mid\bm z^{(1)}_{<j},y\right)+\sum_{s=2}^{4}\log p_\theta\!\left(\bm z^{(s)}\mid\bm z^{(<s)},y\right)\right].
$$

因為分母是總 token 數，**每個 token 等權**——但各級的 token 數比例（$16:32:64:128$）決定細節級承擔 80% 的梯度。

### 3.4 聯合訓練、對齊與 post-training（4.3、附錄 H）

每批一次 encoder–quantizer 前向同時給出：量化重建特徵、detached AR 目標、可微 STE 上下文。總目標：

$$
\mathcal L^{\mathrm{hier}}_{\mathrm{E2E}}=\mathcal L_{\mathrm{rec}}+\lambda_{\mathrm{AR}}\mathcal L^{\mathrm{hier}}_{\mathrm{AR}}+\lambda_{\mathrm{align}}\mathcal L_{\mathrm{align}},\qquad \lambda_{\mathrm{AR}}=0.1,\ \ \lambda_{\mathrm{align}}(t)=\min(t/20000,\,1).
$$

**Decoder 端 DINOv2 對齊**（附錄 H.1）：凍結 DINOv2 ViT-L/14 對同一張圖（224² 歸一化）給 $16\times16$ 個 1024 維 patch 特徵；decoder 第 $s$ 位置 hidden $h_s$ 經線性投影 $u_{b,p}$，最小化平均餘弦距離：

$$
\mathcal L_{\mathrm{align}}=\frac{1}{BP}\sum_{b=1}^{B}\sum_{p=1}^{P}\left(1-\frac{u_{b,p}^\top v_{b,p}}{\lVert u_{b,p}\rVert_2\lVert v_{b,p}\rVert_2}\right).
$$

**FDPT 分布對齊 post-training**（附錄 H.2，來自同組 AAAI 2027 的 FDPT-AR）：凍結 tokenizer，只更新 AR。對取樣出的序列 $s_i$，用 STE 把「影像級梯度」穿過離散 token 回到 replay logits（$\tau=1$、全 codebook soft assignment）：

$$
p_{i,k}=\operatorname{softmax}_k(\ell_i/\tau),\quad \bar{\bm e}_i=\sum_k p_{i,k}\bm e_k,\quad \tilde{\bm e}_i=\bar{\bm e}_i+\operatorname{sg}(\bm e_{s_i}-\bar{\bm e}_i);
$$

再經凍結 decoder → 凍結 Inception-v3 取 2048 維特徵 $\bm f_b$，以 EMA 追蹤生成分布矩（初始由 50,000 張類別平衡樣本初始化，歷史矩 detached）：

$$
\bm\mu_t=\beta\,\mathrm{sg}(\bm\mu_{t-1})+(1-\beta)\tfrac1B\sum_b\bm f_b,\qquad
\Sigma_t=M_t-\bm\mu_t\bm\mu_t^\top,
$$

Frechet 距離與歸一化損失：

$$
d_t=\lVert\bm\mu_t-\bm\mu_r\rVert_2^2+\operatorname{tr}\!\left(\Sigma_t+\Sigma_r-2\left(\Sigma_r^{1/2}\Sigma_t\Sigma_r^{1/2}\right)^{1/2}\right),\qquad
\mathcal L_{\mathrm{dist}}=\frac{d_t}{\operatorname{sg}(d_t)+\epsilon},\ \epsilon=0.01 .
$$

$\bm\mu_r,\Sigma_r$ 用真實影像統計（JiT 的統計量）。detached 分母讓 Frechet 梯度有單位斜率、不被 $d_t$ 大小主導。[1]

### 3.5 推論：$N_1+S-1$ 步

$$
\underbrace{z^{(1)}_1\to\dots\to z^{(1)}_{N_1}}_{N_1\ \text{global steps}}\ \Rightarrow\ \underbrace{\bm z^{(2)}\Rightarrow\bm z^{(3)}\Rightarrow\bm z^{(4)}}_{3\ \text{local steps}},\qquad \text{sequential steps}=N_1+S-1=19\ \ (\text{vs } N=240).
$$

全域 token 帶 KV cache 逐步取樣；每個區域級一次模型評估、條件為已生成的全域＋所有更粗級；全部完成後把量化特徵送進 decoder。循序深度比 $240/19\approx12.6\times$；實測吞吐（4090、batch 16）同骨架平鋪 4.43→49.57 samples/s（**11.2×**，少於理論值是因為平行級的前向要一次算完整段注意力），相對 VAR-d30（18.10）為 **2.72×**。512² 的模型另外疊 **Internal Guidance**（權重 2.0 無 CFG／1.6 有 CFG）。[1] [2]

![Fig. 8：三張注意力遮罩——(a) encoder（latent 只看自己格內的 patch，全域因果、區域只看同級或更粗級）；(b) decoder（mask token 只看覆蓋自己的格子）；(c) 區域級 AR（query 看前綴與彼此，前綴看不到 query）。](../../../../asset/2026-12-22-SPAR/spear_fig8.png)

## 實驗結果

**設定**：類別條件 ImageNet；codebook $K=16{,}384$、維度 64；聯合訓練 150 epoch、batch 256、BF16、AdamW；之後 AR 端一輪（epoch）FDPT。Ours-B＝88M+88M tokenizer＋114M AR；Ours-L＝88M+308M tokenizer＋691M AR；CFG 1.5（256²）／1.6（512²）。消融在 100K 步、batch 128 的 Ours-B 上做。[1]

![Table 2：ImageNet 256² 類別條件生成（節錄）——SP-AR-L 在 CFG 下 gFID 1.21 為表中最低，只需 16+3 步。](../../../../asset/2026-12-22-SPAR/spear_table2.png)

| 模型 | Tokenizer（Enc+Dec） | Tokens | rFID | AR | 步數 | 無 CFG gFID／IS | 有 CFG gFID／IS |
|---|---|---|---|---|---|---|---|
| VAR-d30（網格 2D） | 109M | 680 | 0.90 | 2B | 10 | – | 1.92 / 323.1 |
| EOSTok-H（序列 1D） | 388M | 256 | 0.71 | 644M | 256 | 1.48 / 239.5 | 1.38 / 265.7 |
| RAR-XXL | 66M | 256 | 2.28 | 1.5B | 256 | 3.26 / 193.3 | 1.48 / 326.0 |
| BitDance-H-1x | 460M | 256 | – | 1.0B | 256 | – | 1.24 / 304.4 |
| **SP-AR-B-256** | 88M+88M | 240 | 1.58 | 114M | **16+3** | 2.78 / 178.2 | **1.59 / 254.4** |
| **SP-AR-L-256** | 88M+308M | 240 | 1.34 | 691M | **16+3** | 1.96 / 232.9 | **1.21 / 283.1** |
| SP-AR-B-512 | 88M+88M | 496 | 2.46 | 98M | 16+4 | 3.10 / 165.9 | 1.71 / 258.2 |

**吞吐與記憶體**（Table 5，4090、batch 16、50K 張）：SP-AR-B 49.27 samples/s、峰值 2.02 GB——是表中**記憶體最低**、且快過所有平鋪 token-wise AR 基線（TiTok-S-128 4.68、RAR-XXL 2.74、BitDance-B-16x 5.09）；VAR-d30 雖然只 10 步、卻因 2B 生成器與 2240 個粗 token 只有 18.10 samples/s、15.46 GB。SP-AR-L 17.68 samples/s、6.44 GB。[1]

![Table 5：ImageNet-256² 取樣吞吐與峰值 CUDA 記憶體（RTX 4090）——SP-AR-B 49.27 samples/s、2.02 GB。](../../../../asset/2026-12-22-SPAR/spear_table5.png)

**配對消融（Table 1，100K 步、同骨架）**：rFID 4.82→2.63、LPIPS 0.35→0.24、PSNR 18.14→20.31、SSIM 0.37→0.58、gFID 38.06→27.10、吞吐 4.43→49.57。注意 rFID 也降了——金字塔結構並沒有因為平行而犧牲重建。[1]

**AR 消融（Table 4，Ours-B 同設定）**：

| 全域預測方式 | 全域步數 | gFID | 吞吐 |
|---|---|---|---|
| 一次平行 | 1 | 30.32 | 146.61 |
| MaskGIT 式（8 輪） | 8 | 28.55 | 75.65 |
| **因果（採用）** | 16 | **27.10** | 49.57 |
| 因果＋decoder DINOv2 對齊 | 16 | 11.44 →（FDPT）4.60 | 49.27 |

**級內預測方式（Table 8，附錄 D）**：全平行 27.10 gFID／19 步／49.57；L1–L3 全因果 25.83／240 步／4.39（gFID 好 4.7%，慢 11.3×）；L1、L2 masked（各 8 輪）**22.50**／33 步／28.62（比平行好 17%、慢 1.7×）。作者選平行是「品質／效率折衷」。**這個消融很重要**：級內總相關性是真實存在的，只是被便宜地捨棄了。[1]

![Table 8：區域 token 預測策略——平行 19 步 27.10；因果 240 步 25.83；masked 33 步 22.50。](../../../../asset/2026-12-22-SPAR/spear_table8.png)

**表徵診斷（Fig. 3，100K 步 checkpoint、decoder 第三層特徵）**：線性探針 top-1 在 240 token 預算下金字塔 56% 對平鋪 19%（DINOv2-g 參考 84%）；CKNNA vs DINOv2-g 金字塔 0.25 對平鋪 0.02——**同樣 240 個 token，金字塔編碼的 decoder 特徵可分性高約 3×、與 DINOv2 鄰域一致度高一個數量級**。但需注意：這個對照的平鋪模型是「end-to-end 但沒有 DINOv2 對齊」的版本，金字塔欄位也是。[1]

![Fig. 3：decoder 特徵診斷——(a) ImageNet 線性探針、(b) CKNNA 對 DINOv2-g、(c) 25K→100K 步的 rFID–gFID 軌跡。](../../../../asset/2026-12-22-SPAR/spear_fig3.png)

**粗到細的生成與重建（Fig. 4）與 token 組替換（Fig. 5）**：從全域 16 個 token 解碼已能看出構圖與色調（例如博美犬的毛色、山景的綠坡藍天）；加上 +local1(2×2) 已接近成品。Fig. 5 把取樣 token 逐組換成**參考影像編碼的 token**：換全域組→**構圖改變**（狗換成另一隻、山換成另一座），之後換區域組→**恢復參考物件的結構與紋理**。作者自己也承認：「支持互補角色，但**不意味完全資訊分離**或嚴格局部感受野」。[1]

![Fig. 4：左＝從取樣前綴粗到細生成；右＝從編碼前綴全域到局部重建。](../../../../asset/2026-12-22-SPAR/spear_fig4.png)

![Fig. 5：逐組替換為參考編碼 token（藍＝參考編碼、橘＝取樣）——全域組決定構圖，區域組恢復參考細節。](../../../../asset/2026-12-22-SPAR/spear_fig5.png)

## 批判面與需注意之處

1. **gFID 的增益是「組合拳」**：Table 1 的 27.10 → Table 4 的 4.60（100K 設定）來自 DINOv2 對齊＋FDPT；FDPT 從 11.44→4.60（5.9×）是全篇最大一步，而它是同組前作。主結果 1.21 是 150 epoch＋FDPT＋CFG 1.5，**單看「金字塔 vs 平鋪」的貢獻只有 38.06→27.10（−29%）**，其他 AR 是否同樣能吃到 FDPT 的大紅利沒有在 150-epoch 設定下比較（Table 11 只有 100K）。
2. **只有 ImageNet 類別條件**：沒有 T2I、沒有 512² 以上的原生模型（512² 是加一級的 Ours-B）；256² 上 L 模型 691M AR 換 1.21，相對 BitDance-H-1x（1.24、1B、16 步）優勢不大。
3. **訓練成本不低**：聯合訓練 150 epoch／750K 步，8×RTX PRO 6000，Ours-L 每步 1.05 s；消融用的 100K 步模型沒有 FDPT，所以消融的 gFID 都在 7–38 之間，**不代表最終模型**。
4. **級內條件獨立**：Table 8 顯示全因果比平行好 4.7% gFID、masked 好 17%——平行級的「便宜」是用「同一級內 token 互不依賴」換的；論文的 token 級 CFG 也沒有按級分開掃描（全篇 256² 只用 1.5）。
5. **「空間局部性」只是遮罩層面的**：encoder 的 stage-causal 遮罩是設計選擇（Table 7：full 反而 rFID 更好 2.57 vs 2.63、PSNR 更高，但 gFID 較差 28.61 vs 27.10）；decoder 的 latent token 仍能看全部 patch，作者自承感受野不嚴格局部。
6. **沒有 seed／信賴區間**：全篇單次訓練、單次評量（gFID 用 50K 張），像 Table 8 中 27.10 vs 27.36 這種差距落在噪音內。
7. **吞吐對照是自己跑的**：與 VAR-d30 的 2.72× 是在同一張 4090、各自公開的取樣設定；VAR 的 2B 生成器與 SP-AR-B 的 114M 不是同參數量級，**「同樣 gFID 下誰快」應看 VAR-d16／VAR-d24 等小模型**，而 Table 5 沒有列。
8. **訓練 tokenizer 的權重比例**：級 token 數 $16:32:64:128$ 讓 80% 的 AR 梯度落在 L3/L4；Table 6 顯示四級（240 token）rFID 更好但 gFID 略差於兩級（64 token：8.52 gFID 對 10.67 @32 全域），金字塔的層數與每格 token 數似乎沒有系統掃描。

## 延伸想法（對照你近期偏重的 EBT／JEPA／VAR／training-free／attention modulation／zero-shot）

1. **「級內總相關性」當成可量測的能量**：Table 8 的 27.10 → 22.50 是級內依賴的真金白銀。可以用**能量基**指標量它：在級 $s$ 對同一前綴 $K$ 次獨立取樣，取 $E_\theta(\bm z^{(s)}\mid\bm z^{(<s)})$ 的變異數當 TC 的代理，再決定「這一級要不要多跑 2–8 輪 masked 精修」（僅在 L2 精修，$1.7\times$ 換 −17% gFID 已說明「把算力放在中尺度」是有效的）。這和 repo 內 ProbFormer 的「變異數分配算力」是同一種語言。
2. **VAR 與 SP-AR 是同一族**：令 $N_s=1$，級總數 $1,4,16,64$ 就是 VAR 的尺度序列；所以 repo 內的 **SSG（VAR 免訓練尺度空間引導）**、**ReVARE（尺度殘差擦除）** 很可能可以直接搬到 SP-AR 的 $N_s=8$「格內 token 組」上——例如對每格的 $N_s$ 個 token 做「格內弱引導」（組內 DFT 或 token 交換），因為 SP-AR 的 decoder 已保證格子獨立。G-STAR 的「群組容量」也對應到 $(N_1,N_2,N_3,N_4)$ 的分配（Table 6 只掃了 4 種）。
3. **JEPA 式「平行級」的 predictor**：SP-AR 的區域級在似然上條件獨立，但在表示上是「一次前向同時輸出 $C_sN_s$ 個 query」——這正是 JEPA 的「多 block 一次預測」結構。可以把級內預測器改成「預測 encoder 的 level-$s$ 特徵（detached）」＋token 頭的聯合損失（UMM-JEPA 思路），用 V-JEPA 2.1／PRH-JEPA 的 predictor 當 level-$s$ 的「共識預測器」，看能不能把 Table 8 中平行 vs 因果的 4.7% 差距補回來而不加步數。
4. **Training-free 的「提早停止／平行後精修」**：19 步的排程讓「每一級結束都有一張可解碼的預覽」（專案頁的 interactive preview）。可以以 **EBC／energy head**（同組的 EBR 思路）或 **DINOv2 對齊誤差** 當「這一級收斂了沒」，對收斂的格子跳過後續精修、對未收斂的格子多跑一輪 masked——這就是「每級一條自由裁量」的 training-free 版本。GtR 的棋盤式排程也是「免訓練改變因式分解」的對照組。
5. **Attention modulation 與級別調度**：全域級只有 16 個 token，但決定構圖（Fig. 5）——可以對全域級 logit 做**級別溫度／CFG 排程**（如 $\mathrm{cfg}_s=w_0+\alpha s$），或依 **全域 token 的注意力熵** 調 L2 精修輪數；512² 的 Internal Guidance 已在用「同一模型兩次讀數」，可以把「指引強度」也按級調整。
6. **Zero-shot 的能力**：全域 token 的 16 步是「先定構圖」——這給出一個可驗證的問題：**凍結 SP-AR 的 tokenizer＋AR，能不能在零樣本下做「只換構圖／只換細節」的編輯**（替換全域 token、保留區域 token，或反之，如 Fig. 5 的反向操作）？若能，SP-AR 就是「免訓練、按級編輯」的天然結構；需要量測「換全域組時區域組會不會自相矛盾」的洩漏率 $\hat{\mathsf I}(\bm z^{(>1)};\bm z^{(1)})$。

## 個人評價與意義

SP-AR 的核心貢獻不是一個新損失或新模型，而是把「**因式分解跟著表徵走**」這件事做成了可端到端訓練的系統：空間金字塔讓「全域因果、區域平行」成為一個自然的條件結構，STE 讓 AR 梯度反過來塑造 tokenizer，DINOv2 對齊與 FDPT 把「token 級」對齊到「影像級」。它的數學非常乾淨——每個區域級的似然是「同前綴下的條件獨立」，所以步數從 $N$ 降到 $N_1+S-1$，KV cache 的注意力成本也跟著降。從「拿來激發想法」的角度，它最有價值的是**Table 8 那一行**：級內因果只換來 4.7% gFID，masked 精修換來 17% 但只 1.7× 慢——這等於明說「級內依賴存在，而且可以被 cheap 地近似」。誰能把這 17% 用 training-free 的方式（能量、JEPA predictor、注意力熵）拿回來，誰就補上了這篇論文留給下一個人的口子。

（引用狀態：2026-12-22 查詢，arXiv 發表 4 天，S2 無引用。）

## 參考資料

[1] Jinhua Zhang et al., *Learning Spatial-Pyramid Visual Representations for Autoregressive Image Generation*, ICLR 2027, arXiv:2612.30465 — https://arxiv.org/abs/2612.30465 ／ https://arxiv.org/html/2612.30465v1
[2] 專案頁 SP-AR — https://nuanbaobao.github.io/SP-AR/ ／ GitHub CVL-UESTC/SP-AR — https://github.com/CVL-UESTC/SP-AR ／ Hugging Face — https://huggingface.co/CVLUESTC/SP-AR
[3] Jinhua Zhang, Wei Long, Minghao Han, Weiyi You, Shuhang Gu, *MVAR: Visual Autoregressive Modeling with Scale and Spatial Markovian Conditioning*, ICLR 2026, arXiv:2505.12742 — https://arxiv.org/abs/2505.12742
[4] Jinhua Zhang, Yisong Lin, Wei Long, Shuhang Gu, *Beyond Token-Level Cross-Entropy: Fréchet Distributional Post-Training for Autoregressive Image Generation*, AAAI 2027, arXiv:2608.00562 — https://arxiv.org/abs/2608.00562
[5] SP-AR GitHub README（權重、FDPT 訓練指令、授權）— https://github.com/CVL-UESTC/SP-AR#readme
[6] Paper Digest, *ICLR 2027 Top-Rated Submissions & Review Score Statistics* — https://www.paperdigest.org/2026/11/iclr-2027-papers-highlights/
[7] Tian et al., *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction*, NeurIPS 2024（arXiv:2404.02905）
[8] Hugging Face Daily Papers, SP-AR — https://huggingface.co/papers/2612.30465
