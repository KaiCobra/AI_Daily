# AI Daily

## 2026-12-23｜WorldFlow（States Before Pixels）：先把「世界狀態」在 V-JEPA 2.1 的原生表徵空間用球面 flow matching 生成出來，再在 VAE 空間把它渲染成影片——同一份狀態可零訓練換外觀、可解碼成 depth／光流／分割／DensePose／骨架，VBench 語義分 83.00 為表中最高的開源對照

> **今日一句話**：VAE latent 為「重建」而生，它記的是顏色與紋理；V-JEPA 2.1 為「預測」而生，它記的是物件、幾何與長程動態——**兩者互補，不該塞進同一個空間**。WorldFlow 把影片生成拆成 $p_\theta(\bm s\mid\bm c)\,p_\phi(\bm y\mid\bm s,\bm c)$：第一階段的 22B DiT（LTX-2.3 骨幹）在 **16 個字元的 V-JEPA token 網格上**直接做 flow matching，而且**不壓縮、不池化**；關鍵是發現這些 token 落在「零均值、半徑 $\sqrt{1664}$ 的球面」上，於是改用**球面上的 Riemannian flow matching＋$v$-prediction**（JiT 的 $x$-prediction 優勢在球面上消失），否則歐氏幾何下 $v$-prediction 100k 步後 FVD 仍停在 233。第二階段只訓練 renderer 的 state 投影與 joint self-attention，在 VAE 空間把狀態「著色」。FVD 83.57 對同資料同步數的 LTX-2.3 續訓基線 103.25；生成狀態可在近乎全黑的低光場景中照樣解出清楚的人體骨架與分割。（Tianxing Wu、Yuanzheng Ci、Kaixin Ding、Xin Tao、Pengfei Wan（KlingAI Research）、Ziwei Liu（NTU S-Lab），NTU／KlingAI／HKU，arXiv:2612.35523v1，預印本）

![Fig. 1：WorldFlow 的兩階段流程——文字先經球面 Riemannian flow matching 生成 V-JEPA 2.1 表徵（PCA 視覺化為「State Tokens」），再經 VAE 空間的歐氏 flow matching 渲染成 RGB；固定狀態、只改第二階段提示即可換外觀；輕量改編後可解出 depth、光流、分割、DensePose、骨架。](../../../../asset/2026-12-23-WorldFlow/worldflow_fig1.png)

**基本資訊**

- **論文標題**：*States Before Pixels: Large-scale Text-to-Video Generation in Representation Space*（方法名 **WorldFlow**）
- **作者／單位**：Tianxing Wu$^{1,2,\dagger}$、Yuanzheng Ci$^2$、Kaixin Ding$^{2,3}$、Xin Tao$^{2,\ddagger}$、Pengfei Wan$^2$、Ziwei Liu$^{1,\boxtimes}$（$^1$南洋理工大學 S-Lab、$^2$KlingAI Research（快手可靈）、$^3$香港大學）。Tianxing Wu 是 VBench 作者群成員之一，Ziwei Liu 是 VBench 通訊作者——評測指標與被評模型同一群人，閱讀時值得留意。
- **發表狀態**：arXiv v1，2026-12-21 上傳（cs.CV），無 venue／Comments 註記，屬預印本。
- **程式碼／權重**：未見開源；訓練資料為「內部百萬級影片語料」。
- **引用狀態**：發表 2 天，尚無後續引用（S2 查詢 2026-12-23 觸發限流，未取得引用欄位；以 arXiv v1 時間判斷不可能有引用）。
- **repo 內相近主題**：**V-RAE（2608.13556，2026-08-14）**：WorldFlow 直接比較的「壓縮版」對照——V-RAE 用可學時間 attention pooling 壓縮凍結 V-JEPA 2.1；**V-JEPA 2.1（2603.14482，2026-11-05）**：本篇的狀態編碼器；**dRAE（HSQ 超球面量化）**：同屬「表徵落在球面上」的幾何問題；**DF（Dino Forcing Flow，2610.11751，2026-12-03）**：把凍結 DINOv2 特徵當 flow 的預測目標；**JEPA-Guided Diffusion（2026-05-30）**：用 JEPA 當「外部引導器」改採樣；本篇則是「JEPA 空間就是生成空間」。

## 為何選它

本日從 arXiv cs.CV 2026-12-22 最新 477 筆投稿清單（關鍵字：JEPA、flow、representation、world model、energy、autoregressive、attention、training-free、zero-shot），加上 Hugging Face Trending Papers 與 repo 既有 259 篇解析交叉篩選。候選包括：

- **WorldFlow／States Before Pixels**（2612.35523，KlingAI × NTU，12/21）——本日精選。
- **Vision Fluxer with Dynamic Global Receptive Field**（2612.35230，Chenheng Xu、Ying Nian Wu、Yixin Zhu）：頻域卷積的 filter 改成由輸入逐點生成的全解析度 kernel，$O(N\log N)$ 換得全域＋動態的感受野，ImageNet/COCO/ADE20K 上與 Vim／ViT 同 FLOPs 更準——非常好的「attention modulation／動態卷積」候選，另一天可寫。
- **360°-JEPA: Latent Prediction Is All You Need**（2612.22573，HF 286 upvotes）——repo 已於 2026-12-16 收錄。
- **Imprint Learning for Few-Step Generative Modeling**（2612.35006）、**VAE-Loop: Reducing Reconstruction Drift via Inference-Time Scaling**（2612.35139）：少步生成與 VAE 重建漂移，屬擴散線；**Closer is not always better: evaluating latent predictions for video world models**（2612.35131）：評測 JEPA 潛在預測——跟本日主題互補，但偏基準型。
- Hugging Face 本週熱門以 agent harness（FreeHand、Harness²、nanolize）與多模態 code 生成（Qwen-SVG、Unlimited SVG）為主，不屬於你偏重的生成架構線。

選 WorldFlow 有三個理由。第一，它把 **JEPA 從「理解／規劃的表徵」直接變成「生成空間」**——這是 V-JEPA 2.1 之後最值得追的一條線，而且作者明確對照了 V-RAE 的壓縮路線，正好補上 repo 內 V-RAE 的後續。第二，它的數學核心是「表徵落在球面 → 換幾何做 flow matching」，這跟 dRAE 的 HSQ、Kumar & Patel 的 Geometric Interference 同一個幾何洞見，**非常適合你從 energy-based／training-free 角度去延伸**（在球面上定義能量、在切空間做 CFG）。第三，它有一個極乾淨的「免訓練」性質：固定狀態、只換渲染提示就是外觀編輯，並且可以拿 DINO 相似度把「狀態到底決定了多少」量出來（Table 5）。

## 背景／相關研究

**VAE latent 不是萬能。**自 LDM（Rombach et al., CVPR 2022）之後，影片生成幾乎都在 3D-VAE latent 上做 flow／diffusion（SVD、CogVideoX、Wan、HunyuanVideo、LTX）。VAE 的目標是像素重建，所以 latent 記的是高頻外觀；但高品質影片需要「穩定的內部狀態」——語義、幾何、運動。

**表徵自編碼器（RAE）路線。**Zheng、Ma、Tong、Xie（RAE, 2510.11690）證明用凍結 DINO／SigLIP 表徵當生成目標收斂更快；JiT（Li & He, CVPR 2026, 2511.13720）指出在高維下**$x$-prediction 比 $v$-prediction 穩**；Kumar & Patel（2602.10099）發現標準 DiT 在表徵上不收斂的根因是幾何——歐氏 flow 會穿過超球面內部的低密度區，提出 Riemannian flow matching。影片版有 **V-RAE**（Guo、Wu、Fei，2608.13556）與 **VideoRAE**（Xie et al., 2607.14088）：兩者都在凍結影片 VFM 表徵上再接一層「為重建最佳化」的壓縮（時間 pooling／1D self-attention 投影）。

**KlingAI 自己的前作。**SemanticGen（Bai、Wu、Xin Tao、Pengfei Wan 等，2512.20619）已經提出「先在語義空間規劃、再補高頻」的兩階層思路，但其語義空間是**另學的 VAE encoder**，不是外部凍結 VFM。WorldFlow 把它推進成「用外部 V-JEPA 的原生 token、不壓縮、球面 flow」。

**世界模型。**預測型世界模型（V-JEPA 2、DINO-WM）做確定性預測／規劃；WorldFlow 則用**機率式 flow matching 從文字生成世界狀態**，生成結果同時可當多模態渲染的介面。這與 repo 內 **Atlas**（自迴歸擴散做 view synthesis）、**Short Hops**（JEPA 世界模型的免訓練長程規劃）可並讀。

**repo 內相近主題。** **V-RAE（2608.13556）**：本篇的壓縮對照，K600 rFVD 2.13／gFVD 19.16，但本篇指出壓縮會讓相似度圖「變回 VAE 樣子」；**V-JEPA 2.1（2603.14482）**：狀態編碼器（ViT-G，1664 維）；**dRAE**：超球面量化，與本篇「token 在半徑 $\sqrt{C}$ 球面」的觀察同源；**DF（Dino Forcing Flow）**：把 DINO 特徵塞進同一個 flow；**JEPA-Guided Diffusion**：JEPA 當外部 energy 引導；**UniJEPA**：統一圖像與影片的潛在世界模型。

## 核心貢獻

1. **兩階段因式分解**：$p_{\theta,\phi}(\bm s,\bm y\mid\bm c)=p_\theta(\bm s\mid\bm c)\,p_\phi(\bm y\mid\bm s,\bm c)$——狀態生成（V-JEPA 2.1 原生空間）與視覺渲染（VAE 空間）各用適合自己的空間。
2. **不壓縮的高維原生表徵生成**：作者展示「壓縮不只是降維，而是把語義組織洗掉」（Fig. 3、Fig. 4），並用球面 Riemannian flow matching＋$v$-prediction 讓 $\sim 9\times 10^6$ 有效維度的資料可以直接被 DiT 建模。
3. **系統性比較「幾何 × 預測參數化」**：歐氏／球面 × $v$／$x$，以 toy（2D 分布嵌入 $\mathbb{R}^D$ 球殼）＋真實影片消融，修正了 JiT「$x$-prediction 較好」的結論：**幾何對齊後兩者差距消失**，且球面 $v$-prediction 最穩。
4. **狀態是「世界狀態」而非「外觀」**：同一狀態可零訓練換外觀（只改第二階段提示）、輕量改編後解碼成 depth／光流／分割／DensePose／骨架，且在全黑場景下仍保有結構——證明狀態編碼幾何與動態而不依賴亮度。

## 技術方法

### 3.1 建模空間：為何不用 VAE、也不用壓縮（第 3 節）

作者在特徵圖上放一個 query patch，算它與所有 patch 的餘弦相似度：原生 V-JEPA 2.1 的相似圖**聚在物件上**（貓、人、椅子各自成塊），LTX VAE 聚在顏色／紋理，而 **V-RAE 壓縮後的 V-JEPA 又退回 VAE 的樣子**；跨長程影格的版本更明顯——原生 V-JEPA 能跨幀追同一物件，壓縮版與 VAE 都會把物件和紋理相似的背景混在一起。

![Fig. 3：不同空間的 patch 相似度——左起：原圖、V-JEPA 2.1、壓縮 V-JEPA（V-RAE）、LTX VAE。原生 V-JEPA 的相似熱圖落在物件級語義上。](../../../../asset/2026-12-23-WorldFlow/worldflow_fig3.png)

因此把聯合分布拆成兩個空間的乘積（Eq. 1），$\theta$ 管狀態、$\phi$ 管渲染。

### 3.2 建模目標與架構（4.1 節）

給影片 $V\in\mathbb{R}^{T\times H\times W\times 3}$（24 fps），做 $2\times2$ 空間縮放、每 4 幀取 1（6 fps，符合 V-JEPA 預訓練設定）：

$$\bm s=E_{\mathrm{JEPA}}(V_{\mathrm{sparse}}),\qquad \bm y=E_{\mathrm{VAE}}(V), \tag{2}$$

- 狀態 $\bm s$：V-JEPA 2.1 **最後一層** token，$16\times14\times24\times1664$（$T/8\times H/32\times W/32\times C$，$C=1664$），**不池化、不壓縮**；
- VAE latent $\bm y$：LTX VAE，$16\times14\times24\times128$。

三個編碼器全部凍結。兩階段都用 LTX-2.3（22B，48 層、寬 4096、32 頭、3D split RoPE）初始化，文字經凍結 Gemma-3-12B 以 cross-attention 注入。

推論：

$$\hat{\bm s}=\theta(\bm c,\bm\epsilon_1),\qquad \hat{\bm y}=\phi(\hat{\bm s},\bm c,\bm\epsilon_2),\qquad \hat V=D_{\mathrm{VAE}}(\hat{\bm y}). \tag{3}$$

Stage 1 訓練整條 video path（可訓練 13.137B），Stage 2 只訓練 self-attention 與新的 state 投影（3.236B）。

![Fig. 5：架構——左：State Generator 在 noisy state tokens 上做球面 flow matching，訓練時以凍結 $E_{\mathrm{JEPA}}$ 提供狀態目標；右：Visual Renderer 把 state tokens（timestep=0、乾淨）與 noisy VAE tokens 串成同一序列做 joint self-attention，只訓練 state 投影與 attention。](../../../../asset/2026-12-23-WorldFlow/worldflow_fig5.png)

### 3.3 表徵幾何：每個 token 都在一個小超球面上（4.2 節）

V-JEPA 2.1 的非仿射 LayerNorm 讓每個 token 零通道均值、範數接近 $\sqrt C$，所以

$$\bm s_i\in\mathcal{M}_R=\Big\{\mathbf z\in\mathbb R^C\ \Big|\ \mathbf 1^\top\mathbf z=0,\ \|\mathbf z\|_2=R\Big\},\qquad R=\sqrt C, \tag{4}$$

資訊全在角度 $\bar{\bm s}_i=\bm s_i/R$ 上。標準 flow matching 用高斯源（帶徑向變異）、線性插值（會離開流形），幾何上就錯了——這正是 Kumar & Patel 的 Geometric Interference。

### 3.4 球面 Riemannian flow matching（4.2 節）

取 $t=0$ 為資料、$t=1$ 為噪聲。源分布是 $\mathcal{M}_R$ 上的均勻分布：$\bm\epsilon_1=R\,P\bm g/\|P\bm g\|$，$P=I-\tfrac1C\mathbf 1\mathbf 1^\top$（去均值投影）。令 $\bm l=\log_{\bm s_0}(\bm\epsilon_1)$、測地角 $\omega=\|\bm l\|/R$，常速測地線與其速度為

$$\bm s_t=\exp_{\bm s_0}(t\bm l)=\cos(t\omega)\,\bm s_0+t\operatorname{sinc}(t\omega)\,\bm l,\qquad \bm v_t=-\omega\sin(t\omega)\,\bm s_0+\cos(t\omega)\,\bm l, \tag{5}$$

整條路徑都在 $\mathcal{M}_R$ 上、速度處處切於流形，所以網路輸出先投影到切空間 $T_{\bm s_t}\mathcal{M}_R$ 再算損失：

$$\mathcal L_\theta=\mathbb E\Big[\frac1{NC}\sum_{i=1}^N w_i\big\|\Pi_{\bm s_{t,i}}\big(v_\theta(\bm s_t,t,\bm c)_i\big)-\bm v_{t,i}\big\|^2\Big],\qquad w_i=\operatorname{sinc}^2\!\big((1-t)\omega_i\big). \tag{6}$$

![Eq. (6)：切空間投影後的 $v$-prediction MSE，權重 $w_i$ 為 Jacobi 因子](../../../../asset/2026-12-23-WorldFlow/worldflow_eq6.png)

權重 $w_i$ 是 Kumar & Patel 的 **Jacobi 正則化**：正曲率流形上的指數映射不是等距映射，從 $\bm s_{t,i}$ 到噪聲端點的切殘差會被曲率縮放，$w_i$ 把每顆 token 的切殘差校正回正確的尺度。直覺上，$\omega\to0$ 時 $\operatorname{sinc}\to1$，權重回到 1（近似歐氏）；角度越大（token 被推到越遠），殘差被壓得越小——避免大角度 token 主導損失。

**為何選 $v$ 而非 $x$-prediction？**作者用「2D 螺旋嵌到 $\mathbb{R}^D$ 的 $\sqrt D$ 球殼」的 toy 重現 JiT：歐氏幾何下 $v$-prediction 隨 $D$ 變差、$x$ 穩；**但在球面上差距消失**，$v$ 反而是四種中最穩的。實務上 $v$ 不用在每個取樣步做除法（$x$-prediction 需 $\hat{\bm v}=-\log_{\bm s_t}(\hat{\bm s}_0)/t$，$t\to0$ 時分母奇異，只能截在 $t_\epsilon=0.05$），直接監督推論時要用的量。

### 3.5 時間步排程（Eq. 7）

單步破壞最多訊號的地方隨目標維度增大而往高噪聲移，所以把 logit-normal 的均值按有效資料維度 $NC$ 平移：

$$t=\sigma(\mu+g),\quad g\sim\mathcal N(0,1),\quad \mu=\tfrac12\ln\!\big(NC/d_{\mathrm{ref}}\big),\quad d_{\mathrm{ref}}=4096. \tag{7}$$

$N=5376$、$C=1664$ 時 $NC\approx8.95\times10^6$，$NC/4096\approx2184$，$\mu\approx3.84$。對照 renderer 沿用 LTX 的 $\mu\approx2.51$——**狀態階段幾乎把訓練預算壓在高噪聲區**（SD3／RAE 的 time shift 思路，但這裡的 $d$ 是原生維度而不是壓縮後的 latent 維度）。

![Eq. (7)：logit-normal 時間步，$\mu$ 隨有效維度 $NC$ 上移](../../../../asset/2026-12-23-WorldFlow/worldflow_eq7.png)

### 3.6 取樣與 guidance（附錄 B，Eq. 10）

30 步 Euler（指數映射版），CFG＋時空跳躍指引（STG，在第 28 個 mid block 把 attention 輸出換成 value bypass）：

$$\hat{\bm v}=v_\theta(\bm s_t,t,\bm c)+(w_{\mathrm{cfg}}\!-\!1)\big(v_\theta(\bm s_t,t,\bm c)-v_\theta(\bm s_t,t,\bm c_{\mathrm{neg}})\big)+w_{\mathrm{stg}}\big(v_\theta(\bm s_t,t,\bm c)-\tilde v_\theta(\bm s_t,t,\bm c)\big),$$

$$\bm s_{t+\Delta t}=\exp_{\bm s_t}\!\big(\Delta t\,\Pi_{\bm s_t}(\hat{\bm v})\big),\qquad \Pi_{\bm s_t}(\bm u)=P\bm u-\bm s_t\langle\bm s_t,P\bm u\rangle/R^2 . \tag{10}$$

**所有 guidance 分支都在同一個切空間**，因為 $\Pi$ 是線性，先合再投與先投再合同價；每步後再重心化＋重新歸一化，防漂移。這是一個很實用的細節：**球面幾何下 CFG 不需要改結構，只要把輸出投到切空間**。

### 3.7 Renderer：VAE 空間的條件 flow matching（4.3 節）

$$\bm y_t=(1-t)\bm y+t\bm\epsilon_2,\qquad \mathcal L_\phi=\mathbb E\big[\|v_\phi(\bm y_t,t,\bm s,\bm c)-(\bm\epsilon_2-\bm y)\|^2\big]. \tag{8}$$

**State conditioning**：state tokens 線性投影到 4096 後與 noisy VAE tokens 串成同一序列（$5376+5376$），每層一次 joint self-attention 同時覆蓋兩種 token；state 的 timestep 設為 0（標記為乾淨），只有 VAE token 被監督；兩套網格共用 RoPE 參數，**依原始影片座標**對齊位置而不是依網格索引。

**Condition noise augmentation**（Eq. 9）：renderer 訓練時看到的是「真實影片編碼的狀態」，推論時看到的是「生成的狀態」，所以對乾淨狀態加噪再投回流形：

$$\tilde{\bm s}=\Pi_{\mathcal M}\big(\bm s+\sigma\bm k\big),\quad \sigma\sim\mathcal U(0,\sigma_{\max}),\quad \bm k\sim\mathcal N(0,I),\quad \sigma_{\max}=0.8, \tag{9}$$

而且 **$\sigma$ 不告訴網路**（不像 cascaded diffusion 的 conditioning augmentation），網路必須「一般性地」對不完美的條件穩健。

## 實驗結果

**設定**：768×448、5 秒、24 fps；兩階段皆由 LTX-2.3（22B）初始化；Stage 1 訓練 100k 步（VBench 比較版 1,000k 步），Stage 2 先 10k 步乾淨狀態、再 60k 步加噪；內部百萬級影片＋2048 部留出驗證集（以 parent-video 切分）。兩個階段的取樣成本合計約為單階段基線的 **3×**（state tokens 讓 self-attention 序列長度加倍）。

**對照 LTX-2.3 與同資料續訓基線（Table 1，100k 步）**：

| Method | FVD↓ | SC↑ | BC↑ | SR↑ | AQ↑ | IQ↑ | Color↑ |
|---|---|---|---|---|---|---|---|
| LTX-2.3 | 99.37 | 90.13 | 93.45 | 81.69 | 64.82 | 68.15 | 80.33 |
| LTX-2.3 + CT（同資料同步數） | 103.25 | 90.76 | 94.90 | 84.03 | 63.54 | 66.24 | 83.50 |
| **WorldFlow (100k)** | **83.57** | **92.10** | **94.94** | **85.66** | 64.12 | 66.95 | 84.41 |

FVD 比同步數續訓低 19.1%，SC 與 SR 同步提升，外觀指標持平——這與「原生表徵抓結構、渲染器補外觀」的分工一致。

**與開源模型比較（Table 2，VBench 16 維）**：WorldFlow 總分 84.58、語義分 **83.00（全表最高）**，Wan 2.2 (A14B) 79.50、Open-Sora 2.0 80.12、HunyuanVideo 76.88；quality 分 84.97 略低於 Wan 2.2 的 85.42。語義分項上 MO（主體排序）94.40、HA（人類動作）83.69、SR（空間關係）89.41、SE（場景）85.90 全部領先；代價是 SC 95.41、BC 97.16 偏低——作者解釋為「高動態通常會壓低 VBench 的 SC／BC」。**DD（動態程度）73.61 是表中最高**。

**定性（Fig. 6）**：在「碗的嵌套順序」「球接觸時的形狀」「人物前後遮擋」等需要跨時間空間推理的提示上，CT 基線的畫面「看起來合理但逐步漂移」，WorldFlow 持續保持提示指定的佈局與物件身份。

**幾何 × 預測參數化消融（Fig. 7）**：歐氏 $v$-prediction 10k 步 FVD ≈950、100k 步仍 233；其餘三種在 100k 步都落在 84–96，**球面 $v$-prediction 在每個 checkpoint 都是最低**（100k 步 83 左右）。

![Fig. 7：歐氏 FM＋$v$-prediction 不收斂；球面 RFM＋$v$-prediction 在各 checkpoint 都是最低 FVD。](../../../../asset/2026-12-23-WorldFlow/worldflow_fig7.png)

**CFG 消融（Table 3）**：Stage 1 的 FVD 在 $w_{\mathrm{cfg}}=2$ 時最低（80.64），$w=4$ 時退化到 93.89；Stage 2 對 CFG 不敏感（83.57→85.22）。作者仍用 $w_{\mathrm{cfg}}=3$／$4$ 換取文字對齊。**這暗示球面狀態空間對過強 guidance 較脆弱**。

**噪聲增廣消融（Table 4、Table 9）**：無增廣的 renderer 在編碼狀態上 FVD 14.59、生成狀態上 85.36；有增廣 15.12／**83.57**。對編碼狀態逐步加噪時，無增廣版本 $\sigma=0.4$ 時 FVD 已破 197、$\sigma=1.2$ 時 4052；有增廣則全程低於 29（$\sigma=1.2$ 為 28.84）。

### 多模態渲染與外觀編輯

同一份生成狀態 $\hat{\bm s}$ 以空文字提示餵給改編 renderer（每個 10k 步、batch 16），得到時空對齊的 depth、骨架、DensePose、分割、光流：

![Fig. 8：同一世界狀態渲染出的六種模態，時空對齊；非 RGB 渲染器只用空提示。](../../../../asset/2026-12-23-WorldFlow/worldflow_fig8.png)

低光場景（Fig. 12）下 RGB 幾乎全黑，非 RGB 輸出仍保有清楚結構——**狀態編碼幾何與動態而不依賴亮度**。

外觀編輯（Fig. 9）：固定 $\hat{\bm s}$、只改第二階段提示 $\bm c_y$，貓從灰虎斑變成漫畫印刷、紙雕質感，皮包從棕色換成藍／紅皮革，佈局與運動不變，**零訓練**：

![Fig. 9：固定生成狀態，只改渲染提示做外觀編輯。](../../../../asset/2026-12-23-WorldFlow/worldflow_fig9.png)

**「像素是否跟隨狀態？」（Table 5、Fig. 10）**：100 個提示、固定種子，逐一移除 renderer 的條件，用 DINO 相似度對照參考輸出——去提示 0.98、換編輯提示 0.92、重抽狀態 0.76、**去狀態 0.36**、兩者都去 0.07。去狀態時只剩「無結構的紋理影片」，兩者都去則全黑。

![Fig. 10：逐一移除 renderer 的條件——無提示只退化細節，無狀態只剩紋理，兩者皆無則全黑。](../../../../asset/2026-12-23-WorldFlow/worldflow_fig10.png)

## 批判面與需注意之處

1. **取樣成本 3×，作者自承是「主要限制」**：30 步＋30 步，且 renderer 的序列長度加倍。沒有任何蒸餾、cache 或 single-stage 的替代實驗（例如把狀態當成 renderer 的「預測 x0 條件」、或用狀態初始化 VAE latent 的前幾步）。
2. **不可重現**：內部百萬級資料、22B 骨幹、權重未開源；FVD 是在自家驗證集上算的（分布擬合），對外部方法只有 VBench。
3. **評測者即作者**：VBench 團隊通訊作者 Ziwei Liu 同時是本篇作者；VBench 比較的是 1,000k 步 Stage 1＋70k Stage 2 對其他模型官方分數，訓練量不對等。
4. **「壓縮破壞語義」的證據偏弱**：只有一個壓縮器（V-RAE）與一張定性相似圖；VideoRAE（同一種壓縮思路的另一個實作）沒有比較；壓縮維度、壓縮目標的影響沒有系統掃描。這其實是一個可證偽的假設：若換成一個「語義保留型」的壓縮（例如以 JEPA 預測損失而非重建損失訓練的 projector），結果會不會反轉？
5. **高維原生空間的效益沒有與「同預算下單純訓練更久」分開**：Stage 1 用 100k 步的消融只有 CT 基線；沒有比較「同樣 22B、把 FVD 擬合到同一個點所需的步數」，所以「原生表徵收斂更快」（RAE 的核心賣點）在這裡只是定性。
6. **高維帶來的容量需求未分析**：$5{,}376\times1{,}664\approx8.95\times10^6$ 維；對照 VAE latent 只有 $\sim 6.9\times10^5$ 維（13×）。22B 模型足夠，但 1–3B 的小模型是否也成立完全未知；這對實務使用者很關鍵。
7. **Toy 實驗是 2D MLP**：幾何與參數化的結論在 toy 上是「$x$ 的優勢消失、$v$ 最穩」，但這是**經驗觀察而非定理**；$v$ 與 $x$ 在球面上是同一分布的兩種參數化（可互相轉換），差別其實是損失加權與數值穩定性。
8. **球面 CFG 不穩**（$w=4$ 時 FVD 93.89）沒有任何分析或修補（例如切空間中的 rescale、按 $\omega$ 調 $w$）；STG 的 block 選擇（第 28 個）也是沿用 LTX 未掃描。
9. **外觀編輯的評估只有 DINO 相似度**（0.98／0.92），沒有人類研究，也沒有和「只換文字提示、重新生成」的對照——DINO 相似度本身對佈局並不敏感（0.76 已是重抽狀態）。
10. **殘差噪聲只靠 noise augmentation 吸收**，沒有量測「狀態誤差如何傳播到 FVD」；$\sigma_{\max}=0.8$ 是常數，沒有與生成狀態的實際噪聲等級匹配。

## 延伸想法（對照你近期偏重的 EBT／JEPA／VAR／training-free／attention modulation／zero-shot）

1. **在球面上定義能量：EBT-WF**。WorldFlow 把「乾淨資料在球面、噪聲也從球面採」作為前提，於是生成就是「從均勻球面分布走向資料分布」的測地流。一個自然的 EBT 版本是：$E_\theta(\bm s)\approx-\log p(\bm s)$，對 $N$ 顆 token 的狀態，能量可取 $\sum_i E(\bm s_i)+\sum_{ij}\mathrm{Attn}_{ij}$ 型的 token 間耦合；取樣改成**球面 Langevin** $\bm s\leftarrow\exp_{\bm s}(-\tfrac{\eta}{2}\Pi_{\bm s}\nabla E+\sqrt\eta\bm\xi_{\parallel})$，其中 $\bm\xi_\parallel=\Pi_{\bm s}\bm\xi$。**可證偽的預測**：球面 Langevin 在 $t\to0$ 的「能量—熵」問題（repo 內 *Likelihood Is Not Sample Quality*）會以「$\omega$ 分布」的形式出現——可以量測生成狀態的 $\omega_i$ 分布是否比真實狀態寬，並以 $F=E-\lambda\,\mathbb E[\omega]$ 做 rerank。
2. **JEPA 當 predictor、flow 當 refiner**。WorldFlow 只把 V-JEPA 當「目標」，沒用它的 **predictor**。可以讓 V-JEPA 2.1 的 predictor 從文字 embedding 與第一幀狀態「確定性地」提出 $\hat{\bm s}$，flow 模型只生成**殘差** $\bm s-\hat{\bm s}$（在切空間），損失權重可直接沿用 Jacobi $w_i$。這正好接上 repo 內 **DPC**（只讓梯度經由上下文回到編碼器）與 **Short Hops**（JEPA 世界模型的分塊規劃）——**「狀態先被規劃、再被渲染」**。
3. **VAR／next-scale 的狀態金字塔**。狀態網格是 $16\times14\times24\times1664$，空間軸 $14\times24$——可以直接做 **VAR 式的 next-scale**：從 $1\times1\times1664$ 的「全域場景碼」開始逐級預測，再把最後一級餵給 renderer。這給 VAR 一個「VAE token 做不到的語義尺度」：VAR 的最粗尺度其實是 VAE latent 的 $1\times1$，語義很弱；V-JEPA 的 $1\times1$ 是 1664 維的物件級摘要。**可測**：VAR 的最粗尺度 gFID 是否會隨語義質量提升？repo 內 **ReVARE**（尺度殘差擦除）與 **SSG**（VAR 免訓練尺度引導）可能可直接搬到 V-JEPA 的尺度軸。
4. **Attention modulation 取代 joint self-attention**。目前 renderer 用「串接＋joint attention」，序列翻倍、成本 3×。最直接的改善是把 state tokens 壓成少量 modulation 向量（per-block AdaLN 的 scale／shift、或少量 register 式的 cross-attention key/value），只讓 VAE token 自己互看——**如果 Table 5 的結論（結構由狀態決定）成立，那狀態應該是以「全局偏置」的形式起作用**。另一個方向：訓練時用 joint attention、推論時**把 joint attention 蒸餾成 modulation**（免訓練：以 state token 對 VAE token 的 attention 權重 $\bm a_{s\to y}$ 對注意力加偏置，類似 repo 內 **RigAttn** 的注意力調製）。
5. **Training-free 的幾何修正**。如果 renderer 是「別人家的」——例如凍結 LTX、只用 state 當「建議的 x0」——可以在每一步把 $v_\phi$ 投影到「與 $\hat{\bm s}$ 相符」的子空間，或把 renderer 在中途產生的 VAE latent 餵進凍結 $E_{\mathrm{JEPA}}$，用 $1-\cos(E(\hat{\bm y}),\hat{\bm s})$ 當能量做 guidance（JEPA-Guided Diffusion 的影片版）。
6. **Zero-shot 控制與規劃**。$\bm s$ 是一個「可被理解」的空間：給定第一幀的狀態做 inpainting，就是 **zero-shot 影片延續**；用 JEPA 的潛在距離當能量（Short Hops／DINO-WM 思路），可以對「哪一個狀態種子最能完成任務」做最佳 $K$ 選取（Table 5 的「重抽狀態」DINO 相似度 0.76 已經說明狀態種子決定了大部分結構——**seeding 比 guidance 更有效**）。外觀編輯本身已經是免訓練的「兩提示介面」：把 $\bm c_s$ 與 $\bm c_y$ 拆開，就得到一個天然的分層控制（狀態提示管幾何，渲染提示管材質）。

## 個人評價與意義

WorldFlow 的價值在於把一個「感覺對」的直覺做成了可運作的系統，並用很乾淨的數學把它固定下來：**表徵 token 在球面上，所以 flow 要在球面上走**。這一步解決了「原生 V-JEPA 空間維度 8.95M、標準 FM 不收斂」的實務障礙，也修正了 JiT 的 $x$/$v$ 結論——幾何對齊後，預測參數化的爭論就不重要了。這對任何想在 RAE／VFM 表徵上做生成的人都是一個「必須知道」的結果。

它的「JEPA 當生成空間」比 V-RAE 更徹底：V-RAE 先壓縮再生成（回到 VAE 的樣子），WorldFlow 接受高維代價換取語義組織。但它付出的代價也很實際——3× 取樣、22B 模型、不可重現。對你的研究方向而言，**最值得帶走的三件事**是：(1) 球面幾何與 Jacobi 加權可直接搬到 EBT 的球面 Langevin 取樣；(2)「狀態決定結構、提示決定外觀」的分工可以用來設計 attention modulation（把 joint attention 換成全局調製）；(3)「重抽狀態 0.76 vs 去提示 0.98」說明**在這類兩階段系統中，種子的選擇比 guidance 更重要**——這正是 energy-based 選種（best-of-$K$）最有價值的地方。

（引用狀態：2026-12-23 查詢，arXiv 發表 2 天，尚無引用。）

## 參考資料

[1] Tianxing Wu, Yuanzheng Ci, Kaixin Ding, Xin Tao, Pengfei Wan, Ziwei Liu, *States Before Pixels: Large-scale Text-to-Video Generation in Representation Space*, arXiv:2612.35523v1 — https://arxiv.org/abs/2612.35523 ／ https://arxiv.org/html/2612.35523v1
[2] Minghui Guo, Shengqiong Wu, Hao Fei, *V-RAE: Rethinking Video Latent Spaces for Generation*, arXiv:2608.13556 — https://arxiv.org/abs/2608.13556
[3] Lorenzo Mur-Labadia et al., *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning*, arXiv:2603.14482 — https://arxiv.org/abs/2603.14482
[4] Tianhong Li, Kaiming He, *Back to Basics: Let Denoising Generative Models Denoise*（JiT）, CVPR 2026, arXiv:2511.13720 — https://arxiv.org/abs/2511.13720
[5] Boyang Zheng, Nanye Ma, Shengbang Tong, Saining Xie, *Diffusion Transformers with Representation Autoencoders*（RAE）, arXiv:2510.11690 — https://arxiv.org/abs/2510.11690
[6] Amandeep Kumar, Vishal M. Patel, *Learning on the Manifold: Unlocking Standard Diffusion Transformers with Representation Encoders*, arXiv:2602.10099 — https://arxiv.org/abs/2602.10099
[7] Jianhong Bai, Xiaoshi Wu, Xintao Wang, Pengfei Wan, Kun Gai et al., *SemanticGen: Video Generation in Semantic Space*, arXiv:2512.20619 — https://arxiv.org/abs/2512.20619
[8] Zhihao Xie, Junfeng Wu, Xinting Hu, Junchao Huang, Li Jiang, *VideoRAE: Taming Video Foundation Models for Generative Modeling via Representation Autoencoders*, arXiv:2607.14088 — https://arxiv.org/abs/2607.14088
[9] Ricky T. Q. Chen, Yaron Lipman, *Flow Matching on General Geometries*, ICLR 2024, arXiv:2302.03660
[10] Junha Hyung et al., *Spatiotemporal Skip Guidance for Enhanced Video Diffusion Sampling*, CVPR 2025；Jonathan Ho, Tim Salimans, *Classifier-Free Diffusion Guidance*, 2021
