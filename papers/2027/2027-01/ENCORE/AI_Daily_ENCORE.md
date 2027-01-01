# AI Daily

## 2027-01-01｜ENCORE：少步擴散不是「軌跡算錯」，而是「整批樣本少了高頻能量、質心偏掉」——把 sampler 每步丟掉的去噪輸出差值當方向，用頻帶增益 $\gamma_b=\sqrt{P^\star_b/P_b}$ 加一組 ridge 係數 $a=(\bar\Phi^\top\bar\Phi+\lambda I)^{-1}\bar\Phi^\top\Delta\mu$ 在終點修一次，Euler 4 NFE 在 CIFAR-10 的 FID 從 67.31 降到 24.58，DiT-XL/2 4 NFE 從 47.16 降到 16.10（ICLR 2027 正會，Jinwoo Jung、Joon-Hyuk Chang（漢陽大學）、Defang Chen（UC Berkeley））

> **今日一句話**：少步取樣的問題被寫成兩個「集合層級」的統計量——16 個頻帶的功率下降與 Inception 特徵均值漂移——而這兩者都不可能從單一軌跡裡看到。ENCORE 因此不碰軌跡，而是在最後一步之後做一次閉式線性修正：先把 $x_N$ 的傅立葉頻帶功率拉到 64 步目標，再把 sampler 本來就算過卻丟棄的去噪輸出差值 $d_k=D_{N-k+1}-D_{N-k}$ 當基底，用最小平方法把特徵質心推回目標。整個推論成本是 0 額外 NFE、0 訓練、0 真實資料，平均只多 0.26–2.10% 延遲。

![Fig. 3：ENCORE 總覽。左邊是少步軌跡（灰）與去噪軌跡 $D_i$（藍），最後的差值 $d_k=D_{N-k+1}-D_{N-k}$ 被保留；右上推論階段 Stage S 用頻帶增益 $\gamma_b$ 縮放 $x_N$，Stage M 再加上縮放後的差值 $\tilde d_k=B_\gamma(d_k)$；右下校準階段用 64 步目標與少步樣本的 FFT 功率解出 $\gamma_b$，再用 Inception 特徵均值的線性位移假設解出 $a$。](../../../../asset/2027-01-01-ENCORE/fig3_overview.png)

## 論文基本資料

- **題名**：*ENCORE: Training-Free Few-Step Diffusion Sampling with Terminal Moment Correction*。
- **作者／單位**：Jinwoo Jung、DongHoon Lim、Joon-Hyuk Chang（通訊，漢陽大學 Hanyang University，AI Semiconductor Engineering／AI Application 系）、Defang Chen（University of California, Berkeley）。Defang Chen 是 ODE 取樣規律性（ICLR 2024 *On the Trajectory Regularity of ODE-based Diffusion Sampling*，第一作者並獲 ICLR 2024 Best Paper Award）、GITS 時間步排程最佳化與 LEAP（ACM MM 2026）的作者，這條「沿軌跡重用資訊」的研究線正是本作的直接前身。
- **venue**：**ICLR 2027 正會論文**（PDF 頁首標註 "Published as a conference paper at ICLR 2027"）；arXiv:2612.47778v1（cs.LG，2026-12-30 上線）。
- **程式碼**：https://github.com/jinwoo0302/ENCORE （作者公開）。
- **引用狀態**：Semantic Scholar Graph API 於 2027-01-01 顯示 citationCount = 0、referenceCount = 55；本報告的「相關研究」以論文參考文獻、同期 arXiv 工作與 repo 既有解析為主。

## 為何選它

本日先看 Hugging Face Papers 的 trending 與每日列表（當週熱門以 agent harness、computer-use agent、world model 為主，與圖像生成距離較遠），再用 arXiv API 以使用者關注的六條線（energy-based、JEPA、visual autoregressive、training-free、attention modulation、zero-shot）交叉搜尋 2026-12-05 之後的 cs.CV 論文，並把候選 arXiv ID 拿去和 repo 既有 267 篇解析比對，排除已寫過的（例如 2612.36056 Image Keys and Values、2612.43136、2610.31889 TEM 等）。

本篇勝出的理由有三。第一，它是**頂會正會論文**，時效性與同儕審核都有保障，而且剛好落在使用者近期偏重的 **training-free** 線。第二，它的核心洞察很「乾淨」且可以完整寫成公式：問題被重新表述成「集合層級的兩個矩統計量」，解法是兩個閉式解，沒有任何額外網路。第三，它與 repo 裡的幾篇 directly-related 工作（ChebBooster 的 Chebyshev 外插、FDS 的 velocity divergence、SSG／ReVARE 的尺度殘差）正好拼成一張「少步取樣的殘差重用地圖」，容易激發新想法。

落選的兩個強候選：*Eliminating Classifier-Free Guidance in Diffusion Transformers with One Linear Layer*（arXiv:2612.44509，2026-12-28，中國科學技術大學 Linli Xu 組，DiT-XL/2 250 NFE 達 1.76 FID、無 CFG 下 MS-COCO FID 23.20→18.16）與 *EMMA: Energy Matching on Manifolds through Ambient Perturbations*（arXiv:2612.17680，Thomas Pock 組，$p(x)\propto\exp(-\mathcal E_\theta(x))$ 的閉式訓練）。兩篇都很值得下次補讀，尤其 EMMA 與 EBT／TEM 的能量學習直接相關。

## 背景／相關研究

**少步取樣的三大路線。** 第一條是**設計更好的 ODE solver**：DPM-Solver／DPM-Solver++（二階）、UniPC（預測–修正）、iPNDM（多步 Adams–Bashforth 型）、EDM 的 Heun，這些方法降低的是單一步的截斷誤差；STORK（ICLR 2026）處理大步長下的剛性（stiffness）。第二條是**重排時間步或擬合係數**：GITS（Defang Chen 等，ICLR 2024/2025）學習一條縮短後的時間表；DPM-Solver-v3、S4S（ICML 2025）擬合更新係數；LEAP（ACM MM 2026）做最小平方法線性跳躍。第三條是**蒸餾或一致性模型**：progressive distillation、consistency models，直接改權重。

**重用中間預測**是介於前兩條之間的一族：LA-DPM（lookahead 外插 clean estimate）、RX-DPM（Richardson 外插，ICLR 2025）、PFDiff（用過去 score 建 "springboard"）、DC-Solver（ECCV 2024，動態補償比例）、PAS（ICML 2025，「約 10 個參數」的軌跡修正）、repo 中的 ChebBooster（Chebyshev 重心外插，處理 Taylor 外插的 Runge 振盪）。它們的共同點是：修正的是**單一樣本的路徑**。

**Post-hoc 分佈修正**是第三族，與 ENCORE 最接近：guidance rescaling（Lin et al., WACV 2024）修正 CFG 造成的過曝；Schioppa & Salimans（2026）的 covariance-aware sampler 用 Tweedie 公式估計反向分佈的協方差並在傅立葉空間分解，每步要多一個 JVP；colored noise sampling（NeurIPS 2026）整形初始噪聲頻譜但需 50–250 步；BFR（Peng & Gao, 2026）要訓練一個 flow refiner 且多至少 1 NFE。ENCORE 的差別在於：**不碰軌跡、不訓練、不增加 NFE**，而且把「集合層級的矩」直接寫成目標。

**為什麼單步修正不夠。** 論文的核心論點是：FID 是 $\lVert\mu-\mu_r\rVert^2+\mathrm{tr}(\Sigma+\Sigma_r-2(\Sigma\Sigma_r)^{1/2})$ 這類「兩個集合之間的距離」，頻帶功率是集合平均，特徵均值是集合質心；sampler 每一步只看得到一條軌跡，所以這兩者在 sampler 內部**根本無法被觀測**。任何 trajectory-level 的方法再準，也只能讓每條路徑更精確，而不能保證整個集合的終點矩正確。

## 核心貢獻

1. **指出少步取樣的兩個分佈層級缺陷**：16 個頻帶的功率損失（高頻最嚴重，CIFAR-10 上 4 NFE 只剩目標的 3%–43%）與 Inception 特徵質心漂移。
2. **發現 sampler 丟棄的資訊可以修這個缺陷**：相鄰兩步去噪輸出的差值 $d_k=D_{N-k+1}-D_{N-k}$ 是該樣本「正在沿著的方向」，用它做有限差分基底，特徵質心位移對係數幾乎線性（餘弦相似度 ≥ 0.90 於 59/64 設定）。
3. **S2M 兩階段閉式解**：先頻帶功率匹配（Stage S），再在縮放後的空間做 ridge 迴歸質心匹配（Stage M）；兩者都只需在 1,000 組模型自生成配對上一次解出，無需真實資料，且對 γ=1、a=0 時退化回原 sampler。
4. **跨像素空間、圖像 latent、音訊 latent 的系統性實證**：63/64 個設定 FID 下降，可疊在 PAS、GITS 之上；人類盲測 31 人，NFE 4 時 97.6% 選擇 ENCORE。

## 技術方法

### 3.1 設定與去噪輸出

擴散取樣是從噪聲積分機率流 ODE（Song et al., 2021b）。噪聲排程 $\alpha_t,\sigma_t$ 定義 $x_t=\alpha_t x_0+\sigma_t\epsilon$，網路 $\epsilon_\theta(x_t,t)\approx-\sigma_t\nabla_{x_t}\log p_t(x_t)$。在第 $i$ 步，solver 先算出「乾淨資料估計」（Eq. 1）：

$$
D_i=\frac{x_{t_i}-\sigma_{t_i}\,\epsilon_\theta(x_t,t_i)}{\alpha_{t_i}}\;\approx\;\mathbb E[x_0\mid x_{t_i}],
$$

也就是 Tweedie 公式下的後驗均值；對資料預測參數化的模型（如 EDM），$D_i$ 本身就是網路輸出。$N$ 步共得到 $D_1,\dots,D_N$，終點為 $x_N=x_{t_{N+1}}$。

### 3.2 為什麼是「差值」而不是「輸出」

最後一步結束時，$x_N$ 與 $D_N$ 的距離被 $O(\sigma_{\min}/\sigma_{t_N})$ 壓小，只剩下尺度約 $\sigma_{\min}$ 的殘差噪聲，因此 $D_N$ 落在樣本「已經走過」的方向上，單獨拿 $D_N$ 當修正方向沒有意義。真正記錄運動的是相鄰差值（論文 Sec. 4）：

$$
d_k=D_{N-k+1}-D_{N-k},\qquad k=1,\dots,K,
$$

其中 $k=1$ 是最後一步 $D_N-D_{N-1}$。$K\le N-1$ 是唯一由驗證集選的超參數。

### 3.3 Stage S：頻帶功率匹配

對終點樣本做離散傅立葉轉換，把頻率軸切成 16 個頻帶（圖像為 16 個等寬徑向頻帶，音訊為 log-spaced），第 $b$ 帶係數乘上 $\gamma_b$。由於功率與係數平方成正比，第 $b$ 帶功率由 $P_b$ 變為 $\gamma_b^2P_b$，令其等於目標功率 $P^\star_b$：

$$
\gamma_b=\sqrt{\frac{P^\star_b}{P_b}} .
$$

$P_b,P^\star_b$ 是校準集中少步樣本與 64 步目標樣本的平均頻帶功率。這個線性算子記作 $\mathcal B_\gamma$，它**只改振幅、保留 sampler 產生的相位**，所以不會像 sharpening 那樣製造假細節。

![Fig. 2：CIFAR-10、Euler sampler，NFE ∈ {4, 6, 8, 10} 對 64 步目標。(a) 虛線為原 sampler 的頻帶功率比，低頻只有 3%–43%，ENCORE（實線）把每帶都拉回 100% 以上；(b) Inception 特徵投影到 $\mu_T-\mu_F$ 方向與 PC1，每個 NFE 的質心（×）都被 ENCORE（★）推向 64 步質心（×，黑）。](../../../../asset/2027-01-01-ENCORE/fig2_distribution.png)

### 3.4 Stage M：特徵均值匹配（線性位移假設）

令 $\varphi$ 為凍結特徵圖（圖像用 Inception，音訊用 CLAP），$\tilde x=\mathcal B_\gamma(x_N)$、$\tilde d_k=\mathcal B_\gamma(d_k)$，目標質心為 $\mu^\star$。關鍵假設是特徵均值對係數**線性**：

$$
\mathbb E\!\left[\varphi\!\left(\tilde x+\sum_k a_k\tilde d_k\right)\right]
=\mathbb E[\varphi(\tilde x)]+\sum_k a_k\bar\Phi_k+r(a),\qquad
\bar\Phi_k=\mathbb E\!\left[\varphi(\tilde x+\tilde d_k)-\varphi(\tilde x)\right].
$$

$\bar\Phi_k$ 是用**整步** $\tilde d_k$ 做的有限差分（而非 Jacobian-vector product），所以不需要 $\varphi$ 的導數，每個方向只需一次特徵前向；對單一方向、係數為 1 時這個等式是**精確**的。把質心殘差 $\Delta\mu=\mu^\star-\mathbb E[\varphi(\tilde x)]$ 當目標，解 ridge 最小平方（Eq. 4）：

$$
a=(\bar\Phi^\top\bar\Phi+\lambda I)^{-1}\bar\Phi^\top\Delta\mu,\qquad \lambda=10^{-3}\,\frac{\mathrm{tr}(\bar\Phi^\top\bar\Phi)}{K}.
$$

注意係數是在**整個校準集上一起解**（不是逐樣本），所以不會抹掉個體差異、只移動集合質心。最終修正（Eq. 2）：

$$
x^{\text{corrected}}_N=\mathcal B_\gamma(x_N)+\sum_{k=1}^{K}a_k\,\mathcal B_\gamma(d_k).
$$

### 3.5 為何是 S2M 而非 M2S

順序不能交換：先解 $\gamma$、對樣本與方向同時套 $\mathcal B_\gamma$，再在縮放後的空間解 $a$，部署的樣本正是 Stage M 求解時用的那個狀態，所以求解之後不再有任何操作。反序（先 M 後 S）則會讓 $\mathcal B_\gamma$ 擾動剛匹配好的質心。實驗上 S2M 在 64 個設定中有 46 個 FID 優於 M2S、3 個打平；唯一的例外是 FFHQ-64（16 個設定中 12 個 M2S 較好），作者歸因於 FFHQ 的頻帶功率本來就差最少。

### 3.6 校準流程與成本

Algorithm 1：對 1,000 個同 seed 的校準對跑少步與 64 步兩次，分成兩半 $\mathcal F,\mathcal H$；$\gamma$ 與 $a$ 在 $\mathcal F$ 上解，$K\in\{1,\dots,N-1\}$ 在 $\mathcal H$ 上以質心距離最小選出。校準**從不計算任何評量指標、也不看任何真實或評測樣本**；文字條件模型用互不重疊的 prompt。時間成本（RTX 4090）：CIFAR-10 上 64 步目標集 66 s、每個 NFE 再 9 s；AudioLDM 2 上分別為 337 s 與 329 s。推論端每張圖多存 $N$ 個 $D_i$ 與 $K$ 個差值，計時多 0.26–2.10%。

## 實驗結果

### 4.1 像素空間（4 個資料集 × 4 種 solver）

![Table 1：像素空間 FID（50k 樣本）。Euler 在 CIFAR-10 4 NFE 從 67.31 降到 24.58（−63.5%），甚至比 DPM++(2M) 的 36.32 與 UniPC(3M) 的 45.01 更低；iPNDM(4M)+GITS 之上再加 ENCORE，CIFAR-10 4 NFE 仍有 15.10→13.48（−10.7%）。](../../../../asset/2027-01-01-ENCORE/tab1_pixel.png)

63/64 個設定 FID 下降。增益集中在 4–6 NFE（越少步損失越大），並隨 solver 階數提高而縮小：在 iPNDM(4M)+GITS 這種已優化時間表的設定上只剩 10.7%。作者把這解讀為「集合層級誤差的效果可與提高 solver 階數相比」：Euler+ENCORE 在 4 NFE 贏過所有高階 solver。

### 4.2 圖像 latent、音訊 latent 與人類盲測

![Table 2–4：圖像 latent（DiT-XL/2 4 NFE 47.16→16.10、6 NFE 11.82→4.70；SD 1.4 6 NFE 18.00→16.18）、音訊 latent（AudioLDM 2 FAD 4 NFE 14.91→11.30、8 NFE 8.86→3.24）、以及 DiT-XL/2 盲測偏好（NFE 4/6/8：97.6%／92.2%／86.7%）。](../../../../asset/2027-01-01-ENCORE/tables2-4_latent_audio_human.png)

DiT-XL/2 在 NFE 6、8 修正後比原 sampler 多跑兩步還低；SD 1.4 修正後 6 NFE 已優於原 10 NFE。SD 1.4 上七個指標（KID、FD-DINOv2、precision、recall、CLIP、HPSv2.1、ImageReward）**每個 NFE 都改善**，這比 FID 更難做到，因為校准空間是 Inception 而 HPSv2／ImageReward 是另外訓練的獎勵模型。

![Fig. 1：DiT-XL/2、ImageNet-256、4 NFE（上）、4 NFE + ENCORE（中）、64 NFE 參考（下）。同 seed 下，鬣蜥的鱗片紋理與雛菊花瓣細節在 ENCORE 後明顯更清晰。](../../../../asset/2027-01-01-ENCORE/fig1_qualitative.png)

### 4.3 消融

![Table 5：Euler、CIFAR-10 與 ImageNet-64 的兩階段消融。S only 40.72、M only 32.59、M2S 27.33、S2M 24.58（CIFAR-10 4 NFE）；單獨 Stage M 永遠優於單獨 Stage S。](../../../../asset/2027-01-01-ENCORE/tab5_ablation.png)

其他關鍵消融：

- **方向必須來自樣本自己的軌跡。** 把 $d_k$ 換成同範數的隨機向量並重新解係數，線性位移假設的相對誤差從 0.31 平均升到 1.12；換成另一樣本的 $d_k$ 更升到 1.57，而且 64 個設定全部變差（Table 9）。
- **Stage S 不只是匹配功率，還會降低 Stage M 的線性化誤差。** 拿掉 Stage S 讓相對誤差從 0.31 升到 0.41（45/64 設定變差）。Stage S 單獨做完後 16 帶功率都在目標的 0.90–1.08 倍，兩階段做完後又偏離到 0.73–4.12，所以功率匹配是「給 Stage M 一個好起點」而非終點性質。
- **閉式解與直接最小化相當。** 不用線性假設、改用 Gauss–Newton 直接最小化質心誤差，64 個設定平均只再降 0.13 FID（30 降、14 持平、20 升）。
- **換特徵空間仍有效。** 在 DINOv2 上解係數、以 Inception 評分，CIFAR-10 4 NFE 為 24.64（Inception 解為 24.58）；音訊在 VGGish、PANNs 上解也都能降 FAD。
- **簡單基線。** 固定外插 $x_N+c\,d_1$ 在 CIFAR-10／ImageNet-64 4 NFE 的 8 個設定中可回收 43–89% 的 FID 降幅，但 S+固定外插只在 1 個設定贏過 ENCORE；unsharp masking 與 PCA 方向沒有任何設定勝出。
- **校準目標可換成真實資料。** 用真實影像的功率譜與 Inception 均值當目標，FFHQ 更好、其餘三組略差，說明「模型自己 64 步」已足夠。
- **係數穩定性。** NFE 4、6 時三個校準 seed 的標準差在 28 個係數中 27 個小於係數本身；NFE 8、10 時 32 個中有 10 個標準差更大，例如 AFHQv2-64 DPM++(2M) 8 NFE 的 $a_1=0.52\pm0.83$。

## 個人評價與意義

**ENCORE 把「少步失真」從幾何問題換成統計問題，這是最大的概念貢獻。** 過去大家盯著 truncation error 與 $x_t$ 的幾何規律（Defang Chen 自己的 ICLR 2024 Best Paper 正是如此），ENCORE 則指出：就算每條軌跡都算得很準，集合終點的兩個矩仍然系統性偏離，而這個偏差只能在「很多樣本」上看到。這和 FID 的定義完全對齊，也解釋了為什麼低頻 OK、高頻幾乎歸零（少步時高頻細節來不及被生成）。

**最優雅的設計是「免費重用」。** $D_i$ 是 solver 每步必算的副產品，以前在高階 solver 內部用完就丟。ENCORE 證實這些差值不是隨機方向：它們是該樣本沿流形前進的方向，所以線性位移假設對它們近似成立（餘弦 ≥ 0.90 於 59/64 設定），換樣本或換隨機向量就立刻失效。這比 PAS 的「每個時間表一組約 10 個參數」更輕——這裡的參數只有 16 個 $\gamma_b$ 加 $K\le N-1$ 個 $a_k$。

**批判面。** 第一，**校準目標是模型自己的 64 步輸出**，不是真實資料，所以它修的是「少步 vs 多步」的差距；如果模型本身（例如蒸餾過）的 64 步也偏，ENCORE 會把偏見一起鎖住。第二，**每個 (模型, solver, NFE, guidance) 要各自校準**，等於每換一個配置就要跑 1,000 次 64 步生成；文字模型在 FLUX／SD3 這類大模型上成本會很重，跨 NFE 遷移只有 24/32 成功、跨 guidance 只有 5/6。第三，**增益的空間部分集中在校準用的特徵空間**：FID 的均值項與協方差項都改善（57/64），但 FD-DINOv2 只改善 46/64、對 64 步樣本的 LPIPS 只有 39/64，表示它不是讓每張圖「更像自己那條軌跡」，而是讓整個集合的統計更像；這在需要單張保真的用途（例如個體一致編輯、樣本可重現）上是缺點。第四，**只修兩個矩**：協方差項雖順帶改善，但 Stage S 只匹配 pooled power 而非完整協方差，高階結構未處理。第五，**沒測 flow matching、VAR／AR、影片與 single-stream 文字模型**；AudioLDM 的 latent 是 log-mel（能量對數），需要改到波形上套 Stage S，換到 rectified flow 的 $x_t=(1-t)x_0+t\epsilon$ 參數化時 $D_i$ 的定義也要重寫。第六，**記憶體**：要保存 $N$ 個 $D_i$，在 1024² 的大模型上不可忽略。第七，**4 NFE 時「固定外插」已能回收 43–89% 的增益**，表示在極少步情境下，真正重要的是「沿最後差值往外推」，ridge 組合主要在 6 NFE 以後才拉開差距。

**意義。** 這是繼 guidance rescaling、covariance-aware sampler 之後，第三個把「擴散取樣的品質缺陷」當成輸出分佈的矩匹配問題來解的頂會工作，而且是最便宜的一個（0 NFE、0 訓練）。它也給了一個可證偽的預測：**凡是集合層級的指標（FID、FAD、VBench 的分布項）都會從「終點矩修正」獲益，而逐樣本指標（LPIPS-to-reference、PSNR）受益較少**——這正好是 Table 13–16 的結果。

## 可以延伸的想法

1. **搬到 VAR：逐尺度的終點矩修正。** VAR 每層尺度 $k$ 預測殘差 $\hat\Delta_k$，累加後才得到潛在 $z$；如果把「第 $k$ 尺度的累加結果」當成 $D_i$，差值 $d_k=\Delta_{k}$ 本身就是相鄰尺度的差異，ENCORE 的結構幾乎可以直接搬過去：Stage S 改成「逐尺度（小波／頻帶）增益」、Stage M 改成在 DINO 空間解 ridge。這能與 repo 的 SSG（scale-space guidance）與 ReVARE（尺度殘差路由）比較：SSG 是逐 step 的溫度調整，ENCORE-VAR 則是生成完之後的一次線性修正，兩者可以疊加檢驗。

2. **flow matching 版本與 $D_i$ 的重定義。** 在 $x_t=(1-t)x_0+t\epsilon$ 下 $D_i=x_{t_i}-t_i v_\theta(x_t,t)$，差值 $D_{i+1}-D_i$ 變成「修正速度在 $x_0$ 空間的累積」。少步 flow 同樣有高頻損失（SiT／FLUX 在 4–8 步時），這是一個只需改參數化的實驗。

3. **把「丟棄的資訊」用到 EBT／TEM 的 Langevin 取樣。** 能量式模型生成是靠 Langevin 下降 $\nabla_xE$，同樣有短鏈高頻不足的問題。EBT 的每一步都評估一次能量，若記錄 $x_{k+1}-x_k$ 就能得到「該樣本能量地形的局部斜率」；把這些差值當基底做質心 ridge，再加上 Metropolis 修正（EBM 天生可以做，score-based 模型不能），理論上能得到比擴散更「正確」的終點分佈。

4. **免 64 步目標的自校準。** 校準成本是 ENCORE 在大模型上最大的阻礙。FDS 用 marginal velocity 的散度當「有多少樣本在互相矛盾」的訊號；可以問：能否用 FDS 的散度或 EBT 的能量直接當目標函數，在少步集內部挑 $K$ 與 $a$，而不必跑一次 64 步？

5. **把 Stage S 從「輸出端頻帶增益」換成「attention 層的頻率調變」。** 現在 $\gamma_b$ 只在終點作用；repo 中 FAM Diffusion（頻率–注意力調變）、Untwisting RoPE（DiT 共享注意力的頻率控制）顯示，頻率增益可以寫成每層的 modulation 或 logit 偏置。把 $\gamma_b$ 變成逐 timestep、逐 block 的 AdaLN scale，就可能用同一個閉式解在軌跡內部修正，而不必等最後一步。

6. **與 guidance 修正結合。** guidance rescaling（WACV 2024）修的是 CFG 過曝、covariance-aware sampler 修的是協方差，ENCORE 修的是均值與功率；三者各修一個矩。是否可以一次 ridge 同時把「質心」與「頻帶協方差」放進目標 $\bar\Phi$（每帶功率當成第二組觀測）？這會是一個 K 維到 2K 維的閉式解擴展。

7. **對 CFG 免除法（如 InL，2612.44509）做終點矩檢驗。** InL 宣稱一個線性層即可替代 CFG，但它無 guidance 的輸出是否仍缺高頻？ENCORE 可以直接當一個零成本的事後檢查器：若 $P^\star_b/P_b$ 的比值在小於 1 的頻帶上與「有 CFG」一致，說明兩種方法都缺同一種能量，那麼合併兩者可能有增益。

## 參考資料

[1] J. Jung, D. Lim, J.-H. Chang, D. Chen, “ENCORE: Training-Free Few-Step Diffusion Sampling with Terminal Moment Correction,” ICLR 2027; arXiv:2612.47778, 2026. https://arxiv.org/abs/2612.47778

[2] Semantic Scholar Graph API, arXiv:2612.47778（citationCount = 0、referenceCount = 55，2027-01-01 查詢）. https://api.semanticscholar.org/graph/v1/paper/arXiv:2612.47778

[3] 官方程式碼：https://github.com/jinwoo0302/ENCORE

[4] D. Chen, Z. Zhou, C. Wang, C. Shen, S. Lyu, “On the Trajectory Regularity of ODE-based Diffusion Sampling,” ICML 2024（ICLR 2024 Best Paper Award）；及 “Geometric regularity in deterministic sampling dynamics of diffusion-based generative models,” J. Stat. Mech., 2025（GITS 時間表最佳化）.

[5] A. Schioppa, T. Salimans, “Covariance-aware sampling for Diffusion Models,” arXiv:2605.13910, 2026. https://arxiv.org/abs/2605.13910

[6] G. Wang, W. Peng, L. Li, W. Chen, Y. Cai, S. Su, “Diffusion Sampling Correction via Approximately 10 Parameters (PAS),” ICML 2025；J. Choi, J. Kang, B. Han, “RX-DPM,” ICLR 2025；H. Zheng et al., “LEAP: Accelerating ODE-based Diffusion Sampling with Optimal Linear Leaps,” ACM MM 2026.

[7] S. Lin, B. Liu, J. Li, X. Yang, “Common Diffusion Noise Schedules and Sample Steps are Flawed（guidance rescaling）,” WACV 2024；H. Davidson, N. Issachar, S. Benaim, “Colored noise diffusion sampling,” NeurIPS 2026.

[8] X. Peng, A. Gao, “Rethinking Refinement: Correcting Generative Bias without Noise Injection (BFR),” arXiv:2601.21182, 2026. https://arxiv.org/abs/2601.21182

[9] B. Li, L. Xu, “Eliminating Classifier-Free Guidance in Diffusion Transformers with One Linear Layer,” arXiv:2612.44509, 2026. https://arxiv.org/abs/2612.44509

[10] L. Glaszner, A. Habring, T. Pock, “EMMA: Energy Matching on Manifolds through Ambient Perturbations,” arXiv:2612.17680, 2026. https://arxiv.org/abs/2612.17680

[11] repo 解析：ChebBooster（arXiv:2608.23429）— papers/2026/2026-09/ChebBooster/AI_Daily_ChebBooster.md

[12] repo 解析：FDS（arXiv:2604.04646）— papers/2026/2026-09/FDS/AI_Daily_FDS.md

[13] repo 解析：SSG（VAR 尺度空間引導）— papers/2026/2026-01/SSG/AI_Daily_SSG.md

[14] repo 解析：ReVARE（AAAI 2027，arXiv:2612.18026）— papers/2026/2026-12/ReVARE/AI_Daily_ReVARE.md

[15] repo 解析：TEM（arXiv:2610.31889）— papers/2026/2026-10/TEM/AI_Daily_TEM.md

[16] repo 解析：FAM Diffusion（頻率與注意力調製）— papers/2026/2026-01/FAM_Diffusion/AI_Daily_FAM_Diffusion.md；Untwisting RoPE — papers/2026/2026-01/Untwisting_RoPE/AI_Daily_Untwisting_RoPE.md
