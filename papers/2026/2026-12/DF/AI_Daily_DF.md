# AI Daily

## 2026-12-05｜Dino Forcing Flow Models（DF）：不要替 DINO 再開一條 ODE——預測它，再用預測反過來條件化自己

> **今日一句話**：近兩年「用預訓練表徵加速生成」的主流做法，是把 DINO 特徵當成第二個模態、和影像一起從噪聲去噪（ReDi、REG、Latent Forcing、SFD），代價是兩條 ODE、一個手工調的噪聲排程，以及一個在 $[0,1]^2$ 的時間方格上做回歸的網路。這篇只改一件事：$\phi$ 是影像的確定性函數，所以它不需要自己的生成軌跡——讓網路在每一步**預測** $\phi(x)$，再把這個預測當成下一步的條件。少了第二條 ODE、少了排程，ImageNet 256² 在 latent 空間 100 個 epoch 就到 FID 1.84（REG 要 800 個 epoch 才到 1.80、RAE-DiT-XL 800 個 epoch 到 1.87），pixel 空間 200 個 epoch 是 5.53（Latent Forcing 7.20）。代價寫在另一欄：它的無條件與有條件差距只有 **0.02 FID**（其他方法 0.38–5.24），precision 0.85、recall 0.69，表示那個自條件其實已經替引導做掉大部分工作——這既是它「不需要 CFG」的解釋，也是它「有 CFG 時只排中段」的原因。

![Fig. 1：左邊是共去噪（co-denoising）：影像與 DINO 特徵各自從獨立噪聲出發，各自跑一條 ODE，網路必須在整個 $[t_I,t_D]\in[0,1]^2$ 的方格上都準確，排程決定「DINO 資訊何時被揭露」。右下是幾何版本：獨立的 $\epsilon_I,\epsilon_D$ 讓訓練樣本散在乘積空間裡，而真正的資料只住在 $\{(x,\phi(x))\}$ 這張圖上。右邊是本文：只留影像的 ODE，$\phi$ 由同一次前向預測，預測在 $t=0$ 時是資料集的平均方向，隨著影像成形才「吸附」到流形上。](../../../../asset/2026-12-05-DF/df_fig1_prior_vs_ours.png)

## 論文基本資料

- **題名**：*Dino Forcing Flow Models: Do not denoise what you can predict*。[1]
- **論文連結**：https://arxiv.org/abs/2610.11751（abs）、https://arxiv.org/pdf/2610.11751v2（PDF，v2 於 2026-12-03 上線，v1 為 2026-10-08）。[1]
- **作者／單位**：Arijit Ghosh、Lucas Degeorge、Paul Couairon、Alexei A. Efros、Vicky Kalogeiton、David Picard。Ghosh 與 Degeorge 共同第一作者（ENPC, IP Paris；École Polytechnique, IP Paris；Degeorge 另屬 AMIAD），Couairon 與 Kalogeiton 在 École Polytechnique（IMAGINE／VISTA 組），Efros 在 UC Berkeley（BAIR），Picard 在 ENPC。Kalogeiton 與 Picard 共同指導。這條線的作者群與 REPA、RAE、JiT 生態高度重疊：Degeorge 前作是 *Balancing Frequencies and Pixels in Flow Matching*，Dufour（CAD、coherence-aware diffusion）在致謝裡被列為主要討論對象。[1] [2] [3]
- **發表狀態**：arXiv 預印本，cs.CV，25 頁；沒有 Comments 欄位、沒有 journal reference、PDF 頁尾只有「Preprint」，專案頁標「arXiv 2026」。截至 2026-12-05 是未經同儕審查的預印本，不能算 CVPR／ICCV／NeurIPS 錄取論文。[1] [2]
- **程式碼與權重**：GitHub `arijit-hub/dino_forcing`（2026-10-05 建立、9 個 commit），含 SiT／JiT 兩套訓練與評估設定（`src/configs`）、生成腳本、ADM 與 JiT 評估工具；權重已上 Hugging Face `arijitghosh/dino_forcing`，另附 JiT 的 Inception 統計檔。這是本庫近期少見「數字、程式、權重三者都在」的預印本。[3]
- **被引用情況**：Semantic Scholar 的 metadata 端點在本次執行中被限流（HTTP 429），但 citations 端點回傳 4 篇後續工作：fwDiT（2612.02632）、*It's Not Too Late to Boost Your Latents*（2611.41864）、Repr-MoE（2611.41781）、Semantic Detour Flow（2611.38522）。四篇都與「用 DINO 語義加速生成」直接相關，其中兩篇（fwDiT、Detour）在概念上與本文正面競爭，下文會逐篇對照。[4] [5] [6] [7]
- **實驗規模**：ImageNet-1K 類別條件生成，latent（sd-vae-ft-ema，patch 2）與 pixel（JiT，patch 16）兩套骨幹，B／L／XL 三個尺寸（130M–686M），256² 與 512² 兩種解析度，加上無條件（class 設為 null）與 DINO 反演兩組介面實驗；50K 樣本算 FID／IS／precision／recall；成本以 PFLOPs 與單張 H100 小時計。[1]

## 為何選它

今天掃到的候選有四篇都落在本庫主軸上，但只有一篇是**機制層的簡化**，其餘三篇是「新管線」或「新外掛」。

**JudgeJEPA**（2612.04116，12-02）把 JEPA 的未來表徵預測接上條件流匹配解碼器，用 $K$ 條軌跡假設渲染出可看的結果，再讓多模態模型判斷物理合理性，最後用 group-relative preference 把判斷回傳成 reward-weighted flow matching 的權重。它把「均勻監督問題」講得很清楚，但本質是訓練管線，而且實驗在 EgoDex／Physion／Maze 這些世界模型任務上，離圖像生成的度量（FID）很遠。[23]

**Semantic Detour Flow**（2611.38522，11-28）和本文是同一塊問題的兩種切法：它主張「高噪聲時像素的後驗均值是模糊的，DINO 特徵的後驗均值卻是一個保留內容的語義原型」，於是讓單一網路在高噪聲段跟隨凍結的 DINOv2、在低噪聲段切回像素，用一個統一的 velocity 損失訓練；ImageNet 256² 在 200 epoch 到 FID 1.43、512² 在 160 epoch 到 1.59，還把 3.3B 模型推到 GenEval 0.88／DPG 87.4。它的分數比本文好，而且有文生圖；但它是「換目標」而不是「換條件」，沒有回答「表徵該不該有自己的軌跡」這個結構性問題。[24]

**fwDiT**（2612.02632，12-01）把 DiT 相鄰取樣步之間「只透過低維樣本空間溝通」當成瓶頸，把上一層的後段特徵用可訓練投影器轉發到下一步的輸入，再用 LoRA 讓凍結模型學會用它；約兩個 epoch 的微調就把 SiT-XL/2 的無引導 FID 從 8.67 壓到 1.74、REPA 從 6.00 壓到 1.36，加上 feature-space CFG 可到 1.30。它和本文共用「把某種表徵回饋進下一步」的骨架，差別在特徵來源（模型自己的內部特徵 vs 外部凍結編碼器）與訓練方式（LoRA 微調 vs 從零訓練）。[25]

**LeVJEPA 的 scaling law**（2612.06223，12-03）問的是端到端 JEPA 預訓練的算力—資料縮放律，對「聯合嵌入預測要多少資料」有價值，但沒有生成端。[26]

選 DF 的理由有三個。第一，它把一個「一直在長胖」的家族（共去噪）壓回一句可檢驗的話：**表徵是影像的函數，所以它不該有自己的擴散軌跡**。這句話可以直接翻譯成數學（第 3 節），也可以直接翻譯成成本（第 10 節），而不是又一個經驗配方。第二，它的消融剛好回答了本庫累積的一個問題：既然 REPA（只對齊、不在推論時使用）、RAE（把表徵當 latent）、ReDi／REG（共去噪）三條路線都能加速，差別到底在哪裡？Table 7 給了一個乾淨的答案——把監督目標從 DINO 換成 MAE、換成像素、換成無監督，FID 從 2.25 退到 7.97、11.93、12.96，說明**內容**比**機制**重要。第三，它的失敗面（引導幾乎沒有增益、recall 偏低）是一個可以直接接到本庫 EBT／能量與 attention modulation 主軸上的缺口，比「又一個 SOTA」更值得寫。

## 背景／相關研究

要理解這篇的位置，得先把四條一直在互相靠攏的路線分開。

第一條是**對齊**（alignment）：REPA 把 DiT 中間層的隱藏狀態用一個可訓練投影器對到 DINOv2 的特徵，用餘弦損失訓練，報告 17.5× 的收斂加速；後續的 iREPA 問「全域資訊還是空間結構重要」，HASTE 主張對齊應該在訓練早期就停、改對齊整層的關係，DDT 把對齊放進解耦的雙分支。這條線的共同限制是：對齊只活在訓練期，取樣時模型仍然是「無引導」的，等於在最需要語義的時候把訊號丟掉。[5] [21] [22]

第二條是**把表徵當 latent**：RAE 用凍結的 DINOv2 編碼器加上一個訓練過的解碼器取代 VAE，直接在表徵空間跑流匹配，RAE-DiT-XL 在 800 epoch 到 FID 1.87、RAE-DiT-DH-XL 到 1.51；DINO-SAE 走同一條路。這條線把語義帶進整個取樣過程，代價是要訓練新的解碼器、改架構，而且解碼器會限制高頻細節。[6]

第三條是**共去噪**（co-denoising）：ReDi 在 latent 空間同時生成影像與特徵（NeurIPS 2025 spotlight）、REG 把它讀成「表徵糾纏」（NeurIPS 2025）、REGLUE 加上全域與局部的語義（ECCV 2026）、CoReDi 讓兩者共同演化（ECCV 2026）、V-Co 系統性地比較不同的融合方式（ECCV 2026）。pixel 端有 Latent Forcing（ICML 2026）與 SFD（CVPR 2026），兩者都發現「先把表徵去噪到低噪聲，再開始去噪影像」收斂最快——這個排程正是本文要拿掉的東西。[7] [8] [9] [10] [11] [12] [13]

第四條是**自條件**（self-conditioning）：Analog Bits 在離散擴散裡把上一輪的預測當成輸入（ICLR 2023），Dufour 等人把「用模型自己的乾淨預測當條件」正式化成 coherence-aware training（CVPR 2024），Jabri 等人則把它用在迭代生成的算力分配上（ICML 2023）。這些工作的自條件都是**未被監督**的（任意編碼都行），DF 的差別是把它釘在一個外部的語義空間上。[14] [15] [16]

骨架方面，latent 版沿著 SiT（interpolant transformer，[36]）與 DiT（[35]），pixel 版沿著 JiT（「讓去噪模型專心去噪」，[17]），加速的對照組是 TREAD（在訓練時路由 token，[18]）；表徵端是 DINOv2（[19]），無條件生成的對照是 RCG（[20]）。本庫 2026-01 的 RAE 報告與 2026-11 的 RevFlow 報告已經分別從「表徵當 latent」與「把編碼器層序當生成軌跡」兩側碰過同一塊地；DF 補上的是第三個角：**表徵既不當 latent、也不當軌跡，而是當每一步的條件**。[local-RAE] [29]

## 核心貢獻

第一個貢獻是**一個可寫下來的診斷**：共去噪把問題從一維時間軸 $[0,1]$ 擴張成二維方格 $[0,1]^2$，因為它必須替一個確定性的量（$\phi(x)$）另外採一組獨立噪聲。既然給定乾淨影像時 $\phi(x)$ 沒有分布可採，這一維自由度在機率上是多出來的；模型花在「把表徵從噪聲裡解出來」的容量，換來的是「讓表徵在取樣時仍然在場」。作者主張這個交換可以用更便宜的方式完成：直接預測。

第二個貢獻是**兩次前向的訓練配方**：Pass-1 用零張量當表徵條件、不做梯度，得到 look-ahead $\hat z^{(\Phi)}$；Pass-2 用 $\hat z^{(\Phi)}$ 當條件，同時輸出 velocity 與精修後的表徵 $\hat z$，後者用餘弦損失對齊凍結的 DINOv2。融合方式是在通道維度拼接（token 數不變），因此不需要改動 SiT／JiT 的架構，也不需要上採樣。

第三個貢獻是**取樣端的 rollout**：把每一步的 $\hat z$ 直接餵給下一步，取代訓練時的零張量。於是條件訊號從「資料集的平均方向」逐步長成「這張圖的語義」，而且**不需要任何與表徵相關的噪聲排程**——這是它與 Latent Forcing／SFD 最本質的差別。

第四個貢獻是**對照實驗把「機制」與「內容」分開**：同一個架構、同樣預算，只改監督目標（無監督／像素／MAE／DINOv2），FID 分別是 12.96／11.93／7.97／2.25。這說明自條件機制本身只值 6 點，真正值錢的是「目標必須是語義緊緻的表徵」。

第五個貢獻是**幾個介面實驗**：DINO 反演（把真實 DINO 特徵餵進去、class 設 null，重建影像，16.86 dB／0.48 SSIM）、無類別條件生成（latent 8.19、pixel 15.19）、以及對自條件注入高斯噪聲的穩健性測試（$\sigma\le0.25$ 時 PSNR 仍在 41 dB 以上，語義探針最多掉 1.8 點）。這三組實驗合起來回答「那個分支到底學到了什麼」。

## 技術方法

### 1. 時間約定與一個資料對

先把符號釘死，因為這篇的「$t$」和一般擴散論文相反。取 $t\in[0,1]$，$t=0$ 是純噪聲、$t=1$ 是資料：

$$x_t = t\,x + (1-t)\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I),\qquad v^\star = \frac{dx_t}{dt}=x-\epsilon.$$

訓練損失是標準的 velocity 回歸 $\mathcal L_{\mathrm{FM}}=\|v_\theta(x_t,t)-(x-\epsilon)\|^2$，取樣則從 $x_0\sim\mathcal N(0,I)$ 用 Euler 或 Heun 往 $t=1$ 積分。論文用 lognormal 抽 $t$（$\mu=0,\sigma=1$），也就是絕大多數樣本落在高 $t$（低噪聲）端；取樣時改用均勻的 50 步。

另一個要記住的物件是**一個資料對**：$(x,\phi(x))$，其中 $\phi$ 是凍結的 DINOv2-B，輸出 16×16 個 patch token、每個 768 維。這對資料的關鍵性質是 $\phi$ 確定性——給定 $x$，$\phi(x)$ 沒有分布。

### 2. 共去噪在 $[0,1]^2$ 上學什麼

共去噪對兩個模態各採一組噪聲、各給一個時間：

$$x_{t_I}=t_I x+(1-t_I)\epsilon_I,\qquad z_{t_D}=t_D\,\phi(x)+(1-t_D)\epsilon_D,$$

網路要擬合 $v_z(x_{t_I},z_{t_D},t_I,t_D)$，目標是 $\phi(x)-\epsilon_D$。把 $\epsilon_D$ 的條件期望代進去（它與其他一切都獨立，所以 $\mathbb E[\epsilon_D\mid\cdot]=(z_{t_D}-t_D\,\mathbb E[\phi(x)\mid\cdot])/(1-t_D)$），最優解是

$$v_z^\star=\frac{\mathbb E\big[\phi(x)\mid x_{t_I},z_{t_D}\big]-z_{t_D}}{1-t_D}.$$

這個式子說明兩件事。第一，$v_z^\star$ 是**表徵的 score**：它把「被噪聲汙染的特徵」往「乾淨特徵的條件平均」推，形狀和像素端的 Tweedie 公式一樣，只是座標換成特徵。第二，最優解對 $t_D$ 的依賴不是多餘的——當 $t_D$ 很小時 $z_{t_D}$ 幾乎是純噪聲，模型必須學會忽略它；當 $t_D$ 大時必須信任它。**排程就是在替這個依賴關係排課**：Latent Forcing 與 SFD 都發現「先讓表徵跑到低噪聲、再開始影像」，就是這個式子的一種人工答案。

從支撐集的角度看更清楚。無噪聲時，$(x,\phi(x))$ 只住在 $\mathbb R^{d_I}\times\mathbb R^{d_D}$ 裡的一張 $d_I$ 維圖上；一旦對 $\phi$ 加噪，支撐集就被膨脹成一條繞著這張圖、半徑約 $(1-t_D)\|\epsilon_D\|$ 的「管子」。共去噪的網路必須學會把點從管子裡投影回圖上，這正是它有效的原因，也正是它貴的原因：容量有一部分花在「重建一個本來就已知的量」。[7] [10] [11]

### 3. 為什麼「多一個自由度」是假的

DF 的論證只有一行：因為 $\phi$ 是確定性的，

$$p\big(\phi(x)\mid x\big)=\delta\big(\phi(x)-\phi_{\text{enc}}(x)\big),$$

所以「給定乾淨影像時表徵的分布」是退化的，不需要生成；唯一的隨機性來自 $x_t$。於是表徵的最佳估計就是條件期望

$$\hat z^\star(x_t,t)=\mathbb E\big[\phi(x)\mid x_t\big],$$

它只依賴 $x_t$ 與 $t$，**沒有自己的噪聲等級**，一次前向就夠，也不需要排程。時間域從 $[0,1]^2$ 塌回 $[0,1]$。

這裡值得停一下：這個論證在機率上是對的，但它偷換了一個東西——「表徵不需要被生成」不等於「表徵不需要被表示成一個可微的軌跡」。共去噪之所以在取樣時還有語義，是因為它把表徵**維持在一個連續的噪聲刻度上**，讓每一步都能讀到「比目前影像更乾淨一點」的語義。DF 改用「預測」來維持同一件事，這在 $t$ 接近 1 時等價，但在 $t$ 接近 0 時不等價：那時 $\mathbb E[\phi(x)\mid x_t]$ 幾乎與 $x_t$ 無關，預測只能給出資料集的平均語義。這一點會在 Fig. 5 裡看到（$t=0$ 那格是一片均勻的紫色），也會在下面第 6 節變成一個可量的量。

### 4. Pass-1／Pass-2 是一次 Jacobi 迭代

把網路寫成兩個輸出 $(f_\theta,g_\theta)$：$f$ 是表徵預測、$g$ 是 velocity。DF 的訓練是

$$\hat z^{(1)}=f_\theta(x_t,\mathbf 0,t)\quad(\text{Pass-1，無梯度}),\qquad \big(\hat z,v\big)=\big(f_\theta(x_t,\hat z^{(1)},t),\;g_\theta(x_t,\hat z^{(1)},t)\big)\quad(\text{Pass-2}).$$

如果定義固定點 $\hat z^\star=f_\theta(x_t,\hat z^\star,t)$，那麼 Pass-2 的 $\hat z$ 就是從 $\mathbf 0$ 出發、**只做一步的 Jacobi 迭代**；Pass-1 則是「第 0 步」。換句話說，DF 是一個被截斷的深平衡模型（deep equilibrium）：它沒有解到收斂，只解一步，然後把剩下的迭代搬到時間軸上——取樣時

$$\hat z_k=f_\theta\big(x_{t_k},\hat z_{k-1},t_k\big),\qquad v_k=g_\theta\big(x_{t_k},\hat z_k\big),\qquad x_{t_{k+1}}=x_{t_k}+\Delta t\,v_k.$$

這個讀法立刻指出兩個論文沒有處理的地方。第一，**訓練與推論迭代的不是同一個東西**：訓練在同一個 $x_t$ 上迭代兩步，推論則是「每個時間步迭代一步、但 $x$ 一直在動」。第二，兩者之間的分布落差是典型的 exposure bias——訓練時條件來自「同一個 $x_t$ 的 look-ahead」，推論時條件來自「上一個（較噪聲的）$x$ 的預測」。作者用三個超參數去補這個落差：10% 的樣本只訓練 Pass-1（模擬第一步的零條件）、5% 的樣本直接把**真實**的 $\phi(x)$ 當條件（模擬後段的理想條件）、以及 10% 的 null class。這是排程式採樣（scheduled sampling）的靜態版本，但沒有對應的消融——附錄只掃了「Pass-1 單獨訓練的機率 $p$」（0.1 最好，2.64；0.2 是 2.73；0.5 崩到 5.74），沒有掃「用上一步預測當條件」的訓練比例。

![Fig. 3：兩段式訓練。Pass-1 把零張量當表徵條件，輸出 look-ahead $\hat z^{(\Phi)}$（不做梯度，圖中標 stop-gradient）；Pass-2 用同一個噪聲影像 $x_t$、但改以 $\hat z^{(\Phi)}$ 當條件，同時輸出 velocity（$\mathcal L_{\mathrm{FM}}$）與精修表徵（$\mathcal L_{\mathrm{Align}}$）。融合是在通道維度拼接，token 數與純影像模型相同。](../../../../asset/2026-12-05-DF/df_fig3_two_pass_training.png)

成本上，Pass-1 是一次額外的前向（約等於一個訓練步的 $1/3$），所以每一步的算力是 $4/3$ 倍；換來的是 100 個 epoch 就收斂（見第 10 節）。

### 5. 餘弦損失的最佳解：條件平均方向與角集中度

對齊損失是餘弦相似度：

$$\mathcal L_{\mathrm{Align}}=-\left\langle \frac{\hat z}{\|\hat z\|},\frac{\phi(x)}{\|\phi(x)\|}\right\rangle=-\big\langle \hat u,\tilde\phi(x)\big\rangle,\qquad \hat u=\frac{\hat z}{\|\hat z\|},\ \tilde\phi=\frac{\phi}{\|\phi\|}.$$

對 $\hat u$ 而言這是線性的，所以逐點最佳解是

$$\hat u^\star(x_t,t)=\frac{\mathbb E[\tilde\phi(x)\mid x_t]}{\big\|\mathbb E[\tilde\phi(x)\mid x_t]\big\|},\qquad \text{殘值}=1-R_t,\quad R_t:=\big\|\mathbb E[\tilde\phi(x)\mid x_t]\big\|.$$

$R_t\in[0,1]$ 是方向上的**合成長度**（resultant length）：$R_t=1$ 表示給定 $x_t$ 後所有可能影像的 DINO 方向完全一致，$R_t=0$ 表示方向互相抵銷。於是有三個直接推論。

第一，模型學到的是「條件平均的**方向**」，不是條件平均本身；大小（範數）沒有被約束。這不是小事：$\partial\mathcal L_{\mathrm{Align}}/\partial\hat z\propto -(\tilde\phi-\langle\hat u,\tilde\phi\rangle\hat u)$ 與 $\hat z$ 正交，所以**範數是一個規範自由度**，只由初始化與優化器的漂移決定。條件是以通道拼接進網路的，尺度差異會被線性層吸收一部分，但「條件相對影像 token 的相對大小」其實沒有被控制——這和能量模型裡「能量可以整體平移」的規範自由度是同一個結構（本庫 2026-12 的 CEqM 報告討論過 $E$ 與增益 $m$ 的 $(h\circ E,\,m/h'(E))$ 規範）。[28]

第二，$R_t$ 是「這個監督目標好不好」的可量測代理。DINO 特徵在同一類別內方向高度一致（語義緊緻），$R_t$ 高，殘值小；像素與 MAE 特徵帶有大量紋理與遮罩細節，同一個 $x_t$ 下的樣本方向散得很開，$R_t$ 低，殘值大，梯度就變成噪聲。這正好對上 Table 7 的排序（DINO 2.25、MAE 7.97、像素 11.93、無監督 12.96），而且給出一個**可以事先算出來的選目標準則**：在 ImageNet 上對每個候選編碼器估 $\int_0^1 R_t\,dt$，它應該與最終 FID 呈單調關係。

第三，$R_t$ 隨 $t$ 的形狀解釋了 Fig. 5。$t\to0$ 時後驗幾乎與 $x_t$ 無關，$R_t\to$ 常數（等於類別平均方向的長度），所以第一格的 DINO 特徵是一片均勻色；$t\approx0.4$ 時企鵝的輪廓已經在特徵圖裡成形，而像素還是一團糊——**語義比像素早成形**，這是整個方法的視覺重點，也是它為什麼能省掉「表徵的去噪排程」。

![Fig. 5：同一條取樣軌跡上的影像（上）與預測 DINO 特徵的 PCA（下）。$t=0$ 時特徵是一片均勻的紫（條件平均方向）；$t=0.2$ 已經能看到兩隻企鵝的塊狀分割；$t=0.4$ 時語義佈局已定，而像素仍然模糊；$t\ge0.6$ 之後特徵幾乎不再變，影像才開始補細節。這個「先語義、後像素」的順序是自條件帶來的，而不是排程安排的。](../../../../asset/2026-12-05-DF/df_fig5_dino_pca_evolution.png)

### 6. 預測器的 Jacobian：為什麼晚步的擾動不會累積

把 $\hat z_t=\mathbb E[\phi(x)\mid x_t]$ 對 $x_t$ 微分，用 $p(x\mid x_t)$ 的梯度 $\nabla_{x_t}\log p(x\mid x_t)=(tx-x_t)/(1-t)^2$，可以得到一個精確的恆等式：

$$\nabla_{x_t}\hat z_t=\frac{t}{(1-t)^2}\,\operatorname{Cov}\big(\phi(x),\,x\mid x_t\big)\;+\;\hat z_t\,\nabla_{x_t}\log p_t(x_t).$$

第一項是「內容」：它量的是「在這個噪聲等級下，特徵與影像還剩多少相關」。$t\to1$ 時後驗收縮到一個點，$\operatorname{Cov}\to0$，而分母 $(1-t)^2$ 也趨近 0，兩者的比值由後驗的集中速率決定，不會爆炸（若 $\phi$ 在資料附近 Lipschitz，則 $\operatorname{Cov}=O((1-t)^2)$）；$t\to0$ 時後驗幾乎與 $x_t$ 無關，$\operatorname{Cov}\to0$ 而分母趨近 1，整個 Jacobian 趨近 0。第二項是「平均方向乘上 score」，也就是把整片特徵往某個方向平移。

這個結構直接對應 Fig. 8 的量測：在**晚步**（$K=20,35$）注入噪聲，影像幾乎不變，因為那裡的 $\hat z$ 已經飽和、Jacobian 很小；在**中段**（$K=10$）注入噪聲影響最大（$\sigma=2.0$ 時 PSNR 掉到 26.8 dB），因為那裡的 Jacobian 最大；在**極早步**注入噪聲反而會被後續重預測修正，因為每一步都重新從影像讀一次語義——錯誤不會被累加進條件，而是被下一輪的預測覆蓋。

![Fig. 8：在 50 步中的第 $K$ 步對自條件注入標準差 $\sigma$ 的高斯噪聲。左：與參考影像的 PSNR（越深越大）。右：最終預測 DINO 特徵經線性探針的 top-1 準確率（真實特徵的探針是 89.1%）。晚步幾乎不動、中段最敏感、極早步會被後續重預測拉回；語義內容在所有設定下最多只掉 1.8 點。](../../../../asset/2026-12-05-DF/df_fig8_selfcondition_perturbation.png)

用控制語言寫，這個迴路的誤差傳播是

$$e_{k+1}\le \kappa\,\Delta t\,\big\|g_\theta\big\|_{\mathrm{Lip}}\,\big(1+\|f_\theta\|_{\mathrm{Lip}}\big)\,e_k,$$

只要右邊的乘積小於 1 就是收縮；Fig. 8 量到的其實就是這個乘積的經驗版本。論文沒有給出這個條件，也沒有量 $f_\theta$ 的 Lipschitz 常數——這是它可以被補上的一塊。

### 7. 取樣迴路

![Fig. 4：取樣。第 1 步的條件是零張量、輸入是純噪聲；模型同時輸出 ODE 步與 $\hat z$，$\hat z$ 成為第 2 步的條件；第 50 步時條件已經是這張圖的語義（火烈鳥的粉紅與藍色塊），而影像才剛被解出來。每個取樣步仍然只有一次前向。](../../../../asset/2026-12-05-DF/df_fig4_sampling_rollout.png)

兩個實作細節值得記下。第一，$\hat z$ 不是「去噪後的特徵圖」，而是「最終影像的 DINO 特徵的預測」，所以它與 $x_t$ 的噪聲等級無關——這正是「不需要排程」的來源。第二，每個取樣步只有一次前向（$f$ 與 $g$ 共用），所以推論成本與純影像模型相同；變貴的只有訓練（多一次無梯度前向）。

### 8. 與 score／能量的橋接

這一節是我自己的讀法，論文沒有寫。用 Tweedie 公式把像素後驗均值寫成 score：

$$\mathbb E[x\mid x_t]=\frac{x_t+(1-t)^2\nabla_{x_t}\log p_t(x_t)}{t},$$

再把表徵後驗均值寫成一個「傾斜分布」的對數分配函數的梯度。令 $p_\lambda(x)\propto p(x)\,e^{\langle\lambda,\phi(x)\rangle}$，則

$$\nabla_\lambda\log Z_\lambda(x_t)=\mathbb E_{\lambda}\big[\phi(x)\mid x_t\big],$$

其中 $\mathbb E_\lambda$ 是傾斜後驗。$\lambda=0$ 時右邊就是 DF 的 $\hat z_t$。也就是說，**DF 給網路的不只是一個標量能量，而是一個「平滑後對數分配函數對傾斜參數的梯度」**——一個多維的粗粒化讀數。對本庫的 EBT／TEM 主軸，這是一個可以直接搬的介面：TEM 的多層能量頭讀的是「這個樣本有多不可能」（標量），DF 的 $\hat z$ 頭讀的是「這個樣本在語義空間的哪一側」（向量），兩者可以同時存在，而且 $\hat z$ 的 Jacobian 就是能量的 Hessian 的一個低秩投影。[27]

### 9. 引導為什麼幾乎沒有增益：資訊預算與分支耦合

把 Table 2 的兩欄相減，得到「引導彈性」$\Delta=\mathrm{FID}_{\text{無引導}}-\mathrm{FID}_{\text{有引導}}$：

- DF：$1.84\to1.82$，$\Delta=0.02$
- RAE-DiT-DH-XL：$1.51\to1.13$，$\Delta=0.38$
- REG：$1.80\to1.36$，$\Delta=0.44$
- RAE-DiT-XL：$1.87\to1.41$，$\Delta=0.46$
- SFD+LDiT/1：$2.54\to1.06$，$\Delta=1.48$
- CoReDi：$3.30\to1.58$，$\Delta=1.72$
- REED：$4.70\to1.80$，$\Delta=2.90$
- DDT：$6.27\to1.26$，$\Delta=5.01$
- iREPA：$7.13\to1.89$，$\Delta=5.24$

DF 的彈性比第二小的還小 20 倍。附錄 C 給了一個實驗：用 100K 個真實 DINO 特徵訓練線性探針（在 5K 保留集上 89.1%），再用模型生成 2,000 個特徵（每類 2 個），無引導生成的特徵分類準確率也是 89.1%，有引導的則是 96%。作者的解釋是「DINO 自條件太強，已經含有大部分類別資訊，所以 CFG 沒什麼可加」。

我認為這個解釋只講了一半，另一半在實作裡。CFG 是 $v_w=v_\varnothing+w(v_c-v_\varnothing)$，兩條分支共用同一個 $x_t$；但演算法 2 沒有說兩條分支是否各自 rollout 自己的 $\hat z$。如果**無條件分支沿用了有條件分支的 $\hat z$**，那它其實已經透過自條件吃到了類別資訊，差值 $v_c-v_\varnothing$ 會被系統性壓小——這與「96% 探針」的現象完全一致，也意味著「引導沒用」可能不是方法的本質限制，而是分支耦合的產物。這個假設有一個乾淨的檢驗：讓每個分支各自維護 $\hat z$（或直接對 $\hat z$ 也做 CFG：$\hat z_w=\hat z_\varnothing+w(\hat z_c-\hat z_\varnothing)$），看 $\Delta$ 是否回到 0.3–0.5 的量級。如果回不去，才是真的「資訊預算已經花完」。

不管是哪一種解釋，有一個結論是站得住的：**DF 的無引導優勢有一部分是隱式引導**。證據是 precision 0.85（Table 2 最高，其他方法 ≤0.83）、recall 0.69，以及 512² 上 precision 不變（0.65）而 recall 從 REPA 的 0.73 掉到 0.63。也就是說，那個自條件在把樣本往類別中心收，代價是多樣性。這讓「無引導 FID 比較」變得不完全公平：DF 的 1.84 應該與別人的**有引導**數字放在一起看，而在那一欄它只排中段。

### 10. 成本帳

每個訓練步是「兩次前向 + 一次反向」$\approx 4/3$ 個標準步；樣本效率是 100 個 epoch，對照的 REG／REGLUE 是 200 個 epoch（1M 步、batch 256、ImageNet 1.28M 張，也就是每 epoch 5,000 步）。所以相對算力是

$$\frac{4}{3}\times\frac{100}{200}=\frac{2}{3}\approx0.667,$$

與實測的 $126{,}678/197{,}493=0.641$ 相符（差距來自 DINO 特徵抽取的計入方式）；牆鐘時間 $146.1/228.9=0.638$。論文寫的「36% 較少」是對 200-epoch 的 REG（FID 2.70）說的，這是**保守**的口徑：如果拿 800-epoch 的 REG（FID 1.80）當分母，同樣的線性外推會是 $4/3\times1/8=1/6$，也就是約 6 倍的算力節省。讀者要分清楚「8× 較少 epoch」與「1.6× 較少算力」是兩個不同的宣稱。

## 實驗結果

### 主表：latent 空間

![Table 2：ImageNet 256² 的 latent 空間比較。灰底是超過 200 epoch 的方法（不列入同預算比較）。DF 在無引導欄以 1.84（100 epoch）拿下最佳 FID 與最高 IS／precision，但有引導欄只有 1.82，輸給 SFD 的 1.06、RAE 的 1.13、DDT 的 1.26、REG 的 1.36。](../../../../asset/2026-12-05-DF/df_table2_latent_sota.png)

三個尺寸同步改善：SiT-B/2 從 33.00 到 3.66、SiT-L/2 從 18.80 到 2.25、SiT-XL/2 從 17.20 到 1.93（都在 80 epoch、400K 步）；XL 多跑 20 個 epoch 到 1.84（IS 259.2、P 0.85、R 0.69）。作者特別指出 DF-B（138M）在同樣預算下打贏 SiT-XL 的基線（17.20），這說明增益不是規模帶來的。512² 上 80 epoch 是 FID 3.11、IS 274.5（SiT-XL 20.45、REPA 11.05），但 recall 從 0.73 掉到 0.63。

有引導的那一欄用 AutoGuidance（以 150K 步的 L 模型當弱模型），因為作者說 CFG 在 latent 空間「難以實作」（附錄 C 的分析）。這裡有兩個不對稱要記住：別人的有引導數字多半是 CFG，DF 的是 AutoGuidance；而 DF 的無引導數字已經帶著隱式引導。

### 收斂曲線

![Fig. 2（右）：FID-50K 對訓練 epoch（無引導，對數座標）。DF 在 20 個 epoch 時已經到 3.9，而 REG／ReDi／REPA 還在 8–22；DF 在 100 個 epoch 的 1.84，REG 要到 800 個 epoch 才到 1.80。](../../../../asset/2026-12-05-DF/df_fig2_convergence.png)

這張圖是本文最有力的單一證據：整條曲線不是「終點更低」，而是「起點更低」。在 20 個 epoch 時，DF 的 3.9 已經是 SiT-XL 收斂值（8.3）的一半以下。

### 監督目標消融

![Table 7：同一個架構、同樣 80 個 epoch，只改表徵分支的監督目標。無監督 12.96、像素 11.93、MAE 7.97、DINOv2 2.25（基線 SiT-L 18.80）。](../../../../asset/2026-12-05-DF/df_table7_target_ablation.png)

這張表是全文最有資訊量的一張。自條件機制本身值 6 點（18.80→12.96），像素目標幾乎沒再多（11.93），MAE 再多 4 點（7.97），DINO 再多 5.7 點（2.25）。用第 5 節的語言：這四個目標的 $R_t$ 依序上升，殘值依序下降，而 FID 幾乎是殘值的單調函數。這也解釋了為什麼「REPA 用 DINO 有效、用 CLIP 效果差」這類經驗在本庫其他報告裡反覆出現——語義越緊緻，條件平均的方向就越有資訊。

### 表徵讀取位置與 Pass-1 機率

![Fig. 7：SiT-L 上的兩個架構超參數。左：把表徵分支接在第幾個 transformer block 之後；右：只用 Pass 1（無自條件）訓練的機率（圖例標為 drop rate）。兩者都在 250K 步比較。](../../../../asset/2026-12-05-DF/df_fig7_layer_droprate_ablation.png)

表徵分支接得越深越好：接在第 23 個 block（zero-indexed，即最後一層）時，250K 步是 2.64，接在第 7 個 block 時是 5.09，中間的第 8、9、12、15、18 層單調地落在這兩個數之間。作者給的理由是「表徵分支需要只有深層才有的抽象特徵」，這與第 6 節的 Jacobian 分析一致：深層的隱狀態已經聚合了全局語義，從它讀出來的 $\hat z$ 才會是「條件平均」而不是「局部紋理」。

右邊那張圖容易被圖例誤讀：它標的是 "drop rate"，但正文說的是「只用 Pass 1 訓練的機率 $p$」。$p=0.1$ 最好（2.64），$p=0.2$ 是 2.73，$p=0.5$ 退化到 5.74。這個結果比看起來重要：Pass 1 在取樣時是第一步，必須在「還沒有任何真實條件」的情況下把軌跡擺對方向，所以值得被單獨強化；但若有一半的訓練都只有 Pass 1，模型就失去了「用自己預測的 $\hat z$ 修正自己」的練習，2.64→5.74 的落差就是這個練習的價值。

### 解析度與無條件生成

512² 的 FID 3.11 是無引導、80 epoch 的數字，比 REPA（11.05）與 SiT-XL（20.45）低一個量級，但 recall 掉到 0.63（precision 0.65 不變），與「自條件像引導」的解讀一致。

把類別設成 null、只留自條件，latent 是 8.19（Table 6）／9.14（正文，兩個數字不一致，見批判），對照 SiT-L 的 49.51；pixel 是 15.19，對照 JiT-L 的 53.97 與 Latent Forcing 的 20.44。這是全文最能支持「預測勝過去噪」的一組數字：當所有條件都來自表徵分支時，預測比「按固定排程去噪」好 5 點。

### 少量步數

| 取樣步數 | 10 | 15 | 20 | 25 | 50 |
|---|---|---|---|---|---|
| SiT-L/2 | 32.64 | 25.94 | 23.30 | 22.08 | 20.02 |
| REPA | 24.05 | 17.45 | 15.03 | 13.75 | 11.81 |
| DF | 21.70 | 10.13 | 6.08 | 4.32 | 2.25 |

DF 在每個步數都最好，但優勢在 10 步時只剩 2.3（相對 REPA），要到 15 步才拉開。換句話說，**自條件需要時間才能長出語義**：步數太少時 rollout 沒有幾輪，$\hat z$ 還停在平均方向。這對「少步蒸餾」是一個警訊：如果要把它接到 4 步或 1 步的模型上，可能需要把「多輪 look-ahead」壓成一次前向（例如把 $k$ 步的 $\hat z$ 迭代內化進網路），而不是直接套用。

### 成本

500K 步、126,678 PFLOPs、146.1 張 H100 小時（FID 1.84），對照 REG 197,493／228.9（2.70）與 REGLUE 198,812／233.6（2.50）。如第 10 節所述，這是對 200-epoch 基線的保守比較。

### 穩健性與反演

Fig. 8 的數字是：$\sigma\le0.25$ 時 PSNR 在 41 dB 以上（等於幾乎沒改）；最差是 $K=10,\sigma=2.0$ 的 26.8 dB；語義探針在所有設定下最多掉 1.8 點（87.3% 對 89.1%）。這組實驗的價值不在數字，而在它證明了迴路是「自校正」的：每一步都重新從影像讀語義，所以錯誤不會像 autoregressive 的曝光偏差那樣累積。

反演的數字很低：DF-SiT-XL 16.86 dB／0.48 SSIM，DF-JiT-XL 14.33 dB／0.44。這說明那個通道是**語義通道**而不是像素通道——重建得出輪廓與佈局，但重建不出紋理。這既是限制，也是一個介面：任何在 DINO 特徵空間裡做的編輯（插值、方向修正、跨圖交換）都可以直接餵進去解碼，而 16.86 dB 就是這條路徑的保真度上限。

## 批判性限制

**一、無引導比較不公平。** 如第 9 節，DF 的無引導 FID 已經帶著隱式引導（precision 0.85、recall 0.69），而基線的無引導是真的無引導。把 1.84 與 SFD 的 1.06、RAE 的 1.13、DDT 的 1.26 放在同一個「有引導」欄裡，DF 只排中段。論文用「無引導」當主標題是合理的（那是方法的賣點），但讀者不該把它當成「全面超越」。

**二、1.84 與 1.80／1.87 的差距在噪音內。** 沒有 seed、沒有信賴區間、沒有 FID 的 bootstrap 變異數。本庫過去幾篇報告都指出，ImageNet 256² 上 50K 樣本的 FID 在同樣設定下的 run-to-run 差異常是 0.03–0.1，所以「8× 更少 epoch」是站得住的（差距是數量級），但「比 REG 的 1.80 更好」不是。

**三、步數與 epoch 的口徑需要讀者自己換算。** DF 的 batch 是 256（每 epoch 5,000 步），基線的 batch 是 256–1024 不等。以 epoch 當橫軸是公平的（等於看過的樣本數），但「8× 較少 epoch」很容易被讀成「8× 較少算力」；實際是 1.6×（對 200-epoch 基線）或 6×（對 800-epoch 基線）。論文自己在 Table 8／9 用了保守口徑，但摘要沒有說清楚。

**四、CFG 的失敗可能不是本質限制。** 如第 9 節，兩條分支是否共用 $\hat z$ 沒有寫清楚；如果是共用的，96% 探針與 0.02 彈性都可以被解釋成實作耦合，而不是「資訊已花完」。這是一個會改變結論的問題，而論文只用「條件太強」帶過。

**五、訓練／推論的分布落差沒有被直接消融。** 10% 的 Pass-1-only 與 5% 的真實條件是兩個手調的比例，附錄只掃了 $p$；沒有實驗比較「用上一步預測當條件」的比例，也沒有做 unrolled training（把取樣迴路展開幾步一起反傳）。以它的固定點結構來說，後者是最自然的下一步，而且成本不高（展開 2–4 步）。

**六、$R_t$ 的解釋是我補的，論文沒有量。** Table 7 的排序與 $R_t$ 的關係是事後解釋；要成立，需要在每個噪聲等級上估 $\|\mathbb E[\tilde\phi|x_t]\|$。這是可驗證的，但目前不是證據。

**七、解析度的實作細節缺失。** 論文說「表徵 token 數與影像 token 數相同」，latent 32×32、patch 2 給 16×16=256 個 token；DINOv2 的 patch 是 14，256 解析度下是 18×18=324 個，512 解析度下是 36×36=1,296 個。兩者都對不上，合理推測是把輸入縮到 224（16×16）與 448（32×32），但論文沒有寫，也沒有說是否對位置做插值。這是一個影響復現的細節。

**八、沒有文生圖。** 全部實驗都是 ImageNet 類別條件，條件是一個離散標籤；文生圖要處理可變長度的文字、無分類的 CFG、以及不同的 $R_t$ 結構。Semantic Detour Flow 已經在 3.3B 的文生圖上報了 GenEval 0.88，DF 沒有任何對應數字，所以「這個方法能推廣到 T2I」目前只是推測。

**九、Table 6 的數字與正文不一致。** Table 6 寫 DF 在 latent 的無條件 FID 是 8.19，正文 5.4 節寫 9.14。兩者差 0.95，遠超噪音；需要作者澄清。

**十、只有 DINOv2-B 一個目標編碼器。** 沒有 DINOv3、SigLIP、V-JEPA、CLIP 的比較，也沒有目標層數（只取最後一層）的消融；「表徵內容比機制重要」這個結論只在一種編碼器上被檢驗。

## 個人評價與可驗證的延伸想法

**評價。** 這篇的價值不在分數，而在它把一個正在長胖的家族（共去噪：ReDi → REG → REGLUE → SFD → Latent Forcing → CoReDi → V-Co）用一句話收束：**表徵不需要自己的生成軌跡，因為它是影像的確定性函數**。這句話在機率上是對的，在幾何上也是對的（第 2 節的管子 vs 圖），而且它直接翻譯成兩個可量測的後果：不需要排程、訓練步數減半。它的代價也很清楚：條件只在「影像已經長出語義」之後才有資訊，所以它需要 15 步以上才拉開差距，而且它把多樣性換成了 precision。以「省掉一個模態的 ODE」為目標，這是一個乾淨的勝利；以「全面超越有引導的 SOTA」為目標，它沒有做到，而論文對這一點的說明不夠誠實。

**延伸一：把 look-ahead 的步數當成推論時的算力旋鈕（training-free）。** DF 在訓練時只做一次 Jacobi 迭代，取樣時則是「每個時間步迭代一次」。這留下一個沒被用掉的自由度：在**同一個** $x_t$ 上多迭代幾次，$\hat z^{(j+1)}=f_\theta(x_t,\hat z^{(j)},t)$，再拿去算 $v$。這在推論時是免費的（多幾次前向，不改權重），而且與本庫 2026-11 的 EBR（用 $\|\nabla E\|$ 當停止準則）與 2026-10 的 TEM（多層能量頭）是同一種語言：把「多想幾步」當成推論時算力。可驗證的預測：在 $t\in[0.2,0.6]$ 這一段，$j=2$ 或 $3$ 會比 $j=1$ 好（因為那裡的 Jacobian 最大、固定點最沒收斂）；在 $t>0.8$ 與 $t<0.1$ 則沒有差別（前者已飽和、後者 Jacobian 趨近 0）。如果 $j=3$ 在整段都變好，那就表示它其實是一個「用算力換語義解析度」的通用旋鈕，而不是只在固定點附近有效。

**延伸二：用 $R_t$ 當「目標編碼器」的選型準則。** 第 5 節的 $R_t=\|\mathbb E[\tilde\phi(x)|x_t]\|$ 可以在 ImageNet 上離線估計（用凍結編碼器 + 一組最近鄰樣本近似後驗），不需要訓練生成器。可驗證的預測：對 DINOv2-B／DINOv3-L／SigLIP2／V-JEPA 2 各自算 $\int R_t\,dt$，它應該與「用該編碼器做 DF 的 80-epoch FID」呈單調關係；如果 V-JEPA 的 $R_t$ 在低噪聲段更高（因為它是時序預測目標、對紋理更不敏感），那 DF 應該在 V-JEPA 上更好——這會把「JEPA 當生成條件」從直覺變成一個可排序的問題。

**延伸三：把 CFG 的分支解耦，檢驗「引導失效」是不是實作問題。** 兩個乾淨的實驗：(a) 每個分支各自 rollout 自己的 $\hat z$；(b) 對 $\hat z$ 也做 CFG，$\hat z_w=\hat z_\varnothing+w(\hat z_c-\hat z_\varnothing)$，並觀察 $\Delta$ 是否回到 0.3–0.5。如果 (a) 恢復了引導增益，那「自條件吃掉了引導的預算」這個說法就要下修成「兩個分支共用條件時，無條件分支被汙染」——這對所有「條件本身就是一個生成結果」的方法（例如本庫的 VMG 用兩個去噪器估變異數、RevFlow 用兩階段表徵）都是同一個陷阱。

**延伸四：搬到 VAR 的尺度軸。** DF 的核心是「不要替確定性的量再開一條軌跡」，而 VAR 的每一個尺度 $s$ 的 token 也是最終影像的確定性函數。可驗證的做法：在每個尺度預測「最終影像的 DINO 特徵」$\hat z_s$，把它當成下一個尺度的額外條件（與本庫 NTI 的「next token imagination」互補），比較 FID 與「語義錯誤是否更早被修正」（例如在 $s=4$ 時用探針讀 $\hat z_s$，看它是否已經包含類別）。如果有效，那就表示「表徵不該有軌跡」這個原則與「next-scale 的粗到細」是同構的；如果無效，那就表示 VAR 的逐尺度離散化本身已經提供了語義，自條件是多餘的。

**延伸五：把通道拼接換成 attention modulation（training-free 的推論旋鈕）。** 目前 $\hat z$ 是以通道拼接 + 線性層進入網路的，這讓「條件有多強」被綁在權重裡。可驗證的改法是：在每個 block 的 cross-attention 上加一個由 $\hat z$ 算出的加性偏置或門控，$\ell_{ij}\gets\ell_{ij}+\gamma\,\langle W_q h_i, W_k \hat z_j\rangle$，$\gamma$ 在訓練時學、在推論時可調。這與本庫 2026-11 的 ActivSteer（把 RL 的行為壓成常數向量注入）與 2026-12 的 NVA（改寫 softmax 的計數）是同一條線：把「條件」從輸入層搬到注意力層，就能在不重訓的情況下掃描強度。預測：$\gamma$ 有一個最佳區間，超過就會像 CFG 一樣犧牲 recall。

**延伸六：把它讀成一個免訓練的「一致性分數」。** 取樣到第 $k$ 步時，定義 $r_k=1-\cos\big(\hat z_k,\ \phi(\hat x_0)\big)$，其中 $\hat x_0$ 是當下對乾淨影像的估計。這個量不需要額外網路，而且 Fig. 8 已經證明它對語義擾動敏感、對細節擾動不敏感。可驗證的用途有三個：best-of-$N$ 的選樣（在 $N$ 條軌跡裡挑 $r$ 最小的）、早期停止（$r$ 低於門檻就跳過剩餘步）、以及本庫 EBR 那套「用能量選樣比用梯度選樣好」的圖像版對照。如果 $r$ 與 FID 的 Spearman 相關高於 0.6，它就是一個便宜的自檢指標。

**延伸七：把它接到能量模型的語言。** 第 8 節的恆等式 $\nabla_\lambda\log Z_\lambda(x_t)=\mathbb E_\lambda[\phi(x)|x_t]$ 說明 $\hat z$ 是「傾斜分布的對數分配函數梯度」。可驗證的做法：用 $\hat z$ 定義一個標量能量 $E_t(x_t)=-\log\langle \hat z_t/\|\hat z_t\|,\ \phi(\hat x_0)/\|\phi(\hat x_0)\|\rangle$，然後比較「沿 $-\nabla E_t$ 走」與「沿 $v_\theta$ 走」的軌跡是否一致（cosine 相似度隨 $t$ 的曲線）。如果一致，DF 就是一個「隱式的能量模型」，可以用 EBT 的停止準則（$\|\nabla E\|<\tau$）取代固定的 50 步；如果不一致，那就表示流匹配的速度場與語義梯度是兩個不同的東西，這個差本身就是一個值得研究的物件。

## References

[1]: https://arxiv.org/abs/2610.11751 "Dino Forcing Flow Models: Do not denoise what you can predict"
[2]: https://arijit-hub.github.io/projects/dino_forcing/ "Dino Forcing project page"
[3]: https://github.com/arijit-hub/dino_forcing "Dino Forcing official implementation"
[4]: https://api.semanticscholar.org/graph/v1/paper/arXiv:2610.11751 "Semantic Scholar record for arXiv:2610.11751"
[5]: https://arxiv.org/abs/2410.06940 "Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think"
[6]: https://arxiv.org/abs/2510.11690 "Diffusion Transformers with Representation Autoencoders"
[7]: https://arxiv.org/abs/2504.16064 "Boosting Generative Image Modeling via Joint Image-Feature Synthesis"
[8]: https://arxiv.org/abs/2507.01467 "Representation Entanglement for Generation: Training Diffusion Transformers Is Much Easier Than You Think"
[9]: https://arxiv.org/abs/2512.16636 "REGLUE Your Latents with Global and Local Semantics for Entangled Diffusion"
[10]: https://arxiv.org/abs/2602.11401 "Latent Forcing: Reordering the Diffusion Trajectory for Pixel-Space Image Generation"
[11]: https://arxiv.org/abs/2512.04926 "Semantics Lead the Way: Harmonizing Semantic and Texture Modeling with Asynchronous Latent Diffusion"
[12]: https://arxiv.org/abs/2604.17492 "Coevolving Representations in Joint Image-Feature Diffusion"
[13]: https://arxiv.org/abs/2603.16792 "V-Co: A Closer Look at Visual Representation Alignment via Co-Denoising"
[14]: https://arxiv.org/abs/2208.04202 "Analog Bits: Generating Discrete Data using Diffusion Models with Self-Conditioning"
[15]: https://arxiv.org/abs/2405.20324 "Don't drop your samples! Coherence-aware training benefits Conditional diffusion"
[16]: https://arxiv.org/abs/2212.11972 "Scalable Adaptive Computation for Iterative Generation"
[17]: https://arxiv.org/abs/2511.13720 "Back to Basics: Let Denoising Generative Models Denoise"
[18]: https://arxiv.org/abs/2501.04765 "TREAD: Token Routing for Efficient Architecture-agnostic Diffusion Training"
[19]: https://arxiv.org/abs/2304.07193 "DINOv2: Learning Robust Visual Features without Supervision"
[20]: https://arxiv.org/abs/2312.03701 "Return of Unconditional Generation: A Self-supervised Representation Generation Method"
[21]: https://arxiv.org/abs/2505.16792 "REPA Works Until It Doesn't: Early-Stopped, Holistic Alignment Supercharges Diffusion Training"
[22]: https://arxiv.org/abs/2504.05741 "DDT: Decoupled Diffusion Transformer"
[23]: https://arxiv.org/abs/2612.04116 "JudgeJEPA: Outcome-Aware Latent World Modeling via Group-Relative Feedback"
[24]: https://arxiv.org/abs/2611.38522 "Semantic Detour Flow: Pixel Diffusion that Decides Semantics First"
[25]: https://arxiv.org/abs/2612.02632 "fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding"
[26]: https://arxiv.org/abs/2612.06223 "Scaling Laws for End-to-End LeVJEPA Pretraining"
[27]: https://arxiv.org/abs/2610.31889 "Scaling Transformer Energy-based Models For High Quality Image Synthesis"
[28]: https://arxiv.org/abs/2611.36846 "Give Me a Brake! Bridging Implicit and Explicit Energy Landscapes with Conformal Equilibrium Matching"
[29]: https://arxiv.org/abs/2611.34782 "Generation as Reverse Encoding"
[30]: https://arxiv.org/abs/2611.18668 "UMM-JEPA: Generative Pretraining via Masked Next-Scale Representation Prediction"
[31]: https://arxiv.org/abs/2612.01437 "Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression"
[32]: https://arxiv.org/abs/2611.08977 "Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model"
[33]: https://arxiv.org/abs/2404.02905 "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"
[34]: https://arxiv.org/abs/2610.36793 "Visual Autoregressive Generation with Next Token Imagination"
[35]: https://arxiv.org/abs/2212.09748 "Scalable Diffusion Models with Transformers"
[36]: https://arxiv.org/abs/2401.08740 "SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers"
[37]: https://arxiv.org/abs/2602.02493 "PixelGen: Improving Pixel Diffusion with Perceptual Supervision"
[38]: https://arxiv.org/abs/2611.41864 "It's Not Too Late to Boost Your Latents: Semantic-Aware Decoding for Latent Generative Models"
[39]: https://arxiv.org/abs/2611.41781 "Scaling Mixture-of-Experts Image Generators with Better Representations"
[40]: https://arxiv.org/abs/2611.24778 "Counterfactual World Models: JEPAs That Reason About What If"
[41]: https://arxiv.org/abs/2610.39293 "Unlocking Any-Order Generation in Pretrained Autoregressive Image Models"
[42]: https://arxiv.org/abs/2602.04361 "SparVAR: Exploring Sparsity in Visual AutoRegressive Modeling for Training-Free Acceleration"
[local-RAE]: ../../2026-01/RAE/AI_Daily_RAE.md "本庫 RAE 報告"
