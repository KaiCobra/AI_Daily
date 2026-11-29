# AI Daily: Generation as Reverse Encoding（RevFlow）

## 論文基本資料

- **論文標題**：Generation as Reverse Encoding
- **作者**：Cheng Shi、Sibei Yang、Hanzhong Guo、Yipeng Qin、Pietro Liò、Yizhou Yu（通訊作者：Sibei Yang、Yizhou Yu）
- **研究單位**：香港大學（HKU）、中山大學、Cardiff University、University of Cambridge
- **發表狀態**：arXiv:2611.34782v1，2026-11-25，14 頁、7 圖、5 表；**預印本，未列正式會議或期刊**（CVPR 模板排版）
- **程式碼與權重**：`github.com/ChengShiest/RevFlow`（MIT 授權），權重與 flow statistics 託管於 ModelScope，總量約 25 GB；README 附完整 sampling / training / native-matching 指令
- **關鍵詞**：representation generation、reverse encoding、flow matching、x-prediction、parameter sharing、native distribution matching、few-step generation、DINOv3

## 為什麼今天選這篇

這篇把一個我們已經很熟悉、但一直沒被認真對待的問題問出來：既然 RAE 這條路線已經證明「用凍結語義編碼器當 latent 空間」可以讓擴散模型收斂快十倍，為什麼從表徵回到像素的那一段，還要另外學一條解碼路徑？作者的答案是——不要另外學，直接把編碼器自己的層序倒過來走：先從類別標籤生成深層語義表徵，再用它當條件生成淺層表徵，最後才解碼成像素。

它同時命中你最近幾個主軸的交會點。第一，它把「生成順序」變成可量測的物件：層與層之間的線性 $R^2$ 直接決定哪一層該當生成目標，這跟 VAR [11] 用「尺度」切階段是同一種思路，只是把尺度換成了語義深度。第二，它的核心訓練設計是 x-prediction 與 v-prediction 在共享參數下的差異（1.96 對 4.25 FID），這正好接上你十一月讀過的 v-prediction PCA 那條線。第三，native matching 讓「在表徵空間做分佈匹配」不需要 decode–re-encode，這是一個很乾淨的 training-free 鄰居：訓練一次，推論端只換匹配空間。

## 核心貢獻

論文的主張可以壓成一句話：**凍結編碼器的中間層，應該被當成「依序到達的生成目標」，而不是被壓成單一 latent。** 由此展開四個貢獻。

第一個是概念上的：作者定義「語義編碼路徑」（semantic encoding path），並主張生成就是這條路徑的反向。編碼器把外觀與空間細節先丟掉、語意最後才丟，這是一個**學出來的**資訊移除順序；反向走，就會先解決語意、再補細節。這一點和擴散模型用高斯噪聲「按空間頻率」無差別地破壞資訊形成對比。

第二個是架構上的 HyC-DiT：一個共享的 DiT 主幹同時學兩個階段，第一階段吃全域類別條件、第二階段吃空間對齊的深層表徵，兩者都透過 per-token AdaLN 注入。

第三個是訓練上的：在共享主幹的前提下，必須用 clean-target prediction（x-prediction）而不是 velocity prediction，否則參數共享會讓 FID 從 2.07 掉到 4.25。

第四個是取樣上的 native matching：因為模型生成的就是編碼器表徵，分佈匹配可以直接在該空間做，省掉 decode–re-encode 迴路，於是單階段 RAE 與兩階段 RevFlow 都能被壓到一步。

## 技術方法與公式

### 1. 設定：把 encoder 的層序當成 forward process

凍結語義編碼器 $\mathcal{E}$ 把影像 $\boldsymbol{x}$ 映射成路徑上的表徵 $\boldsymbol{h}^{\ell}=\mathcal{E}^{\ell}(\boldsymbol{x})$，$\ell\in\{0,\dots,L\}$。生成目標有兩個：深層 $\boldsymbol{z}^{L}=\boldsymbol{h}^{L}$，淺層 $\boldsymbol{z}^{M}=P_{\mathrm{target}}(\boldsymbol{h}^{M})$，其中 $P_{\mathrm{target}}$ 把淺層特徵投影到緊湊的目標空間（1024 → 128 通道，維持 $16\times16$ 佈局），和像素解碼器一起以重建目標訓練、之後凍結。

生成流程寫成

$$y\;\longrightarrow\;\boldsymbol{z}^{L}\;\longrightarrow\;\boldsymbol{z}^{M}\;\longrightarrow\;\boldsymbol{x}. \tag{1}$$

兩個階段共用同一種 flow matching 插值（$t=0$ 乾淨、$t=1$ 純噪）：

$$\boldsymbol{z}^{\ell}_{t}=(1-t)\,\boldsymbol{z}^{\ell}+t\,\boldsymbol{\epsilon}^{\ell},\qquad \boldsymbol{\epsilon}^{\ell}\sim\mathcal{N}(\boldsymbol{0},\mathbf{I}). \tag{2}$$

這裡有一個容易被忽略但很值得記住的換算。速度場是 $\boldsymbol{v}=\mathrm{d}\boldsymbol{z}_t/\mathrm{d}t=\boldsymbol{\epsilon}-\boldsymbol{z}$，而 $\boldsymbol{z}_t-\boldsymbol{z}=t(\boldsymbol{\epsilon}-\boldsymbol{z})$，所以 $\boldsymbol{v}=(\boldsymbol{z}_t-\boldsymbol{z})/t$。若網路輸出乾淨目標的估計 $\hat{\boldsymbol{z}}$，則

$$\boldsymbol{v}-\hat{\boldsymbol{v}}=\frac{\hat{\boldsymbol{z}}-\boldsymbol{z}}{t}\quad\Longrightarrow\quad \mathcal{L}_{\mathrm{FM}}^{\ell}=\mathbb{E}\Big\|\frac{\hat{\boldsymbol{z}}^{\ell}-\boldsymbol{z}^{\ell}}{t}\Big\|_2^{2}. \tag{6a}$$

也就是說，Eq.(6) 裡那個 $t^{-1}$ 的權重不是新設計，而是「x-prediction 寫成 velocity matching」之後的等價形式。這一點在後面解釋 $x$-pred 與 $v$-pred 的差異時會用到：兩種參數化描述的是同一個流場，差別只在**優化時的尺度與耦合結構**。

兩階段的聯合損失是

$$\mathcal{L}=w_{c}\,\mathcal{L}_{\mathrm{FM}}^{L}+\mathcal{L}_{\mathrm{FM}}^{M}. \tag{6}$$

### 2. 為什麼不能一步到位：mean guidance 與殘差變異數

這一節是全文的理論骨幹，也是我認為最值得帶走的部分。

把乾淨目標拆成「條件均值 + 零均值殘差」：

$$\boldsymbol{a}=\underbrace{\mathbb{E}[\boldsymbol{a}\mid\boldsymbol{u}]}_{\boldsymbol{\mu}(\boldsymbol{u})}+\boldsymbol{r},\qquad \mathbb{E}[\boldsymbol{r}\mid\boldsymbol{u}]=\boldsymbol{0}.$$

令殘差插值 $\boldsymbol{r}_t=\boldsymbol{a}_t-(1-t)\boldsymbol{\mu}(\boldsymbol{u})=(1-t)\boldsymbol{r}+t\boldsymbol{\epsilon}$，對 $(\boldsymbol{a}_t,\boldsymbol{u})$ 取條件期望，並記 $\boldsymbol{\epsilon}^{*}=\mathbb{E}[\boldsymbol{\epsilon}\mid\boldsymbol{a}_t,\boldsymbol{u}]$：

$$\boldsymbol{r}_t=(1-t)\,\mathbb{E}[\boldsymbol{r}\mid\boldsymbol{a}_t,\boldsymbol{u}]+t\,\boldsymbol{\epsilon}^{*}.$$

再用 score–noise 恆等式 $\boldsymbol{s}_t(\boldsymbol{a}_t\mid\boldsymbol{u})=-\boldsymbol{\epsilon}^{*}/t$，把 $-t\boldsymbol{\epsilon}^{*}=t^{2}\boldsymbol{s}_t$ 代回去，得到最優乾淨目標預測器

$$\boldsymbol{a}^{*}(\boldsymbol{a}_t,t,\boldsymbol{u})=\boldsymbol{\mu}(\boldsymbol{u})+\mathbb{E}[\boldsymbol{r}\mid\boldsymbol{a}_t,\boldsymbol{u}]=\boldsymbol{\mu}(\boldsymbol{u})+\frac{\boldsymbol{r}_t+t^{2}\boldsymbol{s}_t(\boldsymbol{a}_t\mid\boldsymbol{u})}{1-t}. \tag{9}$$

對輸入微分（Bayes 比值法則，兩個 $-\frac{1}{t^{2}}\mathbb{E}[\boldsymbol{r}\mid\cdot]\boldsymbol{r}_t^{\top}$ 項相消），得到**去噪器對輸入的敏感度正比於後驗殘差協方差**：

$$\nabla_{\boldsymbol{a}_t}\boldsymbol{a}^{*}=\frac{1-t}{t^{2}}\operatorname{Cov}(\boldsymbol{r}\mid\boldsymbol{a}_t,\boldsymbol{u}),\qquad \mathbb{E}\big[\operatorname{tr}\nabla_{\boldsymbol{a}_t}\boldsymbol{a}^{*}\big]=\frac{1-t}{t^{2}}V(\boldsymbol{a}\mid\boldsymbol{a}_t,\boldsymbol{u}). \tag{10}$$

這個式子把「為什麼要先深後淺」講成一句可量測的話。若條件 $\boldsymbol{u}$ 只有類別標籤、而目標是淺層特徵 $\boldsymbol{h}^{M}$，則 $\boldsymbol{\mu}(y)$ 幾乎沒有資訊、$V(\boldsymbol{a}\mid y)$ 很寬；在高噪聲端，乾淨模式的殘差互相抵銷（$\mathbb{E}[\boldsymbol{r}\mid\boldsymbol{a}_t,y]\approx\boldsymbol{0}$，細節被平均掉），而在 $t\to0$ 端 $\operatorname{Cov}(\boldsymbol{r}\mid\boldsymbol{a}_t,y)$ 仍是 $\Theta\big(V(\boldsymbol{a}\mid y)\big)$，於是 $\|\nabla_{\boldsymbol{a}_t}\boldsymbol{a}^{*}\|_{\mathrm{op}}\propto\frac{1-t}{t^{2}}V(\boldsymbol{a}\mid y)\to\infty$——模型被迫在 Dirac 邊界上做「硬跳」，學不到平滑的 score 修正。

反過來，若條件換成深層表徵 $\boldsymbol{h}^{L}$，且殘差只是局部擾動 $\sigma_r^{2}\mathbf{I}$，則 $\operatorname{Cov}(\boldsymbol{r}\mid\boldsymbol{a}_t,\boldsymbol{u})=O(t^{2})$，剛好把 $t^{-2}$ 抵掉，得到 $\|\nabla_{\boldsymbol{a}_t}\boldsymbol{a}^{*}\|_{\mathrm{op}}<1$：映射在 $\boldsymbol{\mu}(\boldsymbol{u})$ 附近是平滑的。這正是「反轉路徑」在優化上划算的原因。

用全變異數定律看，這件事有一個更漂亮的寫法。兩階段其實是在精確地分配變異數預算：

$$V(\boldsymbol{a}\mid y)=\underbrace{V\big(\mathbb{E}[\boldsymbol{a}\mid\boldsymbol{z}^{L}]\;\big|\;y\big)}_{\text{Stage 1 負責}}+\underbrace{\mathbb{E}\big[V(\boldsymbol{a}\mid\boldsymbol{z}^{L})\big]}_{\text{Stage 2 負責}} .$$

作者在 DINOv3-L 上把兩項都量了出來：$R^{2}(\boldsymbol{h}^{7}\leftarrow\boldsymbol{h}^{23})=57.4\%$，所以 $V(\boldsymbol{a}\mid\boldsymbol{z}^{L})\le 0.426\,V(\boldsymbol{a})$；而只用類別標籤時 $R^{2}=4.2\%$，即 $V(\boldsymbol{a}\mid y)=0.958\,V(\boldsymbol{a})$。換句話說，**Stage 2 只需要生出不到一半的變異，直接從類別生成則要生出 95.8%**。這也解釋了 Table 4(a) 那個誇張的落差：同一個淺層目標、同一個解碼器，少了深層這一階，FID 從 1.96 崩到 15.94。

![原文 Figure 7](../../../../asset/2026-11-29-revflow/fig7-layer-statistics.png)
*圖 1：原文 Figure 7。DINOv3-L 在 ImageNet 驗證集（50K 張）的層統計，層號從 0 起算。(a) 每個 block 造成、下一層無法解釋的變異比例（$1-R^{2}$），從第一層的 0.6% 長到最後幾層的 15–22%；(b) 淺層 $\boldsymbol{h}^{7}$ 的變異被第 $j$ 層或類別標籤解釋的比例，$R^{2}$ 由 $\boldsymbol{h}^{8}$ 的 96.2% 單調降到 $\boldsymbol{h}^{23}$ 的 57.4%，類別標籤只有 4.2%；(c) 線性探針準確率與類別可解釋變異，$\boldsymbol{h}^{7}$ 為 23.2%／23.6%，$\boldsymbol{h}^{23}$ 為 77.7%／44.4%。[1]*

### 3. 選哪幾層：相似度區塊

ViT 有 24 層，但逐層走過去會讓取樣成本翻倍，還會累積「均值引導漂移」。作者改看層與層之間 CLS 表徵的餘弦相似度矩陣（Fig. 3）：相鄰層形成高相似度的區塊，區塊之間有明顯斷層。所以語義編碼路徑可以用少數幾個「抽象等級」概括，每個區塊取一個代表層。

![原文 Figure 3](../../../../asset/2026-11-29-revflow/fig3-layer-similarity-regimes.png)
*圖 2：原文 Figure 3。凍結編碼器的層間相似度（CLS 表徵、跨影像平均）。相鄰層形成高相似度區塊，區塊交界處有明顯斷層，紅框標出 RevFlow 選定的代表層。[1]*

在他們檢查的幾個編碼器上，結構都由「早段 + 晚段」兩個區塊主導，因此 $K=2$：深層取 $\boldsymbol{h}^{23}$（晚段末端，最後一個 Transformer block、最終 normalization 之前），淺層取 $\boldsymbol{h}^{7}$（早段末端）。這個選擇不是美學問題，而是兩個條件的折衷：

- **(C1) 跨層均值引導要強**：$V(\boldsymbol{a}\mid\boldsymbol{c})$ 要遠小於 $V(\boldsymbol{a}\mid y)$。實測 $R^{2}$ 從 $\boldsymbol{h}^{8}$ 的 96.2% 一路降到 $\boldsymbol{h}^{23}$ 的 57.4%，區塊間距越大、(C1) 越弱。
- **(C2) 深層目標要低變異且以類別組織**：類別解釋 $\boldsymbol{h}^{23}$ 的 18.6% token 變異、卻只解釋 $\boldsymbol{h}^{7}$ 的 4.2%；池化後是 44.4% 對 23.6%，線性探針 77.7% 對 23.2%。所以先預測 $\boldsymbol{c}$ 是在「正規化殘差變異較小」的空間裡工作。

還有一個上界約束值得記住：像素變異 $V(\boldsymbol{x}\mid\boldsymbol{h}^{\ell})$ 隨深度單調增加，且對任何確定性解碼器都有 $\mathbb{E}\|\boldsymbol{x}-D(\boldsymbol{h}^{\ell})\|^{2}\ge V(\boldsymbol{x}\mid\boldsymbol{h}^{\ell})$。所以從深層硬解碼必然要「用學到的先驗補細節」，補出來的東西可能是平均值或模型偏好的紋理——這就是 Fig. 2 裡 RAE 把灰色聖誕帽畫成紅色的機制性解釋。淺層目標正是為了避開這個下界，但淺層會削弱 (C1)，於是形成「重建 vs 生成」的取捨：把淺層目標從 L1 移到 L3、L5，FID 由 4.36 改善到 3.14、2.69，PSNR 卻由 30.19 掉到 28.32、25.48 dB。

![原文 Figure 2](../../../../asset/2026-11-29-revflow/fig2-reconstruction-fewer-steps.png)
*圖 3：原文 Figure 2。左：ImageNet 驗證影像重建，SD-VAE（23.40 dB）、RAE（18.09 dB，415M 解碼器）與 RevFlow（30.25 dB，89M 解碼器）——RAE 把灰帽畫成紅帽，RevFlow 保住顏色。中：RAE 未經匹配的 1 NFE（FID 284.19）與 RevFlow-XL 經 native matching 的 2 NFE（FID 2.85）。右：收斂曲線與「反轉編碼」示意，RAE 只生成編碼器端點，RevFlow 走深層→淺層→像素。[1]*

### 4. HyC-DiT：一個主幹、兩種條件

共享主幹的難點是兩個階段的條件型態完全不同：Stage 1 只有一個全域類別向量，Stage 2 要吃一張與目標空間對齊的 $16\times16$ 特徵圖。若把深層表徵池化成單一向量，就會丟掉它與淺層 token 的位置對應。HyC-DiT 的做法是保留空間結構，並用 per-token AdaLN 注入：

$$\boldsymbol{m}^{L}=T(t)+E_{y}(y)+E_{s}(1),\qquad \boldsymbol{m}^{M}_{i}=P_{\mathrm{cond}}(\boldsymbol{c}^{M}_{i})+T(t+1)+E_{\sigma}(\sigma)+E_{s}(2). \tag{5}$$

其中 $T$ 是時間步嵌入、$E_y$ 類別嵌入、$E_s$ 階段嵌入、$E_\sigma$ 條件噪聲嵌入，$P_{\mathrm{cond}}$ 把深層條件投影到 Transformer 寬度，$i$ 索引空間 token。兩個細節值得注意。第一，$T(t+1)$ 把兩個階段塞進時間嵌入的**不相交區間**，等於用一個連續變數編碼「我現在在哪一階」，比單純的 one-hot 階段嵌入更省參數。第二，每個 DiT block 的 adaLN-Zero 投影把 $\boldsymbol{m}^{L}$ 或 $\boldsymbol{m}^{M}_{i}$ 映射成 shift、scale 與殘差門控 $\alpha$：Stage 1 對所有 token 共享同一組調製，Stage 2 則是**逐 token** 調製，讓每個深層 token 直接控制對應位置的淺層 token。注意力、FFN、AdaLN 的 MLP 全部共享，只有輸入輸出投影與條件映射是分階段的。

還有一個容易被當成小技巧、但我覺得是概念的設計：**條件噪聲**。Stage 2 訓練時吃的是從真實影像抽出的 $\boldsymbol{z}^{L}$，推論時吃的卻是 Stage 1 生成的 $\hat{\boldsymbol{z}}^{L}$，這是典型的 exposure bias。作者把條件也做插值擾動：

$$\tilde{\boldsymbol{z}}^{L}=\sqrt{1-\sigma}\,\boldsymbol{z}^{L}+\sqrt{\sigma}\,\boldsymbol{\epsilon}_{c},\qquad \boldsymbol{\epsilon}_{c}\sim\mathcal{N}(\boldsymbol{0},\mathbf{I}),\quad \sigma\sim\mathrm{Uniform}[\sigma_{\min},\sigma_{\max}], \tag{4}$$

並把 $\sigma$ 透過 $E_\sigma$ 告訴模型。注意這個形式和 Eq.(2) 的 flow 插值是同一個家族：$\sigma=0$ 是乾淨條件，$\sigma=1$ 就退化成純噪（等於無條件）。所以它不只是「加噪正則」，而是把「條件可信度」變成一個連續旋鈕——這一點在後面的延伸想法裡會被我用來做 training-free 的測試時控制。

![原文 Figure 4](../../../../asset/2026-11-29-revflow/fig4-reverse-encoding-hycdit.png)
*圖 4：原文 Figure 4。(a) 反轉編碼：凍結編碼器定義淺層到深層的編碼路徑，RevFlow 反向走——Stage 1 由類別 $y$ 生成深層 $\boldsymbol{z}^{L}$，Stage 2 以 $\boldsymbol{z}^{L}$ 為條件生成淺層 $\boldsymbol{z}^{M}$，最後由凍結解碼器輸出像素；$P_{\mathrm{target}}$ 把淺層特徵映射成 Stage 2 的目標。(b) HyC-DiT：Transformer block 兩階段共享，目標的輸入／輸出投影與條件映射分階段；Stage 1 用全域類別條件，Stage 2 用逐 token 的空間條件，條件透過 AdaLN 調製 shift、scale $(\beta,\gamma)$ 與殘差門控 $\alpha$。[1]*

### 5. 為什麼 x-pred 能被共享，v-pred 不行

這是全文最「可遷移」的技術結論。Eq.(6a) 告訴我們兩種參數化描述同一個流場，但在參數共享下優化行為不同。用 x-pred 時，兩個階段的輸出都錨在各自的條件均值附近（$\hat{\boldsymbol{z}}^{\ell}\approx\mathbb{E}[\boldsymbol{z}^{\ell}\mid\boldsymbol{c}^{\ell}]$），是**同構的物件**：都是「某個空間裡的一張乾淨特徵圖」。用 v-pred 時，目標是 $\boldsymbol{\epsilon}^{\ell}-\boldsymbol{z}^{\ell}$，把每個階段自己的殘差和同一個高維噪聲 $\boldsymbol{\epsilon}^{\ell}$ 綁在一起；兩個階段的目標維度（1024 對 128 通道）與尺度都不同，共享的 MLP 必須同時輸出兩種尺度的速度場，於是互相干擾。

實測非常乾淨：共享主幹下 v-pred 由 2.07 退到 4.25 FID，x-pred 則幾乎不動（1.92 → 1.96），而參數由 1.361B 降到 690M。

![原文 Figure 5](../../../../asset/2026-11-29-revflow/fig5-xpred-vs-vpred.png)
*圖 5：原文 Figure 5。參數共享對預測目標的影響。分開訓練時 v-pred（2.07）與 x-pred（1.92）接近；共享主幹後 v-pred 崩到 4.25，x-pred 維持 1.96，參數從 1.361B 降到 690M。[1]*

這裡有一個我認為作者沒做、但很便宜的檢驗：如果把兩個階段的目標先做 per-channel 標準化（whitening）再共享，v-pred 的退化應該大幅縮小。若是如此，「干擾」的機制就被確認為尺度不匹配，而不是「殘差與噪聲耦合」這個較模糊的說法。

### 6. Native matching：直接在表徵空間做分佈匹配

最後一塊是少量步數。既有做法（FD-loss、representation distribution matching）在預訓練特徵空間對齊生成與真實樣本，但 VAE 路線的生成器必須先把 latent 解碼成影像、再抽特徵，這個 decode–encode 迴路既貴又引入解碼器誤差。RevFlow 生成的**就是**編碼器表徵，所以匹配可以「原生」進行。

一步版本（每階段一次網路評估）：

$$\hat{\boldsymbol{z}}^{L}=f_{\theta}(\boldsymbol{\epsilon}^{L},1,y),\qquad \hat{\boldsymbol{z}}^{M}=f_{\theta}(\boldsymbol{\epsilon}^{M},1,\hat{\boldsymbol{z}}^{L}). \tag{7}$$

參考分佈由一個 EMA 生成器對「加了噪聲的真實表徵」產生，並作為 stop-gradient 目標。損失在每個類別 $y$ 內由兩項組成：drifting loss $\mathcal{L}_{\mathrm{stat}}^{y}$ 匹配多尺度的逐通道窗口統計量，IMQ-MMD $\mathcal{L}_{\mathrm{IMQ}}^{\ell,y}$ 對齊每個層級 $\ell\in\{L,M\}$ 的邊際分佈；兩者都直接作用在生成表徵上，不需要逐樣本配對、也不需要額外的特徵網路。整體目標保留 flow matching 當正則：

$$\mathcal{L}_{\mathrm{NM}}=\mathbb{E}_{y}\Big[\lambda_{s}\mathcal{L}_{\mathrm{stat}}^{y}+\sum_{\ell}\lambda_{\ell}\mathcal{L}_{\mathrm{IMQ}}^{\ell,y}\Big]+\lambda_{\mathrm{FM}}\,\mathcal{L}. \tag{8}$$

設定上，被適配的 RevFlow-XL 用 DDT 頭（852M 生成器參數），從 80 epoch 的 checkpoint 初始化，只做 **1,000 次更新**，之後每階段一次評估加凍結解碼器。

## 實驗結果

### ImageNet 256×256 主表

| 方法 | Epochs | 解碼器參數 | 總參數 | FID↓（無 CFG） | FID↓（CFG／AG） |
|---|---|---|---|---|---|
| DiT-XL/2 | 1400 | 49M | 675M | 9.62 | 2.27 |
| SiT-XL/2 | 1400 | 49M | 675M | 8.61 | 2.06 |
| REPA | 800 | 49M | 675M | 5.90 | 1.42 |
| LightningDiT | 800 | 41M | 675M | 2.17 | 1.35 |
| REPA-E | 800 | 41M | 675M | 1.69 | 1.12 |
| RAE | 800 | 415M | 839M | 1.51 | 1.13 |
| LightningDiT | 64 | 41M | 675M | 5.14 | – |
| RAE | 20 | 415M | 839M | 3.71 | – |
| **RevFlow-XL** | **5** | **89M** | **690M** | **1.96** | – |
| **RevFlow-H** | **5** | **89M** | **1.55B** | **1.74** | – |
| RAE | 80 | 415M | 839M | 2.16 | 1.74 |
| **RevFlow-XL** | **80** | **89M** | **690M** | **1.36** | **1.33** |
| **RevFlow-H** | **80** | **89M** | **1.55B** | **1.17** | **1.09** |

五個 epoch 就到 1.96／1.74，是這篇最抓眼球的數字。作者的計算量論證也值得記下來：每個訓練樣本的前向成本是 1,652.92 GFLOPs（RevFlow-XL）對 1,134.59（RAE），但 5 epoch 對 80 epoch 的累積前向 FLOPs 只有約 **1/11**，FID 反而更好（1.96 對 2.16）。80 epoch 時 RevFlow-H 到 1.17，勝過 RAE 的 800 epoch 結果（1.51／1.13），等於用十分之一的 epoch 數追上。

### 跨表徵空間的品質

FID 只看 Inception 一個特徵空間，所以作者另外報了六個空間（Inception、ConvNeXt、DINOv2、MAE、SigLIP、CLIP）的正規化 Fréchet 距離與其平均 $\mathrm{FDr}^{6}$。RevFlow-H（80 epoch）拿到 2.40，低於 REPA-E 的 3.04 與 RAE-XL 的 3.26（兩者都是 800 epoch），六項中有四項勝過 REPA-E。5 epoch 的 RevFlow-XL 是 4.52，說明前期優勢主要在 Inception 空間，跨空間的對齊需要更長時間才長出來。

### 少量步數

| 方法 | 匹配空間 | NFE | FID↓ |
|---|---|---|---|
| MeanFlow（外部參考） | VAE | 1 | 3.43 |
| LightningDiT（800 ep） | VAE | 1 | 264.56 |
| ＋ NM | VAE | 1 | 291.68 |
| RAE | Encoder | 1 | 284.19 |
| ＋ NM | Encoder | 1 | **3.46** |
| RevFlow（Ours） | Encoder | 2 | 281.78 |
| ＋ NM | Encoder | 2 | **2.85** |

未適配的一步生成器 FID 在 280 上下，等於幾乎沒有生成能力；適配 1,000 次更新後直接落到 3.46／2.85。同一個配方用在 VAE latent 上（LightningDiT）反而從 264.56 惡化到 291.68，作者用這一組對照主張「匹配空間必須是語義表徵」。

### 消融

| 變體 | PSNR↑ | FID↓ |
|---|---|---|
| RevFlow：$\boldsymbol{z}^{L}_{23}\to\boldsymbol{z}^{M}_{7}\to\boldsymbol{x}$ | 30.25 | **1.96** |
| 只生成深層：$\boldsymbol{z}^{L}_{23}\to\boldsymbol{x}$ | 19.87 | 2.65 |
| 只生成淺層：$\boldsymbol{z}^{M}_{7}\to\boldsymbol{x}$ | 30.25 | 15.94 |
| 淺層換成 SD-VAE latent | 23.40 | 2.94 |
| 三階段（加 $\boldsymbol{z}_{16}$） | 30.25 | 2.51 |
| 條件注入：加池化 context token | 30.25 | 2.02 |
| 條件注入：只用第一層 | 30.25 | 2.03 |
| 條件噪聲 $\sigma=0$ | 30.25 | 2.10 |
| $v$-prediction | 30.25 | 4.25 |

這張表其實是全文的邏輯閉環：路徑（a）驗證「深→淺」的必要性，條件注入（b）驗證「空間對齊」比「池化向量」好，條件噪聲（c）驗證 train/test mismatch 的處理有價值，預測目標（d）驗證共享的可行性。值得注意的是三階段**變差**（2.51）：多一階段的均值引導漂移抵不過更短的層距，這說明這個框架的有效階段數被漂移項卡住，不是「越多越好」。

### 文生圖

512×512、把第一階段的類別條件換成凍結 Flan-T5 的文字嵌入，其餘不變。與自己復現的 RAE 在相同設定、5k–35k iterations 下比較：35k 時 GenEval 77.54%、DPG-Bench 81.55，比復現的 RAE 高 3.65 與 4.04 分；而且 30k→35k 兩項都還在上升。對照已發表模型：PixNerd（512²）GenEval 0.73／DPG 80.9，RAE 復現 0.74／77.6，FLUX.1-dev（1024²）0.67／84.0。

## 批判性檢視

有幾個地方我會打星號。

**第一，它沒有和 RAEv2 比。** 這是最實質的問題。RAEv2（arXiv:2605.18324）在 80 epoch 就到 1.06 gFID，而 RevFlow-H 在 80 epoch 是 1.17。也就是說，「比 RAE 快十倍收斂」是對著 2025 年的基線說的，而 2026 年的同路線 SOTA 已經在同樣 epoch 數上更好。RevFlow 的差異化應該寫成「重建品質／解碼器成本／步數」，而不是「收斂速度」。

**第二，5 epoch 的比較並不對稱。** 主表裡 5 epoch 的對手是 RAE 的 20 epoch（3.71）與 LightningDiT+IG 的 60 epoch（2.42），這些都是別人不同配方下的結果；真正的同配方對照只有 Table 4 的消融。而且所有數字都是單次訓練、**沒有任何 seed 變異或信賴區間**，消融裡 1.96 對 2.02／2.03 這種差距在單次實驗下很難說不是噪聲。

**第三，FID 的參考統計量有兩種說法。** 論文寫「ImageNet training-set reference statistics」，GitHub README 寫「JiT ImageNet-256 reference statistics」。兩者不同，而 FID 對參考分佈很敏感。這種不一致在預印本很常見，但它直接影響主表數字的可比較性。

**第四，native matching 的增益被「起點太差」放大了。** 未適配的一步生成器 FID ≈ 280，所以 3.46 幾乎是「用 1,000 次更新訓出一個一步生成器」的成績，而不是「把一個好模型壓成一步」。而且 RAE＋NM 的 3.46 仍略輸 MeanFlow 的 3.43，RevFlow 的 2.85 則是 2 NFE，與 1 NFE 的方法不可直接比。VAE 對照只有一個（LightningDiT 的 latent），「必須用語義表徵」這個結論因此只建立在一組反例上。

**第五，重建的比較不是同一個物件。** 30.25 dB／89M 是解碼**第 7 層**，RAE 的 18.09 dB／415M 是解碼**最後一層**。公平的對照是作者自己做的「只生成深層、89M 解碼器」的 19.87 dB——仍然明顯更好，但差距沒有標題暗示的那麼誇張。

**第六，文生圖只跟自己復現的 RAE 比。** 512²、35k iterations、單一資料配方，沒有和任何已發表的 T2I 系統在同設定下對照；GenEval 0.78 在 512² 算好，但放在 2026 年的全景裡並不是前沿。

**第七，「反轉編碼」的新穎性需要打折。** 先生成表徵再回到像素，這條線已經有 RCG（生成自監督表徵）、Latent Forcing（先去噪特徵再生成高頻像素）、RAEv2（多層相加當單一 target）。RevFlow 真正新的是「用同一個編碼器的**多個中間層**當**依序**的目標」＋「一個共享主幹＋混合條件」＋「原生匹配」，而不是「生成表徵」這個大方向。

## 相關研究背景

把這篇放回脈絡裡，會看到三條線在同一個點上交會。

第一條是**目標空間**的演化。像素空間（ADM、SiD、JiT、RG）沒有解碼誤差，但訓練慢；VAE latent（LDM、DiT、SiT）好訓練，但 latent 的語義弱；於是出現「把預訓練語義編碼器當 latent」的路線：REPA 把凍結特徵蒸餾到中間層、LightningDiT/VA-VAE 讓 latent 同時具備重建與語義、RAE 直接生成最後一層、RAEv2 把最後 $k$ 層相加、REPA-E 端到端微調 VAE。共同點是：**只有一個生成目標，其餘交給解碼器**。RevFlow 的差異就是把「其餘」也變成生成目標。

第二條是**多階段生成**。從 unCLIP（先生成 CLIP 嵌入）、RCG（生成自監督表徵）、Würstchen（生成壓縮語義 latent）、到 Latent Forcing（把去噪軌跡重排成 latent 先、像素後），都是「先生成緊湊表徵再回到像素」。差別在於：這些方法的表徵是**另一個空間的條件**，而 RevFlow 的連續目標是**同一個凍結編碼器的配對特徵**，每一階段反轉編碼路徑的一段。

第三條是**少量步數**。蒸餾（progressive distillation、DMD）、一致性模型、平均速度場（MeanFlow）、以及近年的分佈匹配（MMD、FD-loss、representation distribution matching、drifting）。RevFlow 的貢獻不是新的匹配目標，而是「匹配空間剛好就是生成空間」，於是省掉 decode–re-encode。

和我們庫裡既有文章的關係也值得標一下。RAE（2026-01）是這篇的直接父類；RiT／v-prediction PCA（2026-11）處理的正是「v-prediction 為什麼會壞」，RevFlow 的 Table 4(d) 提供了一個新的失效模態——不是數值精度或高頻懲罰，而是**參數共享下的尺度耦合**；UMM-JEPA（2026-11）做的是「遮罩下的 next-scale 表徵預測」，和 RevFlow 的「next-depth 表徵生成」是同一個骨架換軸；MS-pDiT（2026-11）把「尺度」當模態，RevFlow 則把「深度」當模態。

## 個人評價與意義

我會把這篇歸類成「一個好問題 + 一個乾淨答案 + 一組不夠硬的實驗」。好問題是：解碼器為什麼要獨立學？乾淨答案是：因為編碼器已經提供了學好的反向路徑，沿著它走，每一階段的殘差變異數都被前一階段壓小，回歸因此平滑。這個論證有 Prop. 1 支撐，也有 $R^{2}$ 的實測支撐，是我近期看到「用一個統計量決定架構」最漂亮的一次。

但它的實驗強度撐不起標題的野心。缺 RAEv2 對照、缺多 seed、缺同配方的 T2I 基線，這些都是可以補的，補完之後結論可能仍然成立（因為重建 30.25 dB 與 89M 解碼器這件事很難被否認），但「快十倍」的敘事會需要重寫。

對你的研究方向，我認為真正的價值不在 ImageNet 的 FID，而在三個可搬移的零件：**(i) 用層間 $R^2$ 決定階段切點**（可量測、可證偽）；**(ii) 用 x-pred 讓多個階段的參數共享變得可行**；**(iii) 用條件噪聲把 train/test mismatch 變成一個可調的連續變數**。這三個零件都不依賴 DINOv3，也不依賴 ImageNet。

## 六條可驗證的延伸線索

**一、把「深度」換成「尺度」：VAR × reverse encoding。** VAR [11] 的 next-scale 是「由粗到細」，RevFlow 是「由語意到外觀」，兩者其實是同一種變異數預算的兩種切法。可做的實驗：在同一個凍結 encoder 上，取三個尺度對應的 token 網格（$16^2$、$32^2$、$64^2$ 的池化特徵），用 HyC-DiT 的共享主幹依序生成，比較「尺度軸」與「深度軸」哪一種切法在相同 NFE 下 $R^2$ 衰減更慢。可證偽的預測是：尺度軸的 $V(\boldsymbol{a}\mid\boldsymbol{c})$ 會比深度軸更接近 $0.426V(\boldsymbol{a})$ 這個量級，因為池化保留了更多空間對齊資訊。

**二、EBT × x-pred：能量最小點就是條件均值。** RevFlow 的 x-pred 本質上是在回歸 $\mathbb{E}[\boldsymbol{z}\mid\boldsymbol{c}]$，而在能量模型裡，這個量對應「能量對 $\boldsymbol{z}$ 的梯度為零的點」。於是可以問一個很具體的問題：如果把 Stage 2 的輸出頭換成能量標量 $E_\phi(\boldsymbol{z}^{M};\boldsymbol{z}^{L},t)$，用 $\nabla_{\boldsymbol{z}}E$ 取代 velocity，共享主幹的退化會不會消失？我預測**會消失**，因為能量參數化下兩個階段的輸出都是標量、尺度一致，正好避開 Table 4(d) 的耦合。這個實驗成本低、結論明確，而且能把 EBT 的「共享」問題一併回答。

**三、JEPA × 淺層目標：把 predictor 反著用。** JEPA 的 predictor 是「從可見 patch 預測被遮 patch 的表徵」，RevFlow 的 Stage 2 是「從深層表徵預測淺層表徵」。兩者的差異在目標端：JEPA 用 EMA target encoder，RevFlow 用凍結 encoder 的固定層。可檢驗的問題是：如果把 RevFlow 的 Stage 2 目標換成 EMA 更新過的淺層編碼器輸出（讓目標隨訓練漂移），$R^2$ 會上升還是下降？我猜會上升（目標更可預測）但重建會變差（漂移讓目標離開原始語義座標），這正好是 JEPA 與 RAE 兩條線的張力所在。

**四、training-free：把條件噪聲 $\sigma$ 當推論旋鈕。** 訓練時 $\sigma$ 是隨機的、且透過 $E_\sigma$ 告知模型，所以模型學過一整族「條件可信度」。推論時就可以免費掃描：$\sigma$ 大→更依賴類別先驗（多樣性高、保真度低），$\sigma$ 小→緊貼 $\hat{\boldsymbol{z}}^{L}$（保真度高、容易累積 Stage 1 的錯誤）。這是一個零訓練、零額外前向的取樣控制，量測「$\sigma$ 對 FID／多樣性的單調性」就能寫成一篇小分析。更進一步，$\sigma$ 也可以當成 Stage 1 與 Stage 2 的**信任分配**參數，等價於在兩階段之間做自適應的 guidance 強度。

**五、attention modulation：per-token AdaLN 是天然的編輯介面。** HyC-DiT 的 Stage 2 是逐 token 受 $\boldsymbol{z}^{L}$ 調製的，這意味著「局部改一個深層 token，只會影響對應位置的淺層 token」。於是可以做一個純推論的實驗：從真實影像取 $\boldsymbol{z}^{L}$（inversion），只替換某個區域的 token，觀察生成結果是否局部改變而其餘不動。若能成立，這就是一個不需要訓練、不需要 cross-attention 地圖的區域編輯方法，而且它的「定位精度」由 adaLN 的空間對齊保證，比 attention map 的軟遮罩更硬。反過來也可以量測「洩漏」：改一個 token 對鄰居的影響衰減曲線。

**六、zero-shot：把 Stage 1 換成插值與反演。** 兩個很便宜的操作。其一是類別嵌入插值：$\boldsymbol{m}^{L}$ 裡的 $E_y(y)$ 換成 $\alpha E_y(y_1)+(1-\alpha)E_y(y_2)$，看 Stage 1 是否給出語義混種、Stage 2 是否把它落實成具體外觀——這其實是在檢驗「深層表徵是不是類別的線性碼」。其二是用真實影像的 $\boldsymbol{z}^{L}$ 取代生成的 $\hat{\boldsymbol{z}}^{L}$，做 zero-shot 的「表徵→影像」翻譯；如果重建品質接近 30.25 dB 的上限，那 RevFlow 就同時是一個很強的表徵解碼器，可以用來視覺化任何 DINOv3 特徵。

## 參考資料

[1]: https://arxiv.org/abs/2611.34782v1 "Generation as Reverse Encoding"
[2]: https://arxiv.org/html/2611.34782v1 "Generation as Reverse Encoding — HTML full text with appendix"
[3]: https://github.com/ChengShiest/RevFlow "RevFlow official implementation and model zoo"
[4]: https://arxiv.org/abs/2510.11690 "Diffusion Transformers with Representation Autoencoders"
[5]: https://arxiv.org/abs/2605.18324 "Improved Baselines with Representation Autoencoders"
[6]: https://arxiv.org/abs/2410.06940 "Representation alignment for generation: Training diffusion transformers is easier than you think"
[7]: https://arxiv.org/abs/2602.11401 "Latent Forcing: Reordering the Diffusion Trajectory for Pixel-Space Image Generation"
[8]: https://arxiv.org/abs/2505.13447 "Mean Flows for One-step Generative Modeling"
[9]: https://arxiv.org/abs/2504.05741 "DDT: Decoupled Diffusion Transformer"
[10]: https://arxiv.org/abs/2511.13720 "Back to Basics: Let Denoising Generative Models Denoise"
[11]: https://arxiv.org/abs/2404.02905 "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"
[12]: https://arxiv.org/abs/2604.28190 "Representation Fréchet Loss for Visual Generation"
- **程式碼與權重**：`github.com/ChengShiest/RevFlow`（MIT 授權），權重與 flow statistics 託管於 ModelScope，總量約 25 GB；README 附完整 sampling / training / native-matching 指令 [3]
作者在 DINOv3-L 上把兩項都量了出來：$R^{2}(\boldsymbol{h}^{7}\leftarrow\boldsymbol{h}^{23})=57.4\%$，所以 $V(\boldsymbol{a}\mid\boldsymbol{z}^{L})\le 0.426\,V(\boldsymbol{a})$；而只用類別標籤時 $R^{2}=4.2\%$，即 $V(\boldsymbol{a}\mid y)=0.958\,V(\boldsymbol{a})$ [2]。換句話說，**Stage 2 只需要生出不到一半的變異，直接從類別生成則要生出 95.8%**。這也解釋了 Table 4(a) 那個誇張的落差：同一個淺層目標、同一個解碼器，少了深層這一階，FID 從 1.96 崩到 15.94。
**第一，它沒有和 RAEv2 比。** 這是最實質的問題。RAEv2 [5] 在 80 epoch 就到 1.06 gFID，而 RevFlow-H 在 80 epoch 是 1.17。也就是說，「比 RAE [4] 快十倍收斂」是對著 2025 年的基線說的，而 2026 年的同路線 SOTA 已經在同樣 epoch 數上更好。RevFlow 的差異化應該寫成「重建品質／解碼器成本／步數」，而不是「收斂速度」。
**第四，native matching 的增益被「起點太差」放大了。** 未適配的一步生成器 FID ≈ 280，所以 3.46 幾乎是「用 1,000 次更新訓出一個一步生成器」的成績，而不是「把一個好模型壓成一步」。而且 RAE＋NM 的 3.46 仍略輸 MeanFlow [8] 的 3.43，RevFlow 的 2.85 則是 2 NFE，與 1 NFE 的方法不可直接比。VAE 對照只有一個（LightningDiT 的 latent），「必須用語義表徵」這個結論因此只建立在一組反例上。
**第七，「反轉編碼」的新穎性需要打折。** 先生成表徵再回到像素，這條線已經有 RCG（生成自監督表徵）、Latent Forcing [7]（先去噪特徵再生成高頻像素）、RAEv2 [5]（多層相加當單一 target）。RevFlow 真正新的是「用同一個編碼器的**多個中間層**當**依序**的目標」＋「一個共享主幹＋混合條件」＋「原生匹配」，而不是「生成表徵」這個大方向。
第一條是**目標空間**的演化。像素空間（ADM、SiD、JiT [10]、RG）沒有解碼誤差，但訓練慢；VAE latent（LDM、DiT、SiT）好訓練，但 latent 的語義弱；於是出現「把預訓練語義編碼器當 latent」的路線：REPA [6] 把凍結特徵蒸餾到中間層、LightningDiT/VA-VAE 讓 latent 同時具備重建與語義、RAE [4] 直接生成最後一層、RAEv2 [5] 把最後 $k$ 層相加、REPA-E 端到端微調 VAE。共同點是：**只有一個生成目標，其餘交給解碼器**。RevFlow 的差異就是把「其餘」也變成生成目標。
第二條是**多階段生成**。從 unCLIP（先生成 CLIP 嵌入）、RCG（生成自監督表徵）、Würstchen（生成壓縮語義 latent）、到 Latent Forcing [7]（把去噪軌跡重排成 latent 先、像素後），都是「先生成緊湊表徵再回到像素」。差別在於：這些方法的表徵是**另一個空間的條件**，而 RevFlow 的連續目標是**同一個凍結編碼器的配對特徵**，每一階段反轉編碼路徑的一段。
第三條是**少量步數**。蒸餾（progressive distillation、DMD）、一致性模型、平均速度場（MeanFlow [8]）、以及近年的分佈匹配（MMD、FD-loss [12]、representation distribution matching、drifting）。RevFlow 的貢獻不是新的匹配目標，而是「匹配空間剛好就是生成空間」，於是省掉 decode–re-encode。
和我們庫裡既有文章的關係也值得標一下。RAE（2026-01）是這篇的直接父類；RiT／v-prediction PCA（2026-11）處理的正是「v-prediction 為什麼會壞」，RevFlow 的 Table 4(d) 提供了一個新的失效模態——不是數值精度或高頻懲罰，而是**參數共享下的尺度耦合**；UMM-JEPA（2026-11）做的是「遮罩下的 next-scale 表徵預測」，和 RevFlow 的「next-depth 表徵生成」是同一個骨架換軸；MS-pDiT（2026-11）把「尺度」當模態，RevFlow 則把「深度」當模態。DDT [9] 在這裡則是 native matching 階段實際使用的深層預測頭。
