# AI Daily

## 2026-12-03｜Give Me a Brake!（CEqM）：把「能量梯度」與「步長」拆成兩個量，讓顯式能量模型終於追上隱式版本

> **今日一句話**：EqM 的隱式版本直接回歸向量場、品質好但不能給能量；顯式版本回歸 $\nabla E$、能給能量但 FID 差一截。這篇證明差距不是容量或訓練不足，而是「梯度場的 Jacobian 必須對稱」這條硬約束——因為 EqM 看不到噪聲等級 $\gamma$，最優場是多個梯度場依 $p(\gamma\mid z)$ 加權的平均，平均後可以不對稱。作者只加一個純量增益頭，把場寫成 $F=m_\theta\nabla E_\theta$，EqM-B/4 的 FID 就從 60.18（EqM-E）與 59.00（隱式）降到 **46.07**，組合生成成功率 1.8% → 24.2%，而且訓練目標與取樣器一行都不用改。[1] [2]

![Fig. 1：論文的核心圖像。EqM-E 的取樣沒有東西讓它減速，會衝過資料點並持續降低能量；CEqM 用學到的增益 $m\to0$ 當煞車。右下角是沿軌跡的場範數與能量，CEqM 的減速發生在 $m$ 上，而 $\|\nabla E\|$ 反而從 2.6 升到 4.5 後持平。](../../../../asset/2026-12-03-CEqM/ceqm_fig1_brake_teaser.png)

## 論文基本資料

- **題名**：*Give Me a Brake! Bridging Implicit and Explicit Energy Landscapes with Conformal Equilibrium Matching*。[1]
- **論文連結**: https://arxiv.org/abs/2611.36846（abs）、https://arxiv.org/pdf/2611.36846v1（PDF）。
- **作者／單位**：Lorenzo S. Querol（The University of Osaka，情報科學研究科）、Hideaki Hayashi、Hajime Nagahara（同校 D3 Center）。三人皆非 EqM 原作者群，這是一篇外部團隊對 Wang 與 Du 的 EqM 所做的理論補強。[1]
- **發表狀態**：arXiv 預印本 v1，2026-11-27 提交，分類 cs.LG（cross-list 到 cs.CV），20 頁，IEEE 雙欄模板（有 Index Terms、羅馬數字章節），但**沒有 Comments、沒有 journal reference、PDF 頁尾沒有會議名**。截至 2026-12-03 是未經同儕審查的預印本，不能算 ICCV／CVPR／NeurIPS 錄取論文。IEEE 模板與「TABLE I」的全大寫標題暗示它正投期刊（TPAMI 一類），但這只是推測，不應當成事實。[1] [2]
- **程式碼**：截至今日查無公開 repository 或專案頁；論文只給了附錄 K 的訓練細節（AdamW、lr $10^{-4}$、batch 256、EMA 0.9999、單張 H200），沒有提供權重或取樣腳本，因此 FID 無法直接復算。[1]
- **被引用情況**：EqM 原始論文（arXiv:2510.02300）在 Semantic Scholar 上有 32 次引用、6 次 influential citation；CEqM 本體發表六天，S2 查詢被限流，未能取得引用數，推測仍為 0。[3]

## 為何選它

今天掃到的候選有四篇都值得讀。**Anchored and Aging**（2612.01437，12-01）用 512 個 head 解剖 next-scale 自回歸（Infinity-2B、Infinity-8B、STAR、Switti、HART）的注意力匯，證明早期尺度的 sink 是「模型回讀自己過去」的粗參考，這對 VAR 的 KV cache 與注意力調製極有價值；**MEROS**（2611.40234）用分層隨機取樣估計 ViT 的「遠場」，在 17 個分割設定上只掉 0.17 mIoU 卻快 3.8 倍；**Paintscope**（2612.01558）把與 VLM 共享權重的生成器當成「第 $l$ 層的顯影劑」，是免訓練的可解釋性工具。這三篇都在 attention 與 VAR 軸上，但本庫在 2026-10 已有 AttentionSinks、2026-12-02 已有 NVA 兩篇同主題報告，重複度高。[4] [5] [6]

CEqM 選在這裡，是因為它是候選中**唯一一篇直接回答「能量模型為什麼輸」的結構性論文**，而這個問題在本庫已經累積了具體的待解清單：2026-10 的 TEM 把能量從多層抽出相加、用 PRA 對齊表徵，但從沒解釋顯式能量為何在某些設定下較差；2026-11 的 EBR 用 $\mathcal{L}_{\mathrm{conv}}$ 把「殘差 → 可信度」接起來，但能量頭的增益來自訓練訊號而非幾何；2026-05 與 2026-07 的 EBT 報告則一直停在「能量可以當 verifier」的層次。[7] [8] CEqM 把這件事推到參數化層：**同一份回歸目標，換一種參數化就少一個自由度**，而這個自由度恰好是噪聲等級被邊緣化後產生的旋轉分量。這是本庫目前最缺的一塊拼圖。

它也不是既有主題的換皮。庫中關於「引導尺度」的工作（VMG 的變異數缺口、SWG 的頻譜弱化、ActivSteer 的常數向量）調的都是**取樣時的推力大小**；CEqM 調的是**場本身的分解**，而且分解是學出來的、逐樣本不同的。兩者在數學上可以接：$m_\theta$ 就是一個 learned per-sample step size，任何現成的引導方法都可以乘在上面。[9] [10] [11]

## 背景／相關研究

要理解 CEqM 的位置，得先分清楚三條一直在互相靠攏的路線。

第一條是**以回歸取代對比**的能量模型。傳統 EBM 用 contrastive divergence 或 short-run MCMC 抽負樣本，成本高且不穩；diffusion recovery likelihood 用一串噪聲條件的 EBM 把品質差距拉近。2025 年的 Energy Matching 更進一步，把 optimal-transport 流（遠離資料時）與對比精煉（靠近資料時）接起來，NeurIPS 2025 發表。[12] [13]

第二條是**去掉時間條件**。Sun、Jiang、Zhao、He 在 ICML 2025 問「噪聲條件真的必要嗎」，發現多數模型去掉 $\gamma$ 只會溫和退化；Kadkhodaie 與 Simoncelli 則示範用盲去噪器取樣、步長由殘差估出的噪聲等級決定；2026 年 NeurIPS 的 *Geometry of Noise* 則把這件事寫成幾何命題：自主模型的生成是**邊際能量 $E_{\mathrm{marg}}=-\log p(u)$ 上的黎曼梯度流**，而學到的時不變場隱含一個局部共形度量，把資料流形法向的 $1/t^p$ 奇異性抵消成穩定吸引子。CEqM 的第二作者群沒有引用這篇的實作，但論文的加法噪聲章節（附錄 G）本質上是在同一個框架裡補上一塊拼圖。[14] [15]

第三條是**EqM 本身**。Wang 與 Du 把擴散與流的「非平衡、時間條件」動力學，換成單一的不含時場，資料點是這個場的駐點，取樣就是對學到的能量做梯度下降，步長、優化器、停止準則全部自由。EqM 在 ImageNet 256² 上報 1.90 FID（模型規模遠大於本文的 B/4、B/2），同時支援部分加噪去噪、OOD 偵測與圖像組合。[3] 之後陸續出現把 EqM 搬到 3D 先驗的 Projected Energy Matching、用 Lyapunov 理論分析收斂的 Energy Generative Modeling、以及搬到 VLA 控制的 $\pi_0$-EqM 與影片的 Equilibrium Forcing。[16] [17] [18] [19]

EqM 內部有兩種參數化，這篇論文的整個故事就從這裡開始。**隱式 EqM** 直接輸出向量場 $f_\theta$，品質好，但沒有可讀取的純量能量；**EqM-E** 輸出純量 $E_\theta$ 再對輸入求梯度，能量可以直接算，因此能 OOD 偵測、能相加做組合生成。原始論文自己就報告了 EqM-E 的品質較差，但沒有解釋原因。CEqM 的貢獻就是把「為什麼」寫成一句可證明的話：**EqM 要求網路輸出的場不是梯度場，而 EqM-E 只能輸出梯度場**。[1] [3]

歷史上，「學到的場要不要是保守場」在擴散模型裡吵過一輪。Chao 等人量到未約束的 score 模型明顯不保守，並提出正則項；Horvat 與 Pfister 證明精確取樣其實不需要保守性；Salimans 與 Ho 發現架構可比時，能量參數化與未約束的 score 模型表現相當。但那些爭論都發生在**有時間條件**的模型上——每個噪聲等級的最優目標本身就是梯度（Tweedie 公式），所以約束在最優點上沒有代價。EqM 把時間條件拿掉之後，這個代價第一次變成正數。[1] [20]

## 核心貢獻

第一，論文把 EqM-E 的品質差距定位成**參數化的表達誤差**，而不是優化或容量問題。梯度場的 Jacobian 必然對稱（$J_F=\nabla^2E$，Schwarz 定理），因此反對稱部分 $A_F=\frac12(J_F-J_F^\top)$ 恒為零；但在 $\mathbb{R}^D$ 上，$A_F\equiv0$ 反過來也等價於「$F$ 是某個純量的梯度」（Poincaré 引理）。EqM-E 於是被鎖在對稱子空間裡，目標場有多少旋轉，它就損失多少，**網路再大、訓練再久都補不回來**。[1]

第二，論文證明了這個損失為什麼一定會發生。EqM 的網路看不到 $\gamma$，同一個輸入 $z$ 可能來自很多個噪聲等級，所以最小化平方損失的解是各等級目標的後驗加權平均。每個等級的目標都是梯度（這是 Tweedie 公式的直接結果），但**梯度的加權平均不必是梯度**——權重 $p(\gamma\mid z)$ 本身依賴 $z$，微分時會多出一項不對稱的秩一矩陣。作者給出這個不對稱部分的封閉形式（Eq. 14），並證明只要它在訓練分布的支撐上某一點非零，EqM-E 的可達損失就有嚴格正的下界（Prop. 3）。[1]

第三，修正只有一個純量。CEqM 把場寫成 $F_\theta(x)=m_\theta(x)\nabla_xE_\theta(x)$，$m_\theta>0$ 由一個接在最後一層 token 平均上的線性頭 + softplus 產生，$E_\theta(x)=x^\top f_\theta(x)$ 沿用原骨幹。乘積法則給出 $J_F-J_F^\top=\nabla E\nabla m^\top-\nabla m\nabla E^\top$，這個不對稱的秩最多為二，而且只在與 $F$ 正交的方向上起作用——剛好是 EqM 目標場「尺度項」的形狀。初始化時 $m\equiv1$，模型從 EqM-E 出發，訓練目標（Eq. 8）與取樣器（$x_{k+1}=x_k-\eta m_\theta(x_k)\nabla E_\theta(x_k)$）完全不變。[1]

第四，$m$ 同時是一個可解釋的物理量。在加法高斯噪聲、噪聲尺度未知的設定下，作者用 Tweedie 公式導出**精確**分解 $\mathbb{E}[z-x\mid z]=m^\star(z)\nabla E^\star(z)$，其中 $E^\star=-\log S$、$m^\star=S/q=\mathbb{E}[\sigma^2\mid z]$——也就是說，$m_\theta$ 就是「從被污染的輸入反推噪聲變異數」的估計量。這讓 CEqM 不只是補丁，而是「最優盲去噪器」的顯式參數化。[1]

第五，實驗上 CEqM 在兩個 ImageNet 骨幹、兩個 CIFAR 資料集上都把 EqM-E 的 FID 與 sFID 同時壓低，並保留組合生成與能量評分的能力；同時它在步長 $\eta$ 上的敏感度回到隱式 EqM 的水準（FID 變動 1.8 對 43.6）。[1]

## 技術方法

### EqM 的回歸目標與「看不到 $\gamma$」的代價

EqM 用插值 $x_\gamma=\gamma x+(1-\gamma)\epsilon$、$\epsilon\sim\mathcal{N}(0,I)$ 造出中間樣本，回歸目標是

$$
\mathcal{L}_{\mathrm{EqM}}=\mathbb{E}_{x,\epsilon,\gamma}\left[\frac12\left\|F(x_\gamma)-v(x_\gamma)\right\|^2\right],\qquad v(x_\gamma)=c(\gamma)(\epsilon-x),\quad c(1)=0.
$$

兩個細節決定了後面所有事。第一，$c(1)=0$ 讓目標在真實資料上為零，所以理想訓練下資料點是場的駐點。第二，**網路從頭到尾看不到 $\gamma$**；取樣時也只做 $x_{k+1}=x_k-\eta F(x_k)$，沒有時間軸、沒有噪聲排程。這與 flow matching 的 $v$-預測形式上很像，差別在於後者把 $t$ 餵進網路，因此每個時刻的解都是一個條件期望，而 EqM 只有一個解。

在平方損失下，對 $z$ 取條件期望就是逐點最優解：

$$
F^\star(z)=\mathbb{E}\left[c(\gamma)(\epsilon-x)\mid x_\gamma=z\right]=\int_0^1p(\gamma\mid z)\,c(\gamma)\,\mathbb{E}\left[\epsilon-x\mid z,\gamma\right]d\gamma .
$$

因為 $F^\star$ 是 $L^2(q)$ 上的正交投影，任何場的超額損失恰好是「它與 $F^\star$ 的距離平方的一半」——這條恆等式（附錄 C 的 Eq. 10）是後面所有「誤差界」的起點。

### 每個等級都是梯度，但平均不是

給定 $\gamma$，$z\sim\mathcal{N}(\gamma x,(1-\gamma)^2I)$，Tweedie 公式給

$$
\mathbb{E}[\gamma x\mid z,\gamma]=z+(1-\gamma)^2\nabla\log p_\gamma(z).
$$

把 $\mathbb{E}[x\mid z,\gamma]=\frac1\gamma\left(z+(1-\gamma)^2\nabla\log p_\gamma(z)\right)$ 與 $\mathbb{E}[\epsilon\mid z,\gamma]=-(1-\gamma)\nabla\log p_\gamma(z)$ 相減，得到

$$
\mathbb{E}[\epsilon-x\mid z,\gamma]=-\frac1\gamma\left(z+(1-\gamma)\nabla\log p_\gamma(z)\right)=\nabla_z\Psi_\gamma(z),
$$

$$
\Psi_\gamma(z)=-\frac1\gamma\left(\frac12\|z\|^2+(1-\gamma)\log p_\gamma(z)\right).
$$

這一步是整篇論文的支點：**單一等級的最優目標是某個純量的梯度**，而這個純量依賴 $\gamma$。所以問題只出在「把 $\gamma$ 邊緣化」這件事上。代入 $F^\star$ 得

$$
F^\star(z)=\int_0^1p(\gamma\mid z)\,c(\gamma)\,\nabla\Psi_\gamma(z)\,d\gamma .
$$

對 $z$ 微分時，乘積法則會產生兩塊：第一塊是 $\int p(\gamma\mid z)c(\gamma)\nabla^2\Psi_\gamma\,d\gamma$，Hessian 的加權和，對稱；第二塊是 $\int c(\gamma)\nabla\Psi_\gamma\,\nabla_z p(\gamma\mid z)^\top d\gamma$，每個被積項都是秩一的 $ab^\top$，而 $ab^\top$ 的反對稱部分是 $\frac12(ab^\top-ba^\top)$。因此

$$
A_{F^\star}(z)=\frac12\int_0^1c(\gamma)\left[\nabla\Psi_\gamma(z)\,\nabla_zp(\gamma\mid z)^\top-\nabla_zp(\gamma\mid z)\,\nabla\Psi_\gamma(z)^\top\right]d\gamma .
$$

什麼時候這一項為零？當 $\nabla_zp(\gamma\mid z)$ 與 $\nabla\Psi_\gamma(z)$ 平行時，單一被積項消失（這是充分條件，不是必要條件，因為不同等級之間可能互相抵消）。作者給了一個乾淨的反例：資料是各向異性高斯 $\mathcal{N}(0,\mathrm{diag}(0.1,3))$、$\gamma\sim U[0,1]$、$c(\gamma)=1-\gamma$，在 $z=(0.5,1)$ 量到 $\mathrm{curl}\,F^\star=0.290$、$\|A_{F^\star}\|_F/\|S_{F^\star}\|_F=0.209$；換成截斷排程 $c(\gamma)=4\min\{1,5(1-\gamma)\}$，curl 升到 2.537。**各向同性高斯則完全保守**，因為所有 $\nabla\Psi_\gamma$ 都是徑向、權重只依賴 $\|z\|$。[1]

### 顯式能量的損失是一個投影誤差，而且嚴格為正

把「所有可能的梯度場」記成 $\mathcal{G}=\{\nabla E:E\in C^2\}$，EqM-E 的最佳可達損失就是 $F^\star$ 到這個子空間的距離：

$$
L_{\mathrm{cons}}=\inf_E\frac12\mathbb{E}_q\left\|\nabla E-F^\star\right\|^2=\frac12\left\|F^\star-P_{\mathcal G}F^\star\right\|^2_{L^2(q)}=\frac12\mathbb{E}_q\|r\|^2,
$$

其中 $r=F^\star-P_{\mathcal G}F^\star$ 滿足 $\mathbb{E}_q[r\cdot\nabla\phi]=0$ 對所有測試函數 $\phi$ 成立，也就是 $\nabla\cdot(qr)=0$——這是 $q$-加權的 Helmholtz–Hodge 分解，$P_{\mathcal G}F^\star$ 就是 EqM-E 最多能學到的「無旋轉部分」。作者提醒兩件事：投影的結果不一定還是某個 $C^2$ 能量的梯度（它只落在閉包裡），而且這個分解是全局的，**不能把 $A_{F^\star}$ 逐點扣掉就得到梯度部分**。[1]

嚴格正的下界由一個測試泛函給出。假設 $A_{F^\star}(z_0)\neq0$，取一個小球 $B'$ 與非負緊支撐的 $\phi$，令

$$
\Lambda(F)=\int_{B'}\left(F_j\,\partial_i\phi-F_i\,\partial_j\phi\right)dz .
$$

對 $F=\nabla E_n$ 分部積分，$\Lambda(\nabla E_n)=-\int(\partial_i\partial_jE_n-\partial_j\partial_iE_n)\phi=0$，所以極限也為零；但對真正的 $F^\star$，同一條分部積分給出 $\Lambda(F^\star)=-\int(\partial_iF^\star_j-\partial_jF^\star_i)\phi\le-\alpha\int\phi<0$，矛盾。因此只要目標在訓練分布的支撐上某處不對稱，EqM-E 就有一個**與容量、優化器、訓練長度都無關**的近似誤差。[1]

### CEqM：一個純量打破對稱

CEqM 定義

$$
F_\theta(x)=m_\theta(x)\,\nabla_xE_\theta(x),\qquad m_\theta(x)>0,
$$

能量沿用 EqM-E 的 dot-product 形式 $E_\theta(x)=x^\top f_\theta(x)$，增益則由骨幹最後一層 token 的平均 $\bar h$ 產生：

$$
m_\theta(x)=\mathrm{softplus}\!\left(w^\top\mathrm{LN}(\bar h)+b\right).
$$

LN 是不帶可學參數的 layer norm，所以這個頭只有 $d_h+1$ 個參數。初始化 $w=0$、$b=\log(e-1)$，因為 $\mathrm{softplus}(\log(e-1))=\log(1+e-1)=1$，所以訓練開始時 $m_\theta\equiv1$，模型就是 EqM-E；CEqM 是從 EqM-E 連續變形過去的，不是另起爐灶。[1]

乘積法則給出

$$
J_F-J_F^\top=\nabla E\,\nabla m^\top-\nabla m\,\nabla E^\top ,
$$

這個矩陣的秩最多為二，而且對所有與 $F$ 正交的 $u,v$ 有 $u^\top A_Fv=0$——不對稱只出現在「能量梯度方向」與「增益梯度方向」張成的平面上。這個結構不是隨意選的：附錄 E 把最優場的不對稱拆成**尺度項**與**等級項**，

$$
A_{F^\star}=\underbrace{\frac12\left(v\nabla s^\top-\nabla s\,v^\top\right)}_{\text{尺度項}}+\underbrace{\frac{s}{2}\left(w\nabla\hat\gamma^\top-\nabla\hat\gamma\,w^\top\right)}_{\text{等級項}},
$$

$$
s=c(\hat\gamma),\qquad v=G(z,\hat\gamma),\qquad w=\partial_\gamma G(z,\hat\gamma),
$$

其中尺度項正是 $m\nabla E$ 能精確表示的形狀（$s$ 是排程在後驗等級 $\hat\gamma$ 上的取值，$\nabla s=c'(\hat\gamma)\nabla\hat\gamma$ 只在截斷排程的 $[a,1]$ 上非零），等級項則來自「推論出的噪聲等級 $\hat\gamma$ 隨輸入改變」。CEqM 只吃掉尺度項，**吃不掉的等級項就是它與隱式 EqM 之間殘存的差距**——這也解釋了為什麼在 EqM-B/2 上差距會縮到 1.5 FID 以內卻不會消失。[1]

![Fig. 2：二維玩具例。隱式 EqM 學到旋轉（0.27），EqM-E 的旋轉被壓成 0.00 並讓洋紅色軌跡停在駐點之前，CEqM 恢復到 0.25；最右邊是 EqM 損失的最優解，旋轉 0.26，本身就不是梯度場。](../../../../asset/2026-12-03-CEqM/ceqm_fig2_2d_fields_curl.jpg)

### 不對稱的秩只有二，而且有規範自由度

把 CEqM 能表示的場類別寫清楚，才知道它到底補了多少。對 $F=m\nabla E$，反對稱部分就是 Eq. (6)，秩 $\le2$；反過來，任何 $s\nabla\Psi$（$s>0$）都寫得成這個形式。局部上，一個光滑且不為零的場在開集 $U$ 上能被寫成 $m\nabla E$，若且唯若對所有與 $F$ 正交的 $u,v$ 都有 $u^\top A_Fv=0$——由 Frobenius 定理，這正是壹形式 $\alpha=F\cdot dz$ 存在積分因子（integrating factor）的條件 $\alpha\wedge d\alpha=0$。二維時這個條件自動成立，所以 Fig. 2 展示的其實是 EqM-E 的限制，不是 CEqM 的限制；CEqM 的約束要到 $D\ge3$、或透過零點與全局拓撲才真正咬人。[1]

還有一個容易被忽略的點：$(E,m)$ 的分解**不唯一**。對任何 $h'>0$，$(E,m)$ 與 $(h\circ E,\;m/h'(E))$ 給出同一個場，因為 $\nabla(h\circ E)=h'(E)\nabla E$。這意味著損失只決定乘積 $m\nabla E$，至於「多少幅度放在 $m$、多少放在 $\nabla E$」是參數化、初始化與優化器共同決定的，不是目標函數的性質。作者在 Fig. 4c 觀察到 $m$ 掉兩個數量級而 $\|\nabla E\|$ 不掉的現象，自己也承認這是**經驗發現**而非定理；這也解釋了為什麼「移除 $m$」的消融不能單純讀成「煞車的作用」。[1]

### 加法噪聲下的精確分解：$m$ 就是噪聲變異數的後驗平均

CEqM 最有說服力的理論片段，是它與盲去噪的對應。設 $z=x+\sigma\epsilon$、$\sigma\sim\nu$，定義邊際密度與其二階加權版本

$$
q(z)=\int p_\sigma(z)\,\nu(d\sigma),\qquad S(z)=\int\sigma^2p_\sigma(z)\,\nu(d\sigma).
$$

在 $\sigma\ge\sigma_{\min}>0$ 且 $\mathbb{E}\|\sigma\|^2<\infty$ 下，兩者都光滑且為正，且

$$
\mathbb{E}[z-x\mid z]=-\frac{\nabla S(z)}{q(z)}=\frac{S(z)}{q(z)}\left(-\nabla\log S(z)\right)=m^\star(z)\nabla E^\star(z),
$$

$$
E^\star=-\log S,\qquad m^\star=\frac{S}{q}=\mathbb{E}[\sigma^2\mid z].
$$

推導只用一次 Tweedie：$\mathbb{E}[x\mid z,\sigma]=z+\sigma^2\nabla\log p_\sigma(z)$，所以 $\mathbb{E}[z-x\mid z,\sigma]=-\sigma^2\nabla p_\sigma/p_\sigma$；對 $\nu$ 積分時分子恰好是 $\nabla S$，再提出 $S/q$ 就得到分解。這個結果**對任何維度、任何資料分布都精確成立**，不需要高維集中假設。它同時說明了為什麼 CEqM 的參數化「看起來像最優盲去噪器」：能量是類對數密度的景觀，增益是噪聲變異數的後驗平均。[1]

但它也劃出了邊界。EqM 用的是**收縮式**插值 $x_\gamma=\gamma x+(1-\gamma)\epsilon$，前面多了一個 $\gamma$ 因子，因此 $F^\star$ 會多出 $S_1z$ 這一項；附錄 E 的兩項分解證明，這個 $\gamma$ 正是「等級項」的來源。作者自己的說法是：加法噪聲是「一個純量就夠」的**充分**例子，不是 EqM 的普遍保證。[1]

![Fig. 3：CEqM 的結構。骨幹輸出 $f_\theta$ 經 $E_\theta=x^\top f_\theta$ 與 autograd 得到方向 $\nabla E_\theta$；同一批 token 的平均 $\bar h$ 經 softplus 頭得到幅度 $m_\theta$；兩者相乘後，訓練目標與取樣公式都與 EqM-E 相同。](../../../../asset/2026-12-03-CEqM/ceqm_fig3_method_overview.png)

### 煞車的數學：能量單調下降與步長條件

「煞車」不是比喻，它是一個單調性定理。設 $E$ 下有界、$m>0$ 連續，沿 $\dot x=-m\nabla E$ 有

$$
\frac{d}{dt}E(x(t))=-m(x)\left\|\nabla E(x)\right\|^2\le0,
$$

等號只在 $\nabla E=0$ 時成立，所以動力學的駐點恰好是能量的臨界點。離散版本需要 Lipschitz 條件：若 $\nabla E$ 在包含迭代點的凸集上 $L$-Lipschitz、且 $0<m_{\min}\le m\le m_{\max}$，則對 $0<\eta\le1/(Lm_{\max})$，

$$
E(x_{k+1})\le E(x_k)-\frac{\eta\,m(x_k)}{2}\left\|\nabla E(x_k)\right\|^2,\qquad \min_{0\le k<K}\left\|\nabla E(x_k)\right\|^2\le\frac{2\left(E(x_0)-E_{\inf}\right)}{\eta\,m_{\min}K}.
$$

第二式是標準的「梯度範數上界」，但它在此處的角色不同：因為 $m_{\min}$ 可能極小，這個界在靠近資料時會變得很鬆——換句話說，**理論允許煞車把收斂拖慢**，而實驗看到的正是這件事（Fig. 1c 中 CEqM 的能量在 250 步後仍在緩降）。作者也標明這個保證只適用於 ImageNet 用的純梯度下降；CIFAR 用的 Heun 法與 Nesterov 加速會在中間點評估 $F$，即使對二次能量也可能單步上升。[1]

### 黎曼幾何讀法：$m$ 是共形因子的倒數

把歐氏度量換成 $g_x(u,v)=u^\top G(x)v$，黎曼梯度定義為 $g_x(\mathrm{grad}_gE,v)=\nabla E\cdot v$，於是 $\mathrm{grad}_gE=G^{-1}\nabla E$。取 $G=\phi(x)I$（共形平坦，$\phi>0$），令 $\phi=m^{-1}$，得到

$$
\mathrm{grad}_gE=m\nabla E=F .
$$

所以 CEqM 的取樣器就是能量在度量 $m_\theta^{-1}I$ 下的黎曼梯度下降，$m_\theta$ 是共形因子的倒數。同一條連續軌跡有三種等價讀法：共形度量下的黎曼梯度流；帶位置相依速率的歐氏梯度流；以及以 $\tau$ 重新參數化時間的 $\frac{dx}{d\tau}=-\nabla E$，其中 $d\tau=m(x(t))dt$。三者的軌跡是同一條曲線，只是速度不同——這就是「learned per-sample step size」的嚴格意思。距離的讀法也一致：$\|\delta x\|_g=\|\delta x\|/\sqrt{m(x)}$，$m$ 小的地方（靠近資料）長度被拉長，一單位黎曼步長換算成很短的歐氏步長，這就是煞車。[1]

作者提醒兩件事：離散迭代在固定 $\eta$ 下**不是**同一組點；訓練時 $E_\theta$ 本身在變，所以 CEqM 也不等價於「EqM-E 換一個步長排程」。這兩條提醒很重要，因為它阻斷了「只要手調 $\eta$ 就能複製 CEqM」的化約論——後面批判段落會看到，這個說法在 B/2 上其實**部分成立**。

### 組合生成：把能量相加

因為有顯式能量，組合可以直接在能量層做。對兩個類別 $y_1,y_2$，

$$
E_c=E+w\left(E_{y_1}-E\right)+w\left(E_{y_2}-E\right),
$$

其中 $E$ 是空標籤的能量、$w$ 是引導強度（實驗固定 $w=2.0$）。這與 composable diffusion 的「能量相加」是同一套邏輯，但這裡的每個能量都來自同一個時不變場，不需要對每個 $t$ 重新組合。隱式 EqM 只能照原論文的方式組合**場**，EqM-E 則因能量本身不可靠（見下）而幾乎失敗。[1] [21]

![Table I：三種模型類別的對照。隱式 EqM 的旋轉不受限但沒有能量；EqM-E 有能量但旋轉恒為零；CEqM 只允許秩二的「結構化旋轉」，且能量沿取樣軌跡單調下降。](../../../../asset/2026-12-03-CEqM/ceqm_table1_model_classes.png)

## 實驗結果

### 設定

ImageNet-1K 256×256 在 Stable Diffusion VAE 的 32×32×4 潛空間上做類別條件生成，EqM-B/4 與 EqM-B/2 兩個骨幹，400k 次迭代（約 80 epoch），AdamW、lr $10^{-4}$、batch 256、EMA 0.9999；取樣用純梯度下降 $\eta=0.003$、250 步、EMA 權重、**不使用引導**。CIFAR-10/100 用 Flow Matching 的 U-Net、像素空間、200k 迭代（約 1000 epoch）、Heun 法 50 步。所有數字來自**單一訓練種子**，用 ADM 評估套件算 FID-50K、sFID、IS、precision、recall。硬體是單張 H200；顯式變體因為要對輸入梯度再微分一次，訓練速度是 4.2 it/s，隱式 EqM 是 12.9 it/s（約 3 倍差距），取樣每步也多一次反向傳播。[1]

### ImageNet-1K

![Table II：ImageNet-1K 主結果。三種變體共享架構與訓練配方；CEqM 在兩個尺寸上都同時壓低 FID 與 sFID。](../../../../asset/2026-12-03-CEqM/ceqm_table2_imagenet.png)

在 EqM-B/4，CEqM 的 FID 是 **46.07**（sFID 8.13、IS 32.32、precision 0.45、recall 0.64），EqM-E 是 60.18（22.77／22.34／0.30／0.59），隱式 EqM 是 59.00（12.05／23.73／0.40／0.58）。CEqM 不只是「贏過 EqM-E」，它在這個尺寸上連隱式版本都贏 12.9 FID，而且四個指標全部領先。在 EqM-B/2，CEqM 是 34.69（6.61／42.15／0.52／0.64），EqM-E 是 44.93（18.90／30.86／0.37／0.63），隱式（官方 checkpoint）是 33.22（7.94／43.98／0.54／0.64）——差距從 B/4 的 12.9 縮到 1.47，CEqM 的 sFID 甚至比隱式好（6.61 對 7.94）。[1]

sFID 的改善比 FID 更值得注意。sFID 用空間特徵的 Fréchet 距離，對「整體佈局是否合理」比對紋理細節更敏感；EqM-E 的 sFID 在 B/4 是 22.77、B/2 是 18.90，比隱式的 12.05／7.94 差一大截，CEqM 則直接降到 8.13／6.61。這與「EqM-E 的樣本會衝過資料點、過飽和」的視覺觀察一致，也與煞車機制對得上。[1]

### CIFAR-10 與 CIFAR-100

CIFAR-10 上，隱式 3.85（sFID 5.16、IS 9.68）、EqM-E 8.20（5.21／8.94）、CEqM 5.32（4.82／9.21）；FID 差距從 4.35 縮到 1.47，sFID 甚至低於隱式。CIFAR-100 上，隱式 4.70（5.17／11.38）、EqM-E 11.43（5.91／9.84）、CEqM 7.37（5.18／10.00）；差距從 6.73 縮到 2.67，sFID 與隱式幾乎相同。值得注意的是，在 CIFAR 上隱式版本在 FID、IS、precision 三項仍然最好，CEqM 只是把顯式版本的洞補到 1.5 與 2.7——這是「縮小差距」而不是「超越」。[1]

### 煞車在哪裡發生

![Fig. 4：EqM-B/4 的場範數。(a) 在 1000 張驗證圖上隨噪聲比例衰減；(b) 沿 256 條取樣軌跡，終點值分別是 1.3（EqM-E）、0.12（隱式）、0.066（CEqM）；(c) CEqM 的分解——$\|\nabla E\|$ 從 2.6 升到 4.5 後持平，$m$ 從 1.5 掉到 0.015；(d) 預設步數下的樣本與 FID；(e) 拿掉 $m$ 後的樣本，FID 149.3。](../../../../asset/2026-12-03-CEqM/ceqm_fig4_field_norm_gain.jpg)

論文用兩個診斷量把機制釘住。第一個是正規化場範數 $\|F\|/\sqrt d$：在噪聲比例降到 $10^{-3}$ 時，隱式 EqM 與 CEqM 的場分別縮到 0.22 與 0.18，EqM-E 卻在目標開始衰減後不久就停在 1.44，大 6–8 倍，完全不像平衡態。第二個是沿軌跡的分解：CEqM 的場之所以變小，不是因為走到 $E_\theta$ 的臨界點，而是因為 $m_\theta$ 從 1.5 掉到 0.015，同時 $\|\nabla E_\theta\|/\sqrt d$ 從 2.6 升到 4.5 後持平。這個現象在步數 70 左右突然開始，正好是三種變體的場範數同時下墜的位置。[1]

「拿掉 $m$」的消融把 FID 從 46.1 推到 149.3，樣本過飽和、結構崩壞，視覺上與 EqM-E 多跑幾步的結果同類。但作者自己標明這個消融**不能分離**兩件事：拿掉 $m$ 同時移除了取樣時的煞車，也改變了 $E_\theta$ 在訓練中的塑形方式，所以無法判斷增益是「訓練時塑造能量」還是「取樣時減速」。[1]

### 步長穩健性

![Fig. 6：FID 對梯度下降步長 $\eta$ 的敏感度。CEqM 在 0.0015 到 0.006 的步長區間內，FID 變動只有 1.8（B/4）與 0.8（B/2），EqM-E 則是 43.6 與 51.1。](../../../../asset/2026-12-03-CEqM/ceqm_fig6_stepsize_robustness.png)

在 $\eta\in\{0.001,0.0015,0.002,0.003,0.004,0.006\}$ 上掃描，CEqM 的 FID 變動是 1.8（B/4）與 0.8（B/2），隱式是 2.3 與 0.9，EqM-E 是 43.6 與 51.1。EqM-E 的最佳點在最小的步長，步長一大就崩，這與「場不會在資料附近減速、大步長直接跨過資料」的診斷一致。[1]

### 組合生成

![Fig. 5：EqM-B/2 的組合生成。五組類別對，所有模型共用起始噪聲。EqM-E 的樣本糊成一片；CEqM 的成功率 31.8%，隱式 29.4%，EqM-E 只有 1.4%。](../../../../asset/2026-12-03-CEqM/ceqm_fig5_composition.jpg)

評估方式是 50 組隨機類別對、每對 50 個樣本，用預訓練 ResNet-50 的 top-5 是否同時包含兩個類別判定成功。EqM-B/4 上，CEqM 24.2%、隱式 12.5%、EqM-E 1.8%；EqM-B/2 上，CEqM 31.8%、隱式 29.4%、EqM-E 1.4%。表格（Table V）還掃了 $w\in\{1,2,3\}$ 與五個步長，CEqM 在 $w=2$、$\eta=0.002$ 時到 25.0%（B/4）與 32.1%（B/2）。作者誠實地指出：模型放大到 B/2 之後，隱式的場組合已經追平，CEqM 的優勢只剩 2.4 個百分點。[1]

### OOD 偵測

以 CIFAR-10 為 in-distribution、OOD 影像為正類，量 AUROC。結果對「顯式能量的好處」是一個警告：**能量本身幾乎沒有訊號**——CEqM 的 $E_\theta$ 在 SVHN／Textures／Constant 三組上的平均是 0.50（U-Net）與 0.50（B/4），在 Constant 上甚至反向（0.32）；EqM-E 的 $E_\theta$ 同樣是 0.48／0.50、Constant 0.29–0.31。真正有用的是增益 $m_\theta$：U-Net 上前三組平均 0.85（高於文獻報告的 EqM-E 0.68），六組全平均 0.67；但在 B/4 上只有 0.65，反而低於隱式 EqM 的場範數 $\|F\|$（0.73）。[1]

這組數字其實比論文摘要的措辭更值得讀。摘要說 CEqM「保留了顯式能量的好處，例如 OOD 偵測」，但表格顯示 OOD 能力主要來自 $m$ 而不是 $E$，而且 $m$ 的 AUROC 在較大模型上沒有隨之提升。換句話說，CEqM 真正保留的是**組合生成**與**可讀取的純量**，OOD 偵測則是半個好處。

## 批判性限制

第一，**尺度太小，結論不能外推**。全部實驗停在 EqM-B/4 與 EqM-B/2（80 epoch），FID 46 與 35 與當代最先進的 1.5–4 差一個數量級；EqM 原論文報的 1.90 來自大得多的模型，CEqM 從未在「EqM 真正有競爭力」的尺度上驗證。作者自己在結論說「在更大尺度上驗證是重要的未來工作」，這是誠實但也等於承認目前只有小模型證據。[1] [3]

第二，**「縮小差距」在 B/2 上有一部分是步長調出來的**。附錄 J 顯示，EqM-E 若把 $\eta$ 調到最佳，FID 是 51.24（B/4）與 **33.93**（B/2）；CEqM 在各自最佳步長是 45.90 與 34.68。也就是說在 B/2 上，**調好步長的 EqM-E 比 CEqM 還好 0.75 FID**，而主表用的 $\eta=0.003$ 對 EqM-E 並不是最佳。主表的 10.2 點差距（44.93 對 34.69）因此高估了 CEqM 的淨收益；真正的問題是「EqM-E 對步長極度敏感、需要逐模型掃描」，而不是「EqM-E 的表達能力不足」。這兩件事在論文敘事裡被混在一起，但附錄的數字分得很清楚。[1]

第三，**單一訓練種子、沒有變異數**。ImageNet 與 CIFAR 的所有數字都來自一次訓練，FID 沒有信賴區間；B/4 的 12.9 點差距不太可能是噪音，但 B/2 的 1.47 點、CIFAR-100 的 2.67 點、組合生成的 2.4 個百分點，都在單一 seed 的常見變動範圍邊緣。以「within 1.5 FID」作為標題級結論，證據強度偏低。[1]

第四，**能量的語義沒有被校準**。Fig. 1c 自己顯示 CEqM 最終會滾過真實資料的中位能量，作者明說「真實資料不是 $E$ 的極小值」；附錄 H 也明說「這不使 $E_\theta$ 成為校準的密度或 score」。這對所有以能量做門檻的應用（OOD、早停、組合權重）都是根本限制，也與上面 OOD 表格的結果互相印證。[1]

第五，**訓練與取樣成本被低估**。顯式變體每步要對輸入梯度再微分，訓練 3 倍慢、取樣每步多一次反向；論文只報了 it/s，沒有報總 GPU-hours、也沒有與隱式 EqM 的端到端延遲比較。對一個主打「優化式取樣很靈活」的框架，這個成本缺口應該被攤開。[1]

第六，**增益與噪聲等級的對應只停在理論**。附錄 G 證明 $m^\star=\mathbb{E}[\sigma^2\mid z]$，但論文從未量測「學到的 $m_\theta$ 與真實後驗噪聲變異數的相關性」，只把它列為未來工作。這是最可惜的一處：如果這個對應在實務上成立，$m_\theta$ 就是一個免費的噪聲估計器，可以直接驅動步長排程；如果不成立，那「$m$ 是噪聲估計」就只是加法噪聲特例的數學裝飾。[1]

第七，**「拿掉 $m$」的消融有混淆**。作者自己承認無法分離「訓練塑形」與「取樣煞車」；要分離，至少需要三組對照：固定 $m\equiv1$ 但用 CEqM 的 checkpoint、CEqM 的 $E_\theta$ 搭配 EqM-E 的取樣、以及 EqM-E 的 $E$ 搭配一個外掛的步長排程。目前只有第一組的近親（$m$ 頭拿掉重訓）。[1]

第八，**沒有文字條件、沒有高解析度、沒有影片**。所有 ImageNet 實驗都是類別條件、256² 潛空間；EqM 的優勢本來就在「優化式取樣可以自由換步長與停止準則」，但這些優勢在 T2I 與長影片上是否成立，完全沒有資料。[1]

## 個人評價與可驗證的延伸想法

這篇論文值得讀的地方，不在於 46.07 這個 FID，而在於它把一個「大家都知道但沒人解釋」的現象，壓縮成一個**可檢驗的參數化命題**：EqM-E 的損失下界等於目標場到梯度場子空間的距離，而這個距離由 $A_{F^\star}$ 是否非零決定。這個命題可以被證偽——只要找到一個資料分布，其最優場不對稱，卻在 EqM-E 上達到與隱式版本相同的 FID，整個故事就垮了。作者給的二維反例與高維論證目前都支持它，但沒有任何**圖像**上的直接量測（例如用有限差分估計學到的場的 curl）。

從研究品味看，我喜歡它「只加一個純量」的克制。相對地，我也認為它對「等級項吃不掉」的處理過於輕描淡寫：結論說「更豐富的分解是未來工作」，但等級項的結構（$\nabla\hat\gamma$ 與 $\partial_\gamma\nabla\Psi_\gamma$ 的外積）其實已經指出下一條路——如果 $\hat\gamma$ 可以被估出來，場就可以寫成 $m\nabla E+\sum_k c_k\,\omega_k$，其中 $\omega_k$ 是一組與 $\nabla\hat\gamma$ 相關的旋轉基。這是可實作的，不只是口號。

以下幾條是我認為可以直接動手、而且與本庫主軸（EBT、JEPA、VAR、免訓練、注意力調製、zero-shot）相接的線索。

**一、把 $m_\theta$ 當成免訓練的推論旋鈕。** CEqM 的取樣是 $x_{k+1}=x_k-\eta\,m_\theta(x_k)\nabla E_\theta(x_k)$，其中 $m_\theta$ 是一個純量。把 $\eta$ 吸收進 $m$ 之後，可以定義 $m^\alpha$（$\alpha\in[0.5,2]$）並在**同一個 checkpoint** 上掃描：如果 $\alpha>1$ 讓樣本更早停、多樣性下降但 precision 上升，那 CEqM 就多了一個與 CFG 正交的取樣旋鈕，而且是 zero-shot 的（不需重訓、不需無條件分支）。這正是本庫 2026-11 VMG 與 SWG 在做的事，但 CEqM 提供的是**能量空間**的旋鈕，不是分數空間的。[9] [10] [10]

**二、直接量測「$m$ 是不是噪聲估計器」。** 取一批驗證圖，對每個 $\gamma$ 造 $x_\gamma$，計算理論後驗 $\mathbb{E}[1-\gamma\mid z]$（可用 plug-in 估計或直接用已知的 $\gamma$），再與 $m_\theta(x_\gamma)$ 做相關。若 Spearman 相關高（例如 >0.8），$m_\theta$ 就是免費的噪聲等級估計器，可以驅動 adaptive step size（盲去噪取樣正是這樣做 [14]）；若相關低，則說明 EqM 的收縮式插值讓 $m$ 的語義偏移，這本身就是一個值得寫的負結果。這個實驗成本極低，一天可完成。

**三、把 $m$ 搬進 EBT／TEM 的 score head。** 本庫 2026-10 的 TEM 把多層能量相加、用 PRA 對齊表徵；2026-05 的 EBT 則把能量當 verifier。兩者都假設「能量梯度就是推力」。若在 TEM 的每個尺度加一個 $m_\ell$ 頭（$\ell$ 是層索引），就等於讓每個尺度有自己的步長；這與 CEqM 的單一 $m$ 不同，因為不同層的能量尺度本來就不同。可檢驗的預測是：多層 $m_\ell$ 會讓 early-layer 的能量在後期自動關閉，效果類似 classifier-free guidance 的 layer-wise 版本。[7]

**四、用 $m$ 當 JEPA predictor 的停止準則。** JEPA 的 predictor 輸出位移向量 $\hat z_{t+1}-z_t$，本質上就是一個不含時場；若把它寫成 $m_\phi(z_t)\nabla E_\phi(z_t)$，$m_\phi$ 就可以當「還需要預測多少」的標量。這在規劃上有直接用途：$m_\phi$ 小的狀態代表「已到吸引子」，可以提早停止 rollout，或當作 subgoal 的候選。本庫 2026-11 的 CWM 用 $\rho_z$ 當殘差搬運的門控，$m_\phi$ 可以是同一位置的另一個讀數。[22]

**五、VAR 的逐尺度煞車。** VAR 的 next-scale 生成天然有「尺度」這個軸：粗尺度負責佈局、細尺度負責紋理。若把 $m$ 寫成 $m_s(z)$（$s$ 是尺度索引），就可以讓粗尺度在佈局完成後自動減速，把算力留給細尺度——這與本庫 2026-11 的 G-STAR（容量代數）與 Any-Order-AR（順序自由）是互補的。可證偽的預測是：在固定 token 預算下，$m_s$ 的衰減曲線應該與「哪個尺度開始出現高頻細節」對齊；若不對齊，則煞車只是全域步長。更進一步，CEqM 的不對稱是秩二的，這意味著可以在注意力上加一個**秩二修正**（沿 $\nabla E$ 與 $\nabla m$ 的兩個方向），這是比 per-head 溫度更結構化的 attention modulation。[23] [24]

**六、zero-shot 組合的兩個未測變量。** 論文只組合能量、不組合增益：$E_c$ 用 $w=2$ 相加，但取樣時仍用被組合查詢的 $m_\theta$。如果組合後的場應該寫成 $m_c\nabla E_c$，那 $m_c$ 該取哪一個？三種自然選擇（各分量 $m$ 的加權平均、$E_c$ 自己的 $m$、或 $\prod m_i^{w_i}$）會給出不同的組合行為。這是一個便宜且有意思的消融，也能檢驗「增益是否攜帶語義」。[1]

**七、更豐富的分解，對照 Projected Energy Matching。** 若 CEqM 的殘差確實來自等級項，那麼在 $F=m\nabla E+\omega$ 中加入一個低秩的 $\omega$（例如由 $\nabla\hat\gamma$ 與 $\partial_\gamma\nabla\Psi_\gamma$ 張成）應該能把 B/2 的 1.5 FID 再往下推。反之，如果加了 $\omega$ 卻沒有改善，就說明剩下的差距不在表達能力，而在優化或資料。這是一個乾淨的雙向實驗，而且可以直接借用 Projected Energy Matching 的「把能量擬合到無約束速度教師」的做法。[16]

**八、與「幾何之噪」的定量對接。** Sahraee-Ardakan 等人證明自主模型的生成是邊際能量上的黎曼梯度流，且隱含的共形度量把 $1/t^p$ 奇異性抵銷。CEqM 的 $m^{-1}I$ 度量在形式上完全對應，但兩邊都沒有量測「學到的 $m$ 與理論共形因子 $S/q$ 的差距」。把 CEqM 訓練好的 $m_\theta$ 與用 $\sigma$-條件模型估出的 $S/q$ 畫在同一張圖上，就能知道 EqM 的收縮式插值到底讓共形因子偏移了多少——這是把兩條理論線縫起來的實驗。[15]

最後給一個整體判斷：這篇論文是「參數化層面的修正」，不是「新生成範式」。它的價值在於把 EqM 的兩種參數化放回同一個損失函數下比較，並證明差異可以被一個純量吸收；它的弱點在於尺度、種子與「能量語義」三件事都沒有被真正解決。以本庫的閱讀脈絡，我把它歸在「EBT 的參數化補丁」而非「EBT 的替代方案」——如果之後有人把 $m$ 接到 TEM 的多層能量或 EBR 的收斂項上，這篇會變成一個必引的基礎；如果沒有人接，它就是一個漂亮但小尺度的幾何觀察。

## References

[1]: https://arxiv.org/abs/2611.36846 "Give Me a Brake! Bridging Implicit and Explicit Energy Landscapes with Conformal Equilibrium Matching — arXiv"
[2]: https://arxiv.org/html/2611.36846v1 "Give Me a Brake! full paper, version 1 — arXiv HTML"
[3]: https://arxiv.org/abs/2510.02300 "Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models — arXiv"
[4]: https://arxiv.org/abs/2612.01437 "Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression — arXiv"
[5]: https://arxiv.org/abs/2611.40234 "MEROS: The More a ViT Sees, the Less Precise It Needs to Attend — arXiv"
[6]: https://arxiv.org/abs/2612.01558 "Paintscope: Every Layer Holds a Picture — arXiv"
[7]: https://arxiv.org/abs/2610.31889 "Scaling Transformer Energy-based Models For High Quality Image Synthesis — arXiv"
[8]: https://arxiv.org/abs/2611.08977 "Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model — arXiv"
[9]: https://arxiv.org/abs/2611.34801 "Guidance as Variance Matching — arXiv"
[10]: https://arxiv.org/abs/2511.22991 "Guiding Visual Autoregressive Models through Spectrum Weakening — arXiv"
[11]: https://arxiv.org/abs/2611.26627 "RL Post-Training in Diffusion Transformers Is Activation Steering — arXiv"
[12]: https://arxiv.org/abs/2504.10612 "Energy Matching: Unifying Flow Matching and Energy-Based Models for Generative Modeling — arXiv"
[13]: https://arxiv.org/abs/2602.18428 "The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning — arXiv"
[14]: https://arxiv.org/abs/2502.13129 "Is Noise Conditioning Necessary for Denoising Generative Models? — arXiv"
[15]: https://neurips.cc/virtual/2026/poster/151751 "The Geometry of Noise — NeurIPS 2026 poster page"
[16]: https://arxiv.org/abs/2607.07749 "Projected Energy Matching for Generative 3D Priors — arXiv"
[17]: https://arxiv.org/abs/2605.05530 "Energy Generative Modeling: A Lyapunov-based Energy Matching Perspective — arXiv"
[18]: https://arxiv.org/abs/2605.23128 "pi_0-EqM: Equilibrium Matching for Closed-Loop Vision-Language-Action Control — arXiv"
[19]: https://arxiv.org/abs/2608.14706 "Equilibrium Forcing: Adaptive Video Generation Without Noise Conditioning — arXiv"
[20]: https://arxiv.org/abs/2209.12753 "On Investigating the Conservative Property of Score-Based Generative Models — arXiv"
[21]: https://arxiv.org/abs/2206.01714 "Compositional Visual Generation with Composable Diffusion Models — arXiv"
[22]: https://arxiv.org/abs/2611.24778 "Counterfactual World Models: JEPAs That Reason About What If — arXiv"
[23]: https://arxiv.org/abs/2611.28402 "Plan Big, Paint Small: Semantic-Aware Computation Allocation for Efficient Autoregressive Video Generation — arXiv"
[24]: https://arxiv.org/abs/2611.24738 "Jeveration: System One Models Now Generate — arXiv"
