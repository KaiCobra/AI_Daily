# AI Daily

## 2026-12-16｜360°-JEPA: Latent Prediction Is All You Need：把相機旋轉在球面上的「保面積雙射」變成不需要深度、不需要遮擋推理的自監督預測目標——1.5 GPU 小時把凍結的平面 ViT 變成旋轉穩健的全景表徵，推論成本不變

## 論文基本資料

- **論文標題**：360°-JEPA: Latent Prediction Is All You Need
- **作者**：Yao Zhang<sup>1,2,8</sup>、Shijie Lian<sup>3,2,8</sup>、Bin Yu<sup>4,2,8</sup>、Haishan Liu<sup>5,2,8</sup>、Changti Wu<sup>6,2,8</sup>、Hang Phung<sup>9</sup>、Zheng Hu<sup>2</sup>、Kai Hu<sup>8</sup>、Yichao Du<sup>8</sup>、Zhirui Zhang<sup>8</sup>、Zhaoyang Zeng<sup>8</sup>、Yu Wu<sup>1,†</sup>、Kai Chen<sup>2,7,8,†</sup>（專案頁另列 Ruoqi Yang、Tao Luo；<sup>†</sup>為通訊作者；第一作者郵件標註「Work done during internship at DeepCybo」）
- **機構**：Wuhan University、Zhongguancun Academy、Huazhong University of Science and Technology、Harbin Institute of Technology、Nanjing University、East China Normal University、Zhongguancun Institute of Artificial Intelligence、DeepCybo、SCUT
- **發表形式**：arXiv 預印本，arXiv:2612.22573v1 [cs.CV]，2026-12-14 提交；44 頁、雙欄、無 Comments、無 journal reference，**未經同儕審查**
- **授權**：arXiv 非獨佔分發授權（nonexclusive-distributive 1.0）
- **專案頁**：<https://deepcybo-physai.github.io/360-JEPA/>；程式碼尚未釋出（作者在 X 上表示「will open-source」）
- **模型**：學生＝未改動的預訓練 ViT（V-JEPA 2.1-L、DINOv3-L 等）；預測器＝12 層、寬 384、12 頭的 ViT-L predictor；教師＝同一網路的 EMA 副本，在較高解析度（$384\times768$，$24\times48$ token 網格）上計算
- **訓練資料**：85k 全景清單（Holo360D 35,437、SUN360 24,632、Structured3D 18,000、Matterport3D 6,931），全部以 SHA-256 驗證互不重複；主評測為 Stanford2D3D，跨資料集測試為 Structured3D、Matterport3D、SynPASS、DensePASS、Deep360
- **關鍵詞**：panoramic representation learning、omnidirectional vision、JEPA、self-supervised learning、spherical geometry、ray-aligned transport

## 為何選它

今天先把 arXiv cs.CV 在 12-14/12-15 的新投稿（419 筆）與 Hugging Face Papers trending 掃過，再用 repo 既有 254 篇解析去重（Code as Pixels、CaP、Atlas、DPC、DF、DeepSink、ProbFormer、Sphere Encoders 等都已寫過），最後依「作者／機構、方法的可遷移性、實驗可信度、與你偏好軸（JEPA、能量式模型、VAR、training-free、attention modulation、zero-shot）的契合度」排序。

候選與取捨如下。**Not All Prompt Tokens Should Paint**（2612.22461，中山大學 × ByteDance × 清華深研院，Liang Lin）追蹤 T2I 的「輔助 token 洩漏」（畫家名會帶出不想要的人物），並提出免訓練的 temporal／channel routing，與你的 attention modulation 興趣非常契合；但數學內核薄（主要是注意力遮罩與排程的消融）、實驗只有 GenEval 子集，且它本質上是「提示詞工程 + 機制探測」，留作明天的候選。**Qwen-SVG**（HF trending 88 分）、**HiDream Video**、**Vidu S3** 都是大廠產品式報告，數學與可證偽性較弱。**INTACT**（Zhejiang University，JEPA）與 **Just-in-Time Worlds**（agentic world model）相關但偏具身／生成影片。**360°-JEPA** 勝出：第一，它是 JEPA 主線的最新一篇，而且把 JEPA 的「預測什麼、在哪個座標系預測」拆成可消融的幾何變數；第二，它的數學是**精確的**（球面上的 SO(3) 旋轉是保面積雙射，射線對應不需要深度），你可以在紙上完整驗算；第三，實驗規模大（39 個 checkpoint、16 個骨幹、6 個 DINOv3 規模到 6.7B）、三個 seed 的關鍵消融、且有可證偽的成本數字；第四，作者群來自 InternVL 團隊（Kai Chen、Zhaoyang Zeng），第一作者是武漢大學的實習生，題目明確挑戰「球形卷積／多任務偽標籤」兩條既有路線。

## 背景／相關研究

**JEPA 這條線。** 自監督表徵學習（SimCLR、MoCo、SimSiam、DINO、iBOT、MAE）多半在**像素空間或圖像層級**對比／重建；LeCun 的 position paper（2022）與 I-JEPA（Assran 等，2023）把預測搬到**表徵空間**：學生看到被遮的 context，預測 EMA 教師在被遮位置的**特徵**，避開「像素細節不可預測」的問題。V-JEPA 把它擴到影片，V-JEPA 2.1（Mur-Labadia 等，ECCV 2026，arXiv:2603.14482）加入多層特徵與稠密預測，讓密集任務（分割、深度）也能直接用。LeJEPA（Balestriero & LeCun，arXiv:2511.08544）則用 SIGReg 把嵌入推向各向同性高斯，理論上保證避免崩塌。repo 裡已寫過的 DPC、Short-Hops、UniJEPA、UMM-JEPA 都在 JEPA 的變體上打轉：DPC 把梯度切分，Short-Hops 討論長程規劃，UniJEPA 統一光度／時間預測。

**全景（omnidirectional）表徵這條線。** 傳統做法有兩條：一是把球面對稱性做進骨幹（球面卷積、調和域卷積、二十面體網格上的 gauge-equivariant attention，例如 EquiSSL（Zhou 等，2026）），幾何上優雅，但**放棄了從網路規模平面 ViT 初始化的能力**；二是保留平面 ViT，改用切線透視圖（tangent images）或立方體六面投影，或像 MTPano（Zhang 等，ACM MM 2026，arXiv:2602.05330）那樣，用語義／深度／法向的專家用透視切線視角產生偽標籤再蒸餾。前者語義能力弱（Table 2 中 EquiSSL 的直立 mIoU 只有 7.70），後者成本高且繼承透視教師的「正立偏見」。第三條是「改變採樣位置」（SphereNet）與「混合等距柱狀／立方體特徵」（BiFuse、OmniFusion、360MonoDepth），多用在特定任務。

**表徵的等變性與搬運。** SIE（Garrido 等，2023）把不變與等變子空間拆開，seq-JEPA（Ghaemi 等，2025）預測跨觀察-變換序列。與本篇最接近的精神在於：**變換本身可以被寫進預測目標**（把教師的特徵沿著物理射線搬到學生的座標系），而不必用「加權不變性損失」或「架構上的群卷積」。

**與 repo 已有文章的關係。** Sphere Encoders（S3，2026-12-15）用球面均勻性做**生成**（把高噪聲視角壓縮到一步）；360°-JEPA 用球面的**射線雙射**做**表徵對齊**，兩篇都建立在「球面旋轉不產生遮擋」這個同一幾何事實上。Atlas（2026-12-12）的 RICE 把相機寫成注意力裡的相對變換 $q_iT_i^{-1}$、$k_jT_j^{\top}$，與本篇「用已知旋轉搬運目標」是同一個幾何的兩種用法（前者用於生成，後者用於自監督）。

**與 repo 其他條目的呼應。** **RigAttn（2026-12-09）** 把共享注意力寫成「把鄰居相機的 key 重新標記到它的射線在讀者畫面中會落到的位置」——這正是本篇「沿物理射線搬運目標」的**注意力版**：RigAttn 是免訓練的推論期幾何校正，360°-JEPA 是訓練期的幾何對齊；兩者放在一起看，本篇延伸線索中的「以相對旋轉注意力取代雙線性插值」就有一個現成的實作骨架。**SpheRoPE（2026-07-24）** 用球面 RoPE 的頻譜分離（低頻 3D 笛卡爾座標 + 高頻諧波量化）做免訓練的零樣本 360° 全景生成，與本篇同屬「球面幾何 × 注意力位置」這一條線，但前者用於**生成**、後者用於**表徵**。repo 裡的 JEPA 家族（**DPC、Short-Hops、UniJEPA、VL-JEPA、A-JEPA、Causal-JEPA、UMM-JEPA、Counterfactual World Models、LeJEPA World Model、JEPA-Guided Diffusion**）大多研究「預測什麼」（時間、動作、模態）或「怎麼穩定」（梯度切分、SIGReg、殘差搬運）；本篇則是「**在哪個座標系預測**」，是這一族裡少見的「群作用」視角。

## 核心貢獻

第一，**用一個極簡目標讓平面預訓練編碼器學會 360° 幾何**。學生 ViT 吃被遮、被隨機旋轉的 ERP 全景（$256\times512$），預測器沿著**同一條物理射線**預測 EMA 教師（在正立座標系、$384\times768$）的稠密表徵。不需要球形算子、不需要任務偽標籤、不需要像素重建、不需要額外的關係／正則項；85k 全景跑一遍，DINOv3-L 只要 1.2–1.5 GPU 小時、峰值 VRAM $<10$ GiB，推論成本完全不變（335.81 GFLOPs）。

第二，**兩個正交互補的幾何旋鈕**：目標參數化（連續嵌入 $C$ vs. 學習的原型分佈 $P$）決定「哪類下游屬性線性可讀」（$P$ 偏語義分割、$C$ 偏深度／法向／稠密射線對應）；跨幀射線搬運（$R_T\neq R_S$）則決定「旋轉穩健性」，兩者以近似無交互的方式疊加。

第三，**拆出「可見射線」的機制**：對傾斜穩健性貢獻最大的是**跨幀預測已經看得見的射線**（在 V-JEPA 2.1-L 上，$+13.65$ 的旋轉 mIoU 裡有 $+13.06$ 來自可見射線的搬運），因為它直接懲罰「投影造成的特徵漂移」；遮擋（被遮射線）的補全只貢獻剩下的 $+0.59$。

第四，**跨架構與跨規模的普遍性**：同一配方讓 16 個骨幹中的 15 個旋轉分割變好（最多 $+17.25$ mIoU），6 個 DINOv3 規模（21M 到 6.7B）單調縮放，7B 時正立／旋轉 mIoU 為 $54.98/54.49$，把方向落差壓到 $0.49$ 點；甚至能把 MTPano 這類任務蒸餾的全景編碼器再往上推（極區 mIoU $+25.5$–$26.1$）。

第五，**新的評測基準 360RepBench 與 PanoEnhance-10K**：14 條軌道（十個下游任務加四個幾何診斷），39 個凍結 checkpoint 的排行榜，以及 30,000 對室外全景的去雨／去霧／去噪資料。

![360°-JEPA Figure 1：全景上的多任務結果。由一個凍結、經 360°-JEPA 適配的編碼器讀出物件偵測、實例分割、語義分割、深度、法向、去雨／去霧、點雲重建、姿態、旋轉分割與場景分類；不需要額外的球形架構或任務偽標籤。](../../../../asset/2026-12-16-360JEPA/j360_fig1_teaser.jpg)

## 技術方法

### 3.1 為什麼是「精確的」：球面上的旋轉是保面積雙射

全景把單一光心看到的所有方向記成 $I:\mathbb{S}^2\to\mathbb{R}^3$。3D 相機旋轉 $R\in\mathrm{SO}(3)$ 只會改變**觀察的座標系**，不會露出新的表面、也不會被遮擋，每條方向在物理上都是同一條射線；差別只在等距柱狀投影（ERP）的 2D 網格上，內容沿著經度接縫平移、赤道內容被壓到極區。這是本篇的幾何基礎：**任何旋轉都定義一個已知的、封閉式的雙射 $u\mapsto Ru$，不需要深度、不需要運動估計、也不需要對應估計**。對比之下，透視影片或多視角影像要把兩個視角連起來，必須處理深度、相機平移與遮擋，這正是 JEPA 過去「必須預測不可見區域」的原因。

![360°-JEPA Figure 3：整體架構。學生編碼 $256\times512$ 的遮罩＋旋轉全景，透過輕量 transformer predictor 預測稠密目標；EMA 教師在 $384\times768$ 的正立座標系（$R_T$）編碼完整全景，以 $R_T^{-1}R_S u_i$ 把學生的每一格映回教師網格，做面積加權的連續嵌入匹配（C）或原型分佈匹配（P）。部署時只保留凍結的學生編碼器。](../../../../asset/2026-12-16-360JEPA/j360_fig3_overview.jpg)

### 3.2 射線對應與目標：Eq.(1)–(3)

記學生與教師的相機座標系為 $R_S,R_T\in\mathrm{SO}(3)$，使 $I_{R_S}(u)=I(R_Su)$。學生第 $i$ 個 patch 的射線 $u_i\in\mathbb{S}^2$，對應教師座標系裡的**同一條物理射線**

$$
u_i^{T}=R_T^{-1}R_S\,u_i .
$$

以經度 $\lambda$（$-\pi\le\lambda<\pi$）、緯度 $\phi\in[-\pi/2,\pi/2]$ 表示 $u\in\mathbb{S}^2$，ERP 的歸一化座標是

$$
\pi(u)=\left(\frac{\lambda}{2\pi}+\frac12,\;\frac12-\frac{\phi}{\pi}\right)\in[0,1)^2,
$$

並在 $\lambda=\pm\pi$ 處週期性接縫（wrap）。教師的通道正規化 token 網格為 $Z_T$，則學生第 $i$ 格對齊到的連續目標是「接縫環繞的雙線性插值 + LayerNorm」：

$$
t_i=\mathrm{LN}\!\left(\mathrm{bilinear}\big(Z_T,\;\pi(R_T^{-1}R_S u_i)\big)\right).
$$

這個式子有兩個值得注意的地方。第一，**同一條射線的對應是連續的**，所以學生與教師網格解析度不必相同（學生 $16\times32$、教師 $24\times48$）。第二，**被遮的射線與可見的射線用同一個映射**：對被遮的位置，這是一個「從 context 補全」的任務；對可見的位置，這是一個「抑制投影漂移」的任務，後者是本篇的核心發現（見 4.3）。

![360°-JEPA Figure 2：球面上的預測任務設計。(a) context 的支援集（分散區塊 vs. 連續球冠）；(b) 目標支援集（可見、近處隱藏、遠處隱藏，按與 context 邊界的角距離分層）；(c) 座標系（教師與學生同向 vs. 跨向，由物理射線對應連結）。](../../../../asset/2026-12-16-360JEPA/j360_fig2_task.jpg)

### 3.3 ERP 的畸變：面積測度與 Jacobian 各向異性（Eq.(4)）

遠離接縫與極點時，把教師射線映回學生 ERP 座標定義了一個光滑的座標變換 $\Phi_R=\pi\circ R_T^{-1}R_S\circ\pi^{-1}$。因為 $R_T^{-1}R_S$ 保球面立體角 $d\Omega=\cos\phi\,d\phi\,d\lambda$，學生緯度 $\phi_S$ 映到教師緯度 $\phi_T$ 的 $2\times2$ Jacobian $D\Phi_R$ 的行列式是

$$
\big|\det D\Phi_R(u_i)\big|=\frac{\cos\phi_S}{\cos\phi_T}.
$$

令奇異值 $\sigma_1\ge\sigma_2>0$，局部變形可拆成「各向異性拉伸」與「網格面積縮放」兩項：

$$
\kappa_{\mathrm{shape}}(u_i;R)=\log\!\left(\frac{\sigma_1}{\sigma_2}\right),\qquad
\kappa_{\mathrm{area}}(u_i;R)=\big|\log(\sigma_1\sigma_2)\big| .
$$

當 $|\phi_S|\to\pi/2$ 時 $\cos\phi_S\to0$，$\kappa_{\mathrm{shape}}$ 急遽增大：靠近極點的一個 $16\times16$ 學生 patch 在球面上對應一個被拉長的經度楔形，映到正立教師卻只是一個緊湊的赤道鄰域。這正是「極區 mIoU 崩塌」的幾何來源，也是後面用 $\kappa_{\mathrm{shape}}$ 把測試射線分五等分的依據。

### 3.4 目標函數：立體角加權 + 連續／機率兩種參數化（Eq.(5)–(7)）

在歸一化的 $\mathrm{SO}(3)$ 不變測度 $d\mu=\frac{1}{4\pi}\cos\phi\,d\phi\,d\lambda$ 下，均勻 ERP 網格單元的面積權重正比於 $w_i=\cos\phi_i$。對任意射線子集 $S\subseteq C\cup M$（$C$ 為可見、$M$ 為被遮），以求積平均近似球面積分：

$$
D(S)=\frac{\sum_{i\in S}w_i\,\ell_i}{\sum_{i\in S}w_i},\qquad
\mathcal{L}=D(M)+\lambda\,D(C),\qquad \lambda=0.5 .
$$

這個 $\cos\phi$ 權重很關鍵：極區的網格列數在 ERP 上很密，但立體角很小；如果逐像素平均，極區會壓倒赤道。**注意這也意味著論文的「極區大幅改善」是在低權重的情況下取得的。**

**連續潛在預測（360°-JEPA-C）**：預測器直接回歸教師特徵（detach），用 $\ell_1$ 損失：

$$
\ell_i^{\mathrm{C}}=\frac{1}{d}\big\|p_i-\mathrm{sg}(t_i)\big\|_1 .
$$

**機率潛在預測（360°-JEPA-P）**：預測器輸出與教師特徵各自通過 online prototype head（DINO/iBOT 式的 centering 與 temperature sharpening，無語意標籤），映射成 $K=8192$ 個學習原型的分佈 $q_i^{S},q_i^{T}\in\Delta^{K-1}$：

$$
\ell_i^{\mathrm{P}}=-\sum_{k=1}^{K}\mathrm{sg}(q_{ik}^{T})\log q_{ik}^{S}.
$$

受控因子實驗中，P 與 C 共享完全相同的初始化、遮罩、優化器、predictor，只差在 prototype 投影頭與損失；全局 [CLS] 損失也被拿掉，以確保比較乾淨。

### 3.5 為什麼「一個目標就夠」：等距搬運與三角不等式（Eq.(8)）

令 $(U_Rh)(u)=h(Ru)$ 為球面場在 $R\in\mathrm{SO}(3)$ 下的搬運。因為 $R$ 是雙射且 $\mu$ 是 $\mathrm{SO}(3)$ 不變的，$U_R$ 是等距同構：$\|U_Rh\|_{L^1(\mu)}=\|h\|_{L^1(\mu)}$。對任意兩個相機朝向 $R,R'$ 產生的預測場 $P_R,P_{R'}$ 與共同的（detach）正立教師場 $T$，等距性與三角不等式給出

$$
\big\|U_R^{-1}P_R-U_{R'}^{-1}P_{R'}\big\|_{L^1(\mu)}\;\le\;
\big\|P_R-U_RT\big\|_{L^1(\mu)}+\big\|P_{R'}-U_{R'}T\big\|_{L^1(\mu)} .
$$

也就是說：**把任意朝向的預測都拉向同一個正立教師場，就給出了「不同朝向之間預測差異」的上界**，離散 ERP 求積與接縫環繞插值只是這個連續目標的近似。這個界解釋了為什麼「同一個目標」可以處理整個 SO(3) 而不用為每個群元素訓練一個頭。

但作者自己也指出一個重要的細節：這個界只約束**預測器輸出** $P_R=g_\phi(f_\theta(\cdot))$，在丟棄 $g_\phi$ 後，**不能從代數上保證**凍結編碼器 $f_\theta$ 本身是等變的。因此他們在 5.3.1 與 5.4 用「無預測器的凍結編碼器」直接測量不同緯度帶、不同 Jacobian 各向異性分位下的特徵一致性（Table 7、Fig. 5）。

### 3.6 訓練設定

85k 清單一次掃過 $2{,}656$ 步、$84{,}992$ 次呈現；AdamW，全域 batch 32，編碼器 lr $2\times10^{-5}$、預測器 lr $10^{-4}$，weight decay $0.04$，教師 EMA momentum 固定 $0.996$。預設用四區塊（quadrant）遮罩，讓 512 個學生 patch 中一半（256）可見。DINOv3-L 版本重複 seeds 42/43/44，報告平均與樣本標準差；V-JEPA 2.1-L 的關鍵單元亦然。預設 $R_S$ 從「以 $\mathbb{S}^2$ 上均勻軸、旋轉角 $\theta\sim\mathcal{U}[0^\circ,90^\circ]$」抽（重力導向的室內／街道場景），對需要完全倒立不變性的 6-DoF 設定則用 $R_S\sim\mathrm{Haar}(\mathrm{SO}(3))$。

## 實驗結果

### 4.1 主表：Table 2，85k 一次性暴露下，與其他 SSL 目標比較

![360°-JEPA Table 2：相同 85k 一次性暴露、相同 ViT-L 學生下，與 EquiSSL、MAE、iBOT、iBOT+MAE、Vanilla JEPA、Upright same-frame JEPA、Shared-rotation JEPA 的比較。V-JEPA 2.1-L 上標星號者為三個 seed 平均；DINOv3-L 為三個 seed 平均 ± 標準差（感知與姿態軌道）。](../../../../asset/2026-12-16-360JEPA/j360_tab2_ssl.jpg)

| 編碼器／目標 | 直立 | 旋轉 | 落差(%) | 極區 | Match(°) | Room R@1 | Depth δ1 | Scene | PCK@.10 |
|---|---|---|---|---|---|---|---|---|---|
| EquiSSL（100 epoch） | 7.70 | 7.34 | 4.59 | 5.85 | 7.97 | 15.45 | 34.60 | 43.70 | 52.61 |
| V-JEPA 2.1-L（未適配） | 43.26 | 28.88 | 33.24 | 3.66 | 64.07 | 4.40 | 69.99 | 86.33 | 76.18 |
| ＋Masked RGB（MAE） | 43.78 | 30.43 | 30.49 | 4.94 | 46.37 | 9.62 | 69.02 | 86.06 | 77.42 |
| ＋Same-frame iBOT | 46.06 | 33.34 | 27.62 | 4.60 | 45.06 | 4.34 | 71.08 | 87.94 | 76.67 |
| ＋Vanilla JEPA | 43.08 | 30.68 | 28.78 | 3.82 | 60.50 | 4.88 | 65.72 | 86.86 | 73.95 |
| ＋Upright same-frame JEPA | 45.86 | 34.79 | 24.14 | 5.35 | 54.02 | 2.71 | 72.68 | 87.22 | 77.50 |
| ＋Shared-rotation JEPA（$R_T=R_S$） | 44.55 | 33.04 | 25.84 | 5.95 | 58.12 | 2.10 | 71.65 | 85.97 | 77.01 |
| ＋**360°-JEPA-P** | 47.72 | 44.06 | 7.67 | 34.54 | 20.32 | 33.47 | 73.41 | 88.38 | 76.84 |
| ＋**360°-JEPA-C** | 48.18 | 46.69 | 3.09 | 38.65 | 19.47 | 41.46 | 74.40 | 88.20 | 77.42 |
| DINOv3-L（未適配） | 51.00 | 46.08 | 9.64 | 19.72 | 43.06 | 35.77 | 67.25 | 84.99 | 77.42 |
| ＋Same-frame P | 52.02±0.51 | 50.33±0.84 | 3.25±1.04 | 39.97 | 41.55 | 37.06 | 75.14±1.42 | 87.04±0.15 | 76.76±0.14 |
| ＋Same-frame C | 51.47±0.34 | 48.85±0.43 | 5.08±0.22 | 35.42 | 43.75 | 34.96 | 77.62±0.80 | 86.51±0.41 | 75.52±0.38 |
| ＋**360°-JEPA-P** | 52.38±0.26 | 51.54±0.61 | 1.60±0.67 | 46.78 | 29.76 | 44.44 | 76.33±0.99 | 86.68±0.41 | 77.01±0.62 |
| ＋**360°-JEPA-C** | 51.60±0.19 | 50.04±0.22 | 3.02±0.63 | 45.36 | 26.99 | 45.87 | 78.19±0.10 | 85.52±0.46 | 75.35±0.52 |

幾個讀法。**第一，幾何對稱性不是數值本身。** EquiSSL 的射線匹配誤差只有 $7.97^\circ$（甚至優於本篇的 $19$–$30^\circ$），但語意分割只有 $7.70$ 直立 mIoU——把球形對稱做進骨幹，代價是丟掉網路規模預訓練帶來的語意能力。**第二，一般 SSL 目標對傾斜無解。** MAE、iBOT、Vanilla JEPA 的旋轉 mIoU 都在 $30$–$33$，極區 $<5$；連「同幀旋轉增強（$R_T=R_S$）」也只有 $33.04$ 旋轉 mIoU，說明**單純的旋轉增強不等於幾何對齊**。**第三，加上射線搬運之後**，V-JEPA 2.1-L 的旋轉 mIoU 從 $28.88$ 到 $46.69$（$+17.81$），方向落差從 $33.24\%$ 降到 $3.09\%$，極區 mIoU 從 $3.66$ 跳到 $38.65$（超過 $10$ 倍），射線匹配誤差從 $64.07^\circ$ 降到 $19.47^\circ$（$1.41^\circ$ 朝向誤差），$90^\circ$ 傾斜的跨相機房間檢索從 $4.40\%$ 到 $41.46\%$。**第四，DINOv3-L 的增益更精緻。** 同幀適配幾乎不動射線匹配（$41.55^\circ$ / $43.75^\circ$ vs. $43.06^\circ$），跨幀後 P 把極區 mIoU 從 $19.72$ 翻倍到 $46.78$，C 則把線性探測深度 $\delta_1$ 從 $67.25$ 推到 $78.19\pm0.10$（$+10.94$ 點）。

### 4.2 因子實驗：Table 3，目標形式 × 座標系

![360°-JEPA Table 3：DINOv3-L 的 $2\times2$ 因子（P/C × Same/Cross），三個 seed 平均 ± 標準差，固定 epoch-8 線性／ridge 讀出頭。](../../../../asset/2026-12-16-360JEPA/j360_tab3_factorial.jpg)

從同幀到跨幀，旋轉 mIoU 在 P 上增加 $+1.21\pm1.02$、在 C 上增加 $+1.19\pm0.52$（seed 內配對差），兩者的交互項只有 $-0.02\pm0.93$，方向落差幾乎減半（P：$3.25\%\to1.60\%$；C：$5.08\%\to3.02\%$）。把目標參數化換掉，則主要影響「哪類任務的線性可讀性」：跨幀平均下，連續預測相對機率預測讓直立／旋轉 mIoU 各降 $0.66\pm0.28$ 與 $1.49\pm0.55$，但讓 Stanford 的線性深度 $\delta_1$ 升 $2.16\pm0.79$（六項法向指標全改善）。**結論：目標形式與幾何搬運是兩個正交的旋鈕**，前者管語意 vs. 幾何的可讀性，後者管旋轉穩健性。

Table 4 則比較五種球面任務幾何（V-JEPA 2.1-B，100k 全景）：Vanilla JEPA、球冠 context、近／遠邊界外推、立方體→ERP 的跨投影，以及本篇的稠密跨旋轉。稠密跨旋轉在直立（$42.84$）、旋轉（$38.33$）與深度（$71.55$）上全部最佳；「近邊界外推」比「遠邊界外推」好（$40.20$ vs $37.56$ 直立 mIoU），因為近處的補全可以由鄰近 context 決定。

### 4.3 可見 vs. 隱藏射線：機制（Table 5、Table 7、Fig. 4、Fig. 5）

![360°-JEPA Table 5：被遮目標與可見目標各自「同幀／跨幀」的 $2\times2$（上）與監督範圍消融（下），V-JEPA 2.1-L、三個 seed 平均。](../../../../asset/2026-12-16-360JEPA/j360_tab5_visible.jpg)

這是全篇最有洞察力的一組數字。**只搬運可見目標**就能把旋轉 mIoU 從 $33.04$ 推到 $46.10$（$+13.06\pm0.80$），超過只搬運被遮目標的 $+8.99\pm0.96$（$42.03$）；而可見目標已經跨幀後，再搬被遮目標只多 $+0.59\pm0.38$。按旋轉軸拆解更清楚：繞 yaw 的 $\pm90^\circ$ 只增加 $+3.49$ 點，而讓赤道內容被壓進極區的兩個水平軸傾斜，分別增加 $+33.95$ 與 $+34.57$ 點。作者給的解釋是：教師看到整顆球，學生只看到 context，教師在可見射線上的特徵已經吸收了全局上下文，而**局部表面在兩張 ERP 之間經歷非線性 2D 扭曲**，因此「在可見射線上預測跨幀的教師特徵」就是**直接懲罰投影造成的特徵漂移**。這與傳統「遮擋補全」是完全不同的訊號。類別層面也一致：$x$ 軸傾斜下，天花板／牆／地板三個布局類別增加 $+55.09$ IoU，其餘十個物件類別增加 $+26.55$ 點。

另一個乾淨的拆解在 Discussion：把遮罩率降到 $0\%$（每一格都看得見）時，把同幀目標換成跨幀目標，DINOv3-L 的旋轉分割仍從 $39.24\pm2.44$ 升到 $48.82\pm0.63$ mIoU；再加 $50\%$ 區塊遮罩，才補上全局上下文，到 $50.04\pm0.22$。也就是說「座標搬運」與「遮擋補全」在球面上是兩個互補的角色，前者不需要遮罩也能生效。

![360°-JEPA Figure 4：相機傾斜角 $0^\circ/30^\circ/60^\circ/90^\circ$ 下的深度穩健性（$\delta_1$、RMSE、AbsRel，三個 seed 平均）。同幀增強（Augmentation）在 $90^\circ$ 掉到 $\delta_1\approx 22$，跨幀 360°-JEPA 仍有 $\approx 57$；相對同幀增強，$60^\circ$ 與 $90^\circ$ 時深度 $\delta_1$ 分別提升 $+30.15$ 與 $+33.29$ 點。](../../../../asset/2026-12-16-360JEPA/j360_fig4_tilt.jpg)

![360°-JEPA Figure 5：DINOv3-L 對 ERP 畸變各向異性（$\kappa_{\mathrm{shape}}$ 五分位）的穩健性，與全 SO(3) 覆蓋。(a) 凍結編碼器的匹配射線餘弦；(b) 分割 mIoU；(c) 訓練旋轉分布從 yaw-only／$[0,90^\circ]$ 擴到 $[0,180^\circ]$／Haar 後的 mIoU。](../../../../asset/2026-12-16-360JEPA/j360_fig5_warp.jpg)



Table 7 用**無預測器的凍結編碼器**驗證「編碼器本身真的學到旋轉對齊」：極區帶（$60^\circ$–$90^\circ$ 緯度）裡，同幀與同旋轉增強讓 token 餘弦停留在 $0.682$–$0.706$（V-JEPA 2.1-L）／$0.704$–$0.732$（DINOv3-L），跨幀則提升到 $0.926$（V-JEPA 2.1-L）與 $0.827/0.882$（DINOv3-L，P/C），同時拉大對面子午線的鑑別邊界（$0.302\to0.423/0.392$）。把 $758{,}358$ 條測試射線按 $\kappa_{\mathrm{shape}}$ 分五等分（Fig. 5a–b），未適配 DINOv3-L 在最畸變的 $Q_5$ 從餘弦 $0.904$ 掉到 $0.621$、mIoU 從 $46.82$ 掉到 $32.94$、深度 AbsRel 從 $0.269$ 到 $0.395$；同幀適配在 $Q_5$ 也掉（$0.945\to0.726$ 等），但跨幀 C 維持 $0.967\to0.894$（比未適配高 $+0.274$），P 的分割 mIoU 從 $48.77\to48.98$（比初始化高 $+16.04$），也就是**在極端極區拉伸下完全消除準確率損失**。全 SO(3) 覆蓋（Fig. 5c）：訓練只用 yaw 或 $[0,90^\circ]$ 傾斜時，$180^\circ$ 倒立會出現斷崖（有界傾斜時 $180^\circ$ 只剩 $36.19$ mIoU）；改用 Haar 均勻抽樣後，DINOv3-L 在 $0^\circ$ 為 $52.68$、$90^\circ$ 為 $51.80$、$180^\circ$ 為 $50.76$、Haar 平均 $50.96$。

### 4.4 39 個 checkpoint 的 360RepBench 排行榜

![360°-JEPA Table 8：360RepBench 旗艦排行榜（39 個凍結 checkpoint，場景感知軌道 1–4、經度週期實例軌道 8–10、球面診斷軌道 11–14）。底部是三個宿主骨幹做一次無標籤 360°-JEPA 適配的前後配對。](../../../../asset/2026-12-16-360JEPA/j360_tab8_leaderboard.jpg)

這張表的價值在於「不同範式放在同一把尺下量」。**平面基礎編碼器**（C-RADIOv4-SO400M 在週期 Box／Mask AP 領先：$21.09/16.47$；DINOv3-L）直立很好，但極區崩塌（$17.55$、$19.72$）。**窄領域 3D／全景幾何專家**（PanoVGGT 線性深度 $87.11\%$、PaGeR 法向 $23.70^\circ$、EquiSSL 射線匹配 $7.97^\circ$）在自己那一格無人能敵，但語意分割（旋轉 mIoU $17.37$–$25.95$）與球面對應（$77.65^\circ$–$85.52^\circ$、傾斜檢索 $\le3.05\%$）全面崩塌。**適配後的宿主**：DINOv3-L＋360°-JEPA-P 取得通用 ViT 中最強的極區 mIoU（$46.78$，比 DINOv3-L 高 $+27.06$）與傾斜檢索（$45.87\%$）；C 把法向誤差從 $28.66^\circ$ 降到 $26.83^\circ$；V-JEPA 2.1-L＋C 取得 $88.20\%$ 場景 Top-1、$19.47^\circ$ 射線匹配、$1.41^\circ$ 朝向誤差。MTPano-140k／408k 這類**任務蒸餾宿主**加上一次 360°-JEPA-C（保守 lr $2\times10^{-6}$、2.37 GPU 小時）同時修復透視教師的朝向偏見（極區 $+25.51$／$+26.09$、旋轉 $+5.77$／$+6.09$、傾斜檢索 $+13.62$／$+16.53$）並提升直立幾何（MTPano-140k 的深度 $\delta_1$ 到 $84.09\%$、MTPano-408k 的法向誤差 $24.61^\circ$）。具體來說，MTPano-140k 的直立／旋轉／極區 mIoU 從 $52.68/46.05/15.00$ 變成 $53.19/51.82/40.51$，MTPano-408k 則是 $52.86/44.83/13.25\to53.08/50.92/39.34$。這是本篇第二個值得記住的發現：**任務偽標籤訓練出來的專家用編碼器，本身沒有解決極區問題，無標籤的射線預測反而能把它補上**。

### 4.5 跨架構泛化：16 個骨幹

同一配方（85k 一次、連續目標、跨幀）套到 16 個已釋出骨幹（V-JEPA 2.1、I-JEPA、DINOv3、DINOv2、DINO、iBOT、MAE、Depth Anything 3、VGGT-Ω、SAM 3.1、ResNeXt-101），**旋轉分割在 15/16 個骨幹上改善**：V-JEPA 2.1-L $+17.25$、VGGT-Ω $+17.00$、V-JEPA 2.1-B $+14.02$、I-JEPA-H/14 $+13.23$、DINOv2-B $+10.97$、SAM 3.1 $+9.32$、ResNeXt-101（卷積網路）$+6.54$；線性深度 $\delta_1$ 在 13/16 個上改善（DINOv2-L $+13.23$、VGGT-Ω $+11.43$）。唯一明顯的失敗是 Depth Anything 3-Large 1.1：旋轉 mIoU $17.55\to15.96$、深度 $\delta_1$ $44.48\to26.95$（$-17.53$）——一個已大量 3D 預訓練的模型被「平面 JEPA 適配」打亂了它原本的幾何先驗。另外 DINO-B、iBOT-B 的直立場景 Top-1 有明顯退步（$81.77\to71.31$、$85.25\to75.07$），說明**適配不是無代價的**。

### 4.6 規模化：Table 12 與 Fig. 16/17

![360°-JEPA Table 12：一次掃過 85k 的連續跨幀適配，在 DINOv3 六個規模（21M–6.7B）上的結果；$R_0$ 為未適配旋轉 mIoU，$\Delta_{C-S}$ 為三個 seed 的跨幀減同幀配對增益。](../../../../asset/2026-12-16-360JEPA/j360_tab12_scaling.jpg)

![360°-JEPA Figure 16：六個 DINOv3 規模在直立分割、旋轉分割、極區保留與球面稠密對應（面積加權中位角誤差）上的縮放曲線（對數參數軸）。](../../../../asset/2026-12-16-360JEPA/j360_fig16_scaling.jpg)

| DINOv3 規模 | 參數 | 未適配 $R_0$ | 同幀 R | 跨幀直立 | 跨幀旋轉 | 3-seed ΔC−S | 深度 δ1 | 極區 | Match(°) | Room R@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| ViT-S | 21M | 29.30 | 17.98 | 41.35 | 38.26 | +19.62±0.72 | 61.71 | 25.32 | 41.00 | 16.26 |
| ViT-S+ | 29M | 31.91 | 19.03 | 44.08 | 42.62 | +23.30±1.00 | 60.98 | 31.11 | 35.56 | 28.66 |
| ViT-B | 86M | 38.85 | 20.35 | 47.74 | 45.58 | +23.99±1.47 | 74.93 | 39.20 | 38.41 | 41.73 |
| ViT-L | 300M | 46.08 | 49.32 | 51.38 | 49.85 | +0.91±0.44 | 77.89 | 45.73 | 25.75 | 45.66 |
| ViT-H+ | 840M | 48.79 | 51.11 | 52.71 | 52.85 | +1.52±0.19 | 77.73 | 51.07 | 23.58 | 45.53 |
| ViT-7B | 6.7B | 50.42 | 51.93 | 54.98 | 54.49 | +2.98±0.36 | 82.12 | 51.68 | 9.39 | 51.90 |

每個規模都比自己的初始化好（旋轉 mIoU 增益 $+8.96$、$+10.71$、$+6.73$、$+3.77$、$+4.06$、$+4.07$），但「同幀 vs 跨幀」的配對差在小模型上極大（$+19.62$ 到 $+23.99$），到 300M 以上縮到 $+0.91$–$+2.98$——也就是說**大模型更「容易」適配，小模型更依賴正確的幾何目標**。7B 時旋轉 mIoU $54.49$ 只比直立 $54.98$ 低 $0.49$ 點，射線匹配誤差降到 $9.39^\circ$（兩次掃過後 $7.79^\circ$），傾斜檢索從 $16.26\%$ 到 $51.90\%$。作者用飽和冪律 $P(N)=P_\infty-AN^{-\alpha}$ 擬合五個 $<1$B 的點（留出 6.7B）：

$$
P_{\mathrm{upright}}(N)=55.318-2.385\,N^{-0.451},\quad
P_{\mathrm{rotated}}(N)=60.071-7.119\,N^{-0.277},\quad
P_{\mathrm{depth}}(N)=79.899-1.011\,N^{-0.774},
$$

外推到 6.7B 預測 $54.31$／$55.87$／$79.67$，實測落在 $0.67$／$1.38$／$2.45$ 點內。

![360°-JEPA Figure 17：三個 DINOv3 下游軌道的飽和冪律擬合與 6.7B 外推。](../../../../asset/2026-12-16-360JEPA/j360_fig17_powerlaw.jpg)

### 4.7 跨資料集、圖像復原與成本

Table 11 的跨資料集凍結探針測試顯示，V-JEPA 2.1-L 在 Structured3D（mIoU $+5.74$、深度 $+6.18$）、Matterport3D（$+1.90$／$+6.60$）、SynPASS／DensePASS（$+2.04$／$+3.30$ mIoU）、Deep360（深度 $+4.32$，RMSE 從 $203.29$ 降到 $183.06$ m）上全部優於初始化。但 DINOv3-L 在**戶外駕駛**上是退步的：DensePASS $38.74\to37.65$（P）／$36.41$（C），Deep360 深度 $\delta_1$ $9.36\to5.93$（P）／$7.04$（C）。這與 85k 清單以室內為主（Structured3D＋Matterport3D 佔 $25k$）一致：室內重的地表會讓戶外深度漂移；作者用十次掃過的保守排程（lr $2\times10^{-6}$ 或 EMA $0.9999$）把 Structured3D 的 mIoU 拉到 $52.58$、深度 $\delta_1$ 拉到 $84.19\%$，但 Deep360 的深度仍只有 $7.51$／$5.94$。

圖像復原（Table 9，PanoEnhance-10K）被當成「稠密資訊瓶頸」探針：只用 $16\times32$ 凍結特徵的座標解碼器，去雨／去霧／去噪的 WS-PSNR 分別為 $21.32$／$20.18$／$21.63$（C），只比 DINOv3-L 的 $20.97$／$19.98$／$21.21$ 高一點；去噪的 $21.63$ 甚至低於含噪輸入的 $29.62$ dB（這是 stride-16 patchify 的固有上限，不是方法問題）。加回 RGB skip connection 後可到 $32.40/24.63/33.48$ dB。**復原這一塊只有 0.2–0.4 dB 的增益，不應被當成主要賣點。**

成本方面：$256\times512$ 學生、無梯度 $384\times768$ 教師、零 warm-up、零離線偽標籤渲染；85k 一次掃過在 4×A100 上 $1.22$–$1.31$ GPU 小時（峰值 $8.34$–$9.06$ GiB），8×RTX PRO 6000 上 $1.51$ 小時，單張 RTX PRO 6000 上 $0.411$ 小時（$24.6$ 分鐘，$10.09$ GiB）。部署時丟掉預測器與教師，留下的是**未修改的學生 ViT**，成本與原本完全相同（$335.81$ GFLOPs，A100 上 BF16 中位延遲 $50.53$ ms）。

## 相關研究與引用情況

截至 2026-12-16，論文上線 2 天，Semantic Scholar 尚無引用列表，也尚無正式 venue（arXiv 只有 v1）；程式碼「將開源」但尚未發布。它的鄰近工作可以分成四組：

1. **JEPA 家族**：I-JEPA（Assran 等，2023）、V-JEPA（Bardes 等，2024）、V-JEPA 2.1（ECCV 2026）、LeJEPA（Balestriero & LeCun，2025，SIGReg）、data2vec（Baevski 等，2022，預測 contextualized teacher features）、SIE（Garrido 等，2023）、seq-JEPA（Ghaemi 等，2025）。本篇的「連續嵌入 vs. 原型分佈」對照，等同於把 I-JEPA 式回歸與 DINO/iBOT 式自蒸餾放在同一預測架構裡比較，這是少見的乾淨對照。
2. **全景表徵**：球面 CNN（Cohen 等，2018）、EquiSSL（Zhou 等，2026，gauge-equivariant attention）、MTPano（Zhang 等，ACM MM 2026）、BiFuse、OmniFusion、360MonoDepth、HoHoNet、SphereNet（Coors 等，2018）、tangent images（Eder 等，2020）、全景場景分析綜述（arXiv:2606.27745）。
3. **生成路線的球面**：Sphere Encoder／Sphere Encoder 2／Sphere Latent Encoder／TextSphere（repo 2026-12-15 的 S3 一族），把「球面均勻性」用於生成；本篇用「球面雙射」做表徵。
4. **相機與幾何在注意力裡**：Atlas 的 RICE（World Labs，repo 2026-12-12）把相對相機變換寫成 attention 的分數依賴，與本篇「用已知旋轉搬運目標」互為對偶；Aladdin、AlignVid（repo 2026-05-27）等 attention modulation 是訓練期的另一種「幾何/語意引導」。

它與這些工作的差別可以一句話說清：**EquiSSL 與 MTPano 把幾何「做進骨幹或做進偽標籤」；本篇只把幾何「做進目標的座標系」，骨幹完全不動，代價是 1.5 GPU 小時，好處是能直接繼承網路規模預訓練的語意能力。** 同時它把「跨幀可見射線」當作最主要的監督來源，這是與既有「遮擋補全型 JEPA」最本質的差別。

## 個人評價與意義

**它真正解決了什麼。** 全景感知的瓶頸從來不是「模型不夠大」，而是「平面預訓練的表徵不知道極區被拉伸了」。本篇的答案很「JEPA」：不要改架構、不要偽標籤，而是**把『同一條物理射線』這件事寫進預測目標**，讓表徵在「已被拉伸」和「正立」兩種圖表之間被迫一致。這個操作的妙處在於，它不需要任何新的監督訊號，只需要一個**已知的群作用**——任何「已知變換、無遮擋、保測度」的資料（球面旋轉、3D 旋轉、甚至某些不可壓縮的等距變換）都可以用同一個配方。我覺得這是本篇最可遷移的一招：**先問「這個變換群在資料上是無損的嗎？」，如果是，就把它當成免費的預測目標，不必加權不變性損失。**

**「可見射線」這個發現值得記住。** 大多數人（包括我）會直覺認為 JEPA 的價值在「補全被遮的區域」；本篇用三個 seed 的配對實驗證明，在球面上，**預測已看見的射線、但跨幀預測**，才是傾斜穩健性的主要來源（$+13.06$ / $+13.65$）。這和 PixPro（像素跨視圖一致性）、DenseCL 的思路有相通之處，但本篇的貢獻是把「精確幾何」和「預測教師的全局上下文特徵」結合，使訊號不需要對應估計、也不需要像素重建。

**批判點，逐條列出。**

1. **標題「Latent Prediction Is All You Need」的適用範圍是旋轉群，而不是所有幾何。** 作者自己在 Limitations 承認：只處理繞固定光心的 3D 旋轉（無遮擋、無深度），對 360° 影片中的相機平移、深度視差、動態場景完全未測。對「能否推廣到一般世界模型」這個問題，本篇給不出答案。
2. **基準 360RepBench 是作者自建的新基準，39 個 checkpoint 中的「專家用」多是自己重跑的。** 探測頭、分割頭、微調步數等協定都是他們選的；其他專家的 checkpoint 是否在原作者的預訓練分布下最優，無法從外部驗證。檢測／實例分割的參考是「週期性 mask 推導的偽 GT」，本身有噪聲。
3. **復原任務的增益很小**（WS-PSNR 只高 0.2–0.35 dB），而且被「stride-16 特徵只解碼低頻」的協定限制；把它當成「通用視覺」的證據偏弱。作者自己也說是「資訊瓶頸探針」而非實用去噪器。
4. **戶外與跨域的退步被誠實寫出，但沒有系統性解。** DINOv3-L 的 Deep360 深度 $\delta_1$ 從 $9.36$ 掉到 $5.93$（P）／$7.04$（C），DensePASS 也小幅退步；十次掃過的保守排程只把深度拉回 $7.5$／$5.9$，仍遠低於原模型。**這意味著「無標籤適配」在領域偏移下會把模型推往訓練資料的分布（室內、街道），而這不一定是使用者要的。**
5. **不是「零訓練」**：它需要修改編碼器權重（lr $2\times10^{-5}$、2,656 步）。「zero inference overhead」是對的（部署時只留學生），但「不動骨幹」不等於「不動參數」。轉述時容易混淆。
6. **Depth Anything 3-Large 1.1 是唯一被「打壞」的骨幹**（深度 $\delta_1$ $-17.53$），作者只用一句「respecting native interface」帶過，沒有解釋；這提示「已有大量 3D 預訓練的模型」可能不需要、甚至不能承受這種適配。
7. **同幀 vs 跨幀的差距隨規模變小，但「配方」的影響也被模糊**：小模型依賴跨幀（$+20$ 點），大模型只差 $1$–$3$ 點，所以「可見射線預測是核心」的結論在 6.7B 上是否成立，沒有重複三個 seed 的直接證據（只有 Table 5 的 300M 級）。
8. **極區大幅改善，但立體角加權使極區像素只佔很小的權重。** 這是否說明「極區改善」只是「赤道特徵更穩」的副作用，還是真的「極區語意恢復」，需要一個不加權的對照（作者沒有給）。
9. **沒有與「顯式 spherical harmonic 特徵」或「球面 RoPE／rotation-relative attention」對照**：用雙線性插值把教師網格轉到學生座標系，本質上是低通濾波，在 $\kappa_{\mathrm{shape}}$ 大的極區會把特徵糊掉；Atlas 的 RICE 提供了一個不用重採樣的替代方案，本篇未做。
10. **只評測了單張全景，沒有「測試時旋轉集合」或「旋轉平均」的對照**：作者給了「Haar 平均 mIoU」（$50.96$）但那是訓練分布，不是推論時集成的效果；這使得「到底是模型學會了，還是集成平均了」無法分離（對 6.7B 的 $+2.98$ 尤其重要）。

**意義。** 對你關心的幾條線，它給了三樣東西：（i）一個**「用已知群作用定義預測目標」的模板**——能量式模型、JEPA、VAR 都可以問「哪個群作用在我的資料上是免費的」；（ii）一個**「可見射線 > 遮擋補全」的實驗事實**，提醒你不要把 JEPA 的價值綁在遮擋補全上；（iii）一個**「一次 1.5 GPU 小時、推論零成本」的適配範式**，它把「跨域/跨幾何的適配」壓到可以每天重做的程度，這正好適合當作你實驗室的 baseline 和 ablation 的骨架。

## 延伸線索（可證偽的下一步）

1. **把 predictor 做成能量式（EBT 化）**：現有 predictor 是一次前向 $p=g_\phi(f_\theta(x),\,\text{pos})$。可以定義能量 $E_\phi(p;\text{context},u)=\lVert p-t(\cdot)\rVert$ 並用「對 $p$ 梯度下降 + 步數可變」取代前向預測。可證偽的預測：(i) 在 $\kappa_{\mathrm{shape}}$ 大的射線（極區）上，能量需要更多迭代步才收斂，且「迭代步數」與 $\kappa_{\mathrm{shape}}$ 的 Spearman 相關 $>0.5$；(ii) 用能量做停止準則（收斂即停）比固定步數更省，同時不降 mIoU；(iii) 在 6.7B 上，這個關係是否仍成立（大模型可能不需要）。
2. **零樣本朝向估計（training-free，只用凍結預測器）**：本篇報了 $1.41^\circ$ 的「朝向誤差」，但沒有把它當成獨立任務。拿一張全景與它的旋轉版本，最小化 $\min_R\lVert P_R-U_RT\rVert$，看能否零樣本恢復 $R$；預測：誤差 $<3^\circ$，且不依賴訓練時的 $R_S$ 分布；若成立，就是一個免訓練的「全景校正」工具，可與 LoFTR／SIFT 配對的表現比較。
3. **把「雙線性插值」換成「相對旋轉注意力」（attention modulation）**：教師 token 不再被插值到學生網格，而是在注意力的分數裡加上 $q_iT_i^{-1}T_j^{\top}k_j$（Atlas 的 RICE 形式），讓學生「直接看到」教師 token 的精確射線。可證偽：在 $\kappa_{\mathrm{shape}}$ 最高的 $Q_5$ 上，這種精確對應的訓練是否讓極區 mIoU 再升 $>2$ 點，或讓訓練更穩定（無需接縫插值）；與 bilinear transport 用同一預算、同一 seed。
4. **training-free 的旋轉調製**：凍結 DINOv3，在推論時對 self-attention 加「相對旋轉偏置」（或對 patch 位置座標做 $R$ 的旋轉），看能否**不用訓練**就讓旋轉分割接近適配版；預測：只能拿到適配版增益的 1/3 左右（因為適配版改變的是特徵的「座標系內在」）；若能拿到 $>70\%$，則說明「大部分增益其實是座標系」。
5. **測試時旋轉集成（zero-shot 的廉價版）**：對未適配 DINOv3 做 $K$ 個隨機 $R$、各自預測後用 $U_R^{-1}$ 對齊再平均，量測它與「適配版」的差距；這能把「集成」與「學習」分開，也能直接告訴你「這個方法的核心是幾何還是模型」。
6. **VAR 上的逐尺度射線對應**：next-scale 生成（Infinity／HART／repo 的 SparVAR／DeepSink 線）有尺度層級。把 360°-JEPA 用在 VAR 的粗尺度 latent 上（$2\times2$ 到 $32\times32$ 的尺度樹），可證偽：(i) 在粗尺度做射線對應預測，對「極區生成崩塌」的修復是否比在細尺度更划算；(ii) 生成模型的 latent 是否也存在「極區語意流失」，以及逐尺度加權 $\cos\phi$ 是否要重新設計（粗尺度 patch 面積大，權重應不同）。
7. **360° 影片與平移**：把「精確雙射」換成「深度條件扭曲」$T(u)=\pi(R^{-1}u\cdot d(u))$，用 V-JEPA 2 的影片資料（相機移動）測試 ray-aligned 目標是否仍然有幫助；預測：在有深度 GT 時有效，在估計深度時效果減半。這是作者明列的下一步，也是對「Latent prediction 是萬能」這個標題最直接的檢驗。
8. **能量／誤差的免費 verifier**：把「射線對應誤差場」$\lVert p_i-t_i\rVert$ 當成逐 token 的不確定度，測量它與「分割錯誤 / 深度錯誤」的 AUROC；若 $>0.7$，就能用在測試時擴展（多個旋轉、多個 seed 選最好的一張）、極區自適應算力、或資料挑選。這與 repo 的 ProbFormer（不確定度）、DPC（預測誤差）、Code as Pixels（測試時擴展）是同一類工具。
9. **把「極區崩塌」與「能量面」連起來**：$\kappa_{\mathrm{shape}}$ 是本篇的「畸變量」，可以把 $\kappa_{\mathrm{shape}}$ 當成 $E_\phi$ 的條件變量，看「畸變大 → 預測能量高」是否單調；若是，就可以用能量作為 loss 權重（極區加權）或作為「是否需要重新旋轉取樣」的觸發器。
10. **Sphere Encoders（S3）的接口**：S3 需要一個「可讀的凍結潛空間」來做 token 手術；把 360°-JEPA 適配過的 DINOv3 當成 S3 的球面版潛空間，測「極區與接縫附近的編輯品質」是否提升，以及 360° 全景生成（panorama generation）是否因此更容易。這是「球面均勻性（S3）」與「球面雙射（本篇）」兩條線的合流點。

## 參考資料

1. Zhang, Lian, Yu, Liu, Wu, Phung, Hu, Hu, Du, Zhang, Zeng, Wu, Chen. *360°-JEPA: Latent Prediction Is All You Need.* arXiv:2612.22573v1, 2026. <https://arxiv.org/abs/2612.22573>；專案頁 <https://deepcybo-physai.github.io/360-JEPA/>
2. LeCun. *A Path Towards Autonomous Machine Intelligence.* 2022（JEPA 的原始動機）。
3. Assran 等. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture（I-JEPA）.* CVPR 2023, arXiv:2301.08243.
4. Bardes 等. *Revisiting Feature Prediction for Learning Visual Representations from Video（V-JEPA）.* arXiv:2404.08471, 2024.
5. Mur-Labadia 等. *V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning.* ECCV 2026, arXiv:2603.14482.
6. Balestriero, LeCun. *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.* arXiv:2511.08544, 2025.
7. Zhou 等. *EquiSSL*（gauge-equivariant spherical SSL，icosahedral meshes）, 2026（本文明列的球面對稱性路線）。
8. Zhang 等. *MTPano: Multi-Task Panoramic Scene Understanding via Label-Free Integration of Dense Prediction Priors.* ACM MM 2026, arXiv:2602.05330.
9. Cohen 等. *Spherical CNNs.* ICLR 2018；Garrido 等. *Learning Partial Equivariances from Data（SIE）.* NeurIPS 2022；Ghaemi 等. *seq-JEPA*, 2025.
10. World Labs. *Atlas*（repo 2026-12-12 已解析，RICE 相對相機注意力，arXiv:2612.12474）。
11. Rawal, Jia, Yue, Goldstein. *Sphere Encoders for One-Step Text-to-Image Generation（S3）.* arXiv:2612.06311, 2026（repo 2026-12-15 已解析）。
12. Dong, Ma, Xia, Wei, Lin. *Not All Prompt Tokens Should Paint.* arXiv:2612.22461, 2026（本日候選之一）。
13. *Panoramic Scene Analysis: A Survey from Distortion-Aware Engineering to Sphere-Native Foundation Modeling.* arXiv:2606.27745, 2026.
