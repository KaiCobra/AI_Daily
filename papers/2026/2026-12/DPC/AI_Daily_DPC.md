# AI Daily

## 2026-12-08｜Denoising Predictive Coding（DPC）：把 teacher forcing 的梯度切一刀，讓影片生成模型變成可端到端訓練的隨機 JEPA

> **今日一句話**：DPC 不改損失、不改取樣器、不改架構，只把去噪梯度「從哪裡回到編碼器」改了一條路——讓未來的損失只能經過乾淨的過去，於是 teacher-forcing 的影片擴散模型同時長出 JEPA 的表徵與生成模型的隨機性。Waymo 上 $\mathrm{AP}_L(16)$ 由 18.15 升到 19.87、RECON 的 ATE 由 1.257 降到 1.164；用同一配方從零預訓練的 1.5B DPC-WAM，在 RoboCasa-365 拿到 47.6%、RoboTwin 清潔場景 92.9%、真機 50 次 rollout 82.0%，是比較表裡最小的模型。[1] [3]

## 論文基本資料

- **題名**：*Denoising Predictive Coding: End-to-End Generative World Models*（DPC）。[1]
- **作者／單位**：Dongwon Kim（KAIST）、Yeho Gwon、Gawon Seo、Jeany Son、Suha Kwak（POSTECH）、Ying Wang、Gaoyue Zhou（NYU）。通訊作者應為 Suha Kwak（POSTECH，Computer Vision Lab）。[1] [3]
- **正式 venue／審查狀態**：arXiv 預印本 v1，2026-12-04 提交，主分類 cs.CV，附屬 cs.AI、cs.RO。arXiv 條目沒有 journal reference、沒有 Comments；截至 2026-12-08 是**未經同儕審查的預印本**，不能稱為任何會議的錄取論文。[1]
- **程式與權重**：專案頁已上線（Paper、Code、Checkpoints 三個入口）；GitHub 倉庫 `kdwonn/DPC` 在 2026-12-07 仍有推送，內容包含 `train.py`、`models/`、`planning/`、`serving/`、`configs/`，授權為 NOASSERTION（附 `NOTICE.md`）；HF 上另有 `kdwon/DPC` 模型頁。這在同日預印本裡算釋出得很完整的一篇，但 README 尚未說明各 benchmark 的重現指令。[3] [4] [5]
- **專案頁的自我定位**："The first JEPA to compete with WAMs and VLAs on modern benchmarks." 這句話值得記住，因為它是本文最強的宣稱，也是最需要外部復現檢驗的地方。[3]

## 為何選它

12-01 到 12-04 這一批 arXiv 裡，和你偏好軸直接重疊的候選有五篇，但大多只碰到一條線。JudgeJEPA（2612.04116）把 flow matching 的解碼器接在 JEPA 表徵後面，再用 MLLM 與幾何評分做 group-relative 的偏好加權，想法漂亮，但獎勵來源（MLLM 判斷）本身就是它最大的不確定性，而且它停在「小規模模擬＋四個 benchmark」。[19] Let the Loop Decide（2612.02451）處理 Looped-DiT 的免訓練快取、ScaleTok（2612.06314）處理 DiT 的 latent token 預算、Counterfactual First-Success Injection（2612.05897）處理文生圖 RL 的冷啟動、VUM（2611.40327）處理生成與感知的統一骨幹——這四篇都在你的軸上，但都比較像「既有範式的效率或對齊補丁」，不是會改變你思考方式的那種。[20] [21] [22] [23]

DPC 不一樣的地方在於它把兩個長期分開的傳統接在同一條損失上：**生成模型要隨機性，JEPA 要端到端**。它給出的答案小到有點反常——不加新損失、不加新模組，只在一次前向裡把梯度切在噪聲輸入上。這種「一行 stop-gradient 換一個架構性質」的結果，正是你想要的靈感型論文：可以立刻拿紙驗算、可以立刻搬到別的模型上、也可以立刻找出它的破口。

庫內沒有重複。截至今日，`papers/` 下 246 篇報告裡沒有 DPC，也沒有「以梯度路徑控制表徵學習」的專文；最接近的是 LEF-JEPA（用去噪訓練的能量場當表徵目標）與 DF（Dino Forcing，讓生成模型預測 DINO 特徵再自我條件化），兩者都在處理「表徵與生成如何互相餵養」，但都沒碰「梯度從哪條路回去」。這個縫隙就是今天選它的理由。[1] [2]

## 背景／相關研究

世界模型有兩條主線，DPC 的整個論證建立在「兩條線各有一半」之上。[1]

第一條是**影片生成模型**。latent video generation 的標準配方是：先用凍結的 tokenizer（VAE 或語義編碼器）把影片壓成 latent，再用 diffusion 或 flow matching 在 latent 上做 teacher forcing——給定乾淨的過去，去噪下一個 latent。NWM 用凍結 VAE 的 latent 做導航世界模型與 CEM 規劃 [9]，FlowWM 把 flow matching 直接搬進 DINOv3 的特徵空間以保留感知資訊 [10]，Cosmos 3 則把它推到 omnimodal 的規模 [24]。這條線的優點是隨機（同一段過去可以有多個未來），缺點是編碼器在學動力學之前就定死了：它保留的是重建或語義預訓練認為重要的東西，不是動力學認為重要的東西。[1]

第二條是**JEPA**。I-JEPA 在表徵空間預測被遮住的區塊 [6]，V-JEPA 2 把同一原則推到影片並證明可以用少量機器人資料做零樣本操作 [7]，LeJEPA 則用 SIGReg 給出「不用啟發式也能防崩塌」的統計保證 [8]。最近的 JEDI 讓 latent diffusion 世界模型透過條件端到端訓練，但只預測下一個 latent、且需要專用架構 [11]；Flow-JEPA 用 flow matching 產生隨機的未來表徵，但防崩塌靠 SIGReg 這類邊際正則化 [12]。這條線的優點是表徵由預測本身塑造，缺點是多數變體只回歸**單一**未來嵌入，遇到遮蔽、他人意圖不明、接觸不確定時只能給出多個未來的平均值。[1]

兩條線的交會處有一個被反覆誤解的地方：**把編碼器解凍並不等於得到 JEPA**。這是 DPC 最重要的一句觀察。去噪損失可以靠「讓被預測的那一幀資訊變少」來下降，而這正好是自監督學習裡最經典的崩塌（SimSiam 的 stop-gradient、BYOL 的非對稱目標網路都是為了處理它 [13] [14]）。DPC 的做法是把崩塌的來源指名道姓地切掉，而不是事後用正則化去補。

預測編碼（predictive coding）在這裡不是修辭。它源自訊號處理的自適應預測編碼，後來在神經科學裡成為感知理論；對應到自監督學習，就是對比預測編碼（CPC）那條「用過去預測未來、以誤差定義表徵」的線 [15]。DPC 的貢獻是把這條線的誤差換成**去噪誤差**，於是影片生成模型的訓練訊號本身就變成了預測編碼訊號。[1]

## 核心貢獻

第一，論文把「teacher forcing 的雙流前向」寫成一張顯式的注意力遮罩：乾淨流 $C_b$ 看得到自己和更早的乾淨區塊，噪聲流 $N_b$ 看得到所有更早的乾淨區塊與自己、但**看不到自己的乾淨副本**。這個佈局讓任何接受區塊遮罩的去噪器都能直接套用，也讓「梯度走哪條路」變成一張可以畫出來的圖。[1]

第二，論文給出梯度的二項分解，並指出其中一項（噪聲幀項）本質上是在要求「latent 容易從自己的噪聲副本還原」——這與「latent 對未來有資訊」是兩件事，而前者單獨就能把 latent 壓成少數通道。切掉它、只留上下文項，就得到 context-only gradient：一個 latent 只因為「它讓後面的區塊更好去噪」而被訓練。[1]

第三，論文把同一個框架套進三種設定：預測（沒有動作 token）、動作條件世界模型（動作是乾淨輸入）、World-Action Model（動作與未來 latent 一起去噪）。三者的差別只在輸入與輸出區塊裡有沒有動作 token，取樣器與損失形式不變。[1]

第四，論文補上兩個讓它在真實資料上站得住的零件：一個跨越多幀的 skip 去噪頭（直接給長時距目標），以及一個給機器人資料用的慢速目標編碼器（解決 context-only 梯度在低運動影片上造成的「時間扁平化」）。[1]

第五，論文把結果推到規模：4,478 小時、六個來源的多機器人資料上從零預訓練 1.5B 的 DPC-WAM，在 RoboCasa-365、RoboTwin 2.0、RoboLab 與真機上都與更大的 VLA/WAM 可比，且在每一個比較裡都是參數最少的模型。[1] [3]

## 技術方法

### 把 teacher forcing 寫成一次前向的雙流

先把影片片段編碼成 latent 序列 $\mathbf{z}_0,\dots,\mathbf{z}_{T-1}$，每一幀 $\mathbf{z}_t\in\mathbb{R}^{N\times D}$ 是 $N$ 個 $D$ 維 token；有動作時，$\mathbf{a}_t\in\mathbb{R}^{K\times A}$ 是從第 $t$ 幀到第 $t+1$ 幀的 $K$ 個動作。flow matching 的路徑與目標速度是

$$
\mathbf{z}_t^{\tau}=(1-\tau)\,\mathbf{z}_t+\tau\,\boldsymbol{\epsilon}_t,\qquad
\mathbf{v}_t=\boldsymbol{\epsilon}_t-\mathbf{z}_t,\qquad \tau\sim p(\tau),
$$

其中 $\tau=1$ 是純高斯噪聲，$\tau=0$ 是乾淨 latent，$p(\tau)$ 是 shifted logit-normal（本文預測與規劃用 shift 13，WAM 用 18）。這個 $\mathbf{v}_t$ 就是路徑對 $\tau$ 的導數，所以「預測速度」與「預測積分方向」是同一件事。[1]

接著把 token 切成區塊：區塊 0 只放第一幀，之後每個區塊放 $F$ 幀 latent 與通往它們的動作塊。訓練時一次前向跑**兩份**片段——乾淨流與噪聲流——遮罩定義為

$$
\mathcal{A}(\mathcal{C}_b)=\{\mathcal{C}_i\}_{i\le b},\qquad
\mathcal{A}(\mathcal{N}_b)=\{\mathcal{C}_i\}_{i<b}\cup\{\mathcal{N}_b\}.
$$

讀法有兩個重點。噪聲區塊**不讀自己的乾淨副本**，所以模型不能直接把答案抄過來；它讀的是**所有**更早的乾淨區塊，而不是固定長度的歷史。因為這只是把序列長度加倍後的一張普通遮罩，任何接受區塊遮罩的去噪器都能用，這也是論文敢說「換的是梯度路徑，不是模型」的技術基礎。[1]

![Fig. 2：DPC 的雙流前向與區塊遮罩。左側乾淨流（$\tau=0$）的梯度一路回到編碼器 $\mathcal{E}_\theta$；右側噪聲流由 $\mathrm{sg}(\mathbf{z}_t)$ 加上噪聲構成，梯度在噪聲輸入處被切斷，只經由它讀取的乾淨區塊回到編碼器。右側矩陣是遮罩：$C_b$ 看得到 $C_{\le b}$，$N_b$ 看得到 $C_{<b}$ 與自己，看不到自己的乾淨副本。](../../../../asset/2026-12-08-DPC/dpc_fig2_twostream_mask.png)

三種設定的差別就落在區塊內容上：預測模型沒有動作 token；動作條件模型把乾淨動作放進輸入、但不去噪它們；WAM 則把動作塊與未來 latent 一起放進噪聲流、一起去噪。[1]

### 損失：x-prediction 與速度換算

去噪器不直接預測速度，而是預測乾淨 latent $\hat{\mathbf{z}}_t$（follow Li & He 的 x-prediction），再換算成速度：

$$
\mathcal{L}_z=\mathbb{E}\left\|\hat{\mathbf{v}}_t-\left(\boldsymbol{\epsilon}_t-\mathbf{z}_t\right)\right\|_2^2,
\qquad
\hat{\mathbf{v}}_t=\frac{\mathbf{z}_t^{\tau_t}-\hat{\mathbf{z}}_t}{\max(\tau_t,\tau_{\min})}.
$$

這個換算是可以自己推的。若 $\hat{\mathbf{z}}_t$ 是對 $\mathbf{z}_t$ 的估計，則由路徑式反解噪聲 $\hat{\boldsymbol{\epsilon}}_t=(\mathbf{z}_t^{\tau}-(1-\tau)\hat{\mathbf{z}}_t)/\tau$，於是

$$
\hat{\mathbf{v}}_t=\hat{\boldsymbol{\epsilon}}_t-\hat{\mathbf{z}}_t
=\frac{\mathbf{z}_t^{\tau}-(1-\tau)\hat{\mathbf{z}}_t-\tau\hat{\mathbf{z}}_t}{\tau}
=\frac{\mathbf{z}_t^{\tau}-\hat{\mathbf{z}}_t}{\tau}.
$$

分母的 $\tau_{\min}$ 只是防止低噪聲端除以接近零的數。這個小推導有用：它說明 x-prediction 與 v-prediction 在這裡不是兩種方法，而是同一個量的兩種寫法，差別只在數值條件。[1]

### 梯度的兩個來源

當編碼器可訓練時，latent 也決定了速度目標。論文照慣例把目標那一路的梯度丟掉（目標若可移動，損失就能被平凡地最小化），剩下的梯度只能從去噪器的兩個輸入回到編碼器：這個區塊讀取的**上下文幀**，以及這個區塊**自己的噪聲幀**。把區塊 $b$ 的損失記為 $\mathcal{L}_b$、它讀到的乾淨上下文記為 $\mathcal{C}_{<b}$，則

$$
\nabla_\theta\mathcal{L}_b=
\underbrace{\frac{\partial\mathcal{L}_b}{\partial\mathcal{C}_{<b}}\frac{\partial\mathcal{C}_{<b}}{\partial\theta}}_{\text{上下文幀：讓未來可預測}}
\;+\;
\underbrace{\frac{\partial\mathcal{L}_b}{\partial\mathcal{N}_b}\frac{\partial\mathcal{N}_b}{\partial\theta}}_{\text{噪聲幀：讓自己容易被還原}} .
$$

DPC 刪掉第二項，做法是把噪聲流建立在 $\mathrm{sg}(\mathbf{z}_t)$ 上（$\mathrm{sg}$ 為 stop-gradient），而乾淨流保留梯度。於是編碼器只收到一個訊號：**你的 latent 有沒有讓後面的區塊更好去噪**，而且在片段內的每一個時距上都收得到。[1]

這兩項對編碼器的要求其實互相衝突，論文用一句話講得很準：噪聲幀項「不管 latent 說了什麼關於未來的事」，只要 latent 資訊少就能滿足；上下文項則要求 latent 真的帶有可外推的結構。[1]

### 為什麼關掉噪聲幀項能防崩塌

論文用實驗說明（Fig. 6、Fig. 10），但沒有給解析論證。這裡補一個最小模型，讓「崩塌」不再是修辭。考慮單一維度、latent 服從 $z\sim\mathcal{N}(0,s)$、噪聲 $\epsilon\sim\mathcal{N}(0,1)$，噪聲副本是 $z^\tau=(1-\tau)z+\tau\epsilon$。若只用噪聲副本做線性最小平方去噪，最優殘差是

$$
R(s)=\operatorname{Var}\!\left(z\mid z^\tau\right)
=s-\frac{(1-\tau)^2s^2}{(1-\tau)^2s+\tau^2}
=\frac{s\,\tau^2}{(1-\tau)^2s+\tau^2}.
$$

$R(s)$ 對 $s$ 單調遞增，且在 $s\to0$ 時趨近 0。多維、通道相關的情形可以逐特徵方向分解，結論一樣：**每一個方向的變異數都被推向零**。也就是說，噪聲幀項的全域最小值就落在「latent 是常數」上；把它打開，等於在訓練裡寫了一條「把資訊丟掉」的下降方向。這正好對上論文量到的 channel std：開滿梯度時掉到 0.15，只留噪聲幀項時更低，0.13。[1]

反過來，上下文項對常數 latent 沒有獎勵：如果所有幀都映到同一個 $\mathbf{z}$，上下文就不含任何關於未來變化的資訊，去噪器只能輸出條件均值，殘差停在未解釋的變異數上，無法下降。所以「丟掉資訊」這條路在 context-only 梯度下被堵住——這是我認為論文最漂亮的一步，也是它不需要任何正則化的原因。[1]

### context-only 仍留了一個洞：時間扁平化

不過「堵住」只堵住通道維度，沒有堵住時間維度。考慮另一條捷徑：如果編碼器讓 $z_{t+1}\approx z_t$，那麼「用過去預測未來」幾乎是恆等映射，殘差只剩噪聲；也就是說，**把未來變得沒什麼好預測**，同樣能降低上下文項。這在相機幾乎不動、動作緩慢的機器人影片上特別容易發生，因為時間變異本來就小。[1]

論文量到的正是這件事。定義時間距離

$$
d_{\text{time}}=1-\mathbb{E}_{n,\,t\ne t'}\left[\cos\left(\mathbf{z}_{t,n},\mathbf{z}_{t',n}\right)\right],
$$

同一個片段內、同一位置的 token 之間的餘弦相似度越高，$d_{\text{time}}$ 越接近 0（latent 在片段內幾乎不動）。拿掉慢速目標後，channel std 還有 0.55（看起來沒崩），但時間距離掉到 0.01，遠低於凍結 DINOv3 的 0.09；成功率的代價是 63.3% 對 72.2%。[1]

![Fig. 11：channel std 與時間距離是兩個不同的健康指標。沒有慢速目標時，通道仍被平均使用（0.55），但 latent 在片段內幾乎靜止（0.01）；慢速目標把時間距離拉回 0.09，成功率同時回到 72.2%。](../../../../asset/2026-12-08-DPC/dpc_fig11_temporal_distance.png)

這個結果值得單獨記住：**channel std 通過不代表表徵健康**。任何用「有效秩」或「通道變異數」監控 JEPA 的人，都可能在一個時間上完全死掉的表徵上看到漂亮的數字。

### 慢速目標：用時間上的非對稱堵住那個洞

修法借用 BYOL / SimSiam 的非對稱：加一個慢速目標編碼器 $\mathcal{E}_\xi$，參數每次優化器步後以

$$
\xi\leftarrow d\,\xi+(1-d)\,\theta
$$

跟隨線上編碼器。具體到 DPC：噪聲區塊的 latent 與速度目標由 $\mathcal{E}_\xi$ 算，乾淨區塊的 latent 仍由 $\mathcal{E}_\theta$ 算。[1]

論文只說「經驗上發現」需要它，沒有給機制。我的讀法是：時間扁平化之所以能降低損失，是因為線上編碼器同時是「被預測的對象」與「提供上下文的來源」，它可以把自己的未來壓平來配合自己；慢速目標把「被預測的對象」換成一個**落後**的版本，線上編碼器壓平自己並不能壓平目標（目標還帶著舊編碼器的時間結構），於是那條捷徑不再有效。這與 BYOL 的解釋同構：非對稱不是為了避免梯度流，而是為了讓「預測」這件事不可能靠退化來完成。[13] [14]

代價是它引入了一個對時間尺度很敏感的超參數。Table 9 裡 $d$ 從 0.999（RoboCasa 單獨訓練）到 0.99999（預訓練後段），而 $d=0.99999$ 的有效記憶長度約 $10^5$ 步，在 660k 步的預訓練裡等於「幾乎凍結」。這是我會想追問的一點：它到底是「慢」在起作用，還是「凍結」在起作用？論文沒有做 decay 的掃描。[1]

### skip 去噪頭：給長時距一條直路

逐區塊去噪要走到遠方，只能透過後面區塊的注意力間接抵達。論文因此加了一個 skip 頭，讀錨點幀 $t$ 的主幹輸出 $\mathbf{h}_t$，直接去噪 $k$ 幀之後的 latent：

$$
\hat{\mathbf{z}}'_{t+k}=\mathcal{D}'_{\psi'}\left(\mathbf{h}_t,\ \mathbf{z}^{\tau'}_{t+k},\ \tau'+\mathbf{c}_{t,k}\right),
$$

其中 $\mathbf{c}_{t,k}$ 把「隔了多遠」與「中間的動作」編進噪聲等級的嵌入；$\tau'+\mathbf{c}_{t,k}$ 這個寫法很省事，等於把條件當成噪聲等級的偏移。因為它的噪聲輸入與目標都照噪聲區塊的規則構造，梯度同樣只經過錨點之前的乾淨上下文回到編碼器。三種設定下 $\mathbf{c}_{t,k}$ 的內容不同：預測是偏移量 $k$，動作條件模型是偏移加動作的合成位移，WAM 是跨越這段間隔的乾淨動作塊。[1]

![Fig. 1：左側是整篇論文的一句話——未來幀的損失訓練去噪器，並經由「只經過更早的乾淨上下文」訓練編碼器，梯度在該幀自己的噪聲輸入處停止。右側是 DPC-WAM 在真機與三個模擬 benchmark 上的成功率。](../../../../asset/2026-12-08-DPC/dpc_fig1_gradient_path.png)

### 架構：MoT、寬頭、慢目標

編碼器從 DINOv3 初始化，但**不加任何模組**在上面，直接端到端微調；每幀獨立編碼，取骨幹四個中間層的 patch token 平均，多相機時把各相機 token 串起來；WAM 再把連續幾幀平均池化（第一幀單獨保留），讓一個 latent 幀概括一小段影片，不花任何參數。[1]

骨幹是 Mixture-of-Transformer：latent 與動作各自擁有 QKV 投影、FFN 與噪聲等級調變，只在每一層的聯合注意力會合；WAM 額外加一路對語言與本體感覺的 cross-attention。去噪頭是「寬而淺」的 cross-attention 解碼器（1536 寬、24 頭、2 層），以原始噪聲 token 為 query、主幹輸出為 key/value——這是因為高維 latent 上的擴散去噪需要至少與 latent 同寬的頭，這點在 RAE 那條線已被反覆驗證。[1] [17]

| 設定 | 骨幹 | 解析度／相機 | 幀數 $T$、區塊 $F$ | MoT 尺寸（寬/頭/層） | 慢速目標 $d$ | 取樣步數 |
|---|---|---|---|---|---|---|
| 預測（Waymo） | ViT-S/16 | 512、1 | 16、1 | 768/12/12 | — | 10 |
| 動作條件（RECON） | ViT-S/16 | 224、1 | 12、1 | 768/12/12 | — | 16 |
| WAM（RoboCasa 單獨） | ViT-S/16 | 224、3 | 5、2 | 1024/16/24 | 0.999 | 10 |
| WAM（預訓練＋微調） | ViT-B/16 | 224、3 | 5、2 | 1152/18/28 | 0.99999 | 10 |

總損失是

$$
\mathcal{L}=\lambda_z\mathcal{L}_z+\lambda_a\mathcal{L}_a+\lambda_s\mathcal{L}_{\text{skip}},
$$

三組權重在所有設定都取 1；$\mathcal{L}_a$ 是 WAM 裡動作塊的 flow-matching 損失，沒有動作輸出時 $\lambda_a=0$。測試時先用觀測區塊在 $\tau=0$ 跑一遍填 KV 快取，再逐區塊用 Euler 積分，噪聲流讀取更早區塊的方式與訓練時一致。[1]

### 與「免訓練」的關係

DPC 本身是**訓練方法**，不是免訓練方法；但它改的是「梯度路徑」這種幾乎不花錢的結構，這讓它與 training-free 的文獻有兩種自然接口。第一，訓練完的模型在推論時可以完全不動權重：取樣器、步數、規劃器都是外掛的（RECON 用 CEM、RoboLab 用 5 步取樣）。第二，如果把它讀成「表徵的哪一部分該被動力學塑造」，那麼任何想在凍結模型上做 attention modulation 或快取策略的人，都可以先問一句「我的修改會不會動到這條梯度路徑」。[1]

## 實驗結果

### 預測與規劃：2×2 的受控比較

Table 1 把兩個性質（端到端編碼器、隨機目標）交叉成四格，四格共用同一個架構與 skip 頭，這是本文最有說服力的一張表。[1]

![Table 1：Waymo 的 $\mathrm{AP}_L(16)$ 與 $\mathrm{AP}_L(\text{Oracle})$，以及 RECON 的 ATE/RPE。兩條對角線分別是「只隨機」與「只端到端」，右下角是兩者兼具的 DPC。](../../../../asset/2026-12-08-DPC/dpc_table1_waymo_recon.png)

Waymo 上，端到端在任一種目標下都改善指標；在隨機目標下，$\mathrm{AP}_L(16)$ 由 18.15 升到 19.87。論文特別指出 oracle 的 $\mathrm{AP}_L$（直接對編碼後的真實未來幀評分，與預測器無關）也從 56.91 升到 57.98，意思是端到端訓練不只讓預測器變強，也讓**表徵本身**更抓到抽象的場景結構。RECON 上，端到端在兩種目標下都降低 ATE 與 RPE；隨機目標的增益在編碼器可訓練時最明顯（1.211→1.164），在凍結編碼器上兩種目標幾乎打平（1.257 對 1.255）。這個互動關係比主效果更有資訊量：**隨機性要有用，得先有一個被動力學塑造過的表徵**。[1]

### 操作：DPC-WAM 與 VLA/WAM 的比較

預訓練資料是六個來源、626,161 個 episode、4,478 小時（AgiBot World 1,971 小時、RoboCOIN 959、RoboCasa-365 398、DROID 329、Open X-Embodiment 704、MimicGen 117），所有來源共用一個 80 維的動作與本體感覺空間，讓單臂、雙臂、靈巧手與移動底盤能一起訓練。[1]

在 RoboCasa-365 上，DPC-WAM 的 atomic 成功率 82.8%，高於 Xiaomi-Robotics-1 的 80.2%；total 47.6% 與 5B 的 ProWAM 48.1% 幾乎相同。RoboTwin 2.0 上，全量微調後清潔場景 92.9%（OpenWAM 7B 為 93.7%）、隨機化場景 92.0%（93.5%）。RoboLab 上 total 24.7% 略低於 14B 的 DreamZero 25.7%，但 complex 層級 20.0% 高於 DreamZero 14.1%、$\pi_{0.5}$ 13.5% 與 Cosmos3-Edge 11.8%。論文強調它沒有預訓練的多模態 LLM 或影片生成器，而是從零訓練，參數 1.5B 是每個比較裡最小的。[1]

真機是 Franka FR3、三台相機（兩台外部、一台手腕），五個任務各 20 次示範、每個策略每個任務 10 次 rollout。DPC-WAM 在 50 次 rollout 中成功 82.0%（Cosmos3-Edge 72.0%、$\pi_{0.5}$ 64.0%），平均分 88.9 最高；差距最大的是螺絲起子任務，那也是所有策略最難的一項。[1] [3]

![Fig. 8：真機五個任務的成功率與平均分。DPC-WAM 在每個任務上都等於或高於兩個基線；「drivers」是所有策略的分水嶺。](../../../../asset/2026-12-08-DPC/dpc_fig8_real_robot.png)

### 消融：每個零件都加分，PC 決定能不能活

RoboCasa 的消融在 18 個 atomic-seen 任務、每個任務 50 個 episode 上做，全部用同一批場景。[1]

![Fig. 6：設計選擇的消融。長條是成功率，虛線方塊是編碼器的 channel std。把 PC（context-only 梯度＋慢速目標）換成 SIGReg，通道變異數回到 1.00，但成功率是全表最低的 38.6%。](../../../../asset/2026-12-08-DPC/dpc_fig6_ablation.png)

數字可以排成一條清楚的因果鏈：凍結編碼器 68.8% → 端到端 72.2%（channel std 由 0.32 升到 0.56）；在端到端下把隨機目標換成回歸，72.2% 掉到 67.7%；拿掉 skip 頭，68.1%。最關鍵的是 PC：拿掉它，成功率掉到 44.1%、channel std 掉到 0.15，比凍結編碼器還低——解凍的編碼器確實崩塌了。用 SIGReg 取代 PC 則把 channel std 拉回 1.00，但成功率只有 38.6%，是全部變體裡最低的；把同一個正則化加到本來就沒崩的 DPC-WAM 上，成功率也從 72.2% 掉到 36.3%。[1]

![Fig. 10：梯度路徑的單獨消融。「Full gradient」把兩項都打開，成功率 44.1%；只留噪聲幀項更差（35.8%）；SIGReg 在 0.01 與 0.001 兩個權重下都無法挽回（38.6%、25.6%）；拿掉慢速目標則是 63.3%，channel std 看起來正常，但時間距離死了。](../../../../asset/2026-12-08-DPC/dpc_fig10_gradient_paths.png)

這個 SIGReg 的結果值得停一下。它說明「邊際分布均勻」與「表徵有用」是兩件事：SIGReg 讓每個通道都被用到，代價是把與觀測相關的資訊一起抹平。DPC 的立場因此很清楚——防崩塌要靠**改變梯度的來源**，不是靠對 embedding 分布加懲罰。

另外三個變體補足了設計空間：只做行為複製（保留編碼器與去噪器，只用動作損失端到端訓練）得到 39.9%，遠低於 72.2%，說明世界模型目標本身在起作用；myopic 版本（只看第一個 latent 與一個未來區塊）得到 64.7%，說明「在片段內每個時距都收梯度」是有效設計；從隨機初始化訓練編碼器則得到 52.8%、channel std 0.92，證明 DPC 可以從零學出可用的視覺特徵，但 DINOv3 初始化仍然值約 20 個百分點。[1]

### 表徵真的變得更懂動力學嗎

論文用一個 4.8M 參數的動作探針檢驗：16 個可學習 query 對兩幀（相隔 16 步）的凍結特徵做 cross-attention，回歸中間的 16 個動作。在 held-out DROID episode 上，從 DPC-WAM 特徵讀出的末端位置平均誤差 3.01 cm，從 DINOv3 特徵讀出的是 3.59 cm，而且訓練過程中每一次評估都較低。兩個編碼器共享初始化、探針看到同樣的幀，所以差距可以歸因於世界模型訓練本身。[1]

### 想像的未來

為了把 latent 視覺化，論文另外訓練一個 0.65B 的 DiT 解碼器（rectified flow、Wan2.2 VAE 的 latent 空間、200k 步），以凍結的 DPC 編碼器 latent 為條件、與噪聲輸入在每個空間位置串接。從一個觀測 latent 與錄下的動作自回歸展開，解碼出的三路畫面都跟著真實畫面走，手臂運動在三個視角間保持一致——而編碼器與世界模型從未見過任何像素損失。[1]

![Fig. 9：一個 held-out AgiBot 片段的三路畫面（head、left wrist、right wrist）。第一列是真實幀，第二列是預測 latent 的 PCA（前三主成分當 RGB），第三列是由另外訓練的解碼器渲染出的像素。](../../../../asset/2026-12-08-DPC/dpc_fig9_imagined_futures.png)

## 值得保留與需要懷疑的地方

這篇的優點是「控制變數乾淨」：2×2 的預測表、逐零件的消融、梯度路徑的單獨開關，都讓因果鏈相對清楚。但仍有幾處我認為讀者應該自己打折。

第一，$\mathrm{AP}_L(16)$ 是 **best-of-16**。隨機模型每次抽 16 個未來取最好的一個，確定性模型只承諾一個未來，這個指標在定義上就偏袒隨機模型。公平的端到端增益是「Frozen, sto. 18.15 → DPC 19.87」的 +1.72，而不是「Frozen, det. 15.48 → DPC 19.87」的 +4.39；論文有給四格，讀者要自己挑對照組。[1]

第二，oracle $\mathrm{AP}_L$ 的 56.91→57.98 只有一個數字、沒有變異數。oracle 必須為每個編碼器重訓偵測頭，1 個百分點的差距可能落在 run-to-run 噪音內；把它當成「表徵更好」的證據可以，當成強證據則不行。[1]

第三，全篇沒有 seed、沒有信賴區間。RoboCasa 消融是 18 任務 × 50 episode = 900 次試驗，成功率 72% 時二項標準誤約 1.5%，所以 72.2 對 68.8 大約是 2.3 個標準誤（勉強），68.8 對 68.1 則完全在噪音內；PC 崩塌（44.1）與 SIGReg（38.6）的差距很大，這兩條結論是穩的。[1]

第四，Table 2 的基線來自各 benchmark 的 leaderboard 或原論文，訓練資料、相機數、評估 harness 都不同；DPC-WAM 是 3 相機、80 維動作空間、4,478 小時從零訓練。參數最少是事實，但「資料效率」與「算力效率」沒有被同等程度地控制（論文沒有報主實驗的 GPU 小時）。[1]

第五，真機結果的統計強度有限：5 個任務 × 10 次 rollout = 50 次，82% 對 72% 的差距在二項標準誤（約 5–7 個百分點）之下只是一個多標準誤；「每個任務都等於或高於基線」這句話比「82 對 72」更有說服力。[1]

第六，RoboLab 的敘事是「total 可比、complex 更高」，但 total 24.7 對 25.7 其實是輸的；complex 的 20.0 對 14.1 每個任務只有 10 次試驗，信賴區間很寬。這是合理的包裝，但讀者要知道主標題選的是哪一格。[1]

第七，SIGReg 只試了兩個權重（0.01、0.001），而且對照組是一個已經崩塌的模型。要主張「正則化無法取代梯度路徑」，至少還需要一個「部分關閉噪聲幀項 + 弱正則化」的中間組；現在的實驗無法排除「權重沒調好」。[1]

第八，慢速目標的 decay 從 0.999 到 0.99999，跨度四個數量級，卻沒有掃描或凍結目標的對照。$d=0.99999$ 在 660k 步內的有效窗口約 10 萬步，實務上接近凍結；「慢」與「凍」的差別可能比論文想像的小。[1]

第九，「從零訓練」在 Fig. 12 與 §A.2 指的是隨機初始化的編碼器（52.8%），主模型仍以 DINOv3 初始化。所以「沒有像素損失塑造編碼器」只對世界模型階段成立，表徵的起點仍然是自監督預訓練。[1]

第十，所謂「統一框架」目前是概念上的統一：三種設定共用損失形式、遮罩佈局與取樣器，但骨幹大小、幀數、區塊大小、噪聲 shift、取樣步數都不同，論文也沒有示範一個模型同時在三種設定上訓練。把它讀成「同一個配方」而不是「同一個模型」比較安全。[1]

## 個人評價與可驗證的延伸想法

DPC 對你的價值不在於又一個世界模型，而在於它示範了一種**用梯度路徑做架構設計**的思路：不動前向、不動損失、不動取樣器，只改「哪一條路可以回傳梯度」，就換到一個原本需要新模組或新正則化才能拿到的性質。這個思路可以直接接到你關心的每一條線上，下面六條是我認為最值得先做的，每一條都附上可證偽的預測。

**一、把去噪殘差當成免訓練的能量，做 best-of-N 重排。** 對任何一個已訓練的 DPC 模型，定義

$$
\mathcal{E}_\theta(\mathbf{z};\,\mathbf{c})=\left\|\hat{\mathbf{v}}_\theta(\mathbf{z}^\tau,\mathbf{c})-\left(\boldsymbol{\epsilon}-\mathbf{z}\right)\right\|_2^2 ,
$$

它在訓練時就是損失，推論時不必更新任何權重就能給候選未來打分。可檢驗的預測是：在 RECON 的 CEM 裡，用 $\mathcal{E}_\theta$ 排序候選軌跡，會比現在用的「預測 latent 與目標 latent 的距離」更省樣本（同樣成功率下候選數更少），因為前者問的是「這個未來是否自洽」，後者問的是「這個未來是否接近目標」。若成立，這就是一個 zero-shot 的 verifier，而且不需要另外訓練獎勵模型。這條也直接連到你庫內的 SWG 與 VMG：兩者都在找「弱分支」或「引導尺度」，能量殘差可能正是那個缺的訊號。[1]

**二、把 stop-gradient 從二元開關改成可學習的閘門，量「多少噪聲幀訊號才不會崩」。** 現在的 PC 是 $g=0$（完全切斷），滿梯度是 $g=1$（44.1%）。用 straight-through 把噪聲流的梯度乘上 $g_b\in[0,1]$（每個區塊一個），做 $\{0,0.02,0.05,0.1,0.25\}$ 的掃描。可檢驗的預測是：存在一個很窄的窗口，$g\approx0.02$–$0.05$ 時 channel std 還在 0.3 以上、時間距離不變，但成功率略高於 72.2%，因為少量的噪聲幀訊號等於一種資料增強；$g>0.1$ 則崩塌。若窗口存在，這個 $g$ 就是一個新的免訓練旋鈕——推論時不動它，訓練時只調它。[1]

**三、把 context-only 梯度搬到 VAR 的尺度軸。** VAR 的 next-scale 預測在結構上與 teacher forcing 同構：尺度 $s$ 的噪聲區塊只看得到更粗的乾淨尺度 $<s$。把同樣的遮罩與 stop-gradient 套上去（噪聲尺度由 $\mathrm{sg}(\mathbf{z}_s)$ 構造），就得到一個「尺度軸上的 DPC」。可檢驗的預測有兩個：其一，解凍 tokenizer/encoder 不再需要 SIGReg 或 VQ 正則化就能穩定，因為「讓某個尺度變得好預測」的退化路徑被切斷；其二，會出現尺度軸的「扁平化」——所有尺度長得一樣——可以用 $1-\mathbb{E}\cos(\mathbf{z}_s,\mathbf{z}_{s+1})$ 量到，而且它與 FID 的關係應該和 DPC 的時間距離與成功率的關係同構。若第二個預測成立，「扁平化」就是跨模態的通用失效模式，值得寫成一篇診斷論文。[1] [25]

**四、用時間距離做免訓練的 checkpoint 選擇器。** 現在選 checkpoint 靠 rollout 或驗證損失；$d_{\text{time}}$ 只需要凍結編碼器跑幾段影片，成本幾乎為零。可檢驗的預測是：在 DPC 的訓練軌跡上，$d_{\text{time}}$ 與 action probe 的 3.01 cm 誤差、以及 RoboCasa 成功率之間存在單調關係，而且比 channel std 更早預警崩塌（Fig. 11 已經顯示兩者在「無慢速目標」那一格分道揚鑣）。如果成立，任何 JEPA 的訓練監控都該加上這個指標。[1]

**五、把去噪器換成能量式 Transformer，讓「停止」有明確的判據。** DPC 的去噪器本質上在學一個條件分數場；EBT 那條線則直接學純量能量。把去噪頭換成 $E_\phi(\mathbf{z}^\tau;\mathbf{c},\tau)$、以 $\nabla_\mathbf{z}E$ 當去噪方向，context-only 梯度仍然成立（梯度一樣只經過乾淨上下文），但推論時多了一個好處：能量本身可以當停止準則（能量不再下降就停），也可以當候選重排的分數。可檢驗的預測是：在同樣成功率下，EBT-DPC 的取樣步數比 flow-DPC 少，而且步數的變異數更小；代價是每步要多一次反向傳播。這條會把 DPC、CEqM（能量梯度場的對稱性）與 HyperIsing（狀態相依的能量）三篇連起來。[1]

**六、用凍結的 DPC-WAM 當 on-policy RL 的獎勵模型。** 世界模型完全凍結，只更新策略：用 DPC-WAM 想像 $K$ 個未來，用上面第一條的能量殘差或動作探針的可達性打分，當成策略的獎勵。這對世界模型而言是 training-free，對策略而言是 sample-efficient。可檢驗的預測是：在 RoboLab 的 complex 層級（目前 20.0%），凍結世界模型的在線微調能在少量真機或模擬互動內超過 20.0%，而且不需要新資料標註；若失敗，失敗模式應該落在「想像與真實的分布差」而不是「獎勵不可靠」，可以用能量殘差在真機 rollout 上的分布來診斷。

最後是對整個論文庫的定位。過去兩個月這條線的報告分別處理了「表徵該長什麼樣」（LEF-JEPA、PRH-JEPA、La-JEPA）、「生成模型如何借用表徵」（DF、RevFlow）、「能量如何進入 Transformer」（CEqM、EBReg、HyperIsing）。DPC 補上的是它們之間缺的那一塊——**訓練訊號的路由**：不是問「表徵長什麼樣」，而是問「什麼訊號有資格塑造它」。如果這個視角成立，庫內很多看起來無關的結果（REPA-E 對 VAE 梯度喊停、SimSiam 的 stop-gradient、DeepSink 的注意力匯、NVA 的測度改寫）其實都是同一類問題的不同投影：哪些路徑該通、哪些該斷。這是我今天讀完最想追的一條線。[1] [13] [17]

## References

[1]: https://arxiv.org/abs/2612.07941 "Denoising Predictive Coding: End-to-End Generative World Models — arXiv"
[2]: https://arxiv.org/html/2612.07941v1 "Denoising Predictive Coding full paper, version 1 — arXiv HTML"
[3]: https://kdwonn.github.io/dpc/ "DPC official project page"
[4]: https://github.com/kdwonn/DPC "DPC official implementation — GitHub"
[5]: https://huggingface.co/kdwon/DPC "DPC released checkpoints — Hugging Face"
[6]: https://arxiv.org/abs/2301.08243 "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture — arXiv"
[7]: https://arxiv.org/abs/2506.09985 "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning — arXiv"
[8]: https://arxiv.org/abs/2511.08544 "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics — arXiv"
[9]: https://arxiv.org/abs/2412.03572 "Navigation World Models — arXiv"
[10]: https://arxiv.org/abs/2606.29059 "Flow Matching in Feature Space for Stochastic World Modeling (FlowWM) — arXiv"
[11]: https://arxiv.org/abs/2605.13013 "JEDI: Joint Embedding Diffusion World Model for Online Model-Based Reinforcement Learning — arXiv"
[12]: https://arxiv.org/abs/2608.29029 "Flow-JEPA: Robust Latent Dynamics for JEPA World Models via Flow Matching — arXiv"
[13]: https://arxiv.org/abs/2011.10566 "Exploring Simple Siamese Representation Learning (SimSiam) — arXiv"
[14]: https://arxiv.org/abs/2006.07733 "Bootstrap your own latent: A new approach to self-supervised Learning (BYOL) — arXiv"
[15]: https://arxiv.org/abs/1807.03748 "Representation Learning with Contrastive Predictive Coding — arXiv"
[16]: https://arxiv.org/abs/2508.10104 "DINOv3 — arXiv"
[17]: https://github.com/End2End-Diffusion "REPA-E official implementation (ICCV 2025) — GitHub"
[18]: https://huggingface.co/papers/trending "Hugging Face Daily Papers — Trending"
[19]: https://arxiv.org/abs/2612.04116 "JudgeJEPA: Outcome-Aware Latent World Modeling via Group-Relative Feedback — arXiv"
[20]: https://arxiv.org/abs/2612.02451 "Let the Loop Decide: Training-Free Loop-Guided Caching for Looped Diffusion Transformers — arXiv"
[21]: https://arxiv.org/abs/2612.06314 "ScaleTok: How Should Latent Token Budgets Scale for Diffusion Transformers? — arXiv"
[22]: https://arxiv.org/abs/2612.05897 "Counterfactual First-Success Injection for Text-to-Image Diffusion RL — arXiv"
[23]: https://arxiv.org/abs/2611.40327 "VUM: Visual Unified Model for Image Generation and Perception — arXiv"
[24]: https://arxiv.org/abs/2606.02800 "Cosmos 3: Omnimodal World Models for Physical AI — arXiv"
[25]: https://arxiv.org/abs/2404.02905 "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction — arXiv"
