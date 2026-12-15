# AI Daily

## 2026-12-15｜Sphere Encoders for One-Step Text-to-Image Generation（S3）：一步生成不必是蒸餾出來的——讓模型在球面上「把自己的四步壓成一步」，順便用手術式 token 編輯換來零樣本改圖

## 論文基本資料

- **論文標題**：Sphere Encoders for One-Step Text-to-Image Generation
- **作者**：Ruchit Rawal<sup>\*</sup>、Menglin Jia<sup>\*</sup>、Kaiyu Yue、Tom Goldstein（<sup>\*</sup>共同第一作者；Menglin Jia 為 Meta，其餘為 University of Maryland；標註「Work done at Meta」）
- **機構**：University of Maryland（Tom Goldstein 實驗室）× Meta
- **發表形式**：arXiv 預印本，arXiv:2612.06311v1 [cs.CV]，2026-12-03 提交；52 頁、CVPR 雙欄模板、無 Comments、無 journal reference，**未經同儕審查**
- **授權**：CC BY-NC-SA 4.0（非商業）
- **專案頁**：<https://sphere-encoder.github.io/t2i>；權重 <https://huggingface.co/tomg-group-umd/sphere-t2i>；程式碼標示 coming soon
- **模型**：S3-L = 918M 參數的 24 層 MMDiT（寬度 1024），條件為凍結 Qwen3-VL-2B 的文字 token 序列，工作在凍結 DINOv2-B（含 registers）的稠密特徵潛空間（$32\times32\times768$），解碼器是 PixArt-α 風格的 28 層 Transformer（寬度 1152，每個 latent token 解 16×16 像素）
- **訓練**：約 5,000 萬組圖–文對（Scale-RAE、FLUX-Reason-6M、Fine-T2I、Echo-4o、i1），從零開始 12 萬步（256² 8 萬步 + 混合解析度 4 萬步，其中 80% 為 512²）
- **關鍵詞**：sphere encoder、one-step generation、self-compression、training-free editing、token surgery、frozen visual latent、null caption
- **資助**：DOE ASCR（Argonne ALCF）、NSF TRAILS、Coefficient Giving、Schmidt Sciences 的 Science of Trustworthy AI 計畫

## 為何選它

今天先把 arXiv cs.CV 在 12-03 至 12-11 的新投稿（`image generation` 關鍵詞下 50 篇，加上 Hugging Face Papers 日榜與週榜）掃過一遍，再用 repo 既有 254 篇解析做去重（Code as Pixels、Jeveration、DF、DPC、DeepSink、ProbFormer、NVA、CEqM 等都已寫過），最後依「作者／機構、方法的可遷移性、實驗可信度、與你偏好軸（energy-based transformer、JEPA、VAR、training-free、attention modulation、zero-shot）的契合度」排序。

候選與取捨如下。**How Should We Scale Visual Generation at Test Time?**（2612.11710，CMU，Deepak Pathak、Katerina Fragkiadaki）系統比較 depth／breadth／hybrid 的測試時策略，用 8 步的 Qwen-Image-2.1-Turbo 在 GenEval2 上贏過 GPT-Image-2.6，實用價值極高，但它的本體是「策略掃描 + 成本會計」，數學內核薄，且與 12-14 已寫的 Code as Pixels（test-time scaling 那一節）重疊。**Qwen-Image-2.1**（2612.18943）是 20B 的開源基座，混合粒度 causal attention 讓 8 張參考圖的 KV cache 可重用、端到端 6.70×，工程味道重但屬技術報告。**TinyLoop**（2612.10823）把 depth pruning 與 weight-shared 區塊迴圈結合，DiT-XL/2 減 49.6% 參數只掉 0.49 FID，和 repo 的 looped／energy 主題貼近，但偏系統優化。**RouteUp**（2612.08704）把稠密 DiT upcycle 成 MoE，提出 routing exposure bias 與 cross-state routing alignment，想法漂亮。**WeGen2**（2612.01618，Tencent WeChat Vision + SJTU，61B/7B）用 A-MoT + A-AttnRes 做原生像素空間的統一生成，其中「generation 分支可獨立選擇影像與 timestep 殘差」其實就是一種 depth-wise 的 attention modulation，值得日後單獨讀。

Sphere Encoders 勝出的理由有三個。第一，**它挑戰的是範式，而不是某個模組**：目前一步生成幾乎都走「train-slow, adapt-fast」（先訓練多步擴散，再蒸餾成一步），S3 則主張在球面上**訓練時就壓縮**，不需要教師模型、不需要 step-size 課程，918M 模型在單次前向、不用 CFG 的情況下拿到 GenEval 0.82。第二，**幾何是可推導、可證偽的**：論文給出 $\cos(v_{\mathrm{hi}},v'_{\mathrm{hi}})\approx\sin^2\alpha+\cos^2\alpha\cos(v,v')$，用一句話解釋了「一步為什麼會糊」，並由此推出三項損失各自的分工；這種「一條式子決定一個設計」的論文，最適合拿來長出自己的變體。第三，**它與你的偏好軸有多個接點**：凍結視覺編碼器上的潛在預測（JEPA 的味道）、球面上的確定性映射與 mode-seeking（energy-based 的味道）、token 層級的 canvas 手術（training-free 與 attention modulation 的味道）、以及零樣本編輯（zero-shot）。

![S3 Figure 1：一步生成的樣本與編輯。上排是 512×512 的文字生圖；下排是零樣本主體編輯（刪除、搬移、放大縮小、換背景）、塗抹式佈局控制，以及微調後的指令編輯。全部都是單次前向、不用 guidance。](../../../../asset/2026-12-15-SphereEncoders/s3_fig1_teaser.jpg)

## 背景／相關研究

**球面編碼器這條線**。原始 Sphere Encoder（Yue、Jia、Hou、Goldstein，arXiv:2602.15030）用一個自編碼器把自然影像均勻映射到高維球面，再用解碼器把隨機球面點解回影像，因此「生成」退化為「解一個隨機點」，單次前向就能出圖；Sphere Encoder 2（arXiv:2610.02208，同組）指出兩個病灶：隨機點集中在赤道附近而訓練旋轉從未到達該區域，以及像素重建損失逼解碼器對多個可能影像取平均，因而模糊。Sphere Latent Encoder（Do、Nguyen、Li，MBZUAI，NeurIPS 2026，arXiv:2605.15592）把「編碼—解碼」換成「凍結特徵空間裡只訓練一個生成器」，避免在像素空間反覆來回，這就是 S3 直接沿用的骨架。TextSphere（arXiv:2611.23155）用 CLIP + AdaLN 把球面編碼器推到文字條件，但沒有跨模態對齊，實測仍落後。

**一步生成這條線**。主流是從強教師蒸餾：progressive distillation、consistency distillation、DMD/DMD2、adversarial distillation、MeanFlow、shortcut、TwinFlow（self-adversarial flows，20B 上 GenEval 0.83）。從零訓練的少數：TiM／Transition Models（Wang 等，CVPR 2026，arXiv:2509.04394）用任何步數的轉移目標，865M 在 GenEval 0.66；Priming Models（Park、Kim、Du、Chen、Han，arXiv:2610.20331）先用固定噪聲等級的重建目標「priming」，再做特徵空間的分布訓練，258M 就拿到 GenEval 0.82、DPG 82.6，是 S3 最直接的對照組。

**表徵自編碼器（RAE）這條線**。S3 的解碼器沿用 RAE（Zheng、Ma、Tong、Xie，ICLR 2026，arXiv:2601.16208）的配方：凍結 DINOv2 的特徵 + 在該特徵上訓練的像素解碼器。差別在 S3 把解碼器**也訓練在噪聲視角上**（多數角度到 85°），所以生成器的預測不必落在真實影像的 latent 流形上也能被解成合理影像——這是一個容易被忽略、但很關鍵的鬆綁。

**編輯這條線**。擴散／流模型的免訓練編輯多半在潛空間做反演、速度編輯或注意力操縱（DDIM inversion、SDEdit、FlowEdit、FluxSpace），要嘛漂移、要嘛需要多步；程式化路線（SVG/HTML 渲染、Pixel as Code）有精確結構但沒有自然影像先驗；昨天讀的 Code as Pixels（arXiv:2612.17346）則在去噪中途解出 $\hat x_0$ 讓 agent 寫 Python 改像素。S3 走第四條：**在凍結的稠密視覺 token 上做「拼貼 + 重噪 + 單次重繪」**，靠 copy-back 精確保住不想動的 token。

## 核心貢獻

第一，**把球面編碼器推到自由文字條件、而且是原生一步**。過去球面編碼器的條件是類別標籤（單一 embedding 走 AdaLN），S3 改成吃整串 Qwen3-VL-2B 的文字 token，並讓生成器與文字在每個 block 做 joint attention；論文稱這是「第一個在數千萬張圖上訓練的原生一步生成式潛在自編碼器」。

第二，**self-compression：用自己的 $k$ 步 rollout 當 teacher**。高噪聲視角不拿訓練影像當目標（那會回歸到均值），而拿模型自己從同一個起點跑 $k=4$ 步的結果當目標，且每步沿起點 $u^{(0)}$ 重噪以維持確定性。訓練過程中 sampler 變好，目標也跟著變好，一步生成能力是「長出來的」，不需要額外的蒸餾階段。

第三，**用噪聲角度把監督分工講清楚**。低噪聲視角由真實影像監督（$\mathcal L^{\mathrm{rec}}_{\mathrm{lat}}$、$\mathcal L^{\mathrm{rec}}_{\mathrm{pix}}$），高噪聲視角由模型自己監督（$\mathcal L^{\mathrm{con}}_{\mathrm{lat}}$、$\mathcal L_{\mathrm{self}}$），並給出「為什麼高噪聲不能回歸到真實影像」的解析理由（Eq. 9/16）。

第四，**把「可讀的潛空間」變成編輯介面**。凍結 DINOv2 的 token 可以被一個 0.7–2.9M 參數的小分割頭讀出物件（mIoU 0.55），因此刪除、搬移、縮放、換背景、重排佈局都能用「改 canvas + 重噪到某個角度 + 單次生成 + copy-back」完成，全部不需要成對編輯資料；同一顆模型只要 20k 步微調，就再多出修補、外擴、分割／深度控制與指令編輯。

第五，**球面上的 walk**。文字條件線性插值、起點 latent 球面插值、屬性方向位移，都能產生「每格都是完成品」的連續影像，而不是 cross-fade；這給了一個觀察生成器「學到了什麼幾何」的新探針。

## 技術方法

### 3.1 球面座標與噪聲角度：$\alpha=\arctan\sigma$ 是怎麼來的

編碼器輸出 $E(x)\in\mathbb R^{N\times C}$，spherify 函數 $f$ 把它展平並縮放到單位 RMS：

$$
v=f(E(x))\in\mathcal S=\{u\in\mathbb R^{NC}:\lVert u\rVert=\sqrt{NC}\},
$$

於是每個點都在半徑 $\sqrt n$（$n=NC$）的球面上。訓練時對同一個 $v$ 沿同一方向 $\epsilon\sim\mathcal N(0,I)$ 加兩次噪聲，得到低噪聲視角與高噪聲視角：

$$
v_{\mathrm{hi}}=f(v+\sigma\epsilon),\qquad v_{\mathrm{lo}}=f(v+\sigma'\epsilon),\qquad \sigma'\le\sigma .
$$

由於 $f$ 只做縮放，$v$ 與 $v_{\mathrm{hi}}$ 的夾角就是 $v$ 與 $v+\sigma\epsilon$ 的夾角。在高維下 $\lVert\epsilon\rVert^2=n(1+O(n^{-1/2}))$、$\cos(v,\epsilon)=O(n^{-1/2})$，所以

$$
\cos\big(v,f(v+\sigma\epsilon)\big)=\frac{\lVert v\rVert^2+\sigma\langle v,\epsilon\rangle}{\lVert v\rVert\,\lVert v+\sigma\epsilon\rVert}\approx\frac{1}{\sqrt{1+\sigma^2}},
$$

也就是**噪聲角度 $\alpha\approx\arctan\sigma$**（論文附錄 A 的 Eq. 13）。這個式子把「噪聲強度」與「球面角度」綁在一起，後面所有設計都用角度講話：$\sigma=r\tan\alpha_{\max}$，$r$ 從 logit-normal 抽樣，並有一部分樣本從 $[\tan\alpha_{\max},\tan\alpha_{\mathrm{top}}]$ 抽以覆蓋接近 90° 的視角。

### 3.2 為什麼一步會糊：90° 處輸入與影像無關，回歸只能回到「均值」

一步生成從「隨機球面點」出發，也就是 $\alpha\to90^\circ$。此時高噪聲視角 $v_{\mathrm{hi}}\approx\cos\alpha\,v+\sin\alpha\,\epsilon$ 中影像項的權重 $\cos\alpha\to0$，輸入幾乎只由噪聲與 caption 決定。若兩張影像 $v$、$v'$ 用同一個 $\epsilon$、同一個 $\sigma$ 加噪，則

$$
\cos\big(v_{\mathrm{hi}},v_{\mathrm{hi}}'\big)\approx\frac{\sigma^2+\cos(v,v')}{1+\sigma^2}=\sin^2\alpha+\cos^2\alpha\cos(v,v'),
$$

在 90° 時**不同影像的高噪聲視角幾乎重合**。這意味著同一個輸入（噪聲 + caption）對應「所有 caption 說得通的影像」；用平方損失回歸到其中一張，最優解就是這些目標的均值（$\ell_1$ 是中位數、餘弦損失是方向的均值）。於是模型輸出「看起來像很多張圖的平均」——結構在、細節糊、prompt 遵循差。作者在附錄 A 把這件事講得很乾淨：一步的模糊不是容量問題，而是**目標不唯一**。

### 3.3 自我壓縮：把模型自己的 $k$ 步 rollout 當 teacher

既然問題出在「一步的目標不唯一」，解法就是給它一個**與起點一一對應**的目標。S3 的取樣是沒有 timestep 輸入的迭代映射：每一步把上一輪預測放回球面、沿起點重噪固定幅度 $s$、再送回生成器：

$$
\hat z^{(j)}=G(u^{(j-1)},c),\qquad u^{(j)}=f\big(f(\hat z^{(j)})+s\,u^{(0)}\big),
$$

其中 $u^{(0)}=f(\epsilon)$。因為重噪沿的是同一個 $u^{(0)}$ 而不是新噪聲，$\hat z^{(k)}$ 是 $(u^{(0)},c)$ 的**確定性函數**，可以當作單一目標。自我壓縮損失就是讓一步預測去追這個 $k$ 步結果：

$$
\mathcal L^{\mathrm{self}}_{\mathrm{lat}}=d_{\mathrm{lat}}\big(\hat z_{\mathrm{hi}},\operatorname{sg}(\hat v^{(k)}_{\mathrm{hi}})\big),\qquad
\mathcal L^{\mathrm{self}}_{\mathrm{pix}}=d_{\mathrm{pix}}\big(\hat x_{\mathrm{hi}},\operatorname{sg}(\hat x^{(k)}_{\mathrm{hi}})\big),
$$

$$
\mathcal L_{\mathrm{self}}=\mathcal L^{\mathrm{self}}_{\mathrm{lat}}+\mathcal L^{\mathrm{self}}_{\mathrm{pix}},
$$

其中 $\hat v^{(k)}_{\mathrm{hi}}=f(\hat z^{(k)}_{\mathrm{hi}})$、$\hat x=D(\hat z)$、$\operatorname{sg}$ 是停止梯度。目標由當前權重、無梯度地跑 $k$ 步得到（第一步直接重用 $\hat z_{\mathrm{hi}}$，所以每步多 $k-1=3$ 次前向）。**用新噪聲會壞**：每步重抽噪聲會讓目標在兩次抽樣間變動，又退回「平均」；消融顯示 DPG 從 78.1 掉到 67.3、HPSv3 從 8.60 掉到 5.24。

![S3 Figure 2：(a) 三種監督的差異——只有 latent 損失時一步樣本模糊；加上低噪聲的像素損失後有主體但細節不足；加上自我壓縮後，一步樣本才接近四步。(b) 球面上的自我壓縮：一步預測落在兩個 mode 之間，四步 rollout 會「選邊」，$\mathcal L_{\mathrm{self}}$ 就是把一步往自己四步的落點拉。](../../../../asset/2026-12-15-SphereEncoders/s3_fig2_training.jpg)

### 3.4 完整目標與三項損失的分工

$$
\mathcal L=\underbrace{\mathcal L^{\mathrm{rec}}_{\mathrm{lat}}+\mathcal L^{\mathrm{con}}_{\mathrm{lat}}}_{\text{sphere latent encoder}}+\underbrace{\mathcal L^{\mathrm{rec}}_{\mathrm{pix}}}_{\text{low-noise anchor}}+\underbrace{\mathcal L_{\mathrm{self}}}_{\text{high-noise self-compression}},
$$

其中潛在距離 $d_{\mathrm{lat}}(p,q)=\frac{\lambda}{NC}\lVert p-q\rVert_1+1-\cos(p,q)$，像素距離 $d_{\mathrm{pix}}$ 是 LPIPS 與「凍結編碼器特徵的逐 token 餘弦距離」的加權和。三項各有不可替代的作用：

- $\mathcal L^{\mathrm{rec}}_{\mathrm{lat}}$ 與 $\mathcal L^{\mathrm{con}}_{\mathrm{lat}}$ 是球面潛在編碼器的原配方：前者把低噪聲預測拉回真實 latent，後者把高噪聲預測綁到低噪聲預測（$\operatorname{sg}$ 停梯度）。
- $\mathcal L^{\mathrm{rec}}_{\mathrm{pix}}$ 解碼低噪聲預測並與真實影像比對。**一步生成沒有後續步可以修錯**，latent 誤差小不代表解出來的像素誤差小，這一項主要買到細節與 prompt 遵循。
- $\mathcal L_{\mathrm{self}}$ 只監督高噪聲（也就是一步真正會遇到的）視角。

一個值得寫下來的觀察：**常數映射是自我壓縮的平凡不動點**。若 $G(\cdot,c)\equiv c_0$，則 $\hat z_{\mathrm{hi}}=\hat z^{(k)}_{\mathrm{hi}}$，$\mathcal L_{\mathrm{self}}=0$。論文實測也支持這點：拿掉 $\mathcal L^{\mathrm{con}}_{\mathrm{lat}}$ 且用當前權重當目標時，GenEval 直接塌到 0.00、DPG 4.1、HPSv3 $-10.22$，輸出對所有 prompt 都是同一片藍色條紋。所以「不需要 EMA 副本」這個賣點，其實是靠 $\mathcal L^{\mathrm{con}}_{\mathrm{lat}}$ 這條錨鏈撐住的；改用 EMA 0.999 當目標則可以拿掉錨鏈，HPSv3 反而升到 11.13（GenEval 0.79、DPG 76.7）。

### 3.5 取樣：沒有 timestep 的迭代映射

一步生成就是

$$
\hat x=D\big(G(u^{(0)},c)\big),\qquad u^{(0)}=f(\epsilon),\ \epsilon\sim\mathcal N(0,I),
$$

要更多步時就用 3.3 的 $\hat z^{(j)}$，但**每一步都是同一個映射**（生成器不接收時間／噪聲等級），差別只在「重噪幅度 $s$ 與起點」。這種「同一個映射反覆施加、以不動點收斂」的結構，與 Jacobi 迭代／DEQ 的味道相同，也是它能被當成「壓縮 sampler」的前提：$k$ 步只是同一個函數的 $k$ 次合成。

### 3.6 零樣本編輯：canvas、copy-back 與角度 $\alpha$

編輯的核心是「組裝一張 token 畫布，重噪到某個角度，讓生成器補畫，再把不想動的 token 貼回去」。給定影像 $x$ 的 latent $v=f(E(x))$（$32\times32$ 個 token），每次編輯決定畫布 $\tilde v$、保留遮罩 $m\in\{0,1\}^N$、角度 $\alpha$ 與 caption $c$：

$$
u=f\big(f(\tilde v)+\tan(\alpha)\,\epsilon\big),\qquad
\hat v=m\odot\tilde v+(1-m)\odot G(u,c).
$$

所有 token 共用同一個角度，因為生成器沒有噪聲等級條件化，混入乾淨與噪聲 token 會產生破碎紋理。編輯的具體做法（附錄 D.1）：

- **刪除**：把主體 $S$ 連同外擴 2 個 token、下方 4 排（影子落點、水面還要包含倒影）挖空，每排用鄰近背景鏡射填補，$\alpha=85^\circ$、$c=\varnothing$（空 caption，靠 caption dropout 學到），生成器只重畫洞。
- **搬移**：$\tilde v_{i+\delta}=v_i$（$i\in S$），vacated 區域與新影子帶重畫；copy-back 同時保住搬過去的主體與背景。
- **放大／縮小**：在像素域以觸地點為中心縮放到 1.35 倍／0.7 倍再重新編碼，這樣細長部位（腿、尾巴）會跟著走；copy-back 保留被覆蓋超過 60% 的 token。
- **換背景**：只留主體與腳下地面，其餘 token 設 0，$\alpha=87^\circ$，caption 只寫主體與新場景，依主體佔比選「Close-up／Medium shot／Wide shot」開頭。

角度本身是一個可掃描的旋鈕：$75^\circ$–$85^\circ$ 的刪除／搬移／縮放結果幾乎一樣，超過 85° 開始「無中生有」（88° 時原羊的位置冒出一個水壺）；換背景則要到 85° 以上才會長出完整場景。

![S3 Figure 9：token 手術的流程。(a) 由影像的 token 組出畫布，刪除／搬移／縮放／換背景後重噪到角度 $\alpha$，生成器重畫斜線 token，其餘 copy-back。(b) 佈局控制把樣本的 token 依畫出的類別圖重排（$m=0$，不做 copy-back）。](../../../../asset/2026-12-15-SphereEncoders/s3_fig9_token_ops.jpg)

![S3 Figure 10：主體編輯的角度掃描。刪除、搬移、放大、縮小在 75°–85° 幾乎一致，88°–89° 開始生成不存在的物件；換背景要到 85° 以上才成立，粗體是論文採用的角度。](../../../../asset/2026-12-15-SphereEncoders/s3_fig10_angle_sweep.jpg)

### 3.7 佈局控制：把 token 重排到畫出來的類別圖

給一張塗抹式類別圖 $M$（133 類 COCO-panoptic），先把參考樣本的每個背景類別區域（水、岩石、天空）沿著欄位單調重採樣到 $M$ 的對應區域；欄位缺該類別時改沿列重採樣；每個物件則取其類別實例，用「實例 bbox → 塗抹區域 bbox」的變換搬移與縮放，並把實例邊緣的 token 從背景候選中剔除以免重複出現。畫布重噪到 $80^\circ$、用原 caption 生成、**不做 copy-back**（$m=0$），所以模型有空間重新組織細節。掃描顯示 70° 太糊、80° 形狀最乾淨、84° 開始變軟、86° 以上湖泊碎成一圈圓池、不再跟著字母走。

### 3.8 屬性方向：逐 token 的仿射場與 ridge 閉式解

對每個屬性，S3 用**同一顆起點噪聲、只改屬性詞**的 caption 生成 100 組成對樣本，得到 $v^-$（無屬性）與 $v^+$（有屬性）。接著擬合兩個作用在單一 token 上的仿射映射 $A^{\pm}(v_i)=W^{\pm}v_i+b^{\pm}$（$768\times768$ 矩陣、所有格點共享）：

$$
\min_{W^{+},b^{+}}\sum_{n,i}\big\lVert A^{+}(v^{-}_{n,i})-(v^{+}_{n,i}-v^{-}_{n,i})\big\rVert^2+\lambda\lVert W^{+}\rVert^2,
$$

$A^-$ 學反方向。ridge 解有閉式 $W=S_{yx}(S+\lambda I)^{-1}$、$b=\bar y-W\bar x$，$\lambda=0.1\,\mathrm{tr}(S)/768$，bias 不懲罰。因為成對樣本並不嚴格對齊，兩個映射都會學到「把 token 往均值拉」的共性，而屬性本身在兩者中符號相反，所以取差再除二就消掉拉均值、留下屬性：

$$
\phi(v)_i=\tfrac12\big(A^{+}(v_i)-A^{-}(v_i)\big).
$$

位移時把 $\phi(v)$ 縮放到單位 RMS，$\tilde v=f(v+s\,\phi(v))$，用空 caption、零噪聲跑一次 $G$。與「均值差方向」（等同 $W^+=0$，對每個 token 加同一個向量）相比，逐 token 的場會改材質與筆觸而保住構圖，均值差則把整張圖染色、強度 1.5 時還變糊。100 組場景擬合出的場很穩，但縮到 50 組餘弦掉到 0.76、10 組掉到 0.38，單一場景只有 0.11——這說明屬性方向是**統計量**，不是單例。

![S3 Figure 11：屬性方向的三種形式。逐 token 的場把牛的毛變成絨布、把房間畫成印象派，並保住佈局；合成場（絨布減青銅、印象派減炭筆）只在天空變暗；均值差向量則把整張圖染成一片、強度高時變糊。](../../../../asset/2026-12-15-SphereEncoders/s3_fig11_attribute_field.jpg)

### 3.9 微調後的多任務編輯：source token 的三種身份

20k 步微調把 S3-L 變成一個「來源感知」的模型：來源影像的 $N$ 個 token 接在影像序列後面，每個來源 token 帶三種身份之一——**known**（給定像素的編碼 token）、**unknown**（可學習的遮罩 token）、**layout**（類別 + 64 個實例 embedding 之一）。它們與目標 token 同位、共用旋轉位置、走過每一層、輸出丟棄；當某一列沒有任何 known／layout token 時，所有來源 key 在注意力層被遮掉，模型**精確退化回原本的文字生圖映射**。損失仍是 3.4 的目標，但對「來源決定的 token」只監督真值並丟掉一致性項：修補／外擴／佈局的給定像素，以及編輯中與來源相差 12° 以內的 token（12°–24° 線性淡出到自由 token）。深度控制把深度圖當灰階影像、用同一個 $E$ 編碼，因此不需要新參數。

### 3.10 球面上的 walk 與滑桿

文字條件的 walk 在固定起點上線性插值 caption embedding（連 attention mask 一起插值，只出現在一邊的 token 會淡入淡出）；latent 的 walk 在固定 caption 下做球面插值；聯合 walk 同時移動兩者。因為影像不會等速變化，作者用 LPIPS 等距取幀。微調後的模型還支援兩種滑桿：指令滑桿在「Keep the image unchanged.」與編輯指令之間插值；深度滑桿固定深度圖、只插值 caption，並對來源 token 的注意力 logits 加 $\log 0.5$，讓它「固定粗形狀而不是細節」——這是一個很便宜的 attention modulation。

![S3 Figure 5：球面上的 walk。(a) 文字條件 walk（獅子 → 蒲公英）、latent walk（燈塔從草地懸崖到礁石小島）、聯合 walk（貓頭鷹 → 冰鋼琴），以及沿屬性方向的 walk（房間 → 印象派）；(b) 微調模型的指令滑桿（「Keep the image unchanged.」→ 移除腳踏車上的植物）與固定深度圖下的 caption 滑桿。](../../../../asset/2026-12-15-SphereEncoders/s3_fig5_walks.jpg)

## 實驗結果

### 4.1 主表：918M、單次前向、不用 guidance

![S3 Table 1：與多步模型、從預訓練模型蒸餾的一步模型、以及從零訓練的一步模型的比較。NFE 把 CFG 的兩次前向算成兩次；S3-L 在 512×512、不用 guidance。](../../../../asset/2026-12-15-SphereEncoders/s3_table1_main.jpg)

| 模型 | 參數 | 指引 | NFE | GenEval | DPG | HPSv3 |
|---|---|---|---|---|---|---|
| Qwen-Image（多步） | 20B | CFG | 50×2 | 0.86 | 88.5 | 12.31 |
| FLUX.1-dev（多步） | 12B | CFG\* | 50 | 0.68 | 83.8 | 13.46 |
| TwinFlow（一步，蒸餾） | 20B | – | 1 | 0.83 | 86.8 | 11.99 |
| Qwen-Image-Lightning（一步） | 20B | CFG\* | 1 | 0.86 | 87.8 | 10.87 |
| TiM（一步，從零） | 865M | – | 1 | 0.66 | 72.9 | 6.81 |
| Priming（一步，從零） | 258M | – | 1 | 0.82 | 82.6 | 8.56 |
| **S3-L（本文）** | **918M** | **–** | **1** | **0.82** | **78.8** | **10.02** |

幾個讀法。第一，**對比同為「從零訓練」的對手**：相對 TiM，GenEval 0.66 → 0.82、HPSv3 6.81 → 10.02，進步集中在位置（0.57 → 0.83）與屬性綁定（0.42 → 0.68）。相對 Priming，GenEval 打平（0.82），DPG 輸 3.8 分（78.8 vs 82.6），HPSv3 贏 1.46 分（10.02 vs 8.56）。第二，**單看 GenEval 的子項**，S3 的位置 0.83 甚至高於 Qwen-Image 的 0.74，但數量（count）只有 0.65、屬性 0.68，仍是弱項。第三，**和蒸餾的一步模型比**，TwinFlow 20B 的 0.83／86.8／11.99 全面更高，Qwen-Image-Lightning 的 GenEval 0.86 也更高——所以「從零一步」目前在絕對分數上還追不上「大模型蒸餾」，論文的主要論點是「成本—品質的帕雷托前緣」，而不是 SOTA。

### 4.2 損失消融：三項各有不可替代的位置

![S3 Table 2：訓練目標消融（30k 步、同架構同資料）。](../../../../asset/2026-12-15-SphereEncoders/s3_table2_ablation.jpg)

只有球面潛在損失時，GenEval 0.19、DPG 23.0、HPSv3 $-9.90$——一步樣本「沒有明確主體」，但同一個模型跑四步就認得出東西，說明它學到的是多步 sampler 而不是一步生成器。加上低噪聲像素損失後，GenEval 0.67、DPG 42.4，主體有了但發白、缺細節。把像素損失換成自我壓縮（latent 項）可把 HPSv3 拉到 $-2.94$、DPG 59.4，但樣本仍霧；再加上像素項，DPG 74.1、HPSv3 7.50、樣本與四步一樣銳利，但 GenEval 停在 0.62、形狀開始漂移。三者全上才是 0.80／78.1／8.60。附錄另外給出：$k=2$ 是 0.76／75.2／7.41（每步只多一次前向）；EMA 0.999 目標 GenEval 少 0.02、HPSv3 多 0.69；PE-Spatial-L 這個「別家族」的稠密編碼器搭 1.38B 生成器是 0.81／77.0／7.55；一半參數的 S3-B（464M）是 0.80／77.6／8.08。

### 4.3 與解碼器的耦合：一個容易被低估的設計

把 S3-L 的 latent 丟進公開的 RAE 解碼器（同一個 DINOv2-B 潛空間）**不做任何訓練**，佈局與內容仍然對，但 GenEval 掉到 0.78、HPSv3 掉到 5.58；只要 5k 步微調就能回到 0.79／78.5／8.25。反之，把 caption 拿掉（空 caption 解碼）只掉到 0.81／78.0／9.92。結論很清楚：**佈局、物件、屬性住在生成器的 latent 裡，而「畫質」住在生成器與解碼器的配對裡**。這也解釋了為什麼 S3 敢把解碼器訓練在噪聲視角上（多數到 85°）：生成器的預測本來就不會落在真實 latent 流形上。

### 4.4 銳利度與 patch 接縫

用 Laplacian 變異數量銳利度（1,000 張、512²）：TiM 是 $1468\pm54$，是實照 $612\pm18$ 的 2.4 倍；S3-L 是 $341\pm10$、Priming 是 $331\pm9$，都偏軟。用 JPEG blockiness 的推廣（跨 cell 邊界的 $|d_h|$ 均值除以 cell 內均值，$c=16$）量接縫：Priming 1.36、S3-L 1.13、TiM 1.00、實照 1.04——也就是說 Priming 的格線感比 S3 明顯，而 TiM 沒有格線但過度銳化。這組數字很誠實地把「一步模型的兩種病」分開：一種是軟（S3、Priming），一種是假細節（TiM）。

![S3 Figure 3：三個從零訓練的一步模型在同一組 prompt 與 seed 下的樣本。TiM 在船槳與木樁上過度銳化，Priming 在水面出現 patch 對齊的接縫，S3 較軟但整體最協調。](../../../../asset/2026-12-15-SphereEncoders/s3_fig3_samples.jpg)

### 4.5 零樣本編輯的前提：潛空間要「可讀」

![S3 Table 6：同一套小頭（0.7–2.9M 參數）在不同潛空間上的可讀性。DINOv2 的 token 能讀出物件（mIoU 0.55）與深度（ordinal 0.96），像素重建潛空間幾乎讀不出物件（0.05／0.02）。](../../../../asset/2026-12-15-SphereEncoders/s3_table6_latent.jpg)

這張表是整篇論文最容易被略過、但最關鍵的一張：零樣本編輯不是「模型很會改」，而是「**token 上讀得出物件**」。分割頭在 DINOv2 潛空間上 mIoU 0.55（EoMT 自己在 COCO val 上是 0.69），換到 DC-AE（TiM、SANA-Sprint）掉到 0.05、SD VAE 掉到 0.02。沒有可讀的物件，就沒有「選取主體 → 動它的 token」這一步。

編輯的質性結果分三塊：主體編輯（刪除羊、搬移羊、放大縮小、把羊換到岩石海岸、把紅雀換到櫻花枝上，背景由生成器補畫）、佈局控制（把瀑布加寬、把湖面改成 SPHERE 六個字母，每格都跟著塗抹圖走）、以及 20k 步微調後的修補／外擴／分割控制／深度控制／指令編輯。論文沒有給任何編輯 benchmark 的數字——這是它最大的實驗缺口（見下節）。

![S3 Figure 4：編輯的三種能力。(a) 零樣本主體編輯（斜體是新的背景描述）；(b) 零樣本佈局控制，輸出跟著內插的塗抹圖；(c) 一個微調後的模型同時做修補、外擴、分割圖控制與指令編輯，全部單次前向、不用 guidance。](../../../../asset/2026-12-15-SphereEncoders/s3_fig4_editing.jpg)

### 4.6 失敗模式（作者自陳）

一步生成最弱的是**計數與文字渲染**：GenEval 的 count 只有 0.65（Qwen-Image 0.90），DPG 的 Other 類別只有 71.6（頂尖多步模型 85.6–90.4）。零樣本編輯會出現：換背景時多出第二隻動物、caption 要求換姿勢但姿勢不變（同一個 token 同時編碼形狀與姿態）、搬移主體後影子或倒影留在原地。微調後，全域編輯（整場下雪）比單一物件編輯（換顏色）可靠。

## 相關研究與引用情況

S3 站在三條線的交會處：球面編碼器（Sphere Encoder → Sphere Encoder 2 → Sphere Latent Encoder（NeurIPS 2026）→ TextSphere）、從零訓練的一步生成（TiM／Transition Models（CVPR 2026）、Priming Models）、以及凍結表徵自編碼器（RAE，ICLR 2026）。它與這些工作的差別可以一句話說清：**球面編碼器原本在像素空間用重建損失做自編碼；S3 把生成器搬進凍結的 DINOv2 潛空間，並用「自己的多步 rollout」當高噪聲目標**。

截至 2026-12-15，論文上線 12 天，Semantic Scholar 的引用列表為空、尚無正式 venue；同期的鄰近工作有 TextSphere（把球面編碼器推到文字，但沒有 cross-modal 對齊）、Qwen-Image-2.1（開源基座，混合粒度 causal attention）、TwinFlow（self-adversarial flows，20B 一步 0.83）與 Priming Models（258M 一步 0.82／82.6）。

和 repo 已寫過的幾篇放在一起看，會出現一條清楚的譜系。**DF（Dino Forcing，2610.11751）**證明「預測凍結 DINO 特徵、再用預測反過來條件化自己」可以把 ImageNet 256² 的 FID 壓到 1.84；S3 則是把同一個「凍結 DINO 潛空間」當成**生成空間**，差別在 DF 仍在多步去噪的框架裡、S3 直接學一步映射。**DPC（2612.07941）**用梯度切分把影片擴散模型變成隨機 JEPA；S3 的自我壓縮在精神上更接近「on-policy 的自蒸餾」，但它證明了**不動點可以取代教師**。**DeepSink（2612.01437）**研究 next-scale 自回歸的注意力匯，發現模型在回讀自己的過去；S3 的 copy-back 則是「人為指定哪些 token 是過去、不准重寫」。**ProbFormer（2612.05810）**讓凍結 Transformer 回報每個 token 的不確定性；S3 的角度 $\alpha$ 是全圖一個純量，兩者合起來正好是「逐 token 的自適應角度」。而**Code as Pixels（2612.17346，昨天）**與 S3 是同一問題的兩個極端：前者在**像素空間**用外部 agent 改圖、需要多步模型與重新編碼；後者在**token 空間**用手術改圖、只需單次前向，但需要一個可讀的稠密潛空間。

## 個人評價與意義

**它真正解決了什麼。** 一步生成的核心矛盾是「一個噪聲點對應多張合理影像」，而 S3 的答案不是換損失函數，而是**換目標的來源**：把「資料集裡的那一張」換成「模型自己從同一個點出發會走到的那一張」。這個操作把「不確定的多對一」變成「確定的多對一」（同一個起點、同一個 caption、同一個確定性 rollout），於是回歸不再平均。我認為這是這篇論文最可遷移的一招：**任何「目標不唯一」的生成式訓練，都可以試著用模型自己的確定性 rollout 當目標**。

**與蒸餾的界線其實很模糊。** 嚴格說，$\mathcal L_{\mathrm{self}}$ 是「以自己當教師、以固定 $k$ 步 Euler 式 rollout 為軌跡」的 consistency 蒸餾，差別只在教師沒有 EMA、也沒有預訓練的多步模型。作者用「no separate distillation stage」來強調差異，但讀者應該理解為：**它把蒸餾折進了訓練迴圈**，省下的是「先練一個多步教師」的成本，而不是省下蒸餾本身。論文沒有報訓練算力（GPU 小時、FLOPs），所以「比蒸餾便宜」這句話目前只有概念上的支持。

**批判點，逐條列出。**

1. **主表的比較對自己有利的部分被放大、不利的部分被誠實承認，但兩者放在一起看仍需小心。** S3-L 對 Priming 是「GenEval 打平、DPG 輸 3.8、HPSv3 贏 1.46」，而 Priming 只有 258M 參數（S3-L 的 28%）。論文把 HPSv3 當成「人類偏好」的代理，但 HPSv3 是一個無界、可為負的獎勵模型分數，和 DPG 的細粒度遵循度不是同一個量綱；用「一勝一負」來宣稱「匹配」是合理的表述，但不足以說「更好」。
2. **所有 baseline 都是自己重跑的，每個 baseline 只有一組取樣設定。** 附錄 C 給了每個 baseline 的原生解析度與取樣設定，這比直接抄論文數字負責，但單一設定的重跑對某些 baseline 可能不公平（例如 FLUX.1-dev 的 50 NFE 設定、Qwen-Image 的 CFG 尺度），而且**沒有報告任何 run-to-run 變異或 seed**。
3. **「從零」的代價沒有被量化。** 12 萬步、5,000 萬對、每步多 3 次生成器前向（$k=4$），與蒸餾路線（先用 50 NFE 訓一個教師、再蒸餾）相比誰貴，取決於教師的訓練成本；論文沒有給任何算力表，這是一個明顯的缺口。
4. **自我壓縮的穩定性靠外部錨鏈。** 沒有 $\mathcal L^{\mathrm{con}}_{\mathrm{lat}}$ 且用當前權重時，訓練塌成常數（GenEval 0.00）。這是因為常數映射是 $\mathcal L_{\mathrm{self}}$ 的平凡不動點；論文把 EMA 當成替代方案（HPSv3 11.13），但沒有分析「什麼條件下自我壓縮不會塌」的理論界。這正是 energy-based／不動點訓練社群的老問題（收縮性、停止準則），值得補。
5. **零樣本編輯完全沒有 benchmark。** 主體編輯、佈局控制、屬性 walk 都只有質性圖，選取角度是「在四張圖上憑眼睛挑」，而且 baseline（TiM、SANA-Sprint、SD-Turbo）的角度也是憑眼睛挑。這對「零樣本」的宣稱是致命的軟肋：讀者無法判斷 85°／87°／80° 是普適的，還是這四張圖的特例。
6. **分割頭不是零樣本的一部分。** 它需要 150 萬張圖 + EoMT 偽標籤 + Depth-Anything-V2 偽標籤訓練，雖然沒有成對編輯資料，但「training-free」這個詞在此處只成立於「不需要編輯訓練」。論文的措辭（"without editing-specific training"）是準確的，但轉述時容易失真。
7. **屬性方向不是「零樣本」，而是「零真實成對資料」。** 它需要 100 組由模型自己生成的成對樣本，並且在 10 組場景時餘弦就掉到 0.38。把它當成「可即時計算的編輯旋鈕」需要先花 100 次生成，這在互動場景是有成本的。
8. **球面均勻性的假設沒有被檢驗。** 整篇的幾何都建立在 $\epsilon$ 與 $v$ 幾乎正交、$\lVert\epsilon\rVert^2\approx n$ 上，這對 iid 高斯成立，但 DINOv2 的特徵分布是否真的「均勻鋪在球面上」、有效維度是多少，論文沒有量（例如 participation ratio、cosine 譜）。如果 DINOv2 的 latent 集中在某個子空間，$\alpha=\arctan\sigma$ 的對應就會偏，而所有角度旋鈕（85°、87°、80°）都建立在這個對應上。
9. **解析度只有 512²。** 沒有 1024² 的比較，也沒有延遲／吞吐的實測（只報 NFE=1）。對「一步生成＝快」這個賣點，缺一個端到端時間表。
10. **解碼器的「噪聲訓練」是一個隱藏假設。** 因為解碼器學過從噪聲視角重建，生成器可以輸出偏離流形的 latent 仍被解成合理影像；這讓「球面」的幾何論證在推論端被鬆綁，但也意味著「latent 是否真的在球面上」不再是可觀測的性質——論文沒有做「把 $f$ 換成 identity 會怎樣」的對照。

**意義。** 把「一步生成」從「蒸餾技巧」提升為「訓練目標的設計問題」，並順手把「編輯」從「反演 + 多步取樣」變成「token 拼貼 + 單次重繪」。對你關心的幾條線，它給了三樣東西：一個**可讀的凍結潛空間**（JEPA 式的表徵生成）、一個**確定性 rollout 當目標**的訓練範式（energy／不動點的味道）、以及一個**角度旋鈕**（training-free 的編輯強度控制）。這三樣都不需要重訓整個模型，正好是可以拿來做實驗的鉤子。

## 延伸線索（可證偽的下一步）

1. **把自我壓縮寫成能量模型的形式。** 一步映射 $T:S\to\mathcal X$ 是球面均勻先驗的推前（pushforward），而 $\mathcal L_{\mathrm{self}}$ 要求 $T$ 是 $G^k$ 的不動點近似。可以定義能量 $E_\theta(v)=\lVert G(v)-G^k(v)\rVert^2$ 並檢驗：(i) 它是否在訓練資料上與 FID／GenEval 負相關；(ii) 把它當推論期的停止準則（跑幾步直到 $E$ 低於閾值）是否比固定 $k=4$ 更省。若 $E$ 與品質無關，這條線就斷。
2. **用殘差當「編輯可行性」的免訓練分數。** DF 用 $R_t=\lVert\mathbb E[\tilde\phi(x)\mid x_t]\rVert$ 當表徵預測的可靠度；S3 可以量 $\lVert\hat v-G(f(\hat v),c)\rVert$ 與編輯成功率（人工標 50 例）的 Spearman 相關。若相關低於 0.3，這個分數就沒有實用價值。
3. **逐 token 的角度。** 論文說「混入乾淨與噪聲 token 會產生破碎紋理」，但那是因為所有 token 用同一個 $\alpha$ 的線性混合；如果改成「依分割頭的類別信心給每個 token 不同的 $\alpha_i$」，預測主體邊緣（信心低）需要更大的角度、主體核心（信心高）需要更小的角度。可證偽的預測：邊緣 artifacts 減少、且 85° 的「無中生有」門檻往後推。
4. **把 canvas 搬到 VAR。** next-scale 模型（Infinity、HART、repo 的 SparVAR／DeepSink 線）的 token 有尺度層級，copy-back 可以只在粗尺度做、細尺度自由重畫；預測：粗尺度 copy-back 比 S3 的等角 copy-back 更不容易在 87° 以上崩壞，因為粗尺度本身承載的是佈局而不是細節。
5. **球面測試時擴展。** 從同一 caption 抽 $K$ 個起點，用「$G^4$ 相對 $G^1$ 的改動量」當免費 verifier 選最好的一張（改動小＝模型有信心），檢驗它是否比隨機選在 GenEval 上多 2–3 分。這是 Code as Pixels 的 test-time scaling 在球面上的對偶。
6. **用 canvas 複製修 count。** S3 最弱的是 count（0.65）。把物件的 token 區塊複製一份到空白處、重噪到 85°，看 GenEval count 子集能否提升；預測會提升但會犧牲遮擋關係（複製的物件不會被前景正確遮住），這個 trade-off 本身就是可量測的。
7. **球面均勻性的診斷。** 對 DINOv2-B 的 1 萬張影像 latent 量 participation ratio 與 cosine 相似度譜，檢驗 $\cos(v,v')$ 的分布是否如 $n^{-1/2}$ 所預測的那樣集中在 0 附近；如果不是，$\alpha=\arctan\sigma$ 的角度對應就要重校，而所有 80°／85°／87° 的旋鈕都要跟著平移。
8. **與 attention modulation 結合。** 深度滑桿的 $\log 0.5$ 偏移是一個「來源 token 的溫度」，可以推廣成 per-source-type 的溫度（known／unknown／layout 三種各一個），並量測「編輯強度—溫度」曲線是否單調；若單調，就能把「編輯強度」變成一個連續旋鈕，而不是 20k 步微調後才有的插值。

## 參考資料

1. Rawal, Jia, Yue, Goldstein. *Sphere Encoders for One-Step Text-to-Image Generation.* arXiv:2612.06311v1, 2026. <https://arxiv.org/abs/2612.06311>；專案頁 <https://sphere-encoder.github.io/t2i>
2. Yue, Jia, Hou, Goldstein. *Image Generation with a Sphere Encoder.* arXiv:2602.15030, 2026.
3. Yue, McLeish, Rawal, Bartoldson, Jia, Goldstein. *Sphere Encoder 2.* arXiv:2610.02208, 2026.
4. Do, Nguyen, Li. *Efficient Image Synthesis with Sphere Latent Encoder.* NeurIPS 2026, arXiv:2605.15592.
5. Zhang, Koushik, Wang, Wang. *TextSphere: Efficient Text-to-Image Generation via Shared Hyperspherical Alignment and Uniformity.* arXiv:2611.23155, 2026.
6. Park, Kim, Du, Chen, Han. *Are We Overthinking One-Step Generation?（Priming Models）* arXiv:2610.20331, 2026.
7. Wang 等. *Transition Models: Rethinking the Generative Learning Objective（TiM）.* CVPR 2026, arXiv:2509.04394.
8. Zheng, Ma, Tong, Xie. *Diffusion Transformers with Representation Autoencoders（RAE）.* ICLR 2026, arXiv:2601.16208.
9. Cheng, Sun, Li, Lin. *TwinFlow: Realizing One-Step Generation on Large Models with Self-Adversarial Flows.* ICLR 2026.
10. Wang 等. *Qwen-Image Technical Report.* arXiv:2508.02324, 2025.
11. Yin 等. *Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model.* arXiv:2612.18943, 2026.
12. Jaiswal, Prabhudesai 等. *How Should We Scale Visual Generation at Test Time? Depth, Breadth, and Hybrid Strategies.* arXiv:2612.11710, 2026（本日候選之一）。
13. Du 等. *Code as Pixels: Language Model Programs for Better Image Diffusion.* arXiv:2612.17346, 2026（repo 2026-12-14 已解析）。
14. Ghosh 等. *Dino Forcing Flow Models.* arXiv:2610.11751, 2026（repo 2026-12-05 已解析）。
15. Chen 等. *VUGEN、SVG-T2I、Pixel as Code* 等程式化／表徵化生成路線，見原文參考文獻 [11][61][75]。
