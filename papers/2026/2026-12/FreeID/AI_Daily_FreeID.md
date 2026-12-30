# AI Daily

## 2026-12-30｜FreeID（Calibrating Attention for Identity Preservation in IT2I Models）：統一注意力的模型「知道該看哪」，但「不知道該看多少」——在凍結的 FLUX.2／LongCat 裡，只對臉部關鍵點對應的稀疏注意力連線加一個有閉式漂移上界的 logit 偏置 $\beta_z$，免訓練把跨視角人臉相似度提升 5–17%，且 $\tau\approx 1.5/(N_{\rm blocks}N_{\rm steps})$ 幾乎能從架構直接算出來（SNU，ICLR 2027）

> **今日一句話**：image-conditioned T2I（IT2I）把文字 $T$、參考圖 token $I$、生成 token $Z$ 串成同一條序列做 joint attention，於是「個體身份」是走**參考注意力通道**傳遞的；但作者量出模型把 2.73 的歸一化參考注意力給了頭髮／衣服，只給臉 1.78。FreeID 不改權重，只做兩件事：用模型**自己的注意力**把參考圖的四個臉部關鍵點（雙眼、鼻、嘴）token 對到生成端的臉 token（$M_k=\sum_{i\in R_k}A^I_{:,i}$，Otsu 自動切），再只對累積注意力質量前 $r=0.8$ 的參考 token 加 logit 偏置 $B_{z,j}=\beta_z\tilde M_{{\rm bias},z,j}$。關鍵是 $\beta_z$ 不是超參數：兩群視角下 $\lVert\Delta o_z\rVert=\Delta p_z\lVert v_\Omega-v_{\bar\Omega}\rVert\le\tau$ 給出閉式 $\beta_{\max,z}$，而 $\tau\approx 1.5/(N_bN_s)$ 在三種骨幹上幾乎吻合（80／160／1344 次注入）。Unsplash 上 FLUX.2-klein InsightFace 0.478→0.537（+12.3%）、CelebA 0.485（+16.3%／AdaFace +17.2%），使用者偏好 90.06%，延遲只多 15.5%、記憶體不變。（Wongi Jeong、Seunggyu Lee、Suh Yoon Jeon、Kyungryeol Lee、Se Young Chun，首爾大學 SNU，ICLR 2027，arXiv:2612.43222v1）

![Fig. 1：FLUX.2-klein 在參考圖與生成圖視角不同時身份漂移，加上 FreeID 後（下半列）臉型與五官更貼近參考圖。](../../../../asset/2026-12-30-FreeID/freeid_fig1.png)

## 論文基本資料

- **論文標題**：FreeID: Calibrating Attention for Identity Preservation in Image-conditioned T2I Models
- **作者**：Wongi Jeong<sup>\*</sup>、Seunggyu Lee<sup>\*</sup>、Suh Yoon Jeon<sup>\*</sup>、Kyungryeol Lee<sup>\*</sup>、Se Young Chun<sup>†</sup>（<sup>\*</sup>共同第一作者；<sup>†</sup>通訊作者）
- **機構**：首爾大學（Seoul National University）電機與電腦工程系、INMC & IPAI；資助含三星電子 MX 事業部、IITP、NRF、BK21 FOUR
- **發表形式**：**ICLR 2027 正式論文**（PDF 標頭「Published as a conference paper at ICLR 2027」）；arXiv:2612.43222v1 [cs.CV]，2026-12-23 提交，41 頁（正文 10 頁＋附錄）
- **專案頁**：<https://ignoww.github.io/FreeID_project>（權重／程式碼狀態在正文中未明示）
- **受測骨幹**：FLUX.2-dev（32B、28 步、4-bit）、FLUX.2-klein-4B（4 步蒸餾）、LongCat-Image-Edit-Turbo（8 步蒸餾）；附錄另含 PuLID、DreamO、OmniGen v1、UNO、Qwen-Image-Edit、FLUX.1-Kontext、InfiniteYou、UMO、Wan2.2／Hunyuan-I2V
- **關鍵詞**：training-free、attention modulation、logit bias、identity preservation、zero-shot personalization、IT2I、trust-region calibration
- **AI 使用聲明**：作者聲明部分證明推導、實作、翻譯與文獻整理使用生成式 AI 輔助，並已人工驗證

## 為何選它

今天是 arXiv cs.CV 上 12-20 至 12-29 的新投稿（`training-free`／`energy-based`／`JEPA`／`visual autoregressive`／`flow matching`／`video generation` 六組查詢，共約 300 篇）與 Hugging Face Papers 趨勢頁的掃描日。HF 趨勢榜今天幾乎全是 agent harness（FreeHand、Harness²、nanolize、MiniSkydive），不在你的主線上；其他值得記的候選有：

- **Eliminating Classifier-Free Guidance in Diffusion Transformers with One Linear Layer**（2612.44509，Bocheng Li、Linli Xu）：凍結骨幹下用一個線性層 InL 把深層語義特徵餵回第一塊以取代 CFG，NFE 減半，與 repo 的 CFG 線（免 CFG 蒸餾、Antelope 類）可對照——**另一天可寫**。
- **Guidance Does Not Extrapolate: Resolution-Equivariant Guidance for DiTs**（2612.42348，單作者）：DiT 超解析度時 CFG 權重不 extrapolate，免訓練補上低頻帶——training-free guidance 線的候選。
- **JEPA's Last Exam**（2612.45727，Zhewen He、Yi Fang 等）：36 個世界模型 checkpoint 的決策相關區辨基準，V-JEPA 2.1-g 與 V-JEPA 2-g 互有勝負——評測型，與 repo 的 JEPA 線（DPC、360°-JEPA、LR-JEPA）互補但偏基準。
- 其他：**Rethinking Forward Noising**（2612.43245，免訓練資料蒸餾）、**Fisherprint**（2612.36179，Adobe、用 Fisher 資訊比較控制任務）、**Camsistency**（2612.37715，免訓練跨視角注意力路由）、**Milanfar & Delbracio 的 diffusion 入門**（2612.35771，Google）。

選 FreeID 有三個理由。第一，它是**頂會正式論文**（ICLR 2027），且方法線正好踩在你偏重的 **training-free ＋ attention modulation ＋ zero-shot** 交叉點：不改權重、只改 logit 偏置，就完成「單張參考圖個性化」。第二，它的核心量 $\beta_z$ 不是憑感覺調的，而是**「對注意力輸出的擾動預算 $\tau$」的閉式解**，這跟你 repo 內 **TRACE**（有界 text-side K/V steering）、**Image Key Steering**（Key 殘差縮放）、**JointAttnSafety**（KV patching）、**DeepSink**（注意力讀回）是同一條「把注意力當可編輯介面」的線，但 FreeID 多了一個**全域預算分配**的視角，很適合當 energy／trust-region 的切入點。第三，它的失敗模式很乾淨：**只作用在有原生參考 token 的 IT2I 骨幹**，作者自己列出「VAR／AR／MLLM 編碼參考」的模型都不適用——這正好是你最想思考的方向（VAR 版怎麼做？）。

## 背景／相關研究

**個性化的三條老路。**微調／embedding 最佳化（Textual Inversion、DreamBooth、LoRA 系列）要對每個新主體迭代，成本高；encoder／adapter 方法（IP-Adapter、BLIP-Diffusion、InstantID、PhotoMaker、PuLID、DreamO、OmniControl）預訓練一個身份模組，推論零樣本但需大規模身份資料；免訓練方法（Tewel 的訓練免一致生成、Shin et al. CVPR 2025 的「inpainting 即 zero-shot 個性化」、Personalize Anything 的 token 替換、FastFace）把參考條件塞進 T2I／inpainting 管線。

**IT2I 是新的預設架構。**FLUX.2、LongCat-Image、OmniGen 這類統一 DiT 直接把參考圖當 token 串進序列（Eq. 1），不需要外掛 adapter。FreeID 針對的正是這類模型：參考 token 在注意力矩陣裡**有明確索引**，因此可以被定位、被加權。

**注意力操作的血緣。**Prompt-to-Prompt（Hertz et al., ICLR 2023）與 Attend-and-Excite／Attention Modulation（Kim et al., ICCV 2023）早就在 logit 上做加減，但作用對象是**文字 token** 且目標由使用者指定；FreeID 的偏置作用在**參考 token** 上，且目標由模型自己的注意力找到。

**repo 內相近主題。** **Image Key Steering**（2612.36056）：多模態 LLM 的文字→圖像注意力中，Key 幾乎是「與輸入無關的先驗」、Value 累積個體資訊——FreeID 的「參考 token 是身份載體」與此互證；**TRACE**（2612.10653）：text-side K/V 的 bounded power-gate 修改 $\tilde h=h-\alpha\gamma_k g(s)u_l$，與 FreeID 的 $\tau$ 預算是同一種「先驗有界」思路，但 FreeID 走 logit、TRACE 走 activation；**JointAttnSafety**（2612.34704）：MM-DiT 的 $K_tV_t$ 才是內容載體——FreeID 改的其實是「$Z$ 的 query 對 $I$ 的 key 的 logits」，屬於 Q–K 路由而非 K–V 內容，正好和 JointAttnSafety「patching 只改路由」的觀察對讀；**Appearance Pointers**／**AttnRouter**：多模態區域控制，FreeID 的 keypoint→generation token 對應可以視為一種「由注意力自己產生的 pointer」。

## 核心貢獻

1. **一個機制診斷**：IT2I 模型具備**區域感知**（個性化區域的參考注意力質量是個性化外的約 4 倍：2.56 對 0.66）與**細粒度語義對應**（頭髮這種重複區域都能對到對應位置，參考注意力熵 0.52 對 0.70），但**分配錯位**：周邊（頭髮、衣服）拿到 2.73，臉只有 1.78。
2. **FreeID 框架**：臉部 token 匹配（只用注意力、不解碼 VAE）＋稀疏 logit 偏置注入，完全免訓練、不新增參數。
3. **閉式漂移上界**：$\lVert\Delta o_z\rVert=\Delta p_z\lVert v_\Omega-v_{\bar\Omega}\rVert\le\tau$ 給出逐 token、逐步的最大偏置 $\beta_{\max,z}$；並給出**架構感知的初始 $\tau\approx 1.5/(N_bN_s)$**（首次把「要注入幾次」變成一個可預測的常數）。
4. **廣泛的遷移性**：三個 IT2I 骨幹＋弱骨幹（UNO +71.2%）＋編碼器型身份模組（PuLID、DreamO）＋I2V（Wan2.2、Hunyuan-I2V）＋多身份基準（MultiID-Bench、MultiHuman-TestBench）＋Qwen-Image-Edit／FLUX.1-Kontext 編輯模型。

![Fig. 3：FLUX.2-klein（a）的參考注意力集中在頭髮／衣服（青色圈），臉部偏弱；FreeID（b）把臉部區域的注意力拉回來，跨視角與小臉兩種難設定都改善。](../../../../asset/2026-12-30-FreeID/freeid_fig3.png)

## 技術方法

### 3.1 前提：IT2I 的統一注意力（第 2.2 節，Eq. 1）

文字 $T$、參考圖 token $I$、生成 token $Z$ 串接後，生成 token 的更新為

$$
Z\leftarrow\mathrm{softmax}_{\rm key}\!\left(\frac{(ZW_Q)([T;I;Z]W_K)^\top}{\sqrt{d_h}}\right)([T;I;Z]W_V).
$$

$Z$ 的 query 直接與 $T$ 和 $I$ 的 key/value 互動；身份資訊因此是經由「$Z\to I$ 的注意力」進入生成端的。FreeID 的所有操作都在這個矩陣的 $Z\times I$ 切片上。

### 3.2 臉部 token 匹配（第 4.1 節，Eq. 2）

令 $S\in\mathbb R^{N_Z\times N}$ 為 softmax 前 logits（$N=N_T+N_I+N_Z$），$A=\mathrm{softmax}_{\rm key}(S)$，$A^I=A_{:,I}\in\mathbb R^{N_Z\times N_I}$。用 `face_recognition` 偵測 $K=4$ 個關鍵點（左眼、右眼、鼻、嘴），第 $k$ 類對應到參考 token 索引集合 $R_k$（每個點經 VAE 下採樣映射到 token 網格後的水平／垂直條帶）。每個關鍵點的「回應圖」是

$$
M_k=\sum_{i\in R_k}A^I_{:,i},
$$

reshape 成生成 token 網格後，用 **Otsu 法**自動取門檻，得到該步的關鍵點對應生成 token。Otsu 的意義：小臉時平均選 1.97% token、大臉 12.20%，固定 top-$p$ 在兩個尺度上必然有一邊失敗（Table A9：top-3% 小臉好大臉差，top-10% 反之；Otsu 整體 0.584 最佳）。

### 3.3 稀疏偏置注入（第 4.2 節，Eq. 3）

對每個匹配到的臉部生成 token，把它的 $A^I_z$ 排序，只保留累積質量前 $r=0.8$ 的參考 token，得到二元遮罩 $M_{\rm bias}\in\{0,1\}^{N_Z\times N_I}$，再零填充成 $\tilde M_{\rm bias}\in\{0,1\}^{N_Z\times N}$：

$$
A_{\rm inj}=\mathrm{softmax}_{\rm key}(S+B),\qquad B_{z,j}=\beta_z\,\tilde M_{{\rm bias},z,j}.
$$

時間軸上，**第一步不加偏置**（用初始注意力找臉 token），第二步起用上一步找到的遮罩、再以當步注意力更新——遮罩隨去噪演化。遮罩只從**單一中間層**抽取並在所有層共用（FLUX.2-klein／LongCat 用第 10/20 塊，FLUX.2-dev 用第 24/48 塊）。$r=1.0$ 時會把背景、衣服、色調 token 也放大，造成臉部顏色污染（0.47）；只加在全部生成 token 上也會讓非臉區域失真（0.54 對 0.58）。

### 3.4 自適應偏置：注意力的 trust-region（第 4.3 節＋附錄 A）

這是本文最漂亮的數學。固定層、頭、token $z$，把 key 分成「被選的 $\Omega_z$」與其補集 $\bar\Omega_z$ 兩群。對 $\Omega_z$ 的所有 logit 同加 $\beta_z$ 時，群內相對分佈不變，所以

$$
p_\Omega^{(\beta)}=\frac{e^{\beta}p_\Omega^{(0)}}{e^{\beta}p_\Omega^{(0)}+(1-p_\Omega^{(0)})}=\sigma\!\left(\sigma^{-1}(p_\Omega^{(0)})+\beta\right),
$$

即「在 logit 空間平移 $\beta$」＝「把選中質量在 log-odds 空間平移 $\beta$」。輸出因此是

$$
o^{(0)}=p_\Omega v_\Omega+(1-p_\Omega)v_{\bar\Omega},\qquad
\Delta o_z=\Delta p_z\,(v_\Omega-v_{\bar\Omega}),
$$

其中 $v_\Omega,v_{\bar\Omega}$ 是兩群的期望 value。於是 $\lVert\Delta o_z\rVert=\Delta p_z\cdot D_z\le\tau$（$D_z=\lVert v_\Omega-v_{\bar\Omega}\rVert$）。取 $\delta_z=\min\{\tau/(D_z+\epsilon),\,1-p-\epsilon\}$（$p=\mathrm{clip}(p_\Omega^{(0)},\epsilon,1-\epsilon)$），解出

$$
\beta_{\max,z}=\log\frac{(p+\delta_z)(1-p)}{p\,(1-p-\delta_z)}.
$$

小 $\delta$ 時 $\beta\approx\delta/(p(1-p))$：**選中質量越小（$p$ 小）時偏置可以越大**，反之當臉部已經被看得很多時，同樣的 $\beta$ 只會造成很小的 $\Delta p$——這正好對應「越缺越補」。

### 3.5 全域預算：為什麼 $\tau\approx 1.5/(N_bN_s)$（附錄 B.3，Eq. A13）

單次注入上界是 $\tau$，總共有 $N_b\times N_s$ 次（每層、每步），一階加性近似下

$$
\sum_{t=1}^{N_s}\sum_{b=1}^{N_b}\lVert\Delta o_{b,t}\rVert\le N_bN_s\,\tau,
$$

要讓累積擾動維持在固定尺度 $1.5$ 左右，就得到 $\tau\approx 1.5/(N_bN_s)$。實測與預測幾乎吻合：

| 模型 | $N_b$ | $N_s$ | $N_bN_s$ | 實選 $\tau$ | 預測 $\tau$ |
|---|---|---|---|---|---|
| FLUX.2-klein | 20 | 4 | 80 | $2.0\times10^{-2}$ | $1.88\times10^{-2}$ |
| LongCat-Turbo | 20 | 8 | 160 | $1.0\times10^{-2}$ | $9.38\times10^{-3}$ |
| FLUX.2-dev | 48 | 28 | 1344 | $1.0\times10^{-3}$ | $1.12\times10^{-3}$ |

**我的理解**：這等於說「一個樣本能承受的總注意力輸出改動是一個常數」，注入點越多，單點預算就該越小。這跟 TRACE 的 $\alpha\gamma_k$（步數權重 $\boldsymbol\gamma$ 遞減）和 Diffusion 的 noise-schedule 預算是同一個結構。

## 實驗結果

![Fig. 4：FreeID 流程——（a）臉部關鍵點經注意力對應到生成端臉部 token（Otsu 切）；(b）只對這些 token 最關注的參考臉部 key 加 $B_{z,j}=\beta_z\tilde M_{{\rm bias},z,j}$，$A_{\rm inj}=\mathrm{softmax}(S+B)$。](../../../../asset/2026-12-30-FreeID/freeid_fig4.png)

**主要結果**（Table 1；每個資料集 25 個身份 × 10 個 prompt = 250 張，1024²，A100）：

![Table 1：三個 IT2I 骨幹在 Unsplash／CelebA 上的人臉相似度、影像品質、文字對齊。](../../../../asset/2026-12-30-FreeID/freeid_tab1.png)

| 模型 | InsightFace | AdaFace | CLIP-IQA | CLIP-T |
|---|---|---|---|---|
| FLUX.2-klein / +FreeID（Unsplash） | 0.478 → 0.537（+12.3%） | 0.446 → 0.504（+13.0%） | 0.655 → 0.656 | 0.236 → 0.236 |
| FLUX.2-dev / +FreeID | 0.709 → 0.749（+5.6%） | 0.670 → 0.710（+6.0%） | 0.652 → 0.651 | 0.234 |
| LongCat-Turbo / +FreeID | 0.633 → 0.665（+5.1%） | 0.589 → 0.624（+5.9%） | 0.664 | 0.236 |
| FLUX.2-klein / +FreeID（CelebA） | 0.417 → 0.485（+16.3%） | 0.401 → 0.470（**+17.2%**） | 0.670 | 0.231 → 0.230 |

配對差 95% CI 全部不跨零（附錄 B.6）；使用者研究 114 人、三種骨幹偏好率 81–90%（binomial $p<10^{-4}$）。

**同骨幹對照**（Table A5，Unsplash）：FLUX.2-dev 上 FreeID 0.749 對 DreamBooth 0.588、Personalize Anything 0.322；FLUX.2-klein 上 0.537 對 0.508／0.244。**弱骨幹**（Table A16）：UNO 0.344 → 0.590（**+71.2%**；AdaFace +80.2%），CelebA 上 +82.5%——基線越差，增益越大。

**難度分層**（200 身份 × 10 prompt = 2,000 對，FLUX.2-klein）：生成圖中臉佔比 <1%（約 6×6 token）時 +30%（0.387→0.504）；偏航角 ≥45° 時 +25%（0.347→0.436），30–45° 最高 +36%；低解析度參考 +41.1%；所有人口統計子群的 95% CI 都不跨零。

**遷移性**（Table 3／A10／A17–A19）：DreamO 0.758 → 0.804、PuLID 0.721 → 0.735；Wan2.2 0.752 → 0.780、Hunyuan-I2V 0.786 → 0.839；FLUX.1-Kontext 0.754 → 0.802；MultiID-Bench 上 FLUX.2-klein Sim(Ref) 0.309 → 0.401。

**消融**：

![Fig. 6／Fig. 7：左——只加在臉 token（0.58）優於全部 token（0.54）；$r=1.0$ 出現臉部顏色污染（0.47），$r=0.8$ 修復（0.70）。右——自適應 $\tau$（紅）的「相似度 vs 品質」Pareto 前緣優於固定 $\beta$（藍）。](../../../../asset/2026-12-30-FreeID/freeid_fig6_fig7.png)

**可控性代價**（Table A14）：$\tau$ 從 0 到 0.2，InsightFace 0.509 → 0.614（+21%），但 edit success 95.5% → 94.2%、笑容保留 100% → 70%；預設 $\tau=0.02$ 時相似度 +16%、edit 95.3% 對 95.5%。**成本**（Table A23）：延遲 +15.5%（FLOPs +10%）、峰值記憶體不變；誤差主因是遮罩建構等 runtime 操作。臉部關鍵點偵測：200 張參考圖中 4 張完全失敗、2 張明顯錯位——這是目前實作的主要失敗模式。

## 批判面與需注意之處

1. **「閉式」只閉式了單次注入，沒有閉式整條去噪軌跡**。$1.5$ 這個常數是由三個骨幹擬合出來的（Table A1 三個點），而一階加性近似在非線性 transformer＋去噪動態下不成立；作者自己也承認它是「initialization rule rather than a bound」。**但這也是最有趣的地方**：它說明「總改動預算」是一個跨架構可遷移的量，卻沒有人量過「超出這個預算會怎樣崩」（只給了 $\tau$ 掃描 Fig. 7，沒有「改動量 vs FID／CLIP」的曲線）。
2. **臉的定義只有 4 個內部關鍵點**。耳朵、下顎線、髮際線、膚質都被歸為「周邊」，而對很多人來說髮型就是身份的重要部分（部分名人的辨識度就來自頭髮）。作者引用人類臉部辨識研究（Bruce & Young 1986；Sinha et al. 2006）為內臉優先背書，但那是「人眼辨識」，對「擴散模型的身份表徵」未必成立——這其實是一個可證偽的假設：把頭髮 token 也加權，InsightFace 會變好還是變差？
3. **遮罩來自單一中間層並在全部層共用，但沒有消融層選擇**。哪些層對身份最敏感（JointAttnSafety 在 SD3 上發現集中在少數 block）完全沒掃。
4. **遮罩遞迴更新是自強化迴圈**：第 $t+1$ 步的遮罩來自第 $t$ 步**已被偏置**的注意力，一旦第一步對錯 token（例如錯位關鍵點、側臉），後續步驟會把錯誤連結越拉越緊。論文沒有量「誤匹配率」或「關掉遞迴、只用第一步遮罩」的對照。
5. **評測規模小且偏易**：主表 25 個身份；CelebA-HQ 是對齊裁切的臉部特寫；Unsplash 是自建集。2,000 對的擴充集補強了統計，但只有 FLUX.2-klein 一個骨幹。
6. **基線不公平處**：DreamBooth 跑在 FLUX.2 上（且可能是 4-bit 量化），Personalize Anything 在 FLUX.2 上的實作未必是原設計；InstantID 0.759、DreamO 0.758 是不同骨幹（SDXL／FLUX.1）的「系統級」數字，作者也明說不應解讀為排序——那這一段的宣傳價值大於證據價值。
7. **DreamO +6.1%、Hunyuan-I2V +6.7% 的增益很可疑地大**：DreamO／PuLID 的參考 token 是經 cross-attention 注入的，與 FreeID 假設的「統一序列」不完全相同，作者卻沒有說明 FreeID 在這些模型上作用在哪個注意力。
8. **「因果」說法來自作者自己的介入**：Fig. 3(b)「只提高臉部注意力就能找回身份」用的是同一套 $\tau$ 校準，不是獨立的干預實驗；附錄 E.3 的相關係數（face share ↔ ID 相關 +0.33）也只能說明相關。
9. **編輯模型上的適用性可疑**：Qwen-Image-Edit／FLUX.1-Kontext 有改善（+0.04–0.07），但這兩者的「生成 token」與「參考 token」語義不同（參考是編輯來源），keypoint 對應的假設是否仍成立沒有分析。
10. **不適用 AR／VAR／MLLM 編碼參考的模型**（作者自承，附錄 F），也不能用在閉源 API 上——這正是你最關心的那條線上的空白。
11. **倫理風險**：單張參考圖即可高保真身份生成，作者在 Broader Impacts 中自行提醒深偽、冒用、詐騙風險。

## 延伸想法（對照你近期偏重的 EBT／JEPA／VAR／training-free／attention modulation／zero-shot）

1. **Energy-based 視角：FreeID 其實是「兩群的指數傾斜（exponential tilting）」**。$A_{\rm inj}\propto A\,e^{B}$ 就是在參考注意力分佈上加一個能量項 $E_{\rm tilt}(j\mid z)=-\beta_z\tilde M_{{\rm bias},z,j}$，再由變分形式（Donsker–Varadhan）知道它等價於「在 KL 預算內最大化對選中 key 的期望 logit」：$\max_\beta\mathbb E_{q_\beta}[\tilde M]-\varepsilon\,\mathrm{KL}(q_\beta\Vert p)$。**於是 $\tau$ 可以換成 KL 預算 $\varepsilon$**（兩群時 $\mathrm{KL}$ 也有閉式），得到「以 nats 為單位的注意力預算」。更進一步：$\Delta o_z=\Delta p_z(v_\Omega-v_{\bar\Omega})$ 是 $p$ 的線性函數，所以**任何輸出層能量 $E(o)$ 對 $\Delta p$ 的梯度都是常數**——可以定義 $E_{\rm id}(o)=-\langle u_{\rm id},o\rangle$（$u_{\rm id}$ 由凍結 ArcFace 的梯度或參考圖的人臉嵌入給出），對每個 token 求 $p$ 的最佳信任區半徑 $\delta_z^\star=\arg\max_{\delta\le\tau/D_z}\delta\,\langle u_{\rm id},v_\Omega-v_{\bar\Omega}\rangle$，即**方向對的 token 用滿預算、方向錯的 token 不用**。**可證偽預測**：FreeID 的 $\Delta o$ 應與 $u_{\rm id}$ 同向的比例在臉 token 上顯著高於隨機；若不高，說明「加權＝往身份方向走」只是事後敘事。
2. **把 $\tau$ 的自適應從「架構常數」變成「樣本自適應」**。目前 $1.5/(N_bN_s)$ 只依賴深度與步數。可以在第 $k$ 步把當前 $\hat x_0$ 預估（flow 模型單步就有）餵給凍結人臉辨識器，量 $\cos(f(x_0),f(I))$，用它當回饋調 $\tau_k$（類似控制器的積分項）。這正好接 repo 的「免 VLM verifier」線（2612.11710）與 **EAAR** 的「不確定性 × 支持度」二維驗收：**把 verifier 當能量、把 $\beta$ 當能量梯度步長**。
3. **訓練免的「特徵選擇器」取代臉部關鍵點偵測器**。4 個關鍵點來自 dlib，漏檢 2%。可以改用模型**自己的注意力**做無監督關鍵點：對參考 token 做 $A^{I\top}A^I$ 的譜分解（token 共注意力圖），取前 $K$ 個特徵向量當「隱式部件」——附錄 D.5 用 CLIP／SAM／DINO 聚類取代關鍵點也驗證了這條路（non-face 0.597 → 0.620）。**這是一個純 attention-modulation 的 zero-shot 個性化**。
4. **VAR／next-scale 版本**。VAR 每個尺度都有自己的 cross-attention 對參考 token 的注意力；最粗尺度 $1\times1$（或 $2\times2$）的 token 已經是「臉的摘要」。可以搬 FreeID 的想法：**在粗尺度用參考圖臉部區域的 token 統計（均值＋協方差）當「身份原型」，在每個尺度算 $p_\Omega$ 並以 $\tau_k$ 注入**；DeepSink 告訴我們 next-scale 的 attention sink 是模型「回讀自己過去」的通道，身份偏置可以只加在「粗尺度 token → 參考臉 token」的連線上。**可測**：VAR 生成的人臉在細尺度崩壞時，粗尺度的臉部注意力是否已經不足（對應 FreeID 的 1.78 對 2.73）？
5. **I2V 的時序版本：身份 token 的追蹤**。FreeID 在影片上是逐幀獨立注入的。臉在動時，生成端臉 token 的位置在變——可以借 **Camsistency** 的「跨視角注意力路由」把第 1 幀找到的遮罩路由到後續幀（依光流或注意力對應），或用 JointAttnSafety 的孿生前向快取，讓身份偏置在時間上連續。
6. **JEPA 版本：用預測器選參考 token**。JEPA 的預測器可以「預測哪些參考 token 對未來生成有用」，於是 $M_{\rm bias}$ 不用從注意力算，而是由 V-JEPA 的預測誤差決定；身份偏置因此變成「預測一致性的 token」。
7. **Zero-shot best-of-$K$**：FreeID 的提升在弱骨幹上最大（UNO +71%），說明「基線差的部分」可由外部訊號補；配合人臉相似度當能量做 $K$ 選一，成本遠低於再多加偏置。

## 個人評價與意義

FreeID 是我近期看過**把「注意力調製」講得最乾淨**的一篇：它沒有發明新的模組，只是把 Prompt-to-Prompt 的「加 logit」搬到參考 token 上，但它回答了三個常被忽略的問題——**加在誰身上**（由模型自己的注意力找對應）、**加多少**（單次有閉式的 trust-region）、**總共加多少**（全域預算 $N_bN_s\tau$ 為常數）。特別是第三點，$1.5/(N_bN_s)$ 幾乎不用調就能跨 20 步蒸餾模型與 48 塊的 32B 模型，這種「架構無關的預算定律」非常值得帶到其他注意力干預方法上（TRACE、Image Key Steering 都只給單次上界，沒有給全域預算）。

它的弱點也很清楚：實驗規模小（主表 25 個身份）、層選擇沒消融、遮罩遞迴有自強化風險、對臉的定義過窄、以及**只適用於有原生參考 token 的 IT2I 骨幹**。但對你的研究方向，**最值得帶走的三件事**是：(1) 把 logit 偏置看成兩群的 energy tilting，$\tau$ 換成 KL 預算，$\beta$ 變成 trust-region 的能量梯度步長——這可以直接接到 EBT 的取樣器；(2) 「$1.5/(N_bN_s)$」這種**全域預算定律**可以當作 attention modulation 的設計原則；(3) 它刻意不碰 VAR／AR——這正是最有空間的地方，用粗尺度身份原型＋逐尺度預算注入的 VAR-FreeID 是一個很具體、可實驗的下一步。

（引用狀態：2026-12-30 查詢，arXiv 發表 7 天、Semantic Scholar 查詢受限，未見公開引用；會議版本為 ICLR 2027。）

## 參考資料

[1] Wongi Jeong, Seunggyu Lee, Suh Yoon Jeon, Kyungryeol Lee, Se Young Chun, *FreeID: Calibrating Attention for Identity Preservation in Image-conditioned T2I Models*, ICLR 2027, arXiv:2612.43222 — https://arxiv.org/abs/2612.43222 ／ 專案頁 https://ignoww.github.io/FreeID_project
[2] Black Forest Labs, *FLUX.2*, 2025 — https://github.com/black-forest-labs/flux2；Batifol et al., *FLUX.1 Kontext*, arXiv:2506.15742
[3] Meituan LongCat Team et al., *LongCat-Image Technical Report*, arXiv:2512.07584（repo 內 Code as Pixels 已引用）
[4] Ruiz et al., *DreamBooth*, CVPR 2023；Gal et al., *Textual Inversion*, ICLR 2023；Guo et al., *PuLID*, NeurIPS 2024；Mou et al., *DreamO*, SIGGRAPH Asia 2025；Wang et al., *InstantID*, ICLR 2024；Li et al., *PhotoMaker*, CVPR 2024
[5] Haoran Feng, Zehuan Huang, Lin Li, Lu Sheng, *Personalize Anything for Free with Diffusion Transformer*, AAAI 2026；Chaehun Shin et al., *Large-scale T2I with Inpainting is a Zero-shot Subject-driven Image Generator*, CVPR 2025
[6] Amir Hertz et al., *Prompt-to-Prompt Image Editing with Cross Attention Control*, ICLR 2023；Yunji Kim et al., *Dense Text-to-Image Generation with Attention Modulation*, ICCV 2023
[7] Nobuyuki Otsu, *A Threshold Selection Method from Gray-Level Histograms*, IEEE TSMC, 1979；Bruce & Young, *Understanding Face Recognition*, 1986；Sinha et al., *Face Recognition by Humans*, Proc. IEEE, 2006
[8] Minchul Kim et al., *AdaFace*, CVPR 2022；InsightFace；Kirillov et al., *SAM*, ICCV 2023
[9] repo 內相關：*Image Key Steering*（arXiv:2612.36056）、*TRACE*（arXiv:2612.10653）、*Where Safety Lives in Joint Attention*（AAAI-27，arXiv:2612.34704）、*DeepSink*（arXiv:2612.01437）
