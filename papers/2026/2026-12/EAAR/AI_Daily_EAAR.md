# AI Daily

## 2026-12-20｜EAAR（Entropy-Adaptive Acceptance Relaxation）：投機解碼放寬驗證時，別只問「機率夠高嗎」——先問「這個 token 在 target 的局部支持裡嗎」；熵決定局部半徑 $K_j$ 與質量門檻 $\rho_j$，候選要同時落在 embedding 鄰域 $\mathcal N_j$ 且 $\sum_{v\in\mathcal N_j}P_j(v)\ge\rho_j$ 才被接受

> **今日一句話**：自迴歸圖像模型每張圖要做幾百到幾千次 target 前向，投機解碼（draft-then-verify）可以把 target 的工作壓縮；但嚴格接受只認 argmax，會拒絕大量「換一個代碼也合理」的視覺 token，而無限放寬又會毀掉保真度。EAAR 不改模型、不重訓、只動 verifier：先用歸一化熵 $h_j=H(P_j)/\log|\mathcal V|$ 決定「允許的局部半徑」$K_j=\lfloor 1+(K_{\max}-1)h_j\rfloor$ 與「鄰域必須涵蓋的機率質量」$\rho_j=\rho_{\min}+\Delta\rho/(1+e^{(h_j-\mu)/s})$，再在凍結的 token embedding 裡以 $\cos$ 距離取出 target argmax $x_j^\star$ 最近的 $K_j$ 個代碼組成 $\mathcal N_j$；硬閘門要求 $x_j\in\mathcal N_j\wedge M_j\ge\rho_j$，只有兩者同時成立才commit 非精確候選，另有一條「鄰域內按 $p^{\rm rel}=\lambda\,P_j(\hat x_j)/M_j$ 擲幣」的放寬分支回收吞吐。COCO 上 $3.69\times$ Step Compression（CLIP 33.12、FID 31.69，基線 Lumina-mGPT 為 31.31／30.79），PartiPrompts 上最高 $4.80\times$（CLIP 32.02）；消融顯示「熵排程 + 鄰域成員」是 CLIP 的主要來源，純機率接受最快（4.15×）卻 CLIP 最低（31.34）。（Zhenbang Ren、Jingyu Li、Juntao Liang、Yang Zheng、Hengrui Hu、Lili Chen、Mingwei Zhou、Lan Zhang，中國科學技術大學／合肥綜合性國家科學中心 AI 研究院／電子科技大學／浙江大華技術，AAAI 2027，arXiv:2612.09566v1）[1] [2]

![Fig. 1：動機——在 COCO 驗證位置上，精確接受集中在低熵區（$[0,0.2)$ 約 85%，$[0.4,0.8)$ 近乎 0），可靠的放寬接受（綠線）主要出現在 $h_j\ge0.4$ 的區間，而 $h_j\ge0.4$ 的驗證位置佔 85.1%。](../../../../asset/2026-12-20-EAAR/eaar_fig1_motivation.png)

## 論文基本資料

- **題名**：*EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding*。[1]
- **作者／單位**：Zhenbang Ren（USTC）、Jingyu Li（合肥綜合性國家科學中心 AI 研究院，共同一作）、Juntao Liang（USTC）、Yang Zheng（電子科技大學）、Hengrui Hu（USTC）、Lili Chen、Mingwei Zhou（浙江大華技術）、Lan Zhang（USTC，通訊）。[1]
- **作者背景**：第一頁的 email 指向 USTC 的組，通訊作者 Lan Zhang 長期做系統與機器學習協同；團隊橫跨中國科大、合工大 AI 院、電子科大與大華（安防影像公司，對部署延遲敏感）。資助方是山東省重點研發計畫的「多智能體協同公共安全」項目，研究取向明顯偏「可部署的推論加速」。[1]
- **正式 venue／審查狀態**：**AAAI 2027 主會**，正文 9 頁（arXiv v1，2026-12-06，cs.AI）。[1] [2]
- **程式碼／權重**：論文未提供程式碼連結；實驗的 target 骨幹是公開的 Lumina-mGPT（UCSC 團隊的 7B 級 AR 圖像模型）[4]。
- **引用狀態**：發表不到兩週，尚無可用的引用資料；以下「相關研究」以論文參考文獻與 repo 既有文章為依據。

## 為何選它

本日從 arXiv cs.CV／cs.LG／cs.AI 近一週的新投稿（關鍵字：image generation、diffusion、autoregressive、visual autoregressive、flow matching、training-free、energy-based、JEPA、attention modulation、zero-shot、speculative），加上 Hugging Face Trending Papers，與 repo 既有 256 篇解析交叉篩選。候選包括：

- **EAAR**（2612.09566，AAAI 2027）。
- **S²-JEPA**（2612.29447，ICLR 2027，MBZUAI Salman Khan 組）：依 loss 曲率調整稀疏化節奏，約 96% 稀疏度下比固定稀疏訓練多 14.4 分。
- **EMMA: Energy Matching on Manifolds**（2612.17680，TU Wien Thomas Pock 組）：閉式解的顯式能量先驗。
- **OptLoop**（2612.28420）：Looped DiT 的免訓練「跳步／跳 loop」排程，由離散 ODE 誤差界 + 馬可夫 DP 解出 $O(1)$ 查表。
- **FaithEdit**（2612.20373，清華朱軍組）：training-free 的 Schrödinger bridge 編輯。
- **Self-Sparsifying JEPA** 與 **Compress the Observation（Context-Level IB for JEPA）**（2612.26729）等 JEPA 線。

選 EAAR 有三個理由。第一，它是本週少數**已被頂會接受**的論文，而且主題正是自迴歸圖像（VAR 同族）的推論端。第二，它把「熵」從單純的溫度調節器升格為**驗證邊界**的排程訊號，再用 embedding 幾何做「支持度」檢查——這是一個可以搬來當 energy / typical-set 判據的數學骨架。第三，它完全 training-free，跟 repo 的 SJD-SV、NOVA、SparVAR、Diagonal Attention 接成同一條「VAR 免訓練加速」的線，但角度不同：那些方法改**候選供應**，EAAR 改**接受決策**。

## 背景／相關研究

**視覺自迴歸生成。** VQ-VAE（van den Oord 2017）、VQGAN、DALL-E、Parti 把圖像寫成離散代碼；VAR（Tian et al., NeurIPS 2024）改成 next-scale prediction；Lumina-mGPT 沿用逐 patch raster-order 的 1D 序列 [4]；GigaTok（ICCV 2025）把 codebook 放大到 30 億參數；Chu et al.（ICML 2026 Spotlight）推出 1D semantic tokenizer。EAAR 處理的是**同一尺度內剩下的 target 決策**——也就是「序列還要跑幾百步」的那個瓶頸。

**投機解碼。** 經典方法 Leviathan et al.（ICML 2023）[3a]、Chen et al.（2023）[3b] 以 $\min(1,p/q)$ 接受 draft，保證分佈不變（lossless）；SpecTr 用 optimal transport 改進候選樹；Medusa、EAGLE、EAGLE-2 [3c] 改進 draft 端。EAAR 指出：對**視覺 token** 來說「精確等於 argmax」太保守，因為多個離散代碼可以表示合理的局部延續。

**視覺加速器。** 候選供應端：Jacobi decoding、GSD（So et al., CVPR 2025）[5]、SJD（Teng et al., ICLR 2025）[6]、SJD++ [7]、SJD2（NeurIPS 2025）[8]、LANTERN（ICLR 2025）與 LANTERN++（ICLR 2025 Workshop, SCOPE Oral）[9]、ZipAR（ICML 2025）。這些方法大多解決「draft 太少、太淺」。EAAR 的立場是：**一旦放寬到非精確身份，驗證端就需要一條能對 token 不確定性敏感的接受邊界**，而候選供應本身決定不了「哪些驗證候選該被 commit」。

**熵感知的接受與採樣。** Ma et al.（2025）[10] 發現圖像 token 資訊密度低、空間分佈不均，提出空間熵動態溫度與「熵感知的投機解碼接受規則」；Holtzman 的 nucleus sampling [12] 與 Meister 的 locally typical sampling [13] 也都是「用分布形狀剪掉尾巴」。EAAR 與 Ma et al. 的差別在於：熵**不直接接受**候選，只用來排程半徑與門檻，真正的接受條件是 target 在 embedding 鄰域裡有沒有足夠質量。

**Repo 內相近主題。** **SJD-SV（ICML 2026，2609.13245）**：用「機率非遞減區段」建 semantic subsequence、以 joint likelihood 驗證——EAAR 可視為「換到 embedding 空間、用質量而非 joint 機率」的對偶；**NOVA（2602.01345）**：熵引導的 VAR 自適應加速；**SparVAR（2602.04361）／StepVAR（2603.01757）**：免訓練的稀疏剪枝；**Diagonal Attention（2609.19702）**：以視覺 token 的對角稀疏加速 VAR；**DeepSink（2612.01437）**：next-scale VAR 的注意力匯（attention sink）是回讀自己過去尺度的通道；**ReVARE（2612.18026）**：VAR 殘差 $\Delta_k=Z_k-\mathrm{sg}[P_k]$ 與「概念在哪些尺度進入」；**Likelihood Is Not Sample Quality（2612.07252）** 與 **JE-Deficit（2612.27729）**：都談「機率（體積）與樣本品質是兩件事」。EAAR 的雙條件閘門其實就是這個區分在 decode 端的版本：**$P_j(\hat x_j)$ 是密度，$M_j$ 是質量**。

## 核心貢獻

1. **把近似視覺投機解碼寫成「熵排程的可靠度控制」問題**：在 target 驗證之後，把「target 的不確定性」與「候選的局部支持」拆成兩個決策。
2. **熵排程的硬式局部支持閘門**：熵決定鄰域大小 $K_j$ 與質量門檻 $\rho_j$，候選必須同時通過「成員」與「質量」兩關。
3. **可選的鄰域受限放寬分支**：只重新考慮「在鄰域內但質量不足」的硬閘拒絕，以有界機率 $\lambda P_j(\hat x_j)/M_j$ 擲幣，換取吞吐。
4. **可控的品質—吞吐前緣**：quality／fast 兩個 profile 以同一組固定超參數切換，不重訓；並用 COCO 上受控重現的 GSD／LANTERN++ 與之比較。

## 技術方法

### 3.1 記號

序列 $x_{1:T}$、詞彙表 $\mathcal V$，target $P_\theta$ 在位置 $i$ 給出 $P_i=P_\theta(\cdot\mid x_{<i})\in\Delta^{|\mathcal V|-1}$。draft 提案長度 $L$ 的區塊 $\hat x_{i:i+L-1}$，target 在「以 draft 前綴為條件」的分佈上並行驗證：

$$
P_j=P_\theta\big(\cdot\mid x_{<i}\circ\hat x_{i:j-1}\big),\qquad i\le j\le i+L-1 .
$$

工作量的度量是 Step Compression：

$$
\mathrm{SC}=\frac{T}{\mathrm{NFE}} ,
$$

$T$ 為序列長度、NFE 為 target 函數評估次數（直接計數，不從牆鐘時間反推）。

![Fig. 2：EAAR 四階段——draft、並行 target 驗證、EAAR 控制層（熵→半徑與門檻→鄰域與質量→雙條件接受規則）、輸出。](../../../../asset/2026-12-20-EAAR/eaar_fig2_overview.png)

### 3.2 歸一化熵

$$
h_j=\frac{-\sum_{v\in\mathcal V}P_j(v)\log P_j(v)}{\log|\mathcal V|}\in[0,1] .
$$

$h_j$ 小表示 target 很尖銳，$h_j$ 大表示模稜兩可。關鍵是它**在 target 驗證之後**計算，反映的正是「要下接受決定這個位置」的不確定性。固定式的放寬規則會把尖銳與模稜兩可一視同仁，EAAR 讓 $h_j$ 控制「放寬多少」。

### 3.3 熵驅動的排程器

$$
K_j=\big\lfloor 1+(K_{\max}-1)\,h_j\big\rfloor,\qquad
\rho_j=\rho_{\min}+\frac{\Delta\rho}{1+e^{(h_j-\mu)/s}} .
$$

$K_j$ 隨熵線性增長（低熵時 $K_j=1$，只允許 argmax 本身）；$\rho_j$ 是一條關於 $h_j$ 的遞減 sigmoid：低熵時門檻逼近 $\rho_{\min}+\Delta\rho$（最嚴），高熵時降到 $\rho_{\min}$（較寬）。$\mu$ 是開始放寬的熵位置、$s$ 控制放寬的陡峭度。

![筆者繪製：排程形狀示意（左 $K_j$ 對 $K_{\max}$、右 $\rho_j$ 對 $s$；右圖 $\rho_{\min}=0.5$、$\Delta\rho=0.4$、$\mu=0.45$ 為示例值，論文未公開實際數值）。](../../../../asset/2026-12-20-EAAR/eaar_schedule_illustration.png)

### 3.4 鄰域與質量

令 $x_j^\star=\arg\max_v P_j(v)$，凍結的 target-token embedding $e_u$，餘弦距離

$$
d(u,v)=1-\frac{\langle e_u,e_v\rangle}{\lVert e_u\rVert_2\lVert e_v\rVert_2},\qquad
\mathcal N_j=\mathrm{TopK}_{K_j}\{-d(v,x_j^\star)\}_{v\in\mathcal V},\qquad
M_j=\sum_{v\in\mathcal N_j}P_j(v).
$$

$\mathcal N_j$ 檢查「局部相容性」（跟 target 偏好長得像），$M_j$ 檢查「target 側支持」（target 把多少機率放在這個局部區域）。單看最近鄰會接受「長得像但 target 根本不想要」的代碼，所以成員資格不能單獨 commit。

### 3.5 硬式局部支持閘門

$$
a^{\rm loc}_j=\mathbb 1\big[\hat x_j=x_j^\star\ \vee\ c_j\big],\qquad c_j=(\hat x_j\in\mathcal N_j)\wedge(M_j\ge\rho_j).
$$

精確候選直接接受；非精確候選要**兩個條件同時成立**。解碼由左到右逐位置驗證，第一個拒絕就從 $P_j$ 依基線規則取回退 token、丟掉後續 draft、開新區塊。

### 3.6 可選的放寬分支

只在 $a^{\rm loc}_j=0$ 且 $\hat x_j\in\mathcal N_j$（也就是「鄰域內但質量不足」）時，以有界機率擲一次 Bernoulli：

$$
p^{\rm rel}_j=\mathrm{clip}\!\Big(\lambda\,\frac{P_j(\hat x_j)}{M_j+\epsilon},0,1\Big).
$$

$\lambda$ 控制激進程度，$\epsilon$ 防除零。注意：$P_j(\hat x_j)/M_j$ 是「在鄰域內部條件化之後」候選的相對機率，所以放寬分支永遠不會接受「離開鄰域」的代碼。

### 3.7 一個等價的「能量」寫法（筆者補充）

定義逐 token 能量 $E(v)=-\log P_j(v)$、鄰域集合自由能 $F_j=-\log M_j$、溫度 $\tau_j=-\log\rho_j$。因為 $M_j\ge\rho_j\iff F_j\le\tau_j$，硬閘門就是一個**顯式能量判據**：

$$
\hat x_j\ \text{accepted}\iff \hat x_j\in\mathcal N_j\ \wedge\ F_j\le\tau_j .
$$

放寬分支的接受機率則寫成 Boltzmann 比值 $\lambda\,P_j(\hat x_j)/M_j=\lambda\,e^{F_j-E(\hat x_j)}$：候選能量離鄰域自由能越近，被接受機率越高；$\lambda=1$ 時它正是 $\mathcal N_j$ 內的條件機率。換句話說，**硬閘門是「自由能上界」判據，放寬分支是同一條判據的軟版本**。這個寫法讓 EAAR 可以直接接上 EBM 的語言（見延伸想法 1）。

## 實驗結果與性能指標

**設定。** Target 骨幹 Lumina-mGPT [4]；COCO 驗證集提示（參考式評估，full-data profile 用 5,000 個提示）與 PartiPrompts；指標為 Step Compression、NFE、端到端相對速度（含各方法自身的推論操作，以純 target Lumina-mGPT 為 1）、CLIP-Score、COCO FID、HPSv2。作者特別標明 Table 1 裡 GSD／LANTERN++ 兩列（†）是**同硬體、同程式庫、同提示、同骨幹**的受控重現，其他基線是公開來源數值，並承認跨論文的速度只在同配置時才有可比性。

| 方法（COCO） | 相對速度 | NFE | Step Comp. | CLIP | FID |
|---|---|---|---|---|---|
| Lumina-mGPT | 1.00× | 2379.00 | 1.00× | 31.31 | 30.79 |
| SJD (ICLR'25) | 2.22× | 1058.60 | 2.25× | 31.31 | 30.78 |
| GSD G=25 | 3.77× | 674.04 | 3.53× | 31.24 | 33.55 |
| SJD2 (NeurIPS'25) | 3.46× | 592.00 | 4.02× | 31.80 | 31.40 |
| LANTERN++ k=10 | 2.56× | 655.47 | 3.63× | 32.67 | 33.91 |
| **EAAR quality** | 3.78× | 643.82 | 3.69× | **33.12** | 31.69 |
| **EAAR fast** | **4.23×** | 555.39 | 4.28× | 32.85 | 35.08 |

PartiPrompts 上，quality profile 為 3.70× SC、CLIP 32.54；fast profile 為 **4.80× SC**（NFE 494.73）、CLIP 32.02。

**Q→F 位移（Table 2）。** COCO 由 quality 切到 fast：相對速度 +1.12×、NFE −13.74%、SC +15.99%，代價是 ΔCLIP −0.27、ΔFID +3.39、ΔHPSv2 −0.0036；PartiPrompts：NFE −22.70%、SC +29.70%、ΔCLIP −0.52。

**消融（Table 3，COCO）。** A1 只加候選供應排程，SC 3.23→3.36、CLIP 幾乎不動（31.80）；A2 加上硬式局部支持閘門是**CLIP 最大的跳升**（32.81，NFE 675.30）；A3 再加放寬分支，SC 3.66、CLIP 32.71。從 A3 往回拆：拿掉熵排程（B1）CLIP 掉到 31.84；拿掉鄰域成員（B2）掉到 31.67；只按機率接受（B3）最快（4.15×）但 CLIP 最低（31.34）。

![Table 3：元件消融——CLIP 的提升幾乎全部來自「熵排程 + 鄰域成員 + 質量」的硬閘門。](../../../../asset/2026-12-20-EAAR/eaar_table3_ablation.png)

**跨框架轉移（Table 4，EAGLE-2 + Vicuna-7B）。** 把同一 policy 搬到 EAGLE-2 文字解碼，六個任務的每個驗證週期 token 數 $\tau$ 全部提升 0.80%–3.10%（macro 平均 2.04%），沒有任務的 judge 分數下降。作者自己把它定位為「驗證端原則可攜性」的探測，而不是視覺品質證據。

**可靠度診斷（Fig. 3、Fig. 4）。** 在 200 個 COCO 提示、935,011 個驗證位置上統計：驗證位置歸一化熵集中在 $[0.4,0.6)$，$h_j\ge0.4$ 的位置佔 85.1%。Fig. 3(b) 畫出線上使用的 $(h_j,M_j)$ 邊界：局部支持接受、放寬接受、拒絕三種結果的分佈。CAG@4（commit 後四個位置與 target-greedy 的吻合比例，每組抽 300 次非精確接受事件）：局部支持 **0.4817±0.0416**、放寬分支 0.3558±0.0374、純機率 0.3617±0.0393——硬閘門接受的候選在「未來四步」上更貼近 target 自己的軌跡。

![Fig. 3：EAAR 的可靠度機制。左：COCO 驗證位置的歸一化熵分佈；右：線上使用的熵—質量邊界與三種接受結果。](../../../../asset/2026-12-20-EAAR/eaar_fig3_reliability.png)

![Fig. 4：CAG@4——局部支持接受明顯高於放寬分支與純機率接受。](../../../../asset/2026-12-20-EAAR/eaar_fig4_cag4.png)

## 限制與誠實的地方

作者主動標出的幾點：沒有多個 seed，小的指標差異不宣稱統計顯著；跨論文的速度是「情境數值」；EAGLE-2 的轉移只探測可攜性，不能取代第二個視覺骨幹的評估；CAG@4 衡量的是短期軌跡保持，不是感知品質或正式的分佈保持（EAAR 本來就是**有損**加速，沒有 $\min(1,p/q)$ 式的無損保證）。

筆者另外標出七處保留：

1. **只有一個視覺 target（Lumina-mGPT）**。GSD、LANTERN++ 是同管線重現，但 SJD2、GSD G=3、PartiPrompts 的 GSD G=100 都是公開數值，硬體與管線不同。
2. **超參數來源不明**。$K_{\max},\rho_{\min},\Delta\rho,\mu,s,\lambda$ 的實際數值在 Supplementary，arXiv 版沒有附錄；如果是用 COCO 調的，Table 1 的 COCO CLIP 就有測試集調參風險。
3. **CLIP 增益不大**：33.12 對 LANTERN++ 32.67、SJD2 31.80，差 0.5–1.3；FID 上 fast profile（35.08）比 SJD2（31.40）差不少——真正的賣點是「同速度下 CLIP 更高、同 CLIP 下更快」的折衷，而不是全面勝出。
4. **Fig. 1 的「reliable inexact accept」沒有給定義**（論文只說靠 CAG@4 診斷），而且綠線在 $[0.4,0.6)$ 之後反而下降，與「熵越高越該放寬」的排程方向不完全一致——高熵區的可靠放寬其實變難，排程器在這裡可能過度樂觀。
5. **鄰域只看 top-1 的幾何**：$x_j^\star$ 一旦被 target 的頭部錯誤主導（VAR 常見的同尺度錯誤），整個 $\mathcal N_j$ 就跟著錯。SJD-SV 正是用「非遞減區段」處理這種頭部不穩。
6. **不適用於 next-scale VAR（Infinity）與 masked 生成（MAR、1D semantic tokenizer）**：這些模型的「token」跨尺度共享 embedding，$K_j$ 應該隨尺度調整；論文沒有測。
7. **EAGLE-2 的增益太小**（2%），不足以支持「文字端也有用」的強主張；作者自己也降級為 supporting observation。

## 個人評價與意義

這篇的價值在於把投機解碼的接受問題**從一維（機率）變成二維（不確定性 × 支持度）**。視覺 token 的低資訊密度讓「換一個代碼」常常等價，但等價是**在一個局部區域內**等價——EAAR 用 target 的質量去量這個區域有沒有被 target「背書」，再用熵去決定區域多大。消融最能說明問題：只要加硬閘門（A2），CLIP 從 31.80 跳到 32.81，而速度幾乎沒退；純機率接受最快卻最差。這是一個「**質量 > 密度**」的乾淨實驗，跟 repo 裡 Likelihood-FreeEnergy 和 JE-Deficit 的主張是同一件事，只是搬到了 decode 端。

我認為比較可議論的有三點。第一，硬閘門與放寬分支其實是同一條判據的硬／軟版本（見 3.7），作者沒有寫出這個統一形式，否則延伸性會更清楚。第二，$\rho_j$ 的 sigmoid 是手工設計的形狀，Fig. 1 的綠線暗示最優門檻與 $h_j$ 不是單調關係，「熵越高門檻越低」可能在 $h_j\approx0.5$ 附近過鬆。第三，embedding 鄰域的幾何完全繼承 tokenizer：GigaTok、1D semantic tokenizer 的代碼空間語義不同，$\cos$ 距離是否還是好的「合理性尺」需要另外驗證。

### 延伸想法（結合 Energy-based、JEPA、VAR、attention modulation、training-free、zero-shot）

1. **把 EAAR 寫成免訓練的能量接受器**。3.7 的 $E_j(\hat x_j)=-\log P_j(\hat x_j)$ 與集合自由能 $F_j=-\log M_j$ 讓「接受」=「自由能上界」。如果加一個小能量頭 $E_\phi(v;x_{<j})$（例如對 Rademacher 探針學出來的 HyperIsing 式耦合，或 CEqM 的顯式能量梯度），可以定義 $E_\phi(\hat x_j)-E_\phi(x_j^\star)\le\tau(h_j)$，把「合理性」從純 embedding 幾何換成學過的 token 能量——energy-based transformer 的 decode 端接口。
2. **Next-scale VAR（Infinity）的逐尺度閘門**。VAR 的第 $k$ 尺度殘差 $r_k$ 與前尺度 $r_{k-1}$ 只共用 $R_{k-1}$ 個低頻係數（ReVARE 的 $\Phi_{k-1\to k}$），所以「換一個代碼是否等價」在尺度 1 與尺度 10 是完全不同的問題。可以讓 $K_{\max},\rho_{\min}$ 隨尺度 $k$ 變化：粗尺度嚴格（$K_{\max}=1$，因為佈局錯就全錯）、細尺度寬鬆；而概念進入的尺度（ReVARE 的路由分數 $s_k$）反而是「需要嚴格」的尺度。
3. **用 DeepSink 的 attention sink 當草稿來源**。EAAR 的 draft 來自外部模型；DeepSink 發現 next-scale VAR 的 sink token 會回讀自己過去的尺度。若拿 sink token 的 value 特徵當 Jacobi 式 draft，再用 EAAR 閘門驗證，就是「以模型自己的回讀通道做免訓練投機解碼」——draft 與 verify 都在同一個 transformer 裡。
4. **Attention modulation**：既然 $h_j$ 已經是逐 token 的不確定性，可以在同尺度平行解碼時，用 $\tau_j\propto(1-h_j)$ 調整 attention 的 logits 溫度（Ma et al. 的空間熵溫度），或讓 $K_j$ 當每個 query 的 top-k 注意力預算（Diagonal Attention 的變體），一次同時加速「接受」與「注意力」兩個層面。
5. **JEPA 視角的「潛在一致性驗證」**：JEPA 的 predictor $\hat z_{t+1}=P_\phi(\mathrm{sg}(E(x_t)))$ 與 EAAR 的 draft 模型是同一個角色——先猜、再被 target 檢查。可以把 EAAR 的 $\mathcal N_j$ 換成 JEPA 的 latent 球：draft predictor 的預測落在 target 編碼器的表示流形某個半徑內就接受。這會把 Dino Forcing Flow（先預測 DINO 特徵再反過來條件化）與 EAAR 接起來，成為「以語義 latent 幾何當驗證邊界」的生成加速。
6. **與 SJD-SV 的複合閘門**：SJD-SV 用 subsequence joint likelihood、EAAR 用 embedding 鄰域質量。可以要求「subsequence 的 joint 機率 + 最後一個 token 的鄰域質量」同時過關，處理頭部不穩（限制 5）。
7. **用 $M_j$ 做 zero-shot 的 draft 長度自適應**：$M_j$ 低表示「target 在這個局部區域沒放多少質量」，可以提早縮短 draft 區塊、改成精確接受；$M_j$ 高則拉長 draft。這把 EAAR 從「接受決策」推到「供應決策」，正好補上 EAAR 自己說的那個缺口（候選供應與驗證邊界是兩件事，但兩者應該互相回饋）。

## 參考資料

[1] Ren Z., Li J., Liang J., Zheng Y., Hu H., Chen L., Zhou M., Zhang L. *EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding*. AAAI 2027. arXiv:2612.09566. https://arxiv.org/abs/2612.09566
[2] arXiv PDF v1（2026-12-06）. https://arxiv.org/pdf/2612.09566v1
[3a] Leviathan Y., Kalman M., Matias Y. Fast inference from transformers via speculative decoding. ICML 2023.
[3b] Chen C., Borgeaud S., Irving G., Lespiau J.-B., Sifre L., Jumper J. Accelerating large language model decoding with speculative sampling. arXiv:2302.01318, 2023.
[3c] Li Y., Wei F., Zhang C., Zhang H. EAGLE-2: Faster inference of language models with dynamic draft trees. EMNLP 2024；EAGLE: Speculative sampling requires rethinking feature uncertainty. ICML 2024.
[4] Liu D., Zhao S., Zhuo L., Lin W., Xin Y., Li X., Qin Q., Qiao Y., Li H., Gao P. Lumina-mGPT: Illuminate flexible photorealistic text-to-image generation with multimodal generative pretraining. arXiv:2408.02657, 2024；Xin Y. et al. Lumina-mGPT 2.0: Stand-alone autoregressive image modeling. arXiv:2507.17801, 2025.
[5] So J., Shin J., Kook H., Park E. Grouped speculative decoding for autoregressive image generation (GSD). CVPR 2025. https://arxiv.org/abs/2508.07747
[6] Teng Y., Shi H., Liu X., Ning X., Dai G., Wang Y., Li Z., Liu X. Accelerating auto-regressive text-to-image generation with training-free speculative Jacobi decoding (SJD). ICLR 2025.
[7] Teng Y. et al. SJD++: Improved speculative Jacobi decoding for training-free acceleration of discrete auto-regressive text-to-image generation. arXiv:2512.07503, 2025.
[8] Teng Y. et al. Speculative Jacobi-Denoising Decoding for Accelerating Autoregressive Text-to-image Generation. NeurIPS 2025.
[9] Jang D., Park S., Yang J. Y., Jung Y., Yun J., Kundu S., Kim S.-Y., Yang E. LANTERN: Accelerating visual autoregressive models with relaxed speculative decoding. ICLR 2025；Park S., Jang D., Kim S., Kundu S., Yang E. LANTERN++: Enhancing relaxed speculative decoding with static tree drafting for visual auto-regressive models. ICLR 2025 Workshop (SCOPE). https://arxiv.org/abs/2502.06352
[10] Ma X., Zhao F., Ling P., Qiu H., Wei Z., Yu H., Huang J., Zeng Z., Ma L. Towards better & faster autoregressive image generation: From the perspective of entropy. arXiv:2510.09012, 2025. https://arxiv.org/abs/2510.09012
[11] He Y. et al. ZipAR: Parallel autoregressive image generation through spatial locality. ICML 2025.
[12] Holtzman A., Buys J., Du L., Forbes M., Choi Y. The curious case of neural text degeneration (nucleus sampling). ICLR 2020.
[13] Meister C., Pimentel T., Wiher G., Cotterell R. Locally typical sampling. TACL 2023.
[14] Tian K., Jiang Y., Yuan Z., Peng B., Wang L. Visual autoregressive modeling: Scalable image generation via next-scale prediction (VAR). NeurIPS 2024.
[15] Xiong T., Liew J. H., Huang Z., Feng J., Liu X. GigaTok: Scaling visual tokenizers to 3 billion parameters for autoregressive image generation. ICCV 2025；Chu W. et al. End-to-end autoregressive image generation with 1D semantic tokenizer. ICML 2026. arXiv:2605.00503
[16] Repo 內相關：SJD-SV（arXiv:2609.13245，ICML 2026）、NOVA（arXiv:2602.01345）、SparVAR（arXiv:2602.04361）、StepVAR（arXiv:2603.01757）、Diagonal Attention（arXiv:2609.19702）、DeepSink（arXiv:2612.01437）、ReVARE（arXiv:2612.18026）、Likelihood Is Not Sample Quality（arXiv:2612.07252）、JE-Deficit（arXiv:2612.27729）。
