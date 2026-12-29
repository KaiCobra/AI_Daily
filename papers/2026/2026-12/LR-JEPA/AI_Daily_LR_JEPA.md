# AI Daily

## 2026-12-29｜LR-JEPA：把推理的每一步當成 action，用句子嵌入訓練一個 action-conditioned JEPA，再用 TD 學的能量頭在潛在空間「想像後果」——FSA 長鏈（訓練只看過 6–10 層）1.25× 預算下 100% 解出，token 級 LM 是 0–12%

> **今日一句話**：語言模型每一步都依「下一個 token 的機率」前進，從不先預測「這一步會帶我到哪裡」。LR-JEPA 把每個推導步驟當成一個 action $a_t$，讓 encoder 同時編碼歷史 $z_h=E_\theta(h)$ 與候選步驟 $z_a=E_\theta(a\mid h)$，predictor 想像下一步的句子嵌入 $\hat z_{h,a}=P_\varphi(z_h,z_a)$；再掛一個由 implicit Q-learning 訓練的能量頭 $F_\psi(z_h,z',z_g,k)$，把「距離目標還剩幾步」寫成一個可比較的純量。測試時規劃器在潛在空間展開候選序列，選平均能量最低的那一條，只執行第一步再重規劃。論文也證明：**只預測對轉移，並不足以決定哪個潛在狀態離目標比較近**（Proposition 1），所以目標距離可以當 baseline，但要逼近最優仍需要學出來的能量。[1]

![Fig. 2：LR-JEPA 總覽。(a) 訓練：encoder 把句子與候選步驟各自編碼，predictor 估計下一句的嵌入，SIGReg 把嵌入分布推近 $\mathcal N(0,I)$ 以防止崩塌。(b) 測試：規劃器在潛在空間想像候選步驟的後果，執行「想像狀態離目標最近」那條序列的第一步，觀察真實結果後再重新規劃。](../../../../asset/2026-12-29-LR-JEPA/fig2_overview.png)

## 論文基本資料

- **題名**：*Language-Reasoning JEPA: A Latent World Model for Planning over Language*。[1]
- **作者／單位**：Filipe Laitenberger、Patrick Haller、Alan Akbik，Humboldt-Universität zu Berlin（通訊作者 Laitenberger，Akbik 組）。計算資源來自 NHR@FAU、NHR@Göttingen/ZIB 與 RWTH Aachen 的 CLAIX。[1]
- **venue**：ICLR 2027（arXiv 頁面標註 “Published as a conference paper at ICLR 2027”，29 頁、7 圖、17 表）；arXiv:2612.35332v1，cs.LG，2026-12-21 上線。[1]
- **模型規模**：LR-JEPA 10M／20M／50M／90M 四個尺寸，全部從零訓練，不用任何預訓練語言模型；主實驗用 10M 版（encoder 4 層、predictor 2 層、寬度 128，實測 7.7M 參數）。baseline 是 5M–90M 的 GPT 式 decoder-only LM、looped LM（Universal／recurrent depth）與句子級 LM（LCM 式）。[1]
- **資料**：兩個合成環境，全部以文字呈現。FSA deduction 是有限狀態自動機式規則鏈（訓練 6–10 層，最短證明 $2L-1$ 步；測試另有 11–16 層）；iGSM 是 Ye et al.（ICLR 2025）式的依賴圖算術（訓練 3–9 步、6–12 變數，mod 23；長版 10–15 步、20–32 變數）。附錄 E 另在 FineWeb-Edu 上做 124M 語言模型的 proof-of-concept。[1]
- **引用狀態**：Semantic Scholar Graph API 於 2026-12-29 回傳 arXiv:2612.35332 的 citations 清單為空；本報告的「相關研究」以論文參考文獻、同期 arXiv 工作與 repo 既有解析為主。[2]

## 為何選它

本日先掃 Hugging Face Papers 的 trending 頁與 12-24 至 12-28 的每日列表。當週熱門幾乎被 agent harness（RSIBench、Multivac-RSI、Freehand）、世界模型影片生成（WorldVerse、PixRenderer）與機器人占用，和「EBT／JEPA／VAR／training-free／attention modulation」的交集不大。接著用 arXiv API 以 16 組關鍵字（JEPA、visual autoregressive、energy-based transformer、attention modulation、training-free diffusion、zero-shot generation 等）搜尋 2026-12-14 之後的投稿，共得約 190 篇候選，並與 repo 既有 266 篇解析的 arXiv ID 逐一比對。

依序被排除的候選如下。JEPA Dots 2（2612.36972）把雙潛在世界模型用到 LIBERO 機械手臂，但偏具身控制；Beyond Full Rank（2612.41268）證明 LeJEPA 的 Jacobian log-volume 當 OOD 分數可以完全反向（AUROC 低到 0.02），題目很有意思但沒有規劃部分；Energy-Based Models: A Tutorial from Hopfield Networks to JEPAs（2612.41656）是把 EBM、Hopfield、JEPA 串起來的教學文；DJT（2612.36551，ICLR 2027，UCAS 葉齊翔組，ImageNet gFID 0.97）是生成品質強，但與使用者近期主軸無關；Fisherprint（2612.36179，UMass × Adobe）用 frozen DiT 的 empirical Fisher 做 training-free 的控制任務比較，是本日最強的第二名；A Favorable Regime Between ODE and SDE（2612.41046）是 few-step 取樣理論；LR-JEPA 的另一個競爭者是 JEPA 連結能量的 tutorial。

本篇勝出的理由有四。第一，它是 ICLR 2027 正式論文，符合「會議優先」。第二，它同時踩在使用者最在意的 **JEPA** 與 **energy-based** 兩條線上，而且是「LeJEPA 配方 + 能量頭 + 規劃」三件事第一次被放進語言推理。第三，它有一條可以直接搬去圖像生成的結構：每一步是一個 action、每次規劃要想像 $H$ 步的後果，這和 diffusion／VAR 的多步生成在形式上同構。第四，Proposition 1 給出一個「不能證明、但可以拿來用」的負面結果，正好可以激發新想法。

## 背景／相關研究

**JEPA 從圖像走到語言。** LeCun（2022）的 path-towards-AMI 把 JEPA 定位成預測潛在狀態的世界模型；V-JEPA 2 用它做機器人規劃（以目標圖像的嵌入當 goal），DINO-WM 在凍結的 DINOv2 特徵上規劃，LeWM 與 LeJEPA 則提出 SIGReg——把嵌入分布推近標準高斯——來取代 EMA／stop-gradient，讓模型可以從像素端到端訓練。這些規劃器的共同前提是「畫面裡看得到整個場景」，所以潛在距離約等於狀態距離。語言不行：一句話只揭露問題狀態的一角，而且同一狀態有無窮多種說法。LR-JEPA 用 predictive state representation（Littman 2001、Singh 2004）的「未來等價類」來定義狀態，正好回應這個差異。

**潛在狀態上的學習成本。** TD-JEPA（Bagatella et al.，ICLR 2026 Oral，FAIR／ETH）用 TD 目標學 latent-predictive 表示做 zero-shot RL；Destrade et al.（2025）與 Delta-JEPA（Zhang et al.，2026）在 JEPA 表示上學 value 或規劃 latent action。repo 的 Short-Hops（Tel Aviv，arXiv:2612.11606）則從反面說明問題：HamJEPA 的 PushT 任務從 25 步移到 75 步，成功率由 92% 掉到 17%，而解藥是**別讓潛在距離當尺**，改用離線資料圖上的 hop 數當成本。LR-JEPA 的 Proposition 1 正是這件事的理論版本。

**語言模型裡的搜尋與潛在推理。** 測試時搜尋（Tree-of-Thoughts、RAP、HyperTree proof search、Let's verify step by step）、looped transformer（Universal Transformer、recurrent depth）、句子嵌入上的自迴歸（LCM）、continuous thoughts（Hao et al.，Meta 2025）、LLM-JEPA（Huang、LeCun、Balestriero，ICLR 2026；arXiv:2509.14252）與 Monea et al. 的 state-prediction separation（NeurIPS 2026，arXiv:2607.01218）都是鄰居。作者自己指出：他們不知道有任何方法在**語言**的 action-conditioned latent dynamics 上做測試時搜尋。

**能量式 Transformer 的脈絡。** Energy-Based Transformers（Gladstone et al.，arXiv:2507.02092）讓一個能量網路把 token 序列當成 $k$ 步推論來最小化能量，repo 的 CEqM（能量梯度與步長解耦）、HyperIsing（離散代碼上的能量與「排序損失就夠了」）、Likelihood Is Free Energy（$F=E-\lambda S$）也都屬於這條線。LR-JEPA 的能量頭是一個小的 MLP，不是 EBT 那種「能量即模型」的架構，但它的訓練與使用方式（排序損失＋TD bootstrapping、在想像狀態上比能量）可以直接借給 EBT。

## 核心貢獻

1. **把語言推理形式化成 POMDP，並以「未來等價」定義狀態。** 歷史 $h$ 的推理狀態是一個等價類 $q(h)=[h]_{\sim_{\rm pred}}$：兩段歷史若在每個可用策略下對未來觀測、成本與可行動作集給出相同分布，就屬於同一狀態。Proposition 3 證明等價歷史對所有策略有相同 value。
2. **從零訓練的 action-conditioned JEPA。** encoder 同時表示歷史與候選步驟，predictor 以同一 encoder 的輸出為目標（online encoder，不用 EMA），用 LeJEPA 的 SIGReg 防崩塌；訓練資料包含環境在每個位置執行的反事實步驟。
3. **兩種規劃器。** training-free 的 goal-distance 規劃器（LN 後 $\ell_1$ 距離 + iCEM），以及 jointly-trained 的能量頭規劃器（TD head 與 contrastive ranking head 兩種）。
4. **Proposition 1（predictive ambiguity）。** 預測正確不能決定潛在距離的次序；任何對實現狀態集的單射 $b$ 都能保留所有轉移並反轉任意一組目標距離比較。
5. **Proposition 2（local ordering suffices）。** 若在可達歷史上，每個最優動作的 score 都嚴格高於次優動作，greedy 就是最優；誤差小於 $\Delta/2$ 亦然。這說明「為什麼 lookahead 對排序頭有幫助、對好的 value 頭沒必要」。
6. **長度外推的實證。** FSA 上長於訓練的 11–16 層鏈，TD head 在 1.25× 預算下 100% 解出，token LM 0–12%；同一能量頭掛在凍結 LM 上，只看一步時 100%，但看八步時降到 0。

## 技術方法

### 3.1 推理作為部分可觀測決策過程

決策過程 $\mathcal M$ 有語義狀態 $s_t$、語義動作 $u_t$、語言觀測 $x_t$ 與語言動作 $a_t$，並有一個映射 $\alpha(a_t)=u_t$。agent 只看得到歷史：

$$
h_t=(x_0,a_0,x_1,\dots,a_{t-1},x_t).
$$

狀態不以文字定義，而以「可能的未來」定義（predictive state representation）。令 $Y$ 為未來任務相關觀測與終點結果、$C$ 為未來成本、$A$ 為未來可行動作集，horizon 為 $\tau$。$L^\pi(\,\cdot\mid h)$ 表示在歷史 $h$ 之後由策略 $\pi$ 選動作時的聯合分布：

$$
h\sim_{\rm pred}h' \iff L^\pi(Y_{t+1:\tau},C_{t:\tau},A_{t:\tau}\mid h)=L^\pi(Y_{t+1:\tau},C_{t:\tau},A_{t:\tau}\mid h'),\quad \forall\pi,
\tag{1}
$$

其中 $\pi$ 跑遍所有只選「在 $h$ 與 $h'$ 都可行」動作的策略。推理狀態是等價類 $q(h)=[h]_{\sim_{\rm pred}}$。Proposition 3 的證明分兩步：先由可達性遞迴證明可行動作集相同；再把 return 寫成 $G=\sum_{k\ge t}\mathbf 1\{\text{未在 }k\text{ 前終止}\}\,c_k=g(W_{h,\pi})$，由 $W_{h,\pi}\overset{d}{=}W_{h',\pi}$ 得 $V^\pi(h)=V^\pi(h')$，取 $\sup_\pi$ 即得 $V^\star$。

這一步很重要，因為它把「訓練目標」直接導向 action-conditioned JEPA：既然狀態是由動作後果定義的，預測後果就是在學狀態。

### 3.2 潛在動態與 SIGReg

世界模型是兩個 causal Transformer。encoder $E_\theta$ 把歷史的 token 映射成 hidden states，最後一個 hidden state 當推理狀態 $z_h$；同一個 encoder 在歷史上下文中表示候選動作 $a$。predictor $P_\varphi$ 接兩者：

$$
z_h=E_\theta(h),\qquad z_a=E_\theta(a\mid h),\qquad \hat z_{h,a}=P_\varphi(z_h,z_a).
\tag{2}
$$

預測目標是「觀察到的後果」由**同一個** encoder 產生的嵌入（不做 stop-gradient，也不用 EMA）：

$$
\mathcal L_{\rm pred}=\mathbb E_{(h,a)}\Big[\ \ell^{\rm sm}_1\big(\hat z_{h,a}-E_\theta(T(h,a))\big)\Big],
\tag{3}
$$

$T(h,a)$ 是執行 $a$ 後的後繼歷史。若 encoder 把每段歷史都映到同一點，Eq. 3 就平凡地最小——也就是崩塌。作者用 LeJEPA 的 SIGReg：把 batch 嵌入投影到 $M$ 個隨機單位方向 $u_m\in S^{d-1}$，沿每個方向算經驗特徵函數

$$
\hat\varphi_m(t)=\frac1N\sum_{j=1}^N e^{\,i\,t\,\langle u_m,z_j\rangle},
$$

並用 Epps-Pulley 統計量懲罰它與標準高斯特徵函數 $e^{-t^2/2}$ 的差：

$$
\mathcal L_{\rm SIGReg}=\frac1M\sum_{m=1}^M\int_{\mathbb R}\big|\hat\varphi_m(t)-e^{-t^2/2}\big|^2\,e^{-t^2/2}\,{\rm d}t,
\tag{SIG}
$$

積分對 $t$ 有閉式解（$e^{-t^2/2}$ 與 $e^{-t^2}$ 的高斯積分可以換成 kernel 形式），實作上不需要數值積分。總目標是

$$
\mathcal L_{\rm JEPA}=\mathcal L_{\rm pred}+\lambda\,\mathcal L_{\rm SIGReg},\qquad \lambda=1,\ M=256.
\tag{4}
$$

SIGReg 的作用是讓嵌入「散開成各向同性高斯」：它不是對比學習，不需要負樣本，也不依賴 augmentation 的不變性——在語言環境裡後者很重要，因為你無法為「一個推理步驟」設計可靠的 augmentation。

### 3.3 Proposition 1：預測正確 ≠ 距離有用

視覺 JEPA 規劃器用「想像狀態到目標嵌入的距離」當成本，隱含假設是「距離近＝離目標近」。Proposition 1 說這個假設沒有被訓練目標保證。

**命題陳述。** 假設 $P(E(h),z_a)=E(T(h,a))$ 在每個實現轉移上都成立，$Z\subset\mathbb R^{d_z}$ 是實現狀態集，$b:Z\to\mathbb R^{d_z}$ 是任一單射。則 $\tilde E=b\circ E$ 與 $\tilde P(b(z),z_a)=b(P(z,z_a))$ 重現所有實現轉移，而且存在合適的 $b$ 反轉任意一組嚴格目標距離比較。

**證明直覺。** 對 $z=E(h)$，由 $b$ 是單射，

$$
\tilde P(\tilde E(h),z_a)=b(P(E(h),z_a))=b(E(T(h,a)))=\tilde E(T(h,a)),
$$

所以轉移完全不變。若 $z^+,z^-,z_g$ 相異且 $\lVert z^+-z_g\rVert<\lVert z^--z_g\rVert$，取 $b$ 只在 $Z$ 上交換 $z^+$ 與 $z^-$：

$$
\lVert b(z^+)-b(z_g)\rVert=\lVert z^--z_g\rVert>\lVert z^+-z_g\rVert=\lVert b(z^-)-b(z_g)\rVert.
$$

轉移不變，距離次序反轉。因此**任何只在實現轉移上評估預測的損失，都無法區分 $(E,P)$ 與 $(\tilde E,\tilde P)$**，目標距離的次序不是可識別的。

這個結果對 repo 的讀者很有用：它和 Short-Hops 的實驗是同一個事實的兩面。LR-JEPA 的態度是「既然如此，就用實驗問 SIGReg 有沒有碰巧給出有用的空間」，答案是有用但不夠——goal distance 在 iGSM 上贏過隨機與未訓練 encoder，但遠輸 gold-solution LM，而且長 FSA 問題上幾乎失效。

### 3.4 Goal-distance 規劃器（training-free 的那條）

目標以觀測的形式給定（像機器人給一張目標圖）。作者把「推導被問數量的那一步 $a^\star$ 與報出答案的句子 $o^\star$」接到目前歷史後面，並在每步執行後重新編碼：$z_g=E_\theta(h\oplus a^\star\oplus o^\star)$。對候選動作序列 $p=(a_1,\dots,a_H)$，反覆套用 predictor 得到想像狀態（$\hat z_0=z_h$，$\hat z_i=P_\varphi(\hat z_{i-1},z_{a_i})$），成本是 LN 後的平均 $\ell_1$ 距離：

$$
c(p)=\frac{1}{H}\sum_{i=1}^H\frac1{d_z}\big\lVert {\rm LN}(\hat z_i)-{\rm LN}(z_g)\big\rVert_1.
\tag{5}
$$

最小化用 iCEM（Pinneri et al. 2020）：每次抽 128 條可行序列、迭代 3 次、每個動作只能從「前一個動作之後可行」的集合抽。搜尋結束只執行第一步，環境回傳後果，再從新歷史重新規劃。這條路線**不需要額外訓練**，也就能直接拿來看「SIGReg + prediction 這個目標本身給出了多少規劃資訊」。

### 3.5 能量頭

能量頭的輸入是目前的真實狀態 $z_h$、可能被想像出來的狀態 $z'$、目標表示 $z_g$ 與 horizon $k$，輸出 $F_\psi(z_h,z',z_g,k)$，越低越好。作者把負能量當 value、每步 reward $-1$：

$$
V(z)=-F_\psi(z_h,z,z_g,1)\approx-\text{（折現後剩餘步數）}.
$$

TD 損失是 implicit Q-learning（IQL）的 expectile 回歸：

$$
\mathcal L_{\rm TD}=\mathbb E_t\Big[\big|\kappa-\mathbf 1(\delta_t<0)\big|\,\delta_t^2\Big],\quad \delta_t=y_t-V(z_t),\quad y_t=-1+\gamma V(z_{t+1}),
\tag{6}
$$

$\kappa=0.9$、$\gamma=0.98$，最後一步 $y_t=-1$，$y_t$ 不回傳梯度（而世界模型的目標 $E_\theta(T(h,a))$ 仍是 online encoding，兩者的處理刻意不同）。scalar value target 在訓練早期變化很慢，所以額外加兩組 pairwise 排序約束：

$$
\mathcal L_{\rm rank}(\mathcal C)=\mathbb E_{(+,-)\sim\mathcal C}\ \log\!\Big(1+e^{(F^+-F^-+m)/\beta}\Big),\qquad F^\pm=F_\psi\big(z_h,\hat z^\pm,z_g,k\big),
\tag{7}
$$

被評分的端點 $\hat z^\pm$ 由 predictor **想像**出來，標籤記的是示範實際走了哪一條。兩組配對：hindsight 組把目標換成同一示範中稍後觀察到的狀態（HER 式 relabel），要求示範延續的端點能量低於反事實端點，且對每個 horizon $k$ 都成立；goal-swap 組則要求端點在自己的目標下比在別的題目的目標下能量更低。能量頭總損失為 $\mathcal L_{\rm TD}+\mathcal L_{\rm rank}(\mathcal C_{\rm hind})+\mathcal L_{\rm rank}(\mathcal C_{\rm swap})$。規劃時把 Eq. 5 的距離換成想像狀態的平均能量 $\frac{1}{H}\sum_{i=1}^H F_\psi(z_h,\hat z_i,z_g,i)$。

**Proposition 2。** 令 $D^\star(h)$ 是剩餘最少步數，optimal 指 $D^\star(T(h,a))=D^\star(h)-1$。若在某歷史下學到的 score 把每個 optimal 動作嚴格排在每個 suboptimal 動作之上，greedy 恰用 $D^\star(h_0)$ 步抵達目標；若 score 與理想值的差處處小於 $\Delta/2$（$\Delta$ 為最小 gap），結論相同。證明是對 $D^\star$ 的歸納加上一個三角不等式：

$$
\hat\sigma(h,a^+)>\sigma^\star(h,a^+)-\tfrac\Delta2\ \ge\ \sigma^\star(h,a^-)+\tfrac\Delta2\ >\ \hat\sigma(h,a^-).
$$

命題的一個推論很有意思：**好的 value 函數不需要 lookahead，壞的 score 才需要**。這預測了下面 Table 2 的結果。

### 3.6 Ranking head（對照組）與 beam search

另一種頭只用 Eq. 7（加上 feasibility 集合：可行動作要低於不可行動作），不加 TD。它用的是較早版本的世界模型：EMA encoder 提供目標，並加了 VICReg、next-sentence 輔助 LM 頭、action decoder、反事實狀態重建、horizon ranking 等多項輔助損失，搜尋改成 beam search（Algorithm 1：每個首動作最多展開 64 個、每層保留 4 條延續，以平均 prefix 能量比較）。

## 實驗結果

### 5.1 FSA：對 token 級語言模型

![Figure 1：FSA 推導鏈上的準確率。(a) 1.25× 預算下，LR-JEPA 在訓練長度（陰影區）與更長的鏈（11–16 層）都接近 100%，LM 20M／50M／90M 在 11 層之後直接掉到 0–12%。(b) 長鏈對不同步數預算：LM 要到約 2× 最短長度才追上。(c) 相同長鏈、1.25× 預算下，想像步數對照：凍結 LM 上的 value head 與 ranking head 隨深度下降，LR-JEPA 保持 100%。](../../../../asset/2026-12-29-LR-JEPA/fig1_fsa_accuracy.png)

![Table 1：FSA 準確率（$b\times$ 最短步數內解出）。上半是 20M–90M token LM 與 looped LM，長問題全部是 0；下半是 LR-JEPA 的能量頭：掛在凍結 LM 上只看一步時 80% 找出最短解，LR-JEPA 自己的 TD head（想像兩步）在 1.25× 下 100%。](../../../../asset/2026-12-29-LR-JEPA/tab1_fsa.png)

訓練長度（6–10 層）上，所有 LM 與 LR-JEPA 都能在 1.25× 內解完，LM 還都是最短解。差距只在訓練分布之外出現：長於訓練的 11–16 層鏈，依 likelihood 選步驟的 LM **沒有任何一個**找到最短解；50M 模型在 1.25× 預算下只解出 12%，20M 與 90M 是 0；looped LM 兩種變體也都是 0。TD head 的 LR-JEPA 在 1.25× 下全數解出，並為其中約一半找到最短解（Table 9 顯示 $b=1$ 時 46–51%）。作者也驗證這不是學習率問題：LM 用 $3\times10^{-5}$ 到 $3\times10^{-3}$ 四種學習率，長問題都解不出。

兩個附帶發現值得注意。

**第一，規劃目標可以掛在凍結 LM 上。** 拿同樣的反事實配對與可行性配對，訓練一個兩層 MLP（輸入是候選步驟前、讀入步驟後、prompt 三個 hidden state 的拼接），掛在凍結 LM 上。只看一步時它 100% 解出長鏈、80% 找出最短解；但看兩步時掉到 32%、八步時 0——因為 LM 不會預測未來狀態，加深時候選序列的輸入差別只剩下最後附加的句子。**準確率隨深度保持，只有「真的會推進潛在狀態」的 predictor 做得到。**

**第二，反事實資料本身不是答案。** 把環境執行的替代步驟序列化成文字、訓練一個 LM 看同樣的反事實後果，它在 1.25× 預算下解不出任何長問題（Table 8）。

### 5.2 能量頭與 lookahead

![Table 2：想像步數的影響。上半：長 FSA 問題 1.25× 準確率。ranking head 隨深度改善（.67→1.00），TD head 在 1–8 步都保持 1.00；凍結 LM 上的能量頭隨深度崩落。下半：iGSM 17–24 步問題的 overshoot（1.00 為最優），TD head 從 2.01 逐步降到 1.78，凍結 LM 的 value head 幾乎不動。](../../../../asset/2026-12-29-LR-JEPA/tab2_lookahead.png)

Table 2 把 Proposition 2 的預測直接對上。ranking head 的單步準確率是 .67，加深到兩步就變 1.00，$b=1.1$ 的準確率從 .17（一步）升到 .72（八步）；這正是「score 不完美時 lookahead 補償」的形狀。TD head 在每個深度都是 1.00。反面是凍結 LM 上的頭：它沒有可以推進的 predictor，加深只讓候選之間更難分。

iGSM 長版（17–24 步，比訓練任何問題都大）的 overshoot（執行步數 ÷ 必要步數）更能看出趨勢：TD head 從 2.01（1 步）降到 1.78（8 步）；goal distance 規劃器在 4 步時最好（1.88），8 步時略回升；凍結 LM 上的 value head 停在 2.07–2.09，幾乎等於隨機。rank head 在長 FSA 上的 overshoot 是 1.09–1.22，TD head 是 1.04–1.05。

### 5.3 Goal distance 規劃與學到的表示

![Table 3：只用目標距離、不用能量頭。左半：iGSM 訓練長度上的準確率，LR-JEPA 的潛在距離比隨機與未訓練 encoder 好（$b=1$ .17 vs .09–.11），拿掉 SIGReg 或拿掉預測損失都退回未訓練水準。右半：長 FSA 問題上，想像 $k$ 步的狀態最接近真實後繼（而非三個替代後繼）的比例，LR-JEPA 在 $k\le4$ 時 93–95%。](../../../../asset/2026-12-29-LR-JEPA/tab3_goaldist.png)

這一節回答「training-free 那條線能走多遠」。iGSM 訓練長度、1.5× 預算內：LR-JEPA 的 goal-distance 規劃器解 .52，隨機與未訓練 encoder 是 .36–.38。但只看示範學會「下一個該算哪個量」的 LM 是 .89，永遠算第一個可行的簡單策略是 .55（因為產生器把計算排得順）。長 iGSM（10–15 步）上，LR-JEPA 只剩 .05。

Table 3 也顯示 $\mathcal L_{\rm JEPA}$ 的兩項都必要：拿掉 SIGReg，encoder 幾乎崩塌成常數；拿掉 prediction 項，嵌入雖不崩塌，但想像狀態很少落在真實後繼附近（最接近真實後繼的比例 .32–.43，和隨機的 .25 差不多），而完整模型在 $k\le4$ 時有 .93–.95。

### 5.4 附錄裡的幾個關鍵數字

- **線性探針**：在同樣長度上，最小的 LM 幾乎完美編碼剩餘步數、可行動作數、已推導事實數（$R^2$ 0.99／1.00／1.00）；在長 FSA 問題上，一個線性探針辨識「最短解的第一步」準確率 0.976，**但同一個 LM 依 likelihood 解不出任何長問題**。資訊在表示裡，likelihood 卻沒用它。LR-JEPA 的潛在狀態用線性探針反而只拿到 $R^2$ 0.56–0.64，「線性可解碼程度不代表規劃能力」。
- **聯合訓練很重要**：TD head 事後凍結在「只用 prediction + SIGReg 訓練」的 encoder／predictor 上，長問題 1.25× 準確率 .78；凍結在隨機初始化上只有 .05。
- **只做 bootstrapping 會失效**：去掉排序損失、只用 SARSA 或 expectile bootstrapping，overshoot 落在 1.76–2.04，接近隨機；訓練曲線顯示 TD error 上升一到兩個數量級，或 value 崩塌成常數；它們對反事實配對的排序準確率只有 0.08–0.66（chance 0.5），ranking head 是 0.87–0.93。
- **自然文字 proof-of-concept**（附錄 E）：124M decoder 在 FineWeb-Edu 上同時做 next-token 與句子級 LR-JEPA 目標（權重 0.1、SIGReg 0.05），validation perplexity 從 38.3 升到 40.6。用另一個 LM 抽 16 條續寫，LR-JEPA 以「想像句末狀態到目標的距離」選一條：unigram F1 0.212（隨機 0.152、最高 log-prob 0.123），選中續寫的端點距離是候選平均的 0.162；拿掉 SIGReg 就退回隨機水準。
- **規模與種子方差**：ranking head 的 20M／90M 在不同 seed 間波動極大（90M 在 $b=1.25$ 是 .37±.47）；作者誠實列出。

## 個人評價與意義

**它把 JEPA 的「世界模型」用法從像素搬到了離散符號，而且搬得很乾淨。** 視覺 JEPA 規劃器的兩個隱含前提——「畫面完整」與「潛在距離有意義」——在語言裡都失效。LR-JEPA 對第一個用 predictive state representation 處理，對第二個直接證明它不可識別（Proposition 1），再用學出來的能量頭補上。Proposition 1 與 Short-Hops 的實驗（長程任務裡潛在距離當尺會崩）互相印證，對任何在 JEPA 上做規劃的人都是一個該記住的負面結果。

**最反直覺的是「bootstrapping 單獨不夠，排序損失才是骨幹」。** TD head 的訓練是 IQL 的 expectile 損失加上兩組 pairwise ranking，但消融顯示拿掉 hindsight ranking 之後長問題直接歸零，而只留 ranking 的 ranking head 也能做到 .98–1.00。這和 repo 裡 HyperIsing 的結論（離散能量模型上「排序損失就夠了」）幾乎一致。換句話說，這個環境裡「能量頭」其實學的是一個相對次序，絕對值（剩餘步數）並不重要——這也是 Proposition 2 只要求 local ordering 的原因。

**線性探針那組數字對 LLM 領域是一個刺。** 一個 5M 的 LM 的 hidden state 線性可解出「最短解的第一步」（0.976），但依 likelihood 選步驟一個長問題都解不出。這表示問題不在表示，而在「用什麼量來選」。LR-JEPA 的做法是在表示上另外學一個 value；另一條同樣可行的路是在測試時把 likelihood 換成探針讀出的量。這對 attention modulation 或 activation steering 是一條明確的動機。

**批判面。** 第一，環境是合成且確定性的，每個位置都直接給出可行動作集，後果由 oracle 執行，包括訓練時的反事實後果；goal-distance 規劃器還直接拿到「解題後」的文字當 goal 觀測。作者自己把它們列為限制，但這也代表「長度外推 100%」不能直接推到自由文字推理。第二，LR-JEPA 在每個位置看到的轉移數大約是 LM 的十倍（約 26 個候選、其中 8 個有反事實 rollout，19 個位置），雖然作者用「LM 吃序列化替代步驟也解不出」來回應，但訓練資料量與結構仍不同。第三，FSA 的 ranking head 結果對 seed 與規模非常敏感（Table 5–6），作者沒有解釋 90M 為什麼變差。第四，能量頭只是一個 MLP，和 EBT 的「能量就是模型」是不同的東西，論文沒有討論把 encoder／predictor 本身寫成能量函數會怎樣。第五，goal distance 用的 $z_g$ 是「目前上下文加解題句子」，和 TD head 的 terminal-state goal 有一點錯配，goal-swap 損失只是部分彌合。

## 可以延伸的想法

1. **把能量頭搬到圖像生成的多步軌跡上（與 VAR／diffusion 同構）。** LR-JEPA 的結構是「action-conditioned predictor 想像 $H$ 步後的潛在狀態，能量頭評分」。在 VAR 裡，每一步是「生成下一個尺度」；在 diffusion 裡，每一步是「去噪一個 $\Delta t$」。若拿凍結生成模型的 denoiser／next-scale head 當 predictor（不改權重），在訓練集的反事實分支上學一個 ranking-only 的能量頭 $F(z_t,z_{t+k},z_{\rm goal},k)$，就能得到一個**訓練免費的解碼器之外的 verifier**：決定 speculative draft 要不要接受（repo 的 EAAR 解決的是 acceptance rule，這裡給的是分支之間的排序）、決定何時早停，或在 test-time scaling 時排序平行候選。LR-JEPA 的消融顯示 ranking-only 頭在 FSA 上就夠強，而且 TD head 事後掛在凍結表示上仍有 .78——這正好是 training-free verifier 的設定。

2. **用 Proposition 1 設計目標距離。** Proposition 1 說「預測轉移」的損失無法識別距離次序。作者在 future work 裡提出「一個讓距離反映剩餘步數的目標」，但沒有給。一個直接的想法：對同一起點的三個後繼 $z^+,z^-,z^0$（$D^\star$ 分別為 $d-1,d-1,d$），要求

   $$
   \lVert z^+-z_g\rVert+\lVert z^+-z^-\rVert\ \le\ \lVert z^0-z_g\rVert,
   $$

   也就是潛在空間滿足「近鄰可加」的三角不等式約束（類似 quasimetric 嵌入）。LR-JEPA 試過把能量頭換成 quasimetric，結果長問題歸零，所以至少要保留能量頭，但可以問「能不能用它把 goal distance 本身變成有用的」。

3. **長度外推的機制可以被檢驗。** 作者沒有分離「LR-JEPA 成功」是來自「不在潛在空間跑自迴歸 token」還是「search」本身。一個乾淨的對照：用同樣的 128 條序列、3 次迭代 iCEM，但成本換成凍結 LM 的 log-likelihood（Table 8 的 lookahead by likelihood 其實只用了 beam，準確率 0.03–0.12）。若 likelihood + 同等搜索仍失敗，則長度外推來自結構；若成功，則說明搜尋預算才是瓶頸。

4. **句子級潛在自迴歸：用能量頭做「拒絕」。** 附錄 E 用一句話的想像狀態排序 16 條續寫，F1 從 0.152 拉到 0.212。把它推到 multi-step：用 $F_\psi$ 對整段想像軌跡評分（不再只比單一句末到目標的距離），當成 LCM 式句子級生成器的 best-of-$N$ 或 speculative 解碼。perp 增加 2.3 點代表這個訓練目標可以和 LM 共存。

5. **能量頭當 attention 的 modulation 訊號。** LR-JEPA 的能量頭是一個外部 MLP，讀的是 $z_h,z',z_g$。一個更「內生」的版本：把 $F$ 的梯度寫成對 cross-attention 的 bias——目標嵌入 $z_g$ 當 query、目前狀態當 key，能量就是「狀態與目標的負相似度」。這條路線和 repo 的 JointAttnSafety／TRACE／Image Key Steering 都連得起來：能量可以被讀出來，也可以被寫進去。

6. **凍結 LM 上的 energy head 當「一步 lookahead」的零樣本獎勵模型。** 凍結 LM 上的能量頭只看一步時 100% 解長 FSA——它幾乎等於一個「學自反事實配對的 pairwise reward model」。Hindsight relabeling 讓這個 reward model 不需要人工標籤，只需要「一條示範軌跡上的前後關係」。這可以直接用在 LLM 的 test-time search（ToT、MCTS）裡取代 self-evaluation，或在 GRPO 裡當 dense reward。

7. **Hierarchical JEPA 與長文本。** 作者在 conclusion 提到 hierarchical JEPA 在句子與段落兩層上規劃。對圖像生成，這對應「global token 一層、local token 一層」的 VAR 金字塔：在高層潛在空間做 action-conditioned 規劃（例如 layout），低層用 predictor 想像細節，能量頭在多個層級上共用 $k$ 當 horizon。repo 的 SP-AR 與 ReVARE 都在同一個「尺度／金字塔」問題上，這條線可以讓它們和能量式 verifier 合流。

## 參考資料

[1] F. Laitenberger, P. Haller, A. Akbik, “Language-Reasoning JEPA: A Latent World Model for Planning over Language,” ICLR 2027; arXiv:2612.35332, 2026. https://arxiv.org/abs/2612.35332

[2] Semantic Scholar Graph API, arXiv:2612.35332 citations. https://api.semanticscholar.org/graph/v1/paper/arXiv:2612.35332/citations

[3] repo 解析：Short Hops, Long Plans（arXiv:2612.11606）— papers/2026/2026-12/Short-Hops/AI_Daily_Short_Hops.md

[4] repo 解析：TD-JEPA（ICLR 2026 Oral，arXiv:2510.00739）— papers/2026/2026-11/TD-JEPA/AI_Daily_TD_JEPA.md

[5] R. Balestriero, Y. LeCun, “LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics,” arXiv:2511.08544, 2025.

[6] L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, et al., “LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels,” arXiv:2603.19312, 2026.

[7] M. Assran et al., “V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning,” arXiv:2506.09985, 2025.

[8] G. Zhou, H. Pan, Y. LeCun, L. Pinto, “DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning,” arXiv:2411.04983, 2024.

[9] Y. LeCun, “A Path Towards Autonomous Machine Intelligence,” OpenReview, 2022.

[10] M. L. Littman, R. S. Sutton, S. Singh, “Predictive Representations of State,” NeurIPS 2001.

[11] I. Kostrikov, A. Nair, S. Levine, “Offline Reinforcement Learning with Implicit Q-Learning,” ICLR 2022.

[12] M. Andrychowicz et al., “Hindsight Experience Replay,” NeurIPS 2017.

[13] C. Pinneri et al., “Sample-efficient Cross-Entropy Method for Real-time Planning,” CoRL 2020.

[14] A. Gladstone et al., “Energy-Based Transformers are Scalable Learners and Thinkers,” arXiv:2507.02092, 2025.

[15] H. Huang, Y. LeCun, R. Balestriero, “LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures,” ICLR 2026; arXiv:2509.14252.

[16] G. Monea, N. Godey, K. Brantley, Y. Artzi, “The State-Prediction Separation Hypothesis,” NeurIPS 2026; arXiv:2607.01218.

[17] repo 解析：HyperIsing（arXiv:2611.37755）— papers/2026/2026-12/HyperIsing/AI_Daily_HyperIsing.md

[18] repo 解析：TRACE（arXiv:2612.10653）— papers/2026/2026-12/TRACE/AI_Daily_TRACE.md；EAAR（arXiv:2612.09566）— papers/2026/2026-12/EAAR/AI_Daily_EAAR.md
