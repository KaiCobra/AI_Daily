# AI Daily

## 2026-12-13｜Likelihood Is Not Sample Quality：把「能量低＝樣本好」拆成「能量＋熵」，於是一個擬合出來的自由能 $F=E-\lambda S_{\rm loc}$ 同時修好了 EBM 的樣本排序、擴散模型的 OOD、以及蛋白設計的活性預測

> **今日一句話**：所有 EBM／EBT／TEM 都默認「能量越低樣本越好」，但這篇指出只要兩個巨觀態（macrostate）的機率質量相同、體積 $\Omega_k$ 不同，能量就必然不同——因為 $p_\theta(\mathcal M_k)\propto\Omega_k e^{-E_k}$，取對數就是 $E_k-S_k=-\log\pi_k+\text{const}$，於是「0」這種筆畫多變的字一定比「1」能量高，不是因為它比較差，而是因為它的可及體積比較大。作者把品質重新定義成「相對自己所在區域平均能量的殘差」，也就是點態自由能 $F(x)=E(x)-E_{\mathcal M(x)}$，操作上用代理 $F=E-\lambda S_{\rm loc}$；在 MNIST RBM、CIFAR-10 DDPM、TinyLlama、beta-lactamase Potts 四種模型上，有效樣本都排成一條能量—熵帶（$r=0.90/0.86/0.97/0.95$），修正後低熵區域不再佔便宜：低熵 prompt 的換字偵測 AUROC 由 0.55 升到 0.97，低能 wild-type 的單點突變偵測由 0.01 升到 0.66，2,684 個 chorismate mutase 設計的活性 AUROC 由 0.79 升到 0.85（同能量配對比較 25.6% 對 4.3%）；代價是 $\lambda$ 必須在參考集上擬合（影像端 25.50、蛋白 1.38、文本 0.82），而且 CIFAR-10 vs SVHN 上 $F$ 輸給單純的 JPEG 壓縮大小（0.88 對 0.96）。

![Figure 1：兩個機率質量相同的巨觀態。左邊「0」的區域寬、可及體積 $\Omega_0$ 大，典型能量 $E_0$ 因此被抬高；右邊「1」的區域窄、$\Omega_1$ 小，能量被壓低。兩者機率一樣，但能量差了一大截——這就是「能量不等於品質」的幾何來源。](../../../../asset/2026-12-13-LikelihoodFreeEnergy/fig1_energy_entropy_band.png)

## 論文基本資料

- **論文標題**：Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images and Proteins
- **作者**：Francesco Calvanese$^{1,2*}$、Jorge Fernandez-de-Cossio-Diaz$^{1*}$、Lorenzo Rosset$^{3,2}$、Martin Weigt$^{2,4}$、Francesco Zamponi$^{5}$（$*$ 共同一作）
- **機構**：$^1$ Institut de Physique Théorique, Université Paris-Saclay／CNRS／CEA；$^2$ Sorbonne Université, CNRS, Dept. of Computational, Quantitative and Synthetic Biology (CQSB)；$^3$ École Normale Supérieure, CNRS, Laboratoire de Physique (LPENS)；$^4$ Institut Universitaire de France；$^5$ Dipartimento di Fisica, Sapienza Università di Roma。
- **發表形式**：AAAI-27 接收（arXiv 註記「Accepted at AAAI-27. Extended version with appendices」），arXiv:2612.07252v1，2026-12-04 提交，含附錄的延伸版。
- **程式碼／資料**：<https://github.com/FrancescoCalvanese/likelihood-is-not-sample-quality>；Zenodo <https://doi.org/10.5281/zenodo.24792854>。
- **關鍵詞**：energy-based model、local entropy、free energy、out-of-distribution detection、mode collapse、locally typical sampling、DCA、Potts model。
- **實驗對象**：MNIST 上的 RBM（精確可見能量）、CIFAR-10 上的預訓練 DDPM（$\varepsilon$-MSE 代理能量 + JPEG 位元組代理熵）、TinyLlama-1.1B（逐 token surprisal 與 emission entropy）、beta-lactamase 家族上的 fully-connected bmDCA（Potts 能量 + CDE），外加 2,684 條 chorismate mutase 設計的濕實驗活性。

## 為何選它

本日先掃 arXiv cs.CV／cs.LG 在 12-03 至 12-12 的新投稿（cs.CV 單日約 200 篇、累積逾 800 篇），再用 Hugging Face Papers 每日榜與 repo 既有 250 篇解析做去重，最後按「作者／機構、是否提供機制、實驗是否可證偽、與你偏好軸（energy-based transformer、JEPA、VAR、training-free、attention modulation、zero-shot）的契合度」排序。

候選與取捨如下。**Code as Pixels**（2612.17346）用語言模型程式在像素空間引導凍結擴散模型、七個 benchmark 拿下六個開源 SOTA，但昨天（Atlas 那篇）已經評估過：它的內核是「外部 agent + 解碼—重編碼」的系統工程，數學薄，較難長出可證偽的機制問題。**Unifying Reasoning and Planning through Energy Minimization**（EMS，2612.07853，NeurIPS 2026，Yilun Du 組）把 Equilibrium Matching 與對比能量合成一個時間不變的能量函數，用能量值挑候選、用能量梯度做精修，是很漂亮的一步，但它屬於 EBT／CEqM／TEM 那條線的延伸，和 repo 近期主題重疊。**How Should We Scale Visual Generation at Test Time?**（2612.11710，NeurIPS 2026 E&D track，Deepak Pathak 組）系統比較 depth／breadth／hybrid 三種 test-time scaling，結論實用（8 步 Qwen-Image-2.1-Turbo + Inkling 2 Mini 的混合策略在 GenEval2 贏過 GPT-Image-2.6），但它是評測論文，沒有新機制。**EAAR**（2612.09566，AAAI 2027）把 VAR 的 speculative decoding 做成 entropy-scheduled hard local-support gate，命中 VAR 與 training-free，但題目偏加速、影響面窄。**Mitigating Feature Suppression in JEPA**（2612.16728）命中 JEPA，但只是加輔助分類任務，規模小。**RePhase Forcing**（2612.15158）是 training-free 的長影片 RoPE 重相位，和 12-11 的 RigAttn 同屬「改位置編碼的相對幾何」家族，短時間內重複。

這篇勝出的理由有五個。第一，**作者是統計物理＋直接耦合分析（DCA）學派的核心**：Weigt 與 Zamponi 是 DCA／Potts 模型推斷蛋白能量景觀的奠基者，Rosset 是 adabmDCA 的作者之一，Calvanese 做 RNA／蛋白家族的簡約生成模型；他們對「能量、熵、配分函數」的直覺，正是當前 EBM 影像生成（TEM、EBT、CEqM、HyperIsing）最缺的那一塊。第二，**它給的是一個機制，不是一個模組**：能量—熵帶可以同時解釋三件原本各自成謎的事——為什麼低溫取樣會塌到「1」、為什麼 likelihood 抓不到 OOD、為什麼 best-of-N 用能量排序會偏。第三，**可證偽性強**：$\lambda$ 有擬合值、$r$ 有相關係數、IDR 縮減有 $\sqrt{1-r^2}$ 的理論對照、AUROC 有 14 列數字，任何一格對不上都能被指出來。第四，**跨模態**：同一個式子同時套在 RBM、DDPM、自迴歸語言模型與 Potts 模型上，這種「一個式子管四個世界」的論文，通常比單一 benchmark 的 SOTA 更耐讀。第五，**與 repo 直接對話**：TEM 的多層能量頭、CEqM 的煞車增益 $m_\theta$、HyperIsing 的溫度掃描、ProbFormer 的不確定性傳播、DF 的自條件引導，全部可以在這篇的語言裡被重新讀一遍。

## 背景／相關研究

「能量／likelihood 不能當品質」這個觀察本身不新，但過去四條線各自為政，沒有人把它們寫成同一個式子。

**OOD 偵測線**。Nalisnick 等人（ICLR 2019）發現深度生成模型會給 OOD 樣本更高的 likelihood；Ren 等人（NeurIPS 2019）提出 likelihood ratio $E-E_{\rm bg}$，用背景模型（對像素是獨立模型、對文字是 unigram、對蛋白是 independent-site）把「輸入複雜度」這一項減掉；Serrà 等人（ICLR 2020）直接把 JPEG 壓縮大小當成複雜度做修正；Caterini 與 Loaiza-Ganem（2022）從熵的角度指出 likelihood 混合了「典型性」與「複雜度」；Kamkari 等人（ICML 2024）用局部內在維度（LID）解釋這個悖論；Morningstar 等人（AISTATS 2021）用 density of states 估計能量分佈。

**文字解碼線**。Holtzman 等人（ICLR 2020）指出低溫／likelihood 取樣會導致重複與模態崩塌；Meister 等人（TACL 2023）的 locally typical sampling 把每個 token 的 surprisal 與其預測分佈的熵相比，只保留「典型」的 token。

**蛋白能量線**。Morcos 等人（PNAS 2011）的 DCA 用成對 Potts 模型描述序列共演化；Hopf 等人（Nat. Biotech. 2017）用 $E-E_{\rm WT}$ 預測突變效應；Riesselman 等人（Nat. Methods 2018）、Figliuzzi 等人（MBE 2016）、Chen 等人（Nat. Commun. 2024）把能量差與實驗適應度連起來；Netti 等人（2026）則用高熵生成模型擴展可設計的序列空間。

**EBM 訓練線**。Izmailov 等人（ICML 2020）發現 normalizing flow 的 likelihood 會偏愛簡單樣本；Zhang 等人（2023）的 persistently trained EBM 與 Soudry 等人（JMLR 2018）的 implicit bias 分析，正好是本篇「能量懲罰只隨 $\log N_{\rm it}$ 成長」那一節的理論基礎；Béreux 等人（ICLR 2025／2026）的 parallel trajectory tempering 則是本篇 MNIST RBM 能收斂的工具。

本篇的位置是：把上述四條線讀成「同一個自由能的不同代理」——LLR 是 $E-E_{\rm bg}\approx E-E^{\rm ref}_{\mathcal M}$，input complexity 是 $\lambda S_{\rm loc}$，locally typical 是逐 token 版本的 $E-\lambda S$，$E-E_{\rm WT}$ 是直接量測參考能量。作者自己說得很清楚：「the contribution of this paper is a unifying statistical-physics interpretation of these fixes」。

## 核心貢獻

第一，**把「能量—熵帶」寫成一條可檢驗的經驗定律**。對每個巨觀態 $\mathcal M_k$（一個數字類別、一組 prompt 回應、一個蛋白 ortholog 群），若模型擬合良好，則 $E_k-S_k=-\log\pi_k+\text{const}$；在四種模型上，有效樣本在 $(S_{\rm loc},E)$ 平面上都落在斜率為 $\lambda$ 的直線上，相關係數 0.86–0.97。這意味著「能量低」有兩個來源：真的比較好，或者只是所在區域比較窄。

第二，**給出滿足三條公理的品質分數**。作者要求品質分數 (i) 在巨觀態內保持能量排序、(ii) 讓不同巨觀態的典型樣本落在同一個基準、(iii) 對巨觀態的出現頻率不敏感；唯一（在理想化假設下）的解是相對參考能量 $Q^\star(x)=E(x)-E^{\rm ref}_{\mathcal M(x)}$，而它恰好等於「超出自己區域平均 surprisal 的那一部分」$-\log q_k(x)-H(q_k)$。

第三，**把它操作化成一個擬合參數的代理** $F(x)=E(x)-\lambda S_{\rm loc}(x)$，並指出 $\lambda$ 是最小平方法斜率時，分數的離散度（IDR）會縮小約 $\sqrt{1-r^2}$ 倍——這給了一個「修正是否真的有效」的內部一致性檢查。

第四，**用同一個式子解釋模態崩塌**。把溫度寫進自由能 $\pi_k(T)\propto e^{-F_k(T)/T}$、$F_k(T)=E_k-TS_k$，則 $T<1$ 時低能量（低熵）巨觀態被指數放大，$T\to0$ 時只剩最低能量的那個——這就是「低溫取樣塌到 1」的機制，而不是模型壞掉。

第五，**在四個世界做驗證，並用濕實驗當裁判**。除了 MNIST／CIFAR／文字的視覺與統計證據，作者用 2,684 條實際測定活性的 chorismate mutase 設計，證明 $F$ 排序活性設計的能力優於 $E$、也優於「與最近自然序列的距離」。

## 技術方法

### 3.1 巨觀態、可及體積與能量—熵帶

把資料空間切成若干巨觀態 $\mathcal M_k$（離散、可重疊，但推導時假設不重疊），體積 $\Omega_k$、熵 $S_k=\log\Omega_k$、資料中的出現頻率 $\pi_k$。若 $\mathcal M_k$ 內的典型能量是 $E_k$，則該巨觀態的總機率質量為

$$
p_\theta(\mathcal M_k)\propto \Omega_k\,e^{-E_k},
$$

一個擬合良好的模型應該有 $p_\theta(\mathcal M_k)\approx\pi_k$，取對數即得

$$
E_k-S_k=-\log\pi_k+\text{const}. \tag{2}
$$

在 MNIST 這種類別平衡的資料上 $\pi_k$ 是常數，於是 $E_k-S_k$ 對所有類別相同：「0」的筆畫、傾斜、粗細變化大，$\Omega_0\gg\Omega_1$，所以 $E_0>E_1$。這不是「0 比較差」，而是「0 的機率質量攤在更多組態上」。反過來說，**任何只看能量的門檻，本質上都在做一次「按體積加權的類別篩選」**。

![Figure 2：RBM on MNIST。(A) 各數字類別的可見能量分佈——「1」整條落在低能量區；(B) 扣掉 $\lambda S_{\rm loc}$ 之後，十個類別的中位數被拉回同一個窄帶；(C) 訓練資料形成一條能量—熵帶（$r=0.90$、$\lambda=1.09$），稀疏像素翻轉的腐壞樣本（橘、藍點）偏離這條帶；(D)(E) 自然樣本與腐壞樣本在 $E$ 與 $F$ 上的分佈——$E$ 幾乎重疊，$F$ 分得開。](../../../../asset/2026-12-13-LikelihoodFreeEnergy/fig2_rbm_mnist.png)

### 3.2 三條公理與唯一解：為什麼是「減掉自己區域的平均能量」

作者把資料寫成兩步生成：先抽巨觀態 $k\sim\pi$，再從 $q_k(x)=p(x\mid\mathcal M_k)$ 抽樣，於是 $p(x)=\sum_k\pi_kq_k(x)$。若模型完美擬合且巨觀態不重疊，則對 $x\in\mathcal M_k$，

$$
E(x)=-\log p_\theta(x)=-\log\pi_k-\log q_k(x). \tag{40}
$$

第一項 $-\log\pi_k$ 只跟「這個類別多常見」有關，第二項才是「這個樣本在類別內多典型」。作者要求品質分數 $Q$ 滿足：

$$
q_k(x)>q_k(y)\Rightarrow Q(x)<Q(y),\qquad \mathbb E_{X\sim q_k}[Q(X)]=0,\qquad \widetilde Q(x)=Q(x)\ \text{（重新加權 }\pi_k\text{ 後不變）}.
$$

原始能量只滿足第一條；它的期望值是

$$
\mathbb E_{X\sim q_k}[E(X)]=-\log\pi_k+H(q_k), \tag{45}
$$

同時混進了熵 $H(q_k)$ 與頻率 $\pi_k$。把參考能量定義為 $E^{\rm ref}_k\equiv\mathbb E_{X\sim q_k}[E(X)]$，就得到

$$
Q^\star(x)=E(x)-E^{\rm ref}_{\mathcal M(x)}=-\log q_k(x)-H(q_k), \tag{51–52}
$$

也就是「這個樣本的 surprisal 比它自己區域的平均 surprisal 高出多少」。它對頻率重加權完全不敏感：若 $\pi_k\mapsto\widetilde\pi_k$，微觀態能量與參考能量同時平移 $-\log(\widetilde\pi_k/\pi_k)$，在相減時抵消。

實際操作時巨觀態不可得，於是用「減掉熵」代替「減掉參考能量」：

$$
F(x)=E(x)-S_k\quad (x\in\mathcal M_k),\qquad F(x)=Q^\star(x)-\log\pi_k. \tag{56–57}
$$

差別只剩一個**只依賴巨觀態頻率、與樣本無關**的項；在平衡資料上它是一個全域常數，所以 $F$ 與 $Q^\star$ 給出完全相同的排序。若不平衡，誤差有封閉形式：

$$
F(x_a)-F(x_b)-\big[Q^\star(x_a)-Q^\star(x_b)\big]=-\log\frac{\pi_a}{\pi_b}, \tag{60–61}
$$

也就是「常見的類別會被系統性往低分推，但位移只隨頻率比取對數」。這是本篇最乾淨的一段推導：**它證明了「減熵」不是啟發式，而是在不知道巨觀態邊界時，對「減參考能量」最自然的近似**。

### 3.3 操作化：$\lambda$ 是最小平方斜率，IDR 縮減比是內部一致性檢查

真實資料裡 $H(q_{\mathcal M(x)})$ 算不出來，作者用點態代理 $S_{\rm loc}(x)$，並把

$$
H\big(q_{\mathcal M(x)}\big)\approx\lambda S_{\rm loc}(x),\qquad F(x)=E(x)-\lambda S_{\rm loc}(x) \tag{9}
$$

中的 $\lambda$ 用參考集上的最小平方迴歸 $E\approx\lambda S_{\rm loc}+C$ 擬合。因為 $\lambda$ 就是斜率，殘差變異數是 $\mathrm{Var}(E)(1-r^2)$，所以分數的離散度應該縮小約 $\sqrt{1-r^2}$ 倍。這是一個**可以立刻打臉作者**的檢查：如果 $F$ 的離散度縮得比 $\sqrt{1-r^2}$ 還多，代表 $F$ 裡還藏著別的東西；縮得比它少，代表代理沒抓到主要的熵成分。實測四組的 IDR 比分別是 0.411／0.210／0.287／0.472，理論值 0.436／0.243／0.312／0.510——**四組都略低於理論值**，作者只用「IDR 不是標準差、分佈不是高斯」帶過。

作者另外指出一個單位條件：若 $S_{\rm loc}$ 與 $E$ 用同一種單位、代理又夠好，$\lambda$ 應該自然等於 1，不需要擬合。文字是最乾淨的檢驗場：在未截斷的祖先取樣（$T=1$、top-$p=1$）下，60 個 prompt 的平均點落在 $E=S_{\rm loc}$ 上、斜率 1.01；但一旦改用 $T=1$、top-$k=50$、top-$p=0.95$ 的截斷取樣，斜率就變成 0.82。**這個差異本身就是一個訊號：截斷取樣是一種熵傾斜（entropy tilt），它會把能量—熵帶的斜率壓下來**。

### 3.4 四種局部熵代理

- **MNIST RBM**：context-dependent entropy（CDE），即對每個像素求「已知其餘所有像素時的條件熵」再對像素加總，$S_{\rm loc}(x)=\sum_i H(x_i\mid x_{-i})$；對 RBM 這個量有封閉形式，因為 $P_\theta(x_i=1\mid z)=\sigma\big(a_i+\sum_\mu w_{i\mu}z_\mu\big)$，而隱變數在給定可見層後條件獨立。
- **CIFAR-10 DDPM**：$E$ 用 64 個時間步上的 $\varepsilon$-prediction MSE 代理，$S_{\rm loc}$ 用 JPEG 壓縮大小（bits）。作者自己承認，這樣 Eq. (9) 本質上就是 Serrà 等人的 input-complexity 分數「加一個擬合係數」。
- **TinyLlama**：$E(\boldsymbol x)=-\frac{1}{T}\sum_t\log P_\theta(x_t\mid\boldsymbol x_{<t})$，$S_{\rm loc}(\boldsymbol x)=-\frac{1}{T}\sum_t\sum_{v\in\mathcal V}P_\theta(v\mid\boldsymbol x_{<t})\log P_\theta(v\mid\boldsymbol x_{<t})$，也就是逐 token 的 surprisal 與 emission entropy。
- **beta-lactamase DCA**：$E_\theta(\boldsymbol a)=-\sum_i h_i(a_i)-\sum_{i<j}J_{ij}(a_i,a_j)$（Potts 能量），$S_{\rm loc}$ 用 CDE，條件機率 $P_\theta(a_i=b\mid\boldsymbol a_{-i})\propto\exp\big[h_i(b)+\sum_{j\neq i}J_{ij}(b,a_j)\big]$，對所有位置加總。

四個代理的共同點是：**它們都只依賴 $x$ 本身，不需要先切出巨觀態**——這正是作者所說「the macrostates are only a conceptual device」。

### 3.5 溫度、模態崩塌與自由能

把溫度放進配分函數，巨觀態的佔比由自由能控制：

$$
\pi_k(T)\propto e^{-F_k(T)/T},\qquad F_k(T)=E_k-TS_k. \tag{10}
$$

$T<1$ 時 $E_k$ 的權重相對放大、$S_k$ 的權重相對縮小，低能量（通常也是低熵）的巨觀態被指數放大；$T\to0$ 時只剩 $E_k$ 最小的那一個。這就是為什麼 MNIST 的低溫取樣會集中到「1」、CIFAR 的 likelihood 篩選會偏愛「飛機與船」。作者用一個漂亮的小技巧在 RBM 上驗證：把隱層複製 $n$ 份、權重乘 $n$，得到的新 RBM 能量是

$$
E'_\theta(x)=n\,E_\theta(x),\qquad P^{(1/n)}_\theta(x)\propto e^{-nE_\theta(x)}, \tag{107}
$$

也就是「溫度 $T=1/n$ 的取樣」不需要重新訓練，只要改架構的複製數。

### 3.6 為什麼修正後仍能抓腐壞：能量懲罰只隨 $\log N_{\rm it}$ 成長

直覺上「訓練久一點，腐壞樣本的能量就會被推高」，但作者證明這件事有多慢。對一個含「資料中從未出現的非負特徵」的指數族模型，沿腐壞方向的能量懲罰在早期—晚期近似下是

$$
\Delta E_i(x_0,N_{\rm it})\simeq\alpha(x_0)\log N_{\rm it},\qquad \alpha_{\rm MF}(x_0)=\frac{1+\sum_{j\neq0}m_jx_{0j}}{1+\sum_{j\neq0}m_j^2}, \tag{90, 104}
$$

在極晚期則是 $\Delta E=\log N_{\rm it}+O(\log\log N_{\rm it})$。這與 Soudry 等人的 max-margin 對數成長同源：**要讓懲罰多 $\Delta$ nats，訓練步數得乘上 $e^{\Delta}$**。於是把腐壞樣本推到「自然樣本能量範圍之外」是指數成本，但把它推離「窄窄的能量—熵帶」只要多一點點。這也解釋了為什麼 $F$ 在 $k=1$ 的單點突變上仍然不夠力（見 4.4）。

## 實驗結果

### 4.1 MNIST RBM：類別偏移被拉回，腐壞樣本被抓出

RBM 在二值化 MNIST 上以 parallel trajectory tempering 訓練（500 個隱單元、$5\times10^5$ 次參數更新、$10^3$ 條 Markov 鏈），可見能量 $E=-\log P_\theta(x)$ 可以精確邊際化，$S_{\rm loc}$ 用 CDE。

![Table 2：四個資料集上的能量—熵帶統計。$r$ 是 $E$ 與 $S_{\rm loc}$ 的 Pearson 相關、$\lambda$ 是擬合斜率、IDR 是分數的 10–90 百分位距；最後一欄是理論上應有的縮減比 $\sqrt{1-r^2}$。](../../../../asset/2026-12-13-LikelihoodFreeEnergy/table2_band_stats.png)

結果：$r=0.90$、$\lambda=1.09$，全參考集的 IDR 從 46.65（$E$）降到 19.16（$F$），十個類別的中位數從「1 一枝獨秀、其餘散在 −880 到 −920」收斂到同一個窄帶。腐壞實驗是對每張圖獨立翻轉每個像素、$p=0.0065$：低能量數字「1」的 AUROC 由 0.60 升到 0.98（LLR 0.84），高能量數字「0」由 0.94 升到 0.95；若把參考集限制在「同 $S_{\rm loc}$ 水準」的自然樣本，則進一步升到 0.99／0.96。**「1」的增益遠大於「0」，正是能量—熵解釋的預測**：能量原本給「1」的優勢被扣掉之後，腐壞造成的位移才顯露出來。

### 4.2 CIFAR-10 DDPM：同熵配對下的視覺品質，與一個很誠實的失敗

DDPM（1,000 步反向擴散、4,096 張參考圖、2,048 張生成圖）用 $\varepsilon$-MSE 與 JPEG 大小當代理，$r=0.86$、$\lambda=25.50$，IDR 由 66,336 降到 31,275。類別偏移同樣存在：飛機與船（背景單純、好壓縮）佔據低能量端，扣掉熵之後類別中位數被拉近。

![Figure 3：同熵配對下的樣本品質。(A)(D) 生成樣本在 $(S_{\rm loc},E)$ 平面上的位置，綠星是每個熵 bin 內 $F$ 最低的樣本、紅菱形是 $F$ 最高的樣本；(B)(E) 低 $F$ 樣本——MNIST 是乾淨可辨的數字，CIFAR 是輪廓清楚的汽車、貓、馬；(C)(F) 同一個熵 bin 內的高 $F$ 樣本——碎裂的筆畫、扭曲的動物。](../../../../asset/2026-12-13-LikelihoodFreeEnergy/fig3_matched_entropy_samples.png)

在同樣的 JPEG 位元組數（同樣的 $S_{\rm loc}$）內，低 $F$ 的樣本明顯比較銳利、語意比較完整，高 $F$ 的則出現物體扭曲、紋理不一致。這是全文最有說服力的一張圖，但也是**最脆弱的一張**：每格只有 16 張樣本、判準是作者的眼睛，沒有 FID-per-bin、沒有 CLIP score、沒有人工評分。

同一節還藏了一個對作者不利的結果（附錄 H）：在標準的 CIFAR-10 vs SVHN 基準上，$F$ 的 AUROC 是 0.88、原始能量 $E$ 只有 0.10，看起來大勝——但**單獨用 JPEG 壓縮大小就有 0.96**。換句話說，在這個最經典的 OOD 測試上，作者的自由能修正輸給了自己用的熵代理。

### 4.3 TinyLlama：三個 prompt 的熵階梯，與一個 0.55→0.97 的跳躍

三個 prompt 分別誘導低／中／高熵回應：「The months of the year are:」「The Pythagorean theorem implies that」「In a distant future」；每個 prompt 生成 100 條、每條最多 60 個新 token，溫度 1.0、top-$k=50$、top-$p=0.95$。

![Figure 4：TinyLlama 的文字能量—熵帶。(A) 三個 prompt 的回應落在同一條帶上（$r=0.97$、$\lambda=0.82$），低熵 prompt 在左下、高熵 prompt 在右上；(B) 自然與換字腐壞的回應在 $E$ 上大幅重疊；(C) 在 $F$ 上分開。](../../../../asset/2026-12-13-LikelihoodFreeEnergy/fig4_tinyllama_band.png)

結果：$r=0.97$、$\lambda=0.82$，IDR 由 1.38 降到 0.29。腐壞方式是隨機交換回應中的兩個詞（保留長度與詞彙），這種擾動對低熵 prompt 幾乎不增加能量，因為它們原本的能量優勢把它吃掉了——所以 AUROC 只有 0.55。換成 $F$ 之後是 0.97；中熵 prompt 由 0.80 升到 0.96；高熵 prompt 原本就 0.98，修正後反而略降到 0.96（原始能量在此已經近乎完美）。作為對照，locally typical sampling 的分數在低／中／高熵分別是 0.66／0.90／0.99——**在高熵區贏過 $F$，在低熵區輸得很慘**，這正好說明兩者的差別：locally typical 是逐 token 的局部修正，$F$ 是整段序列的全域修正。

### 4.4 beta-lactamase：把「同一個能量、不同的自然度」拆開

bmDCA 在 5,578 條 beta-lactamase 序列（$L=222$、$q=21$）上以 PCD 訓練（$10^4$ 條持久鏈、每次更新 10 次 Gibbs 掃描），Potts 能量就是 $E$，CDE 加總就是 $S_{\rm loc}$。

![Figure 5：DCA on beta-lactamases。灰點是自然序列形成的能量—熵帶（$r=0.95$、$\lambda=1.38$），三顆星是低／中／高能量的 wild-type，彩色點是從各 WT 出發的隨機突變，顏色代表突變距離。突變讓序列垂直離開這條帶，但往往仍落在自然序列的整體能量範圍內。](../../../../asset/2026-12-13-LikelihoodFreeEnergy/fig5_dca_protein.png)

自然序列的能量 10–90 百分位距是 151 nats，整體跨度約 200 nats；而一次隨機替換平均只增加約 4 nats（5 次約 8、20 次約 20）。**局部訊號（4 nats）被全域異質性（151 nats）整個淹掉**，這就是為什麼單看能量的突變排序會失效。

- 低能量 WT、$k=2$–6：AUROC 由 0.06–0.61 升到 0.72–0.87；$k=7$–20：由 0.32–0.87 升到 0.98–0.99。
- 單點突變（$k=1$）：低能量 WT 由 0.01 升到 0.66，中能量由 0.21 升到 0.45，高能量反而由 0.52 降到 0.45。作者自己解釋：$k=1$ 的 AUROC 幾乎就是「WT 在自然分數分佈中的百分位」，所以低能量 WT 的 0.01 是天花板效應。
- 有 WT 參考時，$E-E_{\rm WT}$ 在 9 列中贏過 $F$ 六次——這不矛盾，因為 $E-E_{\rm WT}$ 正是在直接估計 Eq. (4) 的參考能量；而 $F-F_{\rm WT}$ 在 9 列全勝。
- 與實驗適應度的相關（VIM-2／NDM-1 的 DMS）：組內 $r=-0.71/-0.66$（$E$）與 $-0.69/-0.64$（$F$），但兩組混在一起時只有 $-0.18$（$E$）與 $-0.29$（$F$）——**修正讓不同序列背景可比，但沒有解決單點突變的解析度問題**。

![Table 3：腐壞偵測的 AUROC。$E$ 是原始能量、LLR 是 $E-E_{\rm bg}$、$F$ 是熵修正分數、$S_{\rm loc}$-lvl 是把參考集限制在同熵水準、$F-F_{\rm WT}$ 是相對同一個 WT 的自由能差。粗體是每列最佳。](../../../../asset/2026-12-13-LikelihoodFreeEnergy/table3_corruption_auroc.png)

### 4.5 chorismate mutase：用濕實驗當品質裁判

2,684 條由 DCA 模型生成、實際在大腸桿菌體內測定活性的 chorismate mutase 設計（367 條有活性），目標分歧度分三群（20–25%、40–45%、60–65%）。

- 整體活性 AUROC：$E$ 0.79、$F$ 0.85、與最近自然序列的距離 0.74。
- 分群：20–25% 是 0.57→0.76、40–45% 是 0.64→0.70、60–65% 是 0.73→0.89。
- 配對比較：在同一個能量水準上，低 $F$ 的設計有 25.6% 有活性、高 $F$ 只有 4.3%；在同一個熵水準上，低 $F$ 是 19.8%、高 $F$ 是 7.6%。

這是全文唯一一個「品質」由外部實驗而非作者眼睛定義的實驗，也是最重要的證據：**自由能分數不是把能量重新排列，而是真的多抓到了一部分能量看不到的東西**。

## 相關研究與引用情況

**與 OOD 修正的關係**。本篇把 LLR、input complexity、locally typical、$E-E_{\rm WT}$ 全部讀成「同一個自由能的不同估計」：LLR 用背景模型估計 $E^{\rm ref}$，input complexity 用壓縮大小估計 $S_{\rm loc}$，locally typical 是逐 token 版本，$E-E_{\rm WT}$ 是直接量測。這個統一確實有解釋力，但也意味著**它沒有提出比這些方法更強的新估計量**——CIFAR-10 vs SVHN 上輸給 JPEG 大小就是明證。Kamkari 等人的 LID 修正（用局部內在維度估計 $S_{\rm loc}$）在本篇裡只被列為相關工作，沒有被當成 baseline 比較，這是一個明顯的缺口：LID 正是「可及體積」最直接的估計量。

**與文字解碼的關係**。locally typical sampling 在低熵 prompt 上只有 0.66，而 $F$ 有 0.97，差別在於「逐 token 正規化」會把長度與位置資訊打散；$F$ 是整段序列的統計量，對「換字」這種全域擾動更敏感。反過來說，$F$ 需要先有整段文字才能算，不能用在解碼過程中——**它是 reranker，不是 sampler**。

**與 repo 既有解析的關係**。這是本篇最值得連起來看的地方：

- **TEM**（2610.31889，Yilun Du 組）用多層能量頭的和當能量，在 ImageNet 256 上做到無引導 FID 3.82，並把「增加 Langevin 步數」當成推論期旋鈕。本篇的語言直接指出：TEM 的「延長取樣會讓樣本更典型、但多樣性下降」正是 $T<1$ 的自由能傾斜；而它用能量做 best-of-N 時，會系統性偏愛低熵類別。
- **EBT**（2507.02092）把能量當 verifier、用內迴圈最佳化當思考，本篇則說「verifier 的分數必須先扣掉局部熵」，否則思考步數越多、越容易收敛到低熵的簡單解。
- **CEqM**（2611.36846）引入純量增益 $m_\theta$ 把場寫成 $F=m_\theta\nabla E_\theta$，本質上是在學一個「局部溫度」；本篇給出這個溫度的熱力學意義：$m_\theta$ 應該約等於 $1/(1+\lambda\,\partial S_{\rm loc}/\partial E)$。
- **HyperIsing**（2611.37755）用 hypernetwork 讓 Ising 係數依組態改變，並用溫度掃描當診斷工具；本篇的 $\pi_k(T)\propto e^{-F_k(T)/T}$ 正好是那個掃描的解析版本。
- **ProbFormer**（2612.05810）把 token 升格成高斯、用傳播出的變異數當不確定性；這個變異數就是 $S_{\rm loc}$ 的一個現成代理，可以直接接進 Eq. (9)。
- **DF**（2610.11751）發現自條件會吃掉引導的資訊預算（有條件與無條件只差 0.02 FID）；從本篇看，這是因為自條件把「低熵的確定性」注入了取樣軌跡，等效於把 $T$ 壓低。

**引用情況**：論文 2026-12-04 上線，距今 9 天，尚無可觀測的後續引用；作者已釋出程式碼與 Zenodo 資料集，AAAI-27 的正式版預計在 2027 年初的會議上發表。

## 個人評價與意義

**意義**。這篇的價值不在於某個新模組，而在於它把一句被默認了十年的話拆開：「能量低」不是品質，而是「品質 + 體積」。對做 energy-based 影像生成的人來說，這等於拿到一把尺：任何「用能量排序／用能量當 verifier／用能量做 composition」的方法，都應該先問「這個能量差裡有多少是熵」。對做擴散模型的人來說，它給了一個不需要重訓的 OOD 與 rerank 分數。對做蛋白設計的人來說，它解釋了為什麼 $E-E_{\rm WT}$ 有效、而全域能量排序無效。

**批判**。我認為有七處值得保留：

1. **$\lambda$ 是擬合出來的，且單位不一致**。影像端 $\lambda=25.50$（MSE 對 JPEG bits），這個數字沒有任何物理意義，Eq. (9) 在 CIFAR 上就是 Serrà 的 input-complexity 分數加一個係數——作者自己承認了，但標題與摘要仍然把它包裝成「free energy」。真正的自由能應該在 $E$ 與 $S$ 同單位時有 $\lambda=1$；四組裡只有文字在未截斷取樣下做到 1.01。
2. **自己輸給自己的代理**。CIFAR-10 vs SVHN 上 $F$ 是 0.88、JPEG 大小單獨是 0.96。如果「熵修正」真的有抓到機制，它應該至少不輸給一個未經任何物理解釋的壓縮率。
3. **巨觀態是分析者選的**。MNIST 用數字類別、文字用 prompt、蛋白用 ortholog 群，這些切法都很自然；但 CIFAR 的「類別」與「背景複雜度」糾纏在一起，作者用 JPEG bin 代替巨觀態，等於用代理去定義代理，Eq. (4) 的推導前提（不重疊、可定義 $q_k$）在此並不成立。
4. **視覺品質的證據是質性的**。Fig. 3 每格 16 張、沒有 seed、沒有人工評分、沒有 per-bin FID；「低 $F$ 比較銳利」這句話沒有統計支撐。相較之下，蛋白那節的濕實驗反而嚴謹得多。
5. **IDR 縮減比與理論值不符**。四組都低於 $\sqrt{1-r^2}$（0.411 vs 0.436、0.210 vs 0.243、0.287 vs 0.312、0.472 vs 0.510），作者只用「IDR 不是標準差」帶過，沒有檢查是不是代理裡混進了非熵的成分（例如 JPEG 大小與類別的相關）。
6. **單點突變仍未解決**。$k=1$ 時低能量 WT 的 0.66 看起來不錯，但那是從 0.01 的地板起跳；高能量 WT 反而變差，且組內與適應度的相關幾乎沒變（$-0.71\to-0.69$）。作者自己承認「one mutant may still overlap strongly with natural sequences」。
7. **沒有碰現代大模型**。四個模型裡最大的是 1.1B 的 TinyLlama 與 32×32 的 DDPM，沒有 DiT、沒有 flow matching、沒有 TEM／EBT。對影像生成社群來說，「across images」這句話的證據強度其實只有 MNIST 與 CIFAR。

**延伸想法**（針對你關心的五條軸，全部是可證偽的）：

1. **TEM 的多層能量頭就是現成的熵代理**。TEM 把早／中／後三層的能量相加，三者的梯度餘弦相似度在取樣後期會下降（作者自己的 Fig. 5 中段），這意味著「頭與頭之間的分歧」可以當成局部熵的估計：$S_{\rm loc}\approx\mathrm{Var}_h(E_h)$。於是 $F=\bar E-\lambda\,\mathrm{Var}_h(E_h)$ 是一個**零額外參數**的自由能分數，可以直接放進它的 best-of-N 與 OOD 評估。預測：加上這一項後，TEM 在 ImageNet 上的 OOD AUROC 會上升，但 FID 幾乎不變（因為它只改排序、不改取樣）。
2. **在 Langevin 步上做「熵排斥」**。對 $F=E-\lambda S_{\rm loc}$ 取梯度，更新式變成 $x_{t+1}=x_t-\eta\nabla E+\eta\lambda\nabla S_{\rm loc}+\sigma\epsilon$——第二項是一個把樣本往「高可及體積」推的力，正好對抗低溫取樣往低熵模態塌陷。這可以當成一個 training-free 的取樣旋鈕，與 TEM 現有的步長 $\eta$ 正交。
3. **EBT 的停止準則應該看自由能，不是能量**。EBT 用能量下降判斷「想夠了」，但低熵候選的能量天然就低，會讓模型過早停止。把停止準則改成 $F$（或 $F$ 的移動平均），預測在組合式推理（如 Sudoku、迷宮）上會增加必要步數、但降低「自信地答錯」的比例。
4. **VAR 的逐尺度自由能**。VAR 在每個尺度上輸出的是類別分佈，token 熵可以精確算：$S_s=\frac{1}{N_s}\sum_i H(p_\theta(\cdot\mid x_{<s,i}))$。於是每個尺度有自己的 $F_s=E_s-\lambda S_s$。這給出兩個可測的推論：(i) 高熵尺度（細節多）應該分配更多取樣步數或更高精度；(ii) 低熵尺度（結構已定）可以提早收斂。這是一條把「next-scale prediction」與「自由能」接起來的線，而且與 DeepSink 的「早期尺度是粗參考、晚期尺度是細節」的普查結果互相印證。
5. **Attention 熵當 training-free 的自由能項**。AlignVid 用 $QK^\top$ 縮放降低交叉注意力熵、ProbFormer 用傳播變異數找不穩定 token、RigAttn 重標記 key 的位置——三者其實都在動同一個量：注意力分佈的熵。把它寫成 $F=E-\lambda\sum_h H(A_h)$，就可以把「注意力調變」讀成「在能量景觀上加一個熵項」，並用 $\lambda$ 當唯一的旋鈕，統一做 ablation。
6. **組合生成的熵偏誤**。TEM 的 composition 是把兩個類別的能量相加，但自由能不可加：$F_{1+2}=E_1+E_2-\lambda(S_1+S_2)$ 會**過度懲罰高熵概念**。可測預測：把「zebra」（低熵、結構固定）與「crowd」（高熵、組態多）組合時，zebra 會主導畫面。若成立，這是一個不需要新模型的診斷實驗。
7. **JEPA 的規劃分數也該扣熵**。Short-Hops 發現 CEM 的成本函數在長視野下被 optimizer's curse 支配、且潛在距離會飽和；從本篇看，飽和正是「不同區域的可及體積不同」的另一種說法。把 CEM 成本改成 $\hat F=\hat E-\lambda\hat S$（$\hat S$ 用 predictor 殘差在鄰域上的變異數估計），預測能部分修掉「模型覺得比專家好、實際卻失敗」的那 33–42%。
8. **用熵代理做 zero-shot 的 checkpoint 選擇**。凍結模型的 $F$ 在驗證集上的離散度（IDR）是一個不需要標籤的訓練診斷：IDR 越小，代表模型越接近「所有巨觀態被公平表示」。這可以當成 early-stopping 或模型選擇的免費訊號，特別是對沒有 FID 的蛋白／文字模型。

| 設定 | 能量 $E$ | 熵代理 $S_{\rm loc}$ | $r$ | $\lambda$ | IDR 縮減 | 最強的對照 |
|---|---|---|---|---|---|---|
| MNIST RBM | 精確可見能量 | CDE | 0.90 | 1.09 | 46.65 → 19.16 | LLR 0.84（「1」的腐壞） |
| CIFAR-10 DDPM | $\varepsilon$-MSE（64 步） | JPEG bits | 0.86 | 25.50 | 66,336 → 31,275 | JPEG 單獨 0.96（SVHN） |
| TinyLlama | 逐 token $-\log p$ | 逐 token emission entropy | 0.97 | 0.82（未截斷 1.01） | 1.38 → 0.29 | locally typical 0.99（高熵） |
| beta-lactamase | Potts 能量 | CDE | 0.95 | 1.38 | 151.00 → 43.30 | $E-E_{\rm WT}$（6/9 列勝 $F$） |

一句話總結：**這篇不是教你怎麼生成更好的樣本，而是教你怎麼正確地讀一個能量**。對正在做 energy-based transformer 的人來說，它把「能量」從一個純量分數，變回一個有兩個座標（能量、熵）的平面；而這個平面上的一條直線，就是你所有 rerank、verifier、composition 方法的偏誤來源。

## 參考資料

1. Calvanese, Fernandez-de-Cossio-Diaz, Rosset, Weigt, Zamponi. *Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images and Proteins.* AAAI-27；arXiv:2612.07252v1（2026-12-04）。<https://arxiv.org/abs/2612.07252>
2. 程式碼：<https://github.com/FrancescoCalvanese/likelihood-is-not-sample-quality>；資料：<https://doi.org/10.5281/zenodo.24792854>
3. Nalisnick et al. *Do Deep Generative Models Know What They Don't Know?* ICLR 2019.
4. Ren et al. *Likelihood Ratios for Out-of-Distribution Detection.* NeurIPS 2019.
5. Serrà et al. *Input Complexity and Out-of-Distribution Detection with Likelihood-Based Generative Models.* ICLR 2020.
6. Meister et al. *Locally Typical Sampling.* TACL 2023.
7. Kamkari et al. *A Geometric Explanation of the Likelihood OOD Detection Paradox.* ICML 2024.
8. Hopf et al. *Mutation Effects Predicted from Sequence Co-variation.* Nature Biotechnology 2017.
9. Morcos et al. *Direct-Coupling Analysis of Residue Coevolution Captures Native Contacts across Many Protein Families.* PNAS 2011.
10. Soudry et al. *The Implicit Bias of Gradient Descent on Separable Data.* JMLR 2018.
11. 相關 repo 解析：TEM（2610.31889）、EBT（2507.02092）、CEqM（2611.36846）、HyperIsing（2611.37755）、ProbFormer（2612.05810）、DF（2610.11751）、DeepSink（2612.01437）、Short-Hops（2612.11606）、AlignVid（ICML 2026）。
