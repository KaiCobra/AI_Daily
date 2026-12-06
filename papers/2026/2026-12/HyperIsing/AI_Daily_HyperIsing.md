# AI Daily

## 2026-12-06｜HyperIsing：把 Ising 耦合交給 hypernetwork——離散代碼上的能量模型，與「排序損失就夠了」的可辨識性

> **今日一句話**：這篇論文只做了一個很乾淨的改動——讓 Ising 模型的場 $h$ 與耦合 $J$ 不再是常數，而是「正在被評分的自旋組態本身」的函數；於是原本只能表達二階交互的能量，變成每個配置各自一張圖的高階能量，而因為這個能量對每個配置都是「自己的」玻爾茲曼分佈，Metropolis 的接受率依然精確、詳細平衡依然成立。真正值得帶走的是兩個副產品：訓練不需要 MCMC 負樣本（只要一個**對稱**的破壞核加上排序損失），以及在人口極限下能量被**可辨識地**釘在 $-\tau\log p$ 上——這正好是 EBT 這條線最缺的一塊拼圖。

![Fig. 1：HyperIsing 的整體工作流程。左邊是凍結的二值自編碼器，把影像壓成 $n$ 位元的代碼並轉成自旋 $s=2b-1$；中間是 hypernetwork，它讀入整個自旋組態（MNIST 上還串接 10 個標籤自旋與條件 $c$），輸出每個自旋的場 $h$ 與每條邊的耦合 $J$，再由這些係數組出能量；右邊是三個下游用途：給定代碼排序標籤、在請求的標籤上取樣、以及在遮罩觀測下同時還原代碼與標籤。注意中間那層的箭頭是「組態 → 係數」的回饋，這正是本文與傳統 Ising／Hopfield 模型的分水嶺。](../../../../asset/2026-12-06-HyperIsing/hyperising_fig1_workflow.png)

## 論文基本資料

- **題名**：*Generative Energy-Based Modeling of Binary Data with Hypernetworks*（arXiv:2611.37755v1；程式碼倉庫命名為 HamilGen）。[1]
- **論文連結**：https://arxiv.org/abs/2611.37755（abs）、https://arxiv.org/pdf/2611.37755v1（PDF，42 頁含附錄）。[1] [2]
- **作者／單位**：Nicolas Armando Cabrera Carpio、Gabriel Pedro Lima Moyses Fernandes、Celso Jorge Villas-Boas、Tiago de Souza Farias（巴西聖卡洛斯聯邦大學 UFSCar）；Antonio Paes（University of North Texas）；Fernandes 另屬坎皮納斯的 Wernher von Braun 高等研究中心；Farias 另屬奧地利因斯布魯克大學。第一作者 Cabrera Carpio 與 Fernandes 的研究重心在量子多體與自旋系統的機器學習，Villas-Boas 是量子光學／量子資訊的資深作者；Farias 同時是 Energy-Based Transformers（EBT）的作者群之一。[1] [8]
- **發表狀態**：arXiv 預印本 v1，2026-11-27 提交，主分類 cs.LG、副分類 physics.comp-ph，授權 CC BY 4.0；沒有 Comments、沒有 journal reference、沒有會議欄位。截至 2026-12-06 是**未經同儕審查**的預印本，不應計為 NeurIPS／ICML 錄取論文。[1]
- **程式碼與資料**：論文指定 https://github.com/NicoCabrera3225/HamilGen 為程式碼與實驗說明所在；本報告撰寫時該網址回傳 404（尚未公開或已改名），因此無法核對實作細節（例如 hypernetwork 的殘差接法、Sparse8 圖的取法、貓圖解碼器的架構）。[3]
- **資助**：Petrobrás/CENPES 2025/00505-2、FAPESP 2025/27502-3、2023/15739-3、2022/00209-6、2025/15490-0，以及 CNPq 422316/2023-7、302234/2026-8。
- **實驗規模**：MNIST（32 位元代碼 + 10 個標籤自旋，四種能量網路尺寸）與 64×64 貓圖（16／32／64／128／256／512 位元六種代碼長度），全部是**小資料、小模型**；沒有 ImageNet、沒有文字條件、沒有與同規模擴散模型的訓練成本對照。

## 為何選它

今天掃到的候選裡，有幾篇直接撞庫（例如 2026-10 已收錄的 TEM，Scaling Transformer Energy-based Models，arXiv:2610.31889），也有幾篇主題偏離（例如用 VLM 做計數驗證的 write-time verification、做不確定性傳播的 ProbFormer）。剩下的預印本大多在既有管線上做增量。這篇的價值不在分數，而在它把三個平常被分開討論的東西放進同一個式子裡：

第一，它回答了「EBT 的能量到底長什麼樣」這個被擱置的問題。EBT 用一個 Transformer 輸出純量能量，再靠能量梯度做驗證與「思考」，但能量本身沒有被賦予任何結構，也沒有人證明它會收斂到某個密度。HyperIsing 給出一個明確的參數化（自旋玻璃的場與耦合）與一個明確的目標（排序損失），並在附錄裡證明了它在人口極限下的解就是 $-\tau\log p$。第二，它把能量模型搬到**離散代碼**上——這正是 VAR、Infinity 這類「next-scale／next-token」生成器真正生活的空間，而離散空間裡的 Metropolis 比連續空間的 Langevin 更容易做精確的詳細平衡。第三，它的訓練不需要 MCMC 負樣本：負樣本來自一個**對稱**的位元翻轉核，於是配對的對數比剛好等於資料密度的對數比，對比學習退化成「排序」，這條思路對 EBT／TEM 的訓練成本是有直接意義的。

同時要說清楚它的定位：這是一篇**機制論文**，不是 SOTA 論文。作者自己在結論裡就把貓圖的結果寫成「pixel diffusion 對原圖的 FLD 最低、HyperIsing 只對重構的 FLD 最低」，並在 3.2 節明說每個點都是在同一張溫度—步數網格上、用同一個指標與同一份資料挑出來的最佳值。因此本報告的讀法是：讀它的參數化、可辨識性與 Metropolis 修正，分數只當作「這個機制在小規模上確實能跑」的存在性證據。

## 背景／相關研究

能量模型的老問題是**配分函數不可解**，所以訓練與取樣都得靠 MCMC。Langevin 動力學加短步數、配合 replay buffer，是 Du 與 Mordatch 的經典配方 [6]；Du 等人後來把它改成「取樣器匹配 + 熵項」的改進版對比散度 [7]。這條線的痛點有兩個：取樣器必須夠好（否則負樣本不準），以及能量必須有界（所以通常要對每層做 spectral normalization）。HyperIsing 兩個都繞開了：負樣本不需要取樣器（只要一個能翻 bit 的核），有界性靠一個平方能量罰項。

第二條線是把注意力與能量連起來。Energy Transformer [4] 把每個注意力層設計成對某個「手工設計」的能量做下降，因此注意力就是能量最小化的一步；EBT [8] 則讓 Transformer 直接輸出能量，用能量做候選排序與「多想幾步」。這兩者都缺一個東西：能量與**資料密度**的關係沒有被約束。HyperIsing 的可辨識性定理（下面第 5 節）補的正是這一塊，代價是它只在人口極限、無限制函數類、且資料有正機率的地方成立。

第三條線是離散潛在生成。VQ-VAE／VQGAN 把影像離散化後用 Transformer 做自回歸，VAR [10] 把「逐 token」換成「逐尺度」；Binary Latent Diffusion [9] 則證明二值代碼可以直接用擴散去噪。HyperIsing 的位置很清楚：它是一種「在二值代碼上做能量式取樣」的生成器，和 Binary Latent Diffusion 共用「二值代碼 + 凍結解碼器」的框架，差別在於去噪過程被換成 Metropolis，而「分數」被換成一個可學習的能量。也因為這樣，它和 TEM（在連續 latent 上做能量模型）剛好互補：TEM 處理連續、HyperIsing 處理離散。

最後是物理側。作者把模型寫成自旋玻璃（Sherrington–Kirkpatrick 型）的形式，並引用 Gibbs 分佈與 Gibbs 取樣 [3-物理]、玻爾茲曼機的學習規則。這不是裝飾：$J$ 依賴 $z$ 之後，能量在多體語言下就是一個「每個構型各自有不同的有效耦合」的系統，等效交互階數可以高於二階——這正是作者在標題與摘要裡強調的「beyond pair interactions」。

## 核心貢獻

1. **一個依構型產生係數的能量參數化**：hypernetwork 讀入整個自旋組態 $z$（以及條件 $c$），輸出場 $h_\theta(z,c)$ 與耦合 $J_\theta(z,c)$，能量仍是 Ising 形式，但係數是組態的函數。因為係數會變，能量在 $z$ 上不再是二次型，等效上包含了三階、四階乃至更高階的交互。
2. **一個不需要 MCMC 負樣本的訓練目標**：用對稱的位元翻轉核產生「腐敗」樣本，對（資料，腐敗）配對做邏輯排序損失；MNIST 上再對 10 個候選標籤做 softmax 交叉熵。梯度只是兩個配置上能量梯度的差，實作上是兩次自動微分。
3. **一個可辨識性結果**（附錄 A.5）：若破壞核對稱、資料分佈有正密度、能量函數類無限制，則排序損失的人口極限解是 $\mathcal E(s,y;c)=-\tau\log p_y(s)+C(y,c)$——也就是能量（差）就是負對數密度。這讓「能量」從一個任意打分函數變成一個有語意的物件。
4. **一個正確但更貴的 Metropolis 方案**：給出係數隨狀態變化時單點翻轉的 $\Delta\mathcal E$ 修正項，並證明在固定溫度下詳細平衡仍成立（因為目標分佈用的就是同一個依賴狀態的能量）。
5. **一個能量、三種推論**：同一個 $\mathcal E_\theta$ 在分類（固定 $s$、對 $y$ 取 softmax）、條件生成（固定 $y$、對 $s$ 取樣）、遮罩還原（對 $s,y$ 聯合搜尋 + 觀測保真項）之間切換，並在 MNIST 上把三者都跑了一遍。

## 技術方法

### 1. 從影像到自旋：凍結的二值自編碼器

影像 $x$ 先經過編碼器得到 logits $a_\phi(x)\in\mathbb R^n$，再以 straight-through estimator 量化：

$$
b_{\mathrm{STE}}=a_\phi(x)+\mathrm{sg}\!\left[b^\star-a_\phi(x)\right],\qquad b^\star=\mathbb 1[a_\phi(x)>0]\in\{0,1\}^n ,
$$

其中 $\mathrm{sg}[\cdot]$ 是停止梯度。自編碼器用三項損失訓練（$D_\psi$ 為解碼器、$\sigma$ 為 sigmoid）：

$$
\mathcal L_{\mathrm{AE}}=\underbrace{\mathrm{MSE}\big(D_\psi(b_{\mathrm{STE}}),x\big)}_{\text{重建}}+\;0.25\,\underbrace{\mathrm{MSE}\big(\sigma(a_\phi),b^\star\big)}_{\text{讓 logits 靠近 }0/1}+\;10^{-4}\underbrace{\mathrm{mean}(a_\phi^2)}_{\text{抑制 logit 爆走}} .
$$

訓練完就**凍結**。能量模型只在代碼空間工作，解碼器只是把代碼映回像素的固定函數；因此「生成的品質」有一半被解碼器的上限鎖死（這一點在後面的批判裡很關鍵）。MNIST 用 32 位元（$n=32$），貓圖用 16–512 位元；自旋定義為

$$
s=2b-\mathbf 1\in\{-1,+1\}^n .
$$

MNIST 另外把類別 $y$ 也編碼成自旋：$\ell(y)=2e_y-\mathbf 1\in\{-1,+1\}^{10}$，聯合狀態 $z=(s,\ell(y))$。這樣「類別」與「像素」在同一張圖上，聯合分佈 $p(s,y)$ 可以被同一個能量描述——這是後面「一個能量、三種推論」的結構性前提。條件 $c\in[0,1]$ 是腐敗強度，經由一個仿射映射變成 16 維向量再與 $z$ 串接。

### 2. 能量：係數依賴構型的 Ising

$$
\mathcal E_\theta(z;c)=-\sum_{i} h_{\theta,i}(z,c)\,z_i\;-\;\sum_{(i,j)\in\mathcal G,\,i<j} J_{\theta,ij}(z,c)\,z_i z_j .
\tag{1}
$$

$h_\theta$ 與 $J_\theta$ 由一個 U-Net 式的全連接 hypernetwork 產生：輸入 $d_0=[z\,;\,W_c c+b_c]$（$W_c c+b_c\in\mathbb R^{16}$），中間幾層以「跳接串接」的方式保留原始輸入的資訊，最後分成兩個頭——field head 輸出 $n$（MNIST 為 42）個場，coupling head 輸出圖 $\mathcal G$ 上每條邊一個耦合。貓圖版本不用稀疏圖，而是輸出整個矩陣 $A\in\mathbb R^{n\times n}$ 再做對稱化與去對角：

$$
J=\tfrac12\left(A+A^\top\right)-\mathrm{diag}(A),\qquad \mathcal E_\theta(z)=-\,h^\top z-\tfrac12\,z^\top J z .
$$

（$\mathrm{diag}(A)$ 是取 $A$ 的對角線元素；減掉它是為了讓 $z_i^2=1$ 的自交互不會偷偷變成常數偏移。）MNIST 的圖有兩種：Dense（32 個影像自旋上的 496 條邊，再加 32×10=320 條「影像—標籤」邊，共 816 條）與 Sparse8（每個自旋只連 8 個鄰居，128 條邊，加 320 條標籤邊共 448 條）。表 1 的「Latent edges」只計影像自旋之間的邊，所以是 496／128。

因為 $h,J$ 對 $z$ 的依賴是透過一個神經網路，對 $h$ 與 $J$ 的梯度非常簡單：

$$
\frac{\partial \mathcal E}{\partial h_i}=-z_i,\qquad \frac{\partial \mathcal E}{\partial J_{ij}}=-z_i z_j\ (i<j),
$$

所以「對能量做自動微分」與「對係數做自動微分」在計算圖上是同一件事，沒有額外的手推梯度。

### 3. 為什麼「依構型變化的耦合」等於高階交互

這是最容易被誤讀的地方，值得用一個例子講清楚。假設只有三個自旋，耦合頭被訓練成輸出 $J_{12}(z)=a\,z_3$（$a$ 為常數）、其他耦合為 0、場為 0。代入式 (1)：

$$
\mathcal E=-J_{12}(z)z_1z_2=-\big(a z_3\big)z_1z_2=-a\,z_1z_2z_3 .
$$

一個只被寫成「成對耦合」的模型，實際表達的是三體交互。推廣下去，$J_{ij}(z)$ 若是 $z$ 的多項式（或任何非線性函數），能量就包含任意階的有效交互。這與傳統 Ising／Hopfield 模型的差別是根本性的：後者的圖固定、能量對 $z$ 是二次型、配分函數可以用轉移矩陣或平均場近似；前者的圖雖然「形式上」還是 $n(n-1)/2$ 條邊，但每條邊的強度隨整個組態重寫，能量景觀不再是二次的，局部最小值可以任意多。

作者在結論裡把這件事說得很保守：「configuration-dependent coefficients allow effective interactions beyond the explicit pair graph」。這個保守是對的——高階表達力同時意味著**訓練更難、取樣更貴**：每一次單點翻轉都要重跑一次 hypernetwork 才能知道新的係數，而傳統 Ising 的一次翻轉只要 $O(n)$ 次加法（見第 8 節的成本帳）。

![Fig. 2：訓練時的兩個比較。(a) 對同一張影像代碼與其腐敗版本，能量模型應該給前者更低的能量——排序損失就是把這個「應該」寫成邏輯損失；腐敗核以機率 $\rho\sim\mathcal U[0,1/2]$ 逐位元翻轉，再以 5% 機率整段換成均勻隨機碼。(b) 在固定代碼上比較 10 個候選標籤，正確標籤的聯合能量應該最低；這一項等於在 $z=(s,\ell(y))$ 上做一個「能量版的分類器」。](../../../../asset/2026-12-06-HyperIsing/hyperising_fig2_training.png)

### 4. 訓練：排序損失是 NCE 的成對形式，不需要 MCMC 負樣本

對每一筆資料 $z_i^+$（MNIST 上是 $z_i^+=(s_i,\ell(y_i))$），用破壞核抽一個負樣本 $z_i^-$，然後要求正樣本的能量低於負樣本：

$$
\ell_{\mathrm{rank},i}=\log\!\left(1+\exp\!\left[\frac{\mathcal E_\theta(z_i^+;c)-\mathcal E_\theta(z_i^-;c)}{\tau}\right]\right).
\tag{3}
$$

令 $g_i=\big(\mathcal E^+-\mathcal E^-\big)/\tau$，則 $\partial \ell/\partial g=\sigma(g)$，於是

$$
\nabla_\theta\,\ell_{\mathrm{rank},i}=\frac{\sigma(g_i)}{\tau}\Big(\nabla_\theta\mathcal E_\theta(z_i^+)-\nabla_\theta\mathcal E_\theta(z_i^-)\Big),
$$

也就是「把正樣本的能量壓低、把負樣本的能量抬高」，權重由目前的能量差決定。這與 NCE（Gutmann & Hyvärinen）的邏輯損失同形，差別在於 NCE 的負樣本來自模型本身（需要取樣器），這裡的負樣本來自一個**與模型無關的核**。這一點是整篇論文的關鍵設計：它把「取樣」從訓練迴路裡拿掉，代價是負樣本永遠只落在資料附近（見下一節的可辨識性與其限制）。

破壞核的定義是（$d_H$ 為漢明距離）：

$$
q_\rho(t\mid s)=(1-u)\,\rho^{\,d_H(s,t)}(1-\rho)^{\,n-d_H(s,t)}\;+\;u\,2^{-n},\qquad \rho\sim\mathcal U[0,\tfrac12],\ u=0.05 .
$$

$u$ 那一項是「整段換成均勻隨機碼」，用來覆蓋遠離資料的區域；$\rho\le 1/2$ 保證核不會把正樣本翻得比負樣本更像「另一個資料點」。**關鍵性質是對稱**：$q_\rho(t\mid s)=q_\rho(s\mid t)$。

MNIST 的總損失再加上標籤項與平方能量罰項：

$$
\mathcal L=\frac1B\sum_i \ell_{\mathrm{rank},i}\;+\;\lambda_{\mathrm{CE}}\cdot\frac1B\sum_i \mathrm{CE}\!\left(\pi_\theta(\cdot\mid s_i),\,y_i\right)\;+\;\frac{\lambda_E}{2}\cdot\frac1B\sum_i\left(\mathcal E_\theta(z_i^+;c)^2+\mathcal E_\theta(z_i^-;c)^2\right),
\tag{5}
$$

$$
\pi_\theta(j\mid s_i)=\mathrm{softmax}_j\left(-\frac{\mathcal E_\theta(s_i,j;0)}{\tau}\right),\qquad j\in\{0,\dots,9\}.
\tag{4}
$$

超參數：$\tau=1$、$\lambda_{\mathrm{CE}}=1$、$\lambda_E=10^{-4}$、Adam 學習率 $10^{-4}$、5,000 步、batch 64、梯度裁剪 5。貓圖只用量到的排序損失（對整個 minibatch，包含未被翻轉的配對），$\tau=1$、學習率 $10^{-4}$、batch 128。平方罰項取代了 spectral normalization：它不保證能量有下界，但抑制了能量在訓練分佈附近的漂移（也順帶固定了規範自由度——能量只差一個常數時分佈不變，這個罰項把那個常數釘住）。

參數量：Dense compact 3,326,266、Sparse8 compact 3,231,690、Dense small 894,554、Sparse8 small 847,082（皆不含凍結的自編碼器與評估用的 CNN）；hypernetwork 寬度為 compact 的 256/128/64、small 的 128/64/32。

### 5. 可辨識性：對稱核把能量釘在 $-\tau\log p$

這一段是全文最有價值的數學，也是 EBT 這條線最缺的。考慮一對隨機變數 $(S,T)$：先抽 $S\sim p$，再抽 $T\sim q_c(\cdot\mid S)$。因為 $q_c$ 對稱，這對變數的聯合分佈是**對稱**的，於是「$S$ 是正樣本」的後驗機率是

$$
\Pr(S=s\mid \{s,t\})=\frac{p(s)\,q_c(t\mid s)}{p(s)\,q_c(t\mid s)+p(t)\,q_c(s\mid t)}=\frac{p(s)}{p(s)+p(t)}\quad(\text{用到 }q_c(t\mid s)=q_c(s\mid t)).
$$

排序損失（對稱的邏輯損失）在給定這對樣本時的期望是

$$
\mathbb E\big[\ell_{\mathrm{rank}}\mid s,t\big]=-\,\frac{p(s)}{p(s)+p(t)}\log\sigma\!\left(-\frac{\mathcal E(s)-\mathcal E(t)}{\tau}\right)-\frac{p(t)}{p(s)+p(t)}\log\sigma\!\left(\frac{\mathcal E(s)-\mathcal E(t)}{\tau}\right),
$$

這是二元交叉熵的標準形式，其最小值在預測機率等於標籤機率時取得：

$$
\sigma\!\left(-\frac{\mathcal E(s)-\mathcal E(t)}{\tau}\right)=\frac{p(s)}{p(s)+p(t)}\iff \mathcal E(s)-\mathcal E(t)=\tau\log\frac{p(s)}{p(t)} .
$$

對所有配對成立，就意味著

$$
\boxed{\;\mathcal E(s)=-\tau\log p(s)+C\;}
$$

在 $p(s)>0$ 的支撐上。有標籤時同理（$C$ 可以依賴 $(y,c)$）：

$$
\mathcal E(s,y;c)=-\tau\log p_y(s)+C(y,c)\quad\Longleftrightarrow\quad p(s,y\mid c)\propto\exp\!\left[-\frac{\mathcal E(s,y;c)}{T}\right]\ \text{取 }T=\tau .
$$

換句話說：**排序損失 + 對稱核 = 在人口極限下把能量訓練成負對數密度**，而且完全不需要 MCMC 負樣本、不需要配分函數。這與「用對比散度訓練玻爾茲曼機」是兩種不同的策略：後者用模型樣本估計正負相的差，前者用一個固定的對稱核把「相對密度」直接編碼進排序標籤。以資訊的語言說，對稱核讓配對的對數比只剩 $\log p(s)-\log p(t)$，核本身被約掉了。

作者也很誠實地標了三個前提：一是**人口極限**（無限資料、無限容量），有限網路只保證在訓練點附近；二是**無限制函數類**，否則能量只能逼近到某個函數類的投影；三是**正支撐**——若 $p(t)=0$，上式要求 $\mathcal E(t)=+\infty$，而神經網路給不出無窮大，只能給一個有限的高值。貓圖的實驗還暴露了第四個問題：$c$ 端點（$c=0$）在連續的 $\rho\sim\mathcal U[0,1/2]$ 下質量為零，模型在那裡的行為只能靠「對 $c$ 的正則性」外推；MNIST 因為有一個「以 0.25 機率令 $c=0$」的分支，才讓 $c=0$ 有正質量。

### 6. 取樣：Metropolis 的 $\Delta\mathcal E$ 修正與詳細平衡

目標分佈是

$$
p_T(z)\propto\exp\!\left[-\frac{\widetilde{\mathcal E}_\theta(z)}{T}\right],
$$

其中 $\widetilde{\mathcal E}$ 是「能量 + 可選的觀測保真項」（見下一小節）。單點翻轉（$z_k\to z'_k=-z_k$，其餘不變）的 Metropolis 接受率為

$$
a(z,z')=\min\!\left\{1,\;\exp\!\left[-\frac{\widetilde{\mathcal E}(z')-\widetilde{\mathcal E}(z)}{T}\right]\right\}.
\tag{7}
$$

麻煩在於：翻轉之後係數也變了（$h'=h+\delta h$、$J'=J+\delta J$），所以 $\Delta\mathcal E$ 不能只用舊係數算。作者給出（附錄 B.1）：

$$
\Delta\mathcal E=\;2z_k\Big(h_k+\sum_{j\ne k}J_{kj}z_j\Big)\;-\;\delta h^\top z'\;-\;\tfrac12\,z'^\top\delta J\,z' .
\tag{8}
$$

這個式子的推導值得走一遍，因為它把「固定耦合」與「變耦合」的差別擺在同一個括號裡。令 $z'$ 只在第 $k$ 位與 $z$ 不同，且 $h'=h+\delta h$、$J'=J+\delta J$，則

$$
\mathcal E(z')=-\sum_i h_i z'_i-\sum_{i<j}J_{ij}z'_iz'_j\;-\;\delta h^\top z'\;-\;\sum_{i<j}\delta J_{ij}z'_iz'_j .
$$

前兩項是「用**舊**係數評估**新**組態」。因為只有第 $k$ 位翻轉，$\sum_i h_iz'_i=\sum_i h_iz_i-2z_kh_k$；而所有含 $k$ 的邊（共 $n-1$ 條）都變號，所以 $\sum_{i<j}J_{ij}z'_iz'_j=\sum_{i<j}J_{ij}z_iz_j-2z_k\sum_{j\ne k}J_{kj}z_j$。把它們代回去，並用「$J$ 對稱、對角為零時 $\sum_{i<j}\delta J_{ij}z_iz_j=\tfrac12 z^\top\delta J z$」，就得到式 (8)。

**為什麼詳細平衡仍然成立？** 因為 Metropolis–Hastings 的接受率只需要目標分佈在**同一個**能量下定義、且提案核對稱；這裡兩者都成立：$z\to z'$ 與 $z'\to z$ 的提案機率相同（均為 $1/n$ 選一個座標），而目標分佈用的就是 $\exp[-\widetilde{\mathcal E}(z)/T]$，即使 $\widetilde{\mathcal E}$ 依賴 $z$ 也不影響。換句話說，**依賴狀態的能量不會破壞 MCMC 的正確性，只會讓每一步變貴**（要重算 hypernetwork）。一個完整 sweep 是隨機排列的 $n$ 次單點提案；依序掃描、固定座標掃描、隨機排列掃描的合成核都保持同一個不變分佈，所以降溫排程（MNIST 從 $T=2$ 降到 $T=1$，64 個 sweeps，每類 200 張）在每個溫度上都有一個精確的不變分佈，但「最終樣本是否接近 $T=1$ 的分佈」仍取決於混合時間——這是本文沒有量測的量。

### 7. 一個能量、三種推論

同一個 $\mathcal E_\theta$ 在三種推論問題上只是「哪些變數被固定」不同：

| 任務 | 固定 | 自由 | 推論規則 |
| --- | --- | --- | --- |
| 分類 | $s$ | $y$ | $p(y\mid s)=\mathrm{softmax}_y(-\mathcal E_\theta(s,y;0)/\tau)$ |
| 條件生成 | $y$ | $s$ | Metropolis 在 $\exp[-\mathcal E_\theta(s,y;0)/T]$ 上取樣 |
| 遮罩還原 | 觀測 $m\odot\tilde x$ | $s,y$ | 在 $\mathcal E_{\mathrm{inf}}$ 上聯合取樣 |

遮罩還原的能量是

$$
\mathcal E_{\mathrm{inf}}(b,y\mid \tilde x,m)=\mathcal E_\theta(2b-\mathbf 1,\,y;\,0)\;+\;\lambda\,\frac{\sum_i m_i\big[D_{\psi,i}(b)-\tilde x_i\big]^2}{\sum_i m_i},
\tag{9}
$$

其中 $m\in\{0,1\}^d$ 是觀測遮罩、$\tilde x$ 是觀測到的像素、$D_\psi$ 是凍結解碼器，$\lambda=1000$ 在驗證集上選出。實作上把它放進 $\exp[-(\mathcal E/\tau_{\mathrm{energy}}+\lambda f_m)/T]$，用 4 條鏈 × 64 sweeps（每張圖 8,192 次 bit-flip 提案）。標籤的條件分佈是

$$
p(y\mid b,\tilde x,m)=\mathrm{softmax}_y\left(-\frac{\mathcal E_\theta(2b-\mathbf 1,y;0)}{\tau_{\mathrm{energy}}\,T}\right),
$$

因為保真項與 $y$ 無關，在 softmax 裡被約掉——這是一個很漂亮的結構：**同一個能量同時是生成先驗與分類器**，而「還原」只是把兩者用一個 $\lambda$ 綁在一起。理論上 $\lambda$ 應該是觀測噪聲變異數的倒數（貝氏後驗的標準形式），這裡用驗證集選，等於承認噪聲模型沒有被建模。

### 8. 成本帳

這一段是我自己算的，論文沒有給 FLOPs。MNIST 的能量網路是 3.3M 參數，一次前向約 $2\times3.3\times10^6\approx6.6$ MFLOPs；而傳統固定耦合 Ising 的一次單點翻轉只需要 $n=42$ 次乘加。因此**每一次 Metropolis 提案**的計算量比「真正的 Ising 取樣」貴了約 $10^5$ 倍。還原一張圖要 8,192 次提案，約 $5.4\times10^{10}$ FLOPs——這在 GPU 上仍可接受（幾十毫秒到幾百毫秒），但與「能量模型可以在 CPU 上跑」的傳統印象完全相反。貓圖更糟：耦合頭輸出 $n^2$ 個原始耦合，$n=512$ 時 $n^2=262{,}144$，以寬度 256 的最後一層計算就是約 $6.7\times10^7$ 個權重（論文未報貓圖的參數量，此為按架構估算），而且每個維度都是不同的網路。作者自己在 3.2 節承認「每個維度上凍結的自編碼器、耦合輸出數、每 sweep 的提案數也一起變」，所以跨維度的比較是「完整配置」的比較，不是單一因素的消融。

## 實驗結果

### MNIST 分類與條件生成

![Fig. 3：(a) 10,000 張驗證影像上的分類準確率——HyperIsing 四種變體落在 91.08–91.34%，同代碼的 MLP 為 90.84%，線性探針只有 76.44%，而像素 CNN 在原圖上是 98.87%、在自編碼器重構上是 92.51%；(b) 每個要求的數字給 7 張生成樣本（未經視覺篩選）；(c) 用同一個固定 CNN 評估每種變體 2,000 張生成影像的條件準確率，compact 變體最高（約 96%），但代碼多樣性較差。](../../../../asset/2026-12-06-HyperIsing/hyperising_fig3_mnist_classification.png)

| 變體 | 影像自旋間的邊 | 可訓練參數 | 條件生成準確率（%） | 2,000 張中的唯一代碼 |
| --- | --- | --- | --- | --- |
| Dense compact | 496（+320 標籤邊） | 3,326,266 | $96.28\pm1.34$ | 1,257.0 ± 52.3 |
| Sparse8 compact | 128（+320） | 3,231,690 | $96.30\pm1.10$ | — |
| Dense small | 496（+320） | 894,554 | $94.27\pm0.57$ | — |
| Sparse8 small | 128（+320） | 847,082 | $92.23\pm0.83$ | 1,973.2 ± 9.5 |

分類與生成的結果要一起讀，因為它們指向相反的取捨。分類上，HyperIsing（91.08–91.34%）只比同代碼的 MLP（90.84%）好一點點，而遠低於在像素上工作的 CNN（98.87%）；但在重構後的影像上，同一個 CNN 也只有 92.51%——換句話說，32 位元代碼本身就丟掉了約 6 個百分點的資訊，能量模型在這之上只多拿了不到 1 點。這是一個很誠實的結果：**能量模型的價值不在「比 MLP 更會分類」，而在它同時是一個密度模型**。

生成上，compact 變體用約 96% 的條件準確率勝過 small 變體（94.27%、92.23%），但代碼多樣性明顯較差：2,000 張樣本裡只有 1,257 個不同的代碼，而 small 變體有 1,973 個（幾乎全不重複）。這其實是「能量景觀太尖」的徵兆——溫度固定、sweeps 固定時，compact 模型更容易塌進少數幾個深井。作者沒有報生成批次的多樣性指標（例如覆蓋率或熵），只用「唯一代碼數」與「到原圖／重構的平均距離」，這兩者對「模式塌縮」的敏感度不如 precision/recall。

### 遮罩還原

![Fig. 5(a)：50% 像素缺失下的還原。由上而下依序是原圖、觀測（白色為保留像素）、直接自編碼器重構、以及四種 HyperIsing 變體的還原結果，每張還原圖下方以綠色標出推斷出的標籤 $\hat y$。可以直接看到 HyperIsing 會把「缺失區域」填成一個與推斷類別一致的數字（例如第 1 欄的 0 與第 4 欄的 3），而直接重構只能靠觀測代碼硬解、筆畫斷裂。](../../../../asset/2026-12-06-HyperIsing/hyperising_fig5_restoration_grid.png)

![Fig. 5(b)(c)：(b) 聯合類別推斷準確率——Dense small 在 50% 缺失下仍有 93.2%，而只看觀測代碼的 MLP 掉到 69.0%；(c) 還原的重建 MSE——Sparse8 small 為 0.01700，直接自編碼器重構為 0.04839。注意 (c) 的比較對象是「同一個凍結解碼器」的單次前向，不是同一個搜尋預算。](../../../../asset/2026-12-06-HyperIsing/hyperising_fig5_restoration_charts.png)

| 指標（50% 缺失像素） | HyperIsing | 對照 |
| --- | --- | --- |
| 聯合標籤準確率 | $93.2\pm2.3$%（Dense small） | 觀測代碼上的 MLP：$69.0\pm1.2$% |
| 整張影像 MSE | $0.01700\pm0.00013$（Sparse8 small） | 直接自編碼器重構：$0.04839$ |

這兩行是全文最強的結果，也最容易被誤讀。標籤準確率的提升（69% → 93%）是真的：觀測代碼的 MLP 看不到缺失區域，而 HyperIsing 在代碼空間裡搜尋「哪個代碼與哪個標籤最能解釋觀測到的像素」，等於把先驗與似然一起用上。但 MSE 那一行需要一個對照：作者做了**匹配控制**——用同樣的凍結解碼器、同樣的觀測、同樣的 8,192 次 bit-flip 預算，但目標只最小化觀測像素的保真度（不含學到的能量先驗）。結果是：在全部五種條件下，這個「保真度優先」的搜尋得到**更低**的整張影像 MSE；在兩個遮罩比例下，缺失像素的 MSE 也更低，且配對 bootstrap 的 95% 信賴區間都在零以下（Fig. 6）。作者對此的解釋是「保真度目標只估計影像，聯合目標還要估計它的類別」——這個解釋合理，但也等於承認：**在解碼器已經固定的情況下，學到的能量先驗對重建誤差的貢獻是負的**，它的價值在標籤。

### 貓圖生成

![Fig. 7：六種代碼長度下的重構與樣本。(a) 兩張驗證影像與其重構——位元越少細節丟得越多，但 256 與 512 位元的重構反而出現色塊與雜訊（論文未討論此現象，我推測是凍結的自編碼器在這些維度上沒有學好）；(b) 每個維度上「對原圖 FLD 最低」的設定所產生的前三張樣本，按生成順序排列、未經視覺篩選。低維度時樣本明顯糊，256 位元最好，512 位元的樣本則出現明顯的色偏與高頻雜訊——這與 FLD 在 512 位元反轉變差是同一件事。](../../../../asset/2026-12-06-HyperIsing/hyperising_fig7_cat_samples.png)

![Fig. 9：貓圖生成器的六個指標。(a)(b) 對原圖與對自編碼器重構的 FLD（越低越好）——對原圖 pixel diffusion 全面最低（約 19–20），HyperIsing 只在 16–256 位元上勝過 uniform 與 latent diffusion；對重構 HyperIsing 全面最低（16 位元甚至到 −20.49，因為它就是在擬合重構分佈），而 pixel diffusion 在低維度上高達 179.49。(c)(d) 兩種參考集下的 recall——對原圖 HyperIsing 最高只有 0.205，pixel diffusion 是 0.322；對重構 16 位元有 0.854。(e)(f) ILMD 與 8 位元區塊 JS——在 256 位元以上，HyperIsing 與 uniform 幾乎重疊，說明這兩個指標在該處已無鑑別力。](../../../../asset/2026-12-06-HyperIsing/hyperising_fig9_cat_fld.png)

下表整理 Table S2–S4 中「每個指標各自在溫度—步數網格上挑出的最佳值」（$T$ 與 sweeps 是該點自己的設定，不是全域設定）：

| 參考 | 位元 | HyperIsing 最佳設定 | HyperIsing | Uniform | Latent diff. | Pixel diff. |
| --- | --- | --- | --- | --- | --- | --- |
| 原圖 FLD | 16 | $T=2$，512 sweeps | 51.38 | 55.48 | 55.85 | **20.28** |
| 原圖 FLD | 64 | $T=8$，2 sweeps | 40.68 | 50.43 | 50.56 | **19.41** |
| 原圖 FLD | 256 | $T=2$，2 sweeps | 44.05 | 62.69 | 56.64 | **19.53** |
| 原圖 FLD | 512 | $T=4$，8 sweeps | 58.27 | 76.81 | 74.54 | **20.26** |
| 重構 FLD | 16 | $T=2$，4 sweeps | **−20.49** | 118.87 | 117.13 | 179.49 |
| 重構 FLD | 128 | $T=32$，2 sweeps | **3.63** | 12.50 | 15.58 | 31.81 |
| 重構 FLD | 512 | $T=8$，2 sweeps | **4.49** | 13.86 | 12.89 | 17.11 |
| 原圖 recall | 256 | $T=8$，128 sweeps | 0.205 | 0.000 | 0.023 | **0.322** |
| 重構 recall | 16 | $T=4$，128 sweeps | **0.854** | 0.788 | 0.624 | 0.032 |
| ILMD | 512 | $T=16384$，256 sweeps | 0.0440 | 0.0448 | 0.0768 | 0.1088 |
| 8-bit JS | 512 | $T=16384$，256 sweeps | 0.0302 | 0.0305 | 0.0440 | 0.0469 |

三件事值得注意。

第一，**「對重構的 FLD 最低」幾乎是同義反覆**：HyperIsing 的訓練目標就是擬合自編碼器產生的代碼分佈，而 uniform 與 latent diffusion 擬合的是原圖，所以前者在重構參考上贏、後者在原圖參考上贏，這不是同一個任務的比較。真正有資訊的是「對原圖的 FLD」那一欄：HyperIsing 在 16–256 位元上勝過 uniform（例如 64 位元 40.68 vs 50.43）與 latent diffusion（50.56），但在 512 位元上反而變差（58.27，雖然仍勝過兩個基線的 76.81／74.54）。位元越多、理論上越能保真，FLD 卻非單調——作者自己說這是「非單調」，但沒有給解釋。我的推測是：位元越多，代碼空間越大，固定的 sweep 數與溫度不足以混合，於是樣本分佈偏向高密度的少數模態，特徵距離反而變差；這也與 512 位元時 ILMD／JS 的最佳溫度飆到 16384 一致——那幾乎就是「均勻取樣」，也就是能量在該操作點上幾乎沒有作用。

第二，**recall 很差**：對原圖，HyperIsing 的最佳 recall 只有 0.023–0.205，而 pixel diffusion 是 0.322；對重構，16 位元時 0.854 很漂亮，但那只是重現解碼器的輸出。換句話說，能量模型學到了「哪裡是貓」，但沒有學到「貓的多樣性」。

第三，**ILMD 與 blockwise JS 在 512 位元時幾乎等於 uniform**（0.0440 vs 0.0448、0.0302 vs 0.0305），作者在正文裡也說「latent discrepancies of HyperIsing and uniform sampling approach one another」。這兩個指標只匹配邊際與成對矩（ILMD）或 8 位元區塊的邊際（JS），本來就無法區分高階依賴；附錄 C.3 用 $s_3=s_1s_2$ 的例子說明了這點（成對矩完全匹配、分佈卻不同）。所以「ILMD 接近 uniform」不能被讀成「模型沒學到東西」，但也不能被讀成「模型學到了」——它只說明這個指標在這組資料上沒有鑑別力。

## 批判性限制

1. **規模太小，且兩個資料集都在「容易」的一端**。MNIST 是 28×28 的十類手寫數字，貓圖是 64×64 的同質資料；沒有 ImageNet、沒有文字條件、沒有多模態。能量模型的計算瓶頸在「每個提案都要重跑 hypernetwork」，這個成本在 $n=42$ 時可以接受，在 $n=4096$（256×256 的 16×16 patch）時就完全不可行——而論文沒有討論任何稀疏化、快取或 amortized 的提案策略。
2. **貓圖的結論被作者自己打了折**。原文：「Pixel diffusion yields the lowest original-reference FLD and the highest recall to originals.」也就是說，在「生成得像真貓」這件事上，能量模型輸給一個普通的像素擴散基線；它贏的兩欄（對重構的 FLD、對重構的 recall）是訓練目標的同義反覆。
3. **最佳點是在被報告的網格上挑的**。每個點各自用該指標、該參考、該維度選出 $T$ 與 sweeps，然後用同一份資料報告；沒有獨立的驗證集選擇、沒有 seed 變異（貓圖），跨維度的比較又同時改變了三個因素（自編碼器、耦合輸出數、提案數）。這使得「HyperIsing 比 uniform 好」這句話的統計強度很弱。
4. **匹配控制打敗了它**。在同樣的解碼器、同樣的觀測、同樣的提案預算下，只最小化觀測保真度的搜尋在全部五種條件上得到更低的整張影像 MSE，缺失像素的 MSE 也更低（配對 bootstrap 信賴區間在零以下）。這是論文自己報的結果，也是最重要的負面證據：**學到的先驗沒有改善重建，改善的是標籤**。作者用「兩個目標不同」解釋，但沒有做「先驗 + 保真度」與「純保真度」的消融去分離兩者。
5. **可辨識性的前提在實務上不成立**。人口極限、無限制函數類、正支撐——三者都是實務上會破的。特別是「零密度狀態需要無限能量」這一條：對 512 位元的貓圖，幾乎所有隨機代碼都是零密度，網路只能給有限的高值，於是排序損失的梯度在遠離資料處會被壓扁（sigmoid 飽和），這可能就是 512 位元時必須把溫度開到 16384 的原因之一。
6. **程式碼不可得**。HamilGen 倉庫回傳 404，無法核對 hypernetwork 的殘差接法、Sparse8 的圖結構（是環狀還是隨機正則圖？）、貓圖解碼器是否與 MNIST 共用、以及「5 個 runs」的隨機性來源。這些細節對復現至關重要。
7. **沒有與同規模的能量模型對照**。TEM 在 256×256 上報 FID 3.82，但它是在連續 latent 上、用大規模 Transformer 與 PRA 取樣；本文沒有和任何能量模型（包括 EBT 的判別用法、EqM 系列）在同一個設定下比較，因此「HyperIsing 的參數化是否比『固定耦合 + 更大的網路』更好」這個核心問題沒有被回答。

## 個人評價與可驗證的延伸想法

我的評價是：**這是一篇「機制正確、證據不足」的論文**。它做對了三件事，而這三件事恰好是 EBT 這條線長期缺的：(a) 給能量一個有物理意義、可解釋的參數化；(b) 用一個對稱核把「排序」變成「密度估計」，繞開 MCMC 負樣本；(c) 證明依賴狀態的能量與 Metropolis 可以共存。但它沒有做對第四件事——把這個機制放到一個「規模足以說服人」的設定上。MNIST 的 91% 分類與 96% 條件生成、貓圖的 40.68 FLD，都只能證明「它會跑」，不能證明「它比現有方法好」。

如果用一句話定位它在研究地圖上的位置：**它是「離散版 EBT」的第一塊磚**——EBT 在連續空間用能量做候選排序，HyperIsing 在離散空間用能量做密度與取樣，而兩者之間的橋樑是可辨識性定理（能量 = 負對數密度）。這個橋樑的實務價值在於：一旦能量有密度語意，你就可以拿它做 **verifier**（對多個候選打分，屬於「免微調」而非「免訓練」）、做 **guidance**（在取樣時把條件寫成能量項，就像式 (9) 的保真項）、做 **composition**（多個能量的乘積就是多個約束的聯集，這是 diffusion 的 classifier guidance 與 product of experts 的共同結構）。

以下幾條是我認為值得做、而且可以被證偽的延伸：

**第一，把 hypernetwork 換成 Transformer 的注意力，檢驗「耦合矩陣就是注意力圖」。** 目前 $J_\theta(z)$ 由一個 U-Net 式 MLP 產生；如果把它換成 $J_{ij}=\tfrac12(q_i^\top k_j+k_i^\top q_j)$（對稱化），能量就變成 $-\tfrac12\sum_{ij}J_{ij}z_iz_j$，而這個二次型在 $z\in\{\pm1\}^n$ 上就是一個 Hopfield 網路的能量。可檢驗的預測是：對稱化會讓 $\delta J$ 的修正項變大、Metropolis 接受率下降，因此取樣品質（FLD）應該比非對稱版差；若實測相反，就說明「耦合必須對稱」這個物理直覺在生成任務上不成立。反過來，如果 $J$ 與注意力圖的相關性很高，那麼 EBT 的「能量」與 VAR 的「注意力」就可以共用同一套計算——這會是一個很省事的統一。

**第二，用「對稱破壞核 + 排序」取代 TEM 的 PRA 負樣本。** TEM 的訓練靠一個 persistent replay buffer 與短期 Langevin，成本高且對取樣器敏感；HyperIsing 的排序損失只需要一個對稱核。在連續 latent 上，對稱核的自然類比是「加高斯噪聲再對稱化」（$q(t\mid s)=\mathcal N(t;s,\sigma^2)$ 本身對稱），而這正好就是 diffusion 的前向過程。於是可以問一個很尖銳的問題：**如果把 TEM 的對比散度換成「加噪 + 排序」，FID 會掉多少？** 我預測會掉，因為加噪核在低噪聲端提供的「相對密度」資訊很少（$t$ 與 $s$ 太近，$\log p(s)-\log p(t)$ 幾乎為零），但在高噪聲端又會把不同模態混在一起；這個預測可以直接用一個 $\sigma$ 掃描來驗證。

**第三，VAR 的逐尺度能量。** VAR 的生成是「由粗到細」的尺度序列；HyperIsing 的 $J(z)$ 恰好可以條件在「已經生成的粗尺度」上，於是每一個尺度都有自己的能量與自己的 Metropolis 步數。可檢驗的設計是「energy-gated VAR」：在每個尺度先用 VAR 的頭部給出候選，再用能量做幾步 Metropolis 修正（步數由該尺度的能量方差決定），量測 NFE、FID 與組合成功率。若能量只在後段尺度有增益，就說明「高頻細節不需要能量、低頻結構需要」，這對 VAR 的排程設計有直接意義。

**第四，把耦合矩陣當成 training-free 的注意力調變先驗。** Sparse8 的結果（448 條邊、92% 條件生成準確率）暗示「稀疏的耦合圖就夠了」。如果在一個已訓練的 VAR／DiT 上，用 HyperIsing 學到的 $|J_{ij}|$ 當成注意力遮罩的先驗（只保留 top-$k$ 的邊），能否在掉不到 1 點 FID 的情況下省下 20–30% 的注意力計算？這是 training-free 的（不改權重），但需要先訓練一個能量模型——所以它其實是「免微調」而非「免訓練」，這個區分在寫作時要說清楚。

**第五，用能量做 zero-shot 的候選重排。** 給定一個 VAR 或 DiT 的多個候選（不同 seed、不同引導尺度），用 HyperIsing 的能量（或它的分類頭）打分並重排，量測 GenEval 的組合指標與人類偏好。這裡的關鍵是能量必須在**與生成器相同的代碼空間**上訓練；如果生成器的代碼空間與 HyperIsing 的不同（例如 VAR 的多尺度殘差碼），就需要一個對齊步驟，這本身是一個可研究的問題。

**第六，把「溫度」當成 zero-shot 的取樣旋鈕來研究。** 本文最有意思的現象是：512 位元時 ILMD／JS 的最佳溫度是 16384，而原圖 FLD 的最佳溫度是 4——同一個模型、同一個代碼長度，不同的指標要求差別 12 個數量級的溫度。這說明「溫度」不是一個超參數，而是「你要匹配哪個分佈」的宣告。如果把溫度掃描當成一個診斷工具（而非調參），就可以量測「能量在哪些溫度區間才有作用」，這對所有能量式生成器都有用。

最後一個想法是關於**評估**的。這篇論文讓我最不舒服的地方不是分數低，而是它的指標選擇：對重構的 FLD、唯一代碼數、ILMD、blockwise JS——這些都對「模式塌縮」與「高階依賴」不敏感。如果要做一個真正有說服力的能量模型論文，應該報：precision/recall 對原圖（不是重構）、覆蓋率、以及「在固定 NFE 下與擴散模型的等成本比較」。這也是我對這條線的期待：**先把評估做對，再談規模**。

## References

[1]: https://arxiv.org/abs/2611.37755 "Generative Energy-Based Modeling of Binary Data with Hypernetworks"
[2]: https://arxiv.org/html/2611.37755v1 "HyperIsing: full text (HTML), arXiv:2611.37755v1"
[3]: https://github.com/NicoCabrera3225/HamilGen "HamilGen (claimed code repository; returned HTTP 404 on 2026-12-06)"
[4]: https://arxiv.org/abs/2302.07253 "Energy Transformer"
[5]: https://arxiv.org/abs/2610.31889 "Scaling Transformer Energy-based Models For High Quality Image Synthesis (TEM)"
[6]: https://arxiv.org/abs/1903.08689 "Implicit Generation and Generalization in Energy-Based Models"
[7]: https://arxiv.org/abs/2012.01316 "Improved Contrastive Divergence Training of Energy Based Models"
[8]: https://arxiv.org/abs/2507.02092 "Energy-Based Transformers are Scalable Learners and Thinkers"
[9]: https://arxiv.org/abs/2304.04820 "Binary Latent Diffusion"
[10]: https://arxiv.org/abs/2404.02905 "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"
[11]: https://doi.org/10.1109/TPAMI.1984.4767596 "Stochastic Relaxation, Gibbs Distributions, and the Bayesian Restoration of Images"
[12]: https://doi.org/10.1016/S0364-0213(85)80012-4 "A Learning Algorithm for Boltzmann Machines"
[13]: https://www.jmlr.org/papers/v11/gutmann10a.html "Noise-Contrastive Estimation of Unnormalized Statistical Models, with Applications to Natural Image Statistics"
[14]: https://arxiv.org/abs/1904.06991 "Improved Precision and Recall Metric for Assessing Generative Models"
[15]: http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf "A Tutorial on Energy-Based Learning"
