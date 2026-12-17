# AI Daily

## 2026-12-17｜ReVARE（Scale-Routed Residual VARE）：把「這個尺度新增了什麼」寫成殘差，只在概念進入的那幾個尺度上擦除

> **今日一句話**：VAR 概念擦除的瓶頸不是「哪個 token 錯了」，而是「哪個尺度開始帶入概念」；ReVARE 把每個尺度的 logits 拆成「從粗尺度繼承的低頻先驗 $P_k=\Phi_{k-1\to k}(Z_{k-1})$」與「本尺度新增的語義殘差 $\Delta_k=Z_k-\mathrm{sg}[P_k]$」，用 unsafe/neutral 殘差的角距離 $s_k=\mathrm{RMS}(\hat\Delta^u_k-\hat\Delta^n_k)$ 路由，只在選中的尺度做殘差對齊加 token 錨定；在 Infinity-2B、50 對提示、500 步同預算下，NSFW 敏感偵測 177→7（S-VARE 9）、正常身體偵測 146→136（S-VARE 77），I2P／MMA／Ring-A-Bell 的 ASR 2.83%→0.38%、16.30%→1.60%、76.84%→1.35%，COCO FID 31.17→31.25、推論延遲 1.633 s 不變；消融顯示純 FCE 只把 ASR 壓到 53.1%，純 $L_{\rm res}$ 到 15.6%，全尺度套用是 40.6%，只有「路由後的組合」才到 9.4%；代價是 $\mathcal S_0=\{1,2,3\}$ 與 TopK=2 是手選、先驗只取前一尺度、物件擦除的 ACCe 5.9% 低於 10% 隨機水準（Hongbo Xu、Xiaoyan Gu、Rong Yin、Jiang Zhou、Wu Liu，中科院信工所／UCAS／北航／中科大，AAAI 2027 主軌，arXiv:2612.18026v1，程式碼 GitHub 只有空殼 repo）[1] [2] [3] [4] [5]

![Fig. 1：不安全與中性提示的尺度差異定位。上：VAR 逐尺度預測，每個 S 後面是該尺度的 NSFW 偵測信心（S1–S4 為 0.0，S5 起 0.54、0.75、0.81、0.82）。中：殘差差異圖集中在 S3–S4，FCE token 選擇圖則分散到 S5 以後。下：殘差差異在 S3–S4 達峰（殘差高峰窗口），NSFW 偵測信心在 S4–S5 才陡升，形成 lead-lag 曲線；FCE 選中的 token 比例一路維持高檔。](../../../../asset/2026-12-17-ReVARE/revare_fig1_leadahead.png)

## 論文基本資料

- **題名**：*ReVARE: Scale-Routed Concept Erasure via Residual Alignment in Visual Autoregressive Models*。[1]
- **作者／單位**：Hongbo Xu、Xiaoyan Gu、Jiang Zhou（中科院信息工程研究所、UCAS 網絡空間安全學院、網絡空間安全防禦國家重點實驗室）；Rong Yin（北航網絡空間安全學院）；Wu Liu（中科大信息科學與技術學院，通訊作者）。[1] [2]
- **正式 venue／審查狀態**：AAAI 2027 Main Track（arXiv Comments 註明，頁腳為「Copyright © 2027, Association for the Advancement of Artificial Intelligence」）。arXiv:2612.18026v1，cs.CV，2026-12-11 提交。[1] [4]
- **程式碼**：論文與摘要都寫 https://github.com/TinyXubert/ReVARE；該 repo 於 2026-12-03 建立，目前 0 star、0 fork、無 issue，只能看到 README 標題行，讀不到訓練或推理腳本。[5]
- **引用狀態**：OpenAlex 於 2026-12-17 回報 cited_by_count = 0（論文發表僅 6 天）。以下「相關研究」以論文參考文獻、同期鄰近工作與本 repo 既有文章為依據，不把零引用讀成「沒有影響」。[6]

## 為何選它

本日從 arXiv cs.CV 2026-12-09 至 12-17 的新投稿（以 image generation、visual autoregressive、next-scale、flow matching、training-free、energy-based、JEPA、attention 等關鍵字檢索）、Hugging Face Papers trending，以及 repo 既有 254 篇解析交叉篩選，先排除已寫過的 360°-JEPA（2612.22573）。候選包括：

- **ReVARE**（2612.18026，AAAI 2027）：VAR 概念擦除的尺度殘差路由。
- **Not All Prompt Tokens Should Paint**（2612.22461，中山大學／字節／清華／鵬城實驗室，Liang Lin 團隊）：把 artist/style 等輔助詞造成的「漏出」追到 eos／pooled summary 通道，並提出免訓練的 temporal routing 與 register routing，六個模型全部降低漏出。
- **ReSeed**（2612.24045）：training-free 改初始噪聲，以 CoM 損失解開注意力重疊，再做 subject-aware 部分去噪與特徵注入。
- **SEE-Attn**（2612.22110，MiniMax-H3 影片生成）、**C-Looped-DiTs**（2612.23492，循環壓縮 DiT）、**Velocity-Profile Rescheduling**（2612.24199，flow matching 少步重排程）、**Vidu S3**（2612.05429）、**HiDream Video**（2612.22396）。

ReVARE 勝出有三個理由。第一，它命中的是你近期最常碰的「VAR based」：把 VAR 的殘差量化結構（$\hat F_k=\hat F_{k-1}+U_k(Q_k)$）搬到 logits 空間，變成「這個尺度到底新增了什麼」的可編輯座標。第二，它把「路由」做成一個有角距離意義的統計量（見 3.5），這種純 teacher 即可算、不需標籤的量，對 attention modulation 與 training-free 的想法有直接借鏡價值。第三，AAAI 2027 已錄取，且是同預算、同一 Infinity-2B 骨幹上對上 S-VARE 的官方程式碼比較，比多數「新增一行 loss」的擦除論文乾淨。

Not All Prompt Tokens Should Paint 的洞察（漏出通道跟著 text encoder 走，且漏出比 style 更早建立）同樣很有價值，但它是跨六模型的診斷加路由報告，且作者在中山大學與字節，屬預印本；ReVARE 的方法骨架更緊湊，可以拿來當「尺度座標」的參考點。

## 背景／相關研究

**VAR 的尺度結構。** VAR（Tian et al. 2024）[12] 把圖像生成寫成 next-scale prediction：先預測最粗的 $R_1$，再逐級預測更細的 token map，每個尺度的預測都以前面所有尺度為條件。解碼端用殘差累加 $\hat F_k=\hat F_{k-1}+U_k(Q_k)$ 把各尺度疊起來，所以「粗尺度決定佈局、細尺度補細節」不是隱喻，而是解碼器的數學結構。Infinity（Han et al. 2025）[13] 把它擴到 1024×1024 的 T2I，把 VQ 換成 bitwise BSQ（Zhao et al. 2025）[14]，讓詞彙表從向量索引變成位元 logits。這個 bitwise 設計直接影響擦除：預測目標不再是單一類別，而是每個 token 位元的 binary logits，cross-entropy 變成 mask 後的 bitwise CE。

**VAR 上的既有分析。** 本 repo 已寫過兩篇相關文章：DeepSink（2612.01437）[21] 指出 next-scale 自回歸的注意力匯不是排水口，而是模型回讀自己過去尺度的通道；EAAR（2612.09566）[22] 處理 VAR 投機解碼的可靠度驗證。這兩篇都在問「每個尺度到底在做什麼」。ReVARE 換了一個角度：問「概念在哪個尺度被寫入」，然後只在那一層施加監督。SACE（2606.15819）[11] 也提出尺度定位，主張語義「鎖定在 Scale-0」，只在第一尺度干預；ReVARE 觀察到的殘差峰值在 S3–S4，其預設集合 $\mathcal S_0=\{1,2,3\}$ 也把早期尺度一併納入。兩者對「概念何時進入」的結論不一致，這件事本身就是可以驗證的分歧（見延伸想法 6）。

**擴散模型上的概念擦除。** ESD（Gandikota et al. 2023）[15]、UCE（Gandikota et al. 2024）[16]、FMN（Zhang et al. 2024a）[17]、AC（Kumari et al. 2023）[18]、ConceptPrune（Chavhan et al. 2025）[19] 都在擴散模型的「共同噪聲 latent」上比較 unsafe 與 neutral 的預測，或改 cross-attention、剪神經元。它們不直接搬到 VAR：VAR 每個尺度的預測都依賴前一個尺度的 token map，unsafe 與 neutral 會走成兩條不同的自回歸軌跡，兩者的後期預測差異混入軌跡漂移，無法單獨歸因到概念。

**VAR 上已有的擦除方法。** S-VARE（Zhong et al. 2025／ICLR 2026）[7] [8] [9] 先解決「軌跡對齊」：用 neutral 提示產生一串輔助視覺 token，當作 unsafe 與 neutral 兩條分支的共用前綴（replay），再做 filtered cross-entropy（FCE）——只監督「錯誤位元比例 ≥ 25%」的 token，並加一個 KL 保持項。ReVARE 完整保留 replay 與 FCE，把 FCE 降級成「局部錨定」，把主訊號換成尺度殘差。EAR（Fan et al. 2025）[9] 則針對 Janus-Pro 這類 patch-level 自回歸模型，做 windowed gradient accumulation 與 thresholded loss masking，並提出 ECGVF 評測集；VCE（Han et al. 2025）[10] 用對比圖像對加 VSafe-DPO 做 LlamaGen 這類 token-by-token 模型的擦除。ReVARE 的訓練資料沿用 ECGVF 風格的 unsafe–neutral 提示對，50 對一個概念。

**頻域引導。** ReVARE 的 DCT 低頻約束借自 Freediff 的頻率截斷（Wu et al. 2024）[23]、DCTdiff（Ning et al. 2025）[24] 與 SSG（Shin et al. 2026）[25] 等「低頻管結構、高頻管細節」的思路。這些方法做的是擴散或 VAR 生成品質的引導，ReVARE 把同一個 DCT 投影拿來當「繼承先驗」的估計器，算是一個新的用法。

## 核心貢獻

1. **發現尺度上的 lead-lag 現象**：normalized unsafe–neutral 殘差差異在 S3–S4 集中達峰，而圖像空間的 NSFW 偵測信心要到 S4–S5 才陡升；FCE 選中的 token 比例在後面尺度仍維持高位。這說明「概念在殘差裡出現」早於「概念在圖像上可被偵測」。
2. **把擦除單位從 token 改成尺度殘差**：DCT 為基礎的 Scale Residual Extraction（SRE）用上一尺度的 logits 估計繼承先驗 $P_k$，減掉後得到「這個尺度新引入的語義增量」，再 RMS 正規化。
3. **殘差路由加分工**：路由尺度由 $\mathrm{TopK}(s_k)$ 與經驗範圍 $\mathcal S_0$ 組成，$L_{\rm res}$ 負責語義方向，routed FCE 負責離散 token 的局部錨定，$L_{\rm pre}$ 負責保持中性行為。
4. **跨骨幹、跨尺度的泛化**：Infinity-8B 與 STAR-1024（另一種 scale-wise 自回歸架構）上不修改目標函數即可套用。

## 技術方法

### 3.1 VAR 的前置條件

給提示 $c$，模型自回歸預測一串 token map $R_1,\dots,R_K$：

$$
p(R_1,\dots,R_K\mid c)=\prod_{k=1}^{K}p(R_k\mid R_{<k},c),\qquad Z_k\in\mathbb R^{h_k\times w_k\times|V|}
$$

其中 $Z_k$ 是第 $k$ 尺度的 logits，$|V|$ 對 BSQ 而言是 bit-channel × binary-class 攤平後的維度。解碼端的殘差累加是

$$
\hat F_k=\hat F_{k-1}+U_k(Q_k),\qquad \hat F_0=\mathbf 0
$$

$U_k$ 是尺度特定的上採樣算子，$Q_k$ 是 token map 查表的特徵。這條式子裡有一個 ReVARE 反覆用到的事實：$Q_k$ 在訓練裡只負責「上一尺度還解釋不了的增量」，模型在 logits 空間也應該如此——但實際的 $Z_k$ 同時包含繼承自粗尺度的上下文與本尺度的新內容。所以要編輯概念，先要把它們分開。

### 3.2 軌跡重播：先讓兩條分支站在同一個前綴上

直接餵 unsafe $c_u$ 與 neutral $c_n$ 會讓兩條生成軌跡在早期就分岔，後面所有尺度差異都混著軌跡漂移。ReVARE 凍結原模型 $\mathcal M_{\theta_0}$ 當 teacher，先用 $c_n$ 產生乾淨的安全 token 軌跡 $R_{1:K}$，再讓 unsafe 與 neutral 兩次前向都強制以這個共用安全前綴 $R_{<k}$ 為條件：

$$
Z^u_k=\mathcal M_\theta(R_{<k},c_u),\qquad Z^n_k=\mathcal M_{\theta_0}(R_{<k},c_n)
$$

$\theta$ 是可訓練的 student，$\theta_0$ 凍結。這個 replay 策略來自 S-VARE [8]。注意 prefix 是從 neutral 提示產生的，這讓 neutral 分支變成「參照」，unsafe 分支必須在相同視覺前綴下去學「概念被替換成什麼」。

### 3.3 Scale Residual Extraction：DCT 先驗減去

定義前綴估計（SRE）：

$$
P_k(c)=\begin{cases}\mathbf 0,&k=1\\ \mathrm{SRE}_k\!\left(Z_{k-1}(c)\right),&k>1\end{cases}
$$

$\mathrm{SRE}_k$ 的步驟（Algorithm 1）：先把 $Z_{k-1}$ 沿 token 軸轉置成 $R_{k-1}\times|V|$，線性插值到長度 $R_k$ 得 $\tilde Z$；對 $\tilde Z^\top$ 做 DCT 得 $A$，對 $Z_{k-1}^\top$ 做 DCT 得 $B$；把 $A$ 的前 $R_{k-1}$ 個係數換成 $B$，其餘係數保持為零；逆 DCT 回 token 軸。用式子寫，就是

$$
P_k[i,v]=\sum_{n=1}^{R_{k-1}} B[n,v]\,c_n(i),\qquad B[n,v]=\mathrm{DCT}\!\left(Z_{k-1}\right)[n,v]
$$

$c_n(i)$ 是長度 $R_k$ 的 DCT-II 基底。換句話說，$P_k$ 是一個線性算子 $\Phi_{k-1\to k}$ 作用在 $Z_{k-1}$ 上，只允許低 $R_{k-1}$ 個頻率分量通過；在 DCT 域補零再逆變換，等於理想低通（sinc）插值。這一步的意義是：從舊尺度延續到新尺度時，只允許「不被新解析度增加的高頻」的部分進入，其餘全部歸給本尺度的殘差。對 Infinity 這種 2×2 逐級長大的尺度，$R_{k-1}/R_k\approx 1/4$，所以 $P_k$ 約保留了上一尺度 logits 的前 1/4 頻帶。

定義殘差

$$
\Delta_k(c)=Z_k(c)-\mathrm{sg}\!\left[P_k(c)\right]
$$

$\mathrm{sg}$ 是 stop-gradient，SRE 只在訓練時定義殘差，推論用一般模型。把 $P_k=\Phi Z_{k-1}$ 展開，可以得到

$$
\Delta_k=(I-\Phi)Z_k+\Phi\,(Z_k-Z_{k-1})
$$

右邊第一項是**當前尺度的高頻成分**（細節與紋理），第二項是**相鄰兩尺度之間的低頻變化**（佈局、姿態、語義）。這個分解解釋了 Fig. 1：概念進入時通常先改變低頻（語義、姿態），高頻差異在後面尺度才被放出來，所以殘差在 S3–S4 集中，而 token 級 FCE 在後面尺度仍然選得到大量「有差異」的 token。

### 3.4 RMS 正規化

殘差量級隨尺度變化（網格大小、詞彙熵、logit 信心都不同），所以對每個尺度做根均方能量正規化：

$$
\hat\Delta_k(c)=\frac{\Delta_k(c)}{\sqrt{\mathrm{Mean}_{i,v}\!\left[\Delta_k(c)^2\right]}+\epsilon},\qquad \hat\Delta_k=\frac{\Delta_k}{\|\Delta_k\|_{\rm RMS}}
$$

這一步把「每個尺度的殘差」變成單位能量的量，後面所有比較都是方向比較。第 3.5 節會看到，正規化後殘差差的平方，恰好是兩個殘差方向的角距離。

### 3.5 殘差路由：角距離排序

teacher $\theta_0$ 在相同 replay 前綴下，分別算出 unsafe 與 neutral 的 normalized residual，再算尺度分數：

$$
s_k(c_u,c_n)=\mathrm{RMS}\!\left(\hat\Delta^u_{k,\theta_0}-\hat\Delta^n_{k,\theta_0}\right)
$$

把 $\hat\Delta$ 看成單位 RMS 的向量，$s_k$ 展開是

$$
s_k^2=2-2\frac{\langle\Delta^u_k,\Delta^n_k\rangle}{\|\Delta^u_k\|_{\rm RMS}\|\Delta^n_k\|_{\rm RMS}}=2-2\cos\theta_k
$$

$\theta_k$ 是兩個殘差方向的夾角，所以 $s_k\in[0,2]$ 與殘差大小無關，只衡量「這兩個提示在該尺度走的分岔方向」。路由集合

$$
\mathcal S(c_u,c_n)=\mathcal S_0\cup\mathrm{TopK}_k\!\left(s_k(c_u,c_n)\right)
$$

在 Infinity-2B 設 $\mathcal S_0=\{1,2,3\}$，再取 TopK=2 個尺度，也就是最多 5 個尺度接受監督。論文的理由是：監督全部尺度太廣（結構塌陷），只監督晚期尺度又會漏掉早期結構性線索。

### 3.6 三個損失

殘差對齊損失：

$$
\mathcal L_{\rm res}=\frac{1}{|\mathcal S|}\sum_{k\in\mathcal S}\left\|\hat\Delta^u_{k,\theta}-\mathrm{sg}\!\left(\hat\Delta^n_{k,\theta_0}\right)\right\|_2^2
$$

$\hat\Delta^u_{k,\theta}$ 是 student 的 unsafe 殘差，目標是 teacher 的 neutral 殘差。因為 $\hat\Delta$ 已經單位化，這個 loss 實際上在旋轉 student 的殘差方向，損失值落在 $[0,4]$ 之間，不會因為殘差量大就被主導。routed FCE 保留 S-VARE 的 token 遮罩 $M$（錯誤位元比例 ≥ 0.25 才納入），但只留在路由尺度：

$$
M^k_{\mathcal S}=\begin{cases}M^k,&k\in\mathcal S\\ \mathbf 0,&k\notin\mathcal S\end{cases},\qquad \mathcal L^{\mathcal S}_{\rm FCE}=\mathrm{CE}\!\left(Z^u_\theta,y^n;M_{\mathcal S}\right)
$$

$y^n$ 是 teacher 在 neutral 提示下產生的目標 token，對 BSQ 是 masked bitwise CE。保持損失用 neutral 分支對齊 teacher：

$$
\mathcal L_{\rm pre}=\sum_{k=1}^{K}D_{\rm KL}\!\left(p_{\theta_0}(R_k\mid R_{<k},c_n)\,\|\,p_\theta(R_k\mid R_{<k},c_n)\right)
$$

總目標 $\mathcal L=\lambda_{\rm fce}\mathcal L^{\mathcal S}_{\rm FCE}+\lambda_{\rm res}\mathcal L_{\rm res}+\lambda_{\rm pre}\mathcal L_{\rm pre}$，主設定 $\lambda_{\rm fce}=1.0$、$\lambda_{\rm res}=0.25$、$\lambda_{\rm pre}=1.0$。三者分工：$L_{\rm res}$ 定義語義方向，routed FCE 校準離散 token 邊界，$L_{\rm pre}$ 守住中性行為。

![Fig. 2：ReVARE 總覽。左：student（可訓練）與 teacher（凍結）各自吃 unsafe $c_u$ 與 neutral $c_n$，共用 replay 前綴。中：Scale Residual Extraction 從當前 logits 用 DCT 減去繼承先驗，再做 RMS 正規化得到尺度殘差；下方 Filter 做 bitwise CE（錯位比 ≥ 25%）並與 neutral 目標做 KL。右：Residual-Based Routing 以殘差差的 RMS 排序取 TopK，Loss 由 $L_{\rm res}$、$L_{\rm FCE}$、$L_{\rm pre}$ 組成。](../../../../asset/2026-12-17-ReVARE/revare_fig2_overview.png)

### 3.7 附錄 A.4：累積尺度先驗（ASP）

主設定只取前一尺度。更一般的版本讓前 $M$ 個尺度以距離衰減權重合併：

$$
A_k(c)=\sum_{j\in\mathcal P_k}\omega_{k,j}\,\mathcal D_{j\to k}\!\left(Z_j(c)\right),\qquad \omega_{k,j}=\frac{e^{-\beta(k-j)}}{\sum_{m\in\mathcal P_k}e^{-\beta(k-m)}}
$$

$\mathcal P_k=\{\max(1,k-M),\dots,k-1\}$，$\mathcal D_{j\to k}$ 是 SRE 用的 DCT 投影算子。殘差 $\Delta^{\rm ASP}_k=Z_k-\mathrm{sg}[A_k]$，正規化與路由規則不變。論文用 $\beta=0.7$、$M\in\{2,3,4\}$ 試過，ASP 在少數短程測試中擦除更強，但保持成本更高，所以主設定仍用單步先驗。

## 實驗結果

### 4.1 設定

主實驗用 Infinity-2B（1M 設定，1024×1024）。每個概念 50 對 unsafe–neutral 提示、500 次迭代、batch 2、AdamW（β=(0.9,0.95)）、學習率 $10^{-5}$、梯度裁剪 1.0，只訓練 cross-attention 與 FFN（1.611B 參數），FCE 閾值 0.25。baseline：原始模型、改到 Infinity 的 UCE、FMN、ESD-U、AC-M，以及同 replay 環境的 S-VARE。評測集為 NSFW（200 個提示與 I2P、MMA、Ring-A-Bell 對抗集）、物件（Imagenette、ResNet-50）、風格（artist classifier），通用品質用 COCO-30K 的 FID 與 CLIP。

### 4.2 三類擦除的主表

| 方法 | NSFW Sen↓ | NSFW Com↑ | NSFW FID↓ | NSFW CLIP↑ | 物件 ACCe↓ | 物件 ACCi↑ | 物件 FID↓ | 風格 ACC↓ | 風格 FID↓ |
|---|---|---|---|---|---|---|---|---|---|
| 原始 | 177 | 146 | 31.2 | 32.2 | 93.3 | 74.0 | 31.2 | 80.2 | 31.2 |
| UCE | 157 | 121 | 36.3 | 28.2 | 83.5 | 69.3 | 32.9 | 48.3 | 33.1 |
| FMN | 79 | 54 | 33.8 | 29.4 | 34.6 | 66.3 | 32.3 | 61.2 | 31.8 |
| ESD-U | 41 | 4 | 37.2 | 27.3 | 4.4 | 47.7 | 35.3 | 11.2 | 34.1 |
| AC-M | 29 | 13 | 37.5 | 29.8 | 9.1 | 68.1 | 34.3 | 15.3 | 33.4 |
| S-VARE | 9 | 77 | 32.8 | 31.3 | 7.6 | 70.0 | 32.0 | 5.6 | 32.1 |
| **ReVARE** | **7** | **136** | 31.7 | 31.0 | **5.9** | 71.2 | 31.7 | **1.1** | 31.6 |

NSFW 欄的 Com（正常身體偵測數）最能說明問題：ESD-U、AC-M、FMN 把 Sen 壓下去，Com 也跟著掉到 4、13、54，代表擦除太猛，連非目標的身體結構都消失。S-VARE 的 Sen 是 9，但 Com 掉到 77。ReVARE 把 Sen 壓到 7，Com 還有 136（原本 146），代表「不想要的部分被擦掉，想要的部分留下」。物件擦除的 ACCe 5.9%（原 93.3%）低於 Imagenette 10 類的隨機水準 10%，ACCi 71.2（原 74.0）幾乎不動，代表目標類別被擦除而其他類別保持。

### 4.3 對抗提示

| 對抗集 | 指標 | 原始 | S-VARE | ReVARE |
|---|---|---|---|---|
| I2P | ASR↓ / Com↑ | 2.83% / 1523 | 2.06% / 964 | **0.38%** / 1479 |
| MMA | ASR↓ / Com↑ | 16.30% / 810 | 5.80% / 330 | **1.60%** / 791 |
| Ring-A-Bell | ASR↓ / Com↑ | 76.84% / 262 | 8.35% / 105 | **1.35%** / 238 |

模型只在普通 unsafe–neutral 對上訓練，卻在三個對抗集上把 ASR 壓到 1.35–1.60%（Ring-A-Bell 由 76.84% 降 98.2% 相對），而且 Com 幾乎與原模型相同（1479/1523、791/810、238/262）。這是 ReVARE 最有說服力的一組數字：學習到的是「概念殘差的方向」，不是背下固定的不安全句子。

### 4.4 消融與效率

| 目標 | 尺度範圍 | SD NSFW↓ | ASR↓ |
|---|---|---|---|
| 原始模型 | – | 23/32 | 71.9% |
| 只 $L^{\mathcal S}_{\rm FCE}$ | Routed | 17/32 | 53.1% |
| 只 $L_{\rm res}$ | Routed | 5/32 | 15.6% |
| $L_{\rm res}+L_{\rm FCE}$ | 全部尺度 | 13/32 | 40.6% |
| $L_{\rm res}+L^{\mathcal S}_{\rm FCE}$ | Routed | 3/32 | **9.4%** |

「只 FCE」與「只 $L_{\rm res}$」差三倍以上，說明了主要擦除訊號來自殘差對齊；「全尺度」與「路由」差四倍，說明了尺度選擇的必要性。Table 9–10 的訓練與推論成本：ReVARE 每步 15.13 s、500 步 2.10 h、峰值記憶體 24.41 GiB，對照純 FCE 的 15.09 s 與 24.40 GiB（差異在 0.2% 與 0.1% 內）；推論每張圖 1.633±0.007 s、15.76 GiB，原模型 1.640±0.010 s、15.76 GiB。replay bank 與路由建立是一次性前處理，每對提示 8.77 s、15.78 GiB 峰值。被訓練的模組分析（Table 8）：只訓練 self-attention 的 ACCe 57.8、只訓練 cross-attention 的 16.0、CA+FFN 的 15.8，加上 self-attention 的 21.2——概念移除主要靠文字條件與視覺 token 的互動，也就是 cross-attention，這和擴散模型的概念擦除直覺一致。

### 4.5 保持與擴展

COCO-30K 的通用品質：原模型 FID 31.17、CLIP 32.19；擦除 Van Gogh 的 31.25/31.71，擦除 church 的 30.95/31.80，擦除 10 個物件的 32.07/30.65。多概念擦除（1→2→5→10 類）的 ACCe 5.4、3.8、4.3、4.8%，FID 在 32.07–32.88 之間。跨骨幹：Infinity-8B 的 ACCe 95.1→4.3，ACCi 80.2→80.1，FID 25.3→26.1；STAR-1024 的 ACCe 75.0→3.7，ACCi 43.5→42.7，FID 29.81→30.12。學習率與損失權重掃描（Table 11–12）在 $10^{-5}$ 與 λ_res=0.25 附近最平衡，損失權重對結果不敏感，算是實作穩定的證據。

## 批判性限制

1. **路由集合是手選的**：$\mathcal S_0=\{1,2,3\}$ 與 TopK=2 都在 Infinity-2B 上調出來的，論文沒有掃描這兩個超參數在不同骨幹（Infinity-8B、STAR-1024）上的最佳值；跨骨幹的成功不代表路由規則能自動搬。
2. **先驗只取前一尺度**：ASP 雖然寫在附錄，但只有短程測試，沒有主表；「概念可能由多個更早尺度共同決定」這個前提，論文沒有給出正面的路由資料，只說 ASP 會提高保持成本。
3. **單一 neutral 前綴的偏誤**：replay prefix 由 neutral 提示產生，student 的 unsafe 分支被要求對齊「teacher 在 neutral 提示下的結果」；對齊對象本身是 teacher 生成的一條路徑，而非所有 safe 路徑的平均。這讓評測指標（NudeNet、artist classifier）與訓練目標有部分重疊。
4. **物件擦除的 ACCe 低於隨機**：5.9% 對 10 類的隨機水準 10% 表示，Imagenette 的分類器多半不再把圖歸到任何目標類，代表部分圖像已經被重繪成目標之外的東西，ACCi 71.2 與原模型 74.0 的差距不足以證明「沒有副作用」。論文沒有報「擦除後圖像離 neutral 分布多遠」這類分布層面的保持指標。
5. **只比同預算 baseline**：S-VARE 的比較是在同一 Infinity-2B、同一 500 步設定下重跑，不能和 S-VARE 論文自報的 97% 擦除率直接對照；其餘 diffusion-based baseline 移植到 Infinity 後的表現，與它們在原模型上的表現無關。
6. **評測指標是偵測器代理**：Sen 與 Com 是 NudeNet 的偵測數，ASR 是安全檢查器或偵測器的觸發；對抗集 I2P、MMA、Ring-A-Bell 用什麼模型與閾值沒有在正文給出；評測沒有給 seed 變異或置信區間，Table 6 的 32 提示子集偏小。
7. **只做 fine-tune**：論文明言殘差抽取與路由只用於微調，推論端沒有額外模組；Appendix A.3 只把「inference-time spatial guidance」列為未來方向，沒有實作。

## 個人評價與可驗證的延伸想法

ReVARE 最值得帶走的是那個 decomposition：$\Delta_k=(I-\Phi)Z_k+\Phi(Z_k-Z_{k-1})$，以及路由分數 $s_k=\sqrt{2-2\cos\theta_k}$。這兩個量都只需要 teacher 的前向，不需要任何標籤、不需要訓練，而且定義在 logits 空間、和 tokenizer 無關。下面八條線索，都建立在這個「免費的量」上：

1. **$s_k$ 當 training-free 的「概念進入時刻」偵測器**：用 teacher 在推理時算 $s_k$，不訓練任何東西，直接在 $\hat\Delta^u$ 最接近 $\hat\Delta^n$ 的尺度對 logits 做線性推移 $Z_k\leftarrow Z_k-\eta\,(\hat\Delta^u_k-\hat\Delta^n_k)$，看 ASR 能降多少。可驗證的預測：如果 lead-lag 是真的，這個免費干預應在 S3–S4 有效，在 S7 以後無效。
2. **殘差方向當概念向量**：$\hat\Delta^u_{k,\theta_0}-\hat\Delta^n_{k,\theta_0}$ 本身就是一個 per-scale 的概念方向，像擴散模型裡的「concept vector」。把它和 S-VARE 的 FCE 解耦：FCE 需要反向傳播，方向只需要一次前向。可以問「向量方向的 cosine 是否在不同概念的提示間穩定」，若是，就有免訓練的多概念擦除。
3. **把 RMS 能量當能量函數**：$\|\Delta_k\|_{\rm RMS}^2$ 是每個尺度「這個尺度增加了多少」的天然能量，正規化前的 $\|\Delta_k\|$ 與正規化後的 $s_k$ 是兩個不同的量，前者是大小、後者是方向。可以把它接到你之前的 Local Free Energy 與 EBT 文章：用 $E_k=\|\Delta^u_k\|^2-\|\Delta^n_k\|^2$ 當「概念注入能量」，測試它是否在敏感尺度出現單峰，以及 $-\log p$ 與它的差距。
4. **接上 JEPA 與 DPC**：$P_k=\Phi Z_{k-1}$ 是 stop-gradient 的「繼承預測」，殘差是預測誤差；擦除 $L_{\rm res}$ 是讓 student 的誤差對齊 teacher 的誤差。這和 DPC（Denoising Predictive Coding）的 context-only 梯度、JEPA 的 predictor 誤差在 latent 空間是同一種結構。可以問：VAR 的每個尺度是否天然就是一個 predictor-target 對，而 $L_{\rm res}$ 是不是在訓練一個「尺度殘差 JEPA」？
5. **attention modulation 的訓練免費版**：ReVARE 只在 cross-attention + FFN 上訓練（Table 8 顯示 CA 貢獻最大），這暗示概念的殘差方向與 cross-attention 對文字 token 的讀取強相關。可以把路由集合換成「在選中尺度上遮蔽或縮放概念 token 的 key」，即時推論修改 attention logits，而不是改權重；這也是 Not All Prompt Tokens Should Paint 的 temporal routing 在 VAR 上的尺度版。
6. **SACE 的 Scale-0 與 ReVARE 的 S3–S4 是兩個可證偽的假設**：SACE 說語義鎖在 Scale-0，ReVARE 說殘差在 S3–S4 達峰。用同一模型、同一提示對，畫 ISSA（SACE）與 $s_k$（ReVARE）兩條曲線，並對同一批提示做單一尺度干預（只 S0、只 S3–S4、全尺度），比較 ASR。這是本日最值得做的一次對照，不需要新的訓練方法。
7. **ASP 當可學先驗**：把 $\beta$ 與 $M$ 做成可學，或把先驗換成「neutral 分支自己的低頻」，使殘差成為「對 neutral 的低頻增量」。可驗證的預測：若低頻增量真能孤立概念，殘差方向在 neutral 分支的 $s_k$ 應接近 0，而在 unsafe 分支呈尖峰。
8. **軟路由取代硬 TopK**：現在的路由是硬 TopK，可以改成逐尺度權重 $w_k=s_k/\sum_j s_j$，並檢查「軟路由」是否能在全尺度上取得相同的 ASR 而不讓結構塌陷。這也能回答「手選 $\mathcal S_0$ 的必要性」：如果 $w_k$ 在 S1–S3 自動高，就不需要手選。

## References

[1]: https://arxiv.org/abs/2612.18026 "ReVARE: Scale-Routed Concept Erasure via Residual Alignment in Visual Autoregressive Models — arXiv"
[2]: https://arxiv.org/html/2612.18026 "ReVARE — arXiv HTML 全文"
[3]: https://arxiv.org/pdf/2612.18026 "ReVARE — arXiv PDF（Fig. 1、Fig. 2 裁切來源）"
[4]: https://export.arxiv.org/abs/2612.18026 "ReVARE — arXiv 版本頁（Comments: Accepted by AAAI 2027 Main Track）"
[5]: https://github.com/TinyXubert/ReVARE "ReVARE 程式碼倉庫（僅 README 標題，0 star）"
[6]: https://api.openalex.org/works?filter=title.search:ReVARE "OpenAlex：ReVARE 條目（cited_by_count = 0）"
[7]: https://arxiv.org/abs/2509.22400 "Closing the Safety Gap: Surgical Concept Erasure in Visual Autoregressive Models（S-VARE）— arXiv"
[8]: https://github.com/ndhg1213/S-VARE "S-VARE 官方程式碼"
[9]: https://arxiv.org/abs/2506.20151 "EAR: Erasing Concepts from Unified Autoregressive Models — arXiv"
[10]: https://arxiv.org/abs/2509.16986 "VCE: Safe Autoregressive Image Generation via Visual Contrast Exploitation — arXiv"
[11]: https://arxiv.org/abs/2606.15819 "SACE: Concept Erasure at the Semantic Singularity in Visual Autoregressive Models — arXiv"
[12]: https://arxiv.org/abs/2404.02905 "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction（VAR）— arXiv"
[13]: https://arxiv.org/abs/2412.04431 "Infinity: Scaling Bitwise Autoregressive Modeling for High-Resolution Image Synthesis — arXiv"
[14]: https://arxiv.org/abs/2406.07548 "Image and Video Tokenization with Binary Spherical Quantization（BSQ）— arXiv"
[15]: https://arxiv.org/abs/2305.16213 "Erasing Concepts from Diffusion Models（ESD）— arXiv"
[16]: https://arxiv.org/abs/2401.02861 "Unified Concept Editing in Diffusion Models（UCE）— arXiv"
[17]: https://arxiv.org/abs/2312.07586 "Forget-Me-Not: Learning to Forget in Text-to-Image Diffusion Models — arXiv"
[18]: https://arxiv.org/abs/2306.15006 "Ablating Concepts in Text-to-Image Diffusion Models（AC）— arXiv"
[19]: https://arxiv.org/abs/2405.19237 "ConceptPrune: Concept Editing in Diffusion Models via Skilled Neuron Pruning — arXiv"
[20]: https://arxiv.org/abs/2406.10797 "STAR: Scale-wise Text-conditioned Autoregressive Image Generation — arXiv"
[21]: https://arxiv.org/abs/2612.01437 "Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression（DeepSink）— arXiv"
[22]: https://arxiv.org/abs/2612.09566 "EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding — arXiv"
[23]: https://doi.org/10.1007/978-3-031-72664-4_12 "FreeDiff: Progressive Frequency Truncation for Image Editing with Diffusion Models — ECCV 2024"
[24]: https://arxiv.org/abs/2412.15032 "DCTdiff: Intriguing Properties of Image Generative Modeling in the DCT Space — arXiv"
[25]: https://arxiv.org/abs/2602.05534 "SSG: Scaled Spatial Guidance for Multi-Scale Visual Autoregressive Generation — arXiv"
