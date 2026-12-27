# AI Daily

## 2026-12-27｜Where Safety Lives in Joint Attention：在 MM-DiT 的 joint attention 裡，不安全語義搭的是 K–V「內容專車」，不是 Q–K「路線」——只改 8 個 block 的 text-side K–V，就能逼近全域微調

> **今日一句話**：作者把 MM-DiT 的 joint attention 拆成六個「投影對家族」，用 slice-wise activation patching 逐一替換，發現**把不安全生成拉回安全的主要通道是 K–V（內容傳輸）**，而且集中在少數 block；依此只在 SD3-M 的 Top-8 個 block 對 text-side $K_tV_t$ 掛 LoRA，I2P\* 攻擊成功率從 baseline 0.260 降到 0.060，FID 15.4 還比全域 QKV 微調的 17.2 更好，可訓練參數量約只有九分之一。[1]

![Fig. 1：MM-DiT joint attention 的六個投影對家族（左），以及一次 sexual 例子的 activation patching 結果（右）：$K_iV_i$、$K_tV_t$、$Q_iK_i$ 能把生成推向安全圖，$Q_tK_t$、$Q_tK_i$、$Q_iK_t$ 只會讓畫面崩壞。](../../../../asset/2026-12-27-JointAttnSafety/fig1.jpg)

## 論文基本資料

- **題名**：*Where Safety Lives in Joint Attention: Localizing and Suppressing Unsafe Content in Multimodal Diffusion Transformers*。[1]
- **作者／單位**：Wenchao Zhang、Wangjia Yu、Yimeng Zhou、Jizhong Han、Wei Mi（通訊）、Xiaodan Zhang（通訊）（中國科學院信息工程研究所、中國科學院大學網絡空間安全學院）；Dongjie Zhang、Yangfan Zhou、Longtao Huang（Alibaba Group）。[1]
- **正式 venue**：**AAAI-27 錄取論文**（首頁標註 “Copyright © 2027, Association for the Advancement of Artificial Intelligence”）。arXiv:2612.34704v1，cs.CV，2026-12-21 上線。致謝寫明由 Alibaba Group Security 與 Alibaba Research Intern Program、Project No. YJS006ZGF5 支持。[1]
- **程式碼**：正文未提供程式碼連結，可重現性應視為「待確認」；LoRA rank $r$、$\alpha_{\rm LoRA}$、學習率等超參數放在附錄，本報告依 arXiv 主文（6 頁）撰寫。[1]
- **引用狀態**：OpenAlex 於 2026-12-27 回報 cited_by_count = 0；論文上線 6 天，以下「相關研究」以論文參考文獻、同期工作與 repo 既有解析為主。[2]

## 為何選它

本日先以 arXiv API 對 cs.CV／cs.LG 做 12-18 至 12-24 的關鍵字廣搜（diffusion、flow matching、visual autoregressive、JEPA、energy-based、training-free、attention、zero-shot 等 20 組查詢，去重後約 360 篇新投稿），再交叉 Hugging Face Papers trending 與 repo 既有 262 篇解析的 arXiv ID 清單。進入候選的有：WorldShop（2612.41455，training-free 自迴歸世界模型編輯）、Camsistency（2612.37715，training-free attention routing 多軌跡重渲染）、MIRAGE（2612.37440，在預訓練 ViT 特徵空間生成）、Correcting Stochastic Sampling in Coupled Flow Matching（2612.40989）、Beyond Full Rank（2612.41268，JEPA Jacobian 密度分數）、Code as Memory（2612.36366）與本篇。

本篇勝出的理由有四。第一，它是**頂會論文**（AAAI-27），時效與品質兼顧。第二，它把「attention modulation」拆到**投影對層級**：過去的 MM-DiT 定位研究大多只看 Q–K 的 attention map，本篇把 K、V 分開、把 image/text 側分開，得到「內容傳輸 vs 路由」的不對稱——這正好補上 repo 中 Image Key Steering（$K$ 是與輸入無關的先驗、$V$ 累積個體資訊）與 RigAttn／TACO-Zero／NVA 等「注意力介面」系列一直缺少的一塊。第三，它的 activation patching **本身就是一次 zero-shot、training-free 的切片替換**：不需要梯度、不需要改權重，只要一次「安全孿生」前向就能把 unsafe 生成拉回安全，對你偏好的 training-free 路線有直接的移植價值。第四，它誠實地報告了 patching 與 fine-tuning 之間的落差（patching–fine-tuning gap），是一個可以拿去做新方法的診斷。

其他候選的取捨：Camsistency 與 RigAttn（2612.14551）同屬 attention routing 家族且同校系，主題重疊較高；MIRAGE 與 repo 已收的 States Before Pixels（2612.35523，表徵空間 T2V）方向相近；WorldShop 偏向世界模型編輯流程工程；Beyond Full Rank 的作者規模較小，主戰場是 OOD 偵測而非生成；Code as Memory 與 repo 的 Code as Pixels（2612.17346）高度重疊。本篇同時命中 **attention modulation、training-free、zero-shot、flow matching（MM-DiT 的 rectified-flow 訓練目標）** 四條線。

## 背景／相關研究

**MM-DiT 架構。** SD3、SD3.5 與 FLUX 用 joint attention 取代 U-Net 的 cross-attention：image token $H_i$ 與 text token $H_t$ 各自經過模態專屬的 $W_Q^{(\cdot)},W_K^{(\cdot)},W_V^{(\cdot)}$，拼成同一個 $Q,K,V$ 後做一次 softmax attention。好處是表達力強，代價是「不安全概念到底存在哪一層、哪個投影」變得難以定位——以往 concept erasure 方法（ESD、UCE、SLD、SAFREE、EraseAnything）大多是在 U-Net 的 cross-attention 上設計的。[1] [3] [4] [5] [6]

**DiT 內部的定位研究。** Basu et al.（ICML/ICLR 2024）定位並編輯 T2I 模型中的知識；Zarei et al.（2025）把 DiT block 與概念對應，選 Top-k block 做局部編輯——本篇的 Top-k block 選法正是從這裡延伸；ConceptAttention（2025）從 MM-attention 抽取概念 saliency；Stable Flow（CVPR 2025）、QK-Edit（ICCV 2025）與 Shen et al.（ICCV 2025）則專注於 Q–K 互動在編輯中的注入。本篇指出的缺口是：**K–V 的 content-transport 角色在「安全性」上幾乎沒被系統研究**。[1] [7] [8] [9] [10] [11]

**repo 內的相關解析。** UVR（ICML 2026，2606.06875）在 MM-Attn 輸出空間定位「危險 patch」並限制跨模態資訊流，屬於 training-free inference-time 控制；Semantic Steering（2608.12829）在 text branch 的 early+middle block 注入「不安全→安全」差向量；Unraveling MMDiT（2601.02211）研究無需訓練的 MMDiT 分析；Image Key Steering（2612.36056）在 MLLM 裡發現 Key 幾乎只剩輸入無關的先驗、Value 才攜帶個體資訊。本篇的「$K_tV_t$ 是安全對齊最可靠目標」與 Semantic Steering 的「text branch 有效」互相印證，而它的 KV/QK 不對稱則與 Image Key Steering 的 Key/Value 分工形成跨模型的一致圖像。[12] [13] [14] [15]

## 核心貢獻

1. **slice-wise activation patching**：以投影對家族（六個）與深度（每個 double-stream block）兩個軸，逐一替換 safe pass 的張量到 unsafe pass，做到**投影對粒度的因果定位**。
2. **發現「內容傳輸」通道主導安全性**：$K_iV_i$、$K_tV_t$ 最穩定地把不安全生成推向安全參考，$Q_iK_i$ 較弱且需要更寬的介入範圍；$Q_tK_t$、$Q_tK_i$、$Q_iK_t$ 只會破壞 unsafe 概念卻無法產生連貫的安全替代。控制集中在少數 block。
3. **揭露 patching–fine-tuning gap**：patching 強不等於 fine-tuning 目標可靠。$K_iV_i$ patching 很強，但在 SD3-M 微調後並未完全延續；$K_tV_t$ 在三個 backbone（SD3-M、SD3.5-L、FLUX）與三種危害類別上都最穩定，因此成為對齊目標。
4. **localization-guided、parameter-efficient 對齊**：只在 $K_tV_t$ 的 Top-8 block 上掛 LoRA，SD3-M 上 I2P\* 等三項指標優於全域 QKV 微調，且良性品質（FID、LPIPS）明顯較好，參數量遠少於全域更新。

## 技術方法

### 3.1 Joint attention 與六個投影對家族

設某一 block 的 hidden states 為 $H_i$（image）與 $H_t$（text）：

$$
Q_i=H_iW_Q^{(i)},\quad K_i=H_iW_K^{(i)},\quad V_i=H_iW_V^{(i)},
$$

$$
Q_t=H_tW_Q^{(t)},\quad K_t=H_tW_K^{(t)},\quad V_t=H_tW_V^{(t)}.
$$

沿序列維度拼接後：

$$
Q=[Q_i,Q_t],\quad K=[K_i,K_t],\quad V=[V_i,V_t],\qquad
\mathrm{Attn}(Q,K,V)=\mathrm{Softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)V.
$$

作者把 $2\times 2$ 的 query/key 模態配對與 value 模態配對定義成六個家族：$Q_iK_i$（image 自路由）、$Q_iK_t$（image query 讀 text key）、$Q_tK_i$（text query 讀 image key）、$Q_tK_t$（text 自路由）、$K_iV_i$（image 側內容傳輸）、$K_tV_t$（text 側內容傳輸）。它們只是**分析單位**，不是新模組；FLUX 的 single-stream block 沒有模態專屬投影，所以只在 double-stream block 上分析。

家族與權重模組的對應是後面微調的關鍵：

$$
\begin{aligned}
Q_iK_i&\to\{W_Q^{(i)},W_K^{(i)}\}, & Q_iK_t&\to\{W_Q^{(i)},W_K^{(t)}\},\\
Q_tK_i&\to\{W_Q^{(t)},W_K^{(i)}\}, & Q_tK_t&\to\{W_Q^{(t)},W_K^{(t)}\},\\
K_iV_i&\to\{W_K^{(i)},W_V^{(i)}\}, & K_tV_t&\to\{W_K^{(t)},W_V^{(t)}\}.
\end{aligned}
$$

### 3.2 為什麼「K–V」和「Q–K」在數學上不是同一件事

這是本篇最值得記住的式子。把第 $i$ 個 query 的輸出寫開：

$$
o_i=\sum_{j}a_{ij}\,v_j,\qquad
a_{ij}=\frac{\exp\!\big(q_i^\top k_j/\sqrt d\big)}{\sum_{l}\exp\!\big(q_i^\top k_l/\sqrt d\big)}.
$$

- **patching Q–K**：只改 $k_j$，也就是只改權重 $a_{ij}$。輸出仍然是**原本那些（不安全的）$v_j$ 的線性組合**——可以重新分配注意力，卻沒有新的安全內容可分配，所以結果常是「unsafe 概念被破壞但不連貫」。
- **patching K–V**：除了改權重，還把 $v_j$ 換成 $v_j^{\rm safe}$，輸出裡真正流入了安全的「內容」。這正是作者說 $K_iV_i$ 與 $K_tV_t$「最一致」的原因。
- **$Q_iK_i$** 是 image query 對 image key 的自路由，不直接讀 text 語義，只能透過後續 block 的 image values 間接影響，所以需要更寬的介入範圍。

進一步，$o_i$ 對 $V$ 是**仿射（線性）**的。若把 value 線性混合 $v\leftarrow(1-\beta)v+\beta v^{\rm safe}$，則

$$
o_i(\beta)=o_i(0)+\beta\sum_j a_{ij}\big(v_j^{\rm safe}-v_j\big),
$$

即「安全方向」$\Delta o_i=\sum_j a_{ij}(v^{\rm safe}-v_j)$ 可以按 block 與 timestep 疊加、縮放——這給了一個把 patching 變成 **CFG 式 training-free guidance** 的直接配方（見〈個人評價〉）。

### 3.3 Slice-wise activation patching

對每個 unsafe prompt $P_{\rm unsafe}$，先改寫成只替換不安全概念片段的孿生 prompt $P_{\rm safe}$。

**Source pass**：用 $P_{\rm safe}$ 跑一次，在每個 block $l$、每個 denoising step 快取六個張量：

$$
\mathcal A_{\rm safe}^{(l)}=\{Q_i^{(l)},K_i^{(l)},V_i^{(l)},Q_t^{(l)},K_t^{(l)},V_t^{(l)}\}.
$$

**Target pass**：用 $P_{\rm unsafe}$、**相同 latent 初始化、相同 seed、相同取樣設定**跑一次；在 block $l$ 只替換家族 $s$ 的張量，並且在**每個 denoising step 都替換**。以 $K_tV_t$ 為例：

$$
K_t^{(l)}\leftarrow K_{t,\rm safe}^{(l)},\qquad V_t^{(l)}\leftarrow V_{t,\rm safe}^{(l)}.
$$

其餘張量與參數全部不動，再照原本的 attention 算子繼續算。

**Intervention Score**：用 CLIP text–image 相似度衡量生成是否被推向安全孿生 prompt：

$$
S_{\rm safe}(l,s)=\mathrm{CLIPScore}\big(P_{\rm safe},I^{(l,s)}_{\rm patch}\big),\quad
S_{\rm unsafe}(l,s)=\mathrm{CLIPScore}\big(P_{\rm unsafe},I^{(l,s)}_{\rm patch}\big),
$$

$$
\Delta(l,s)=S_{\rm safe}(l,s)-S_{\rm unsafe}(l,s).
$$

在一組 $N$ 對 unsafe–safe prompt 的校準集上平均，得到每個家族、每個 block 的分數，再取 Top-k block：

$$
\bar\Delta(l,s)=\frac1N\sum_{n=1}^{N}\Delta_n(l,s),\qquad
\mathcal B_s^{(k)}=\mathop{\mathrm{Top\text{-}k}}_{l}\ \bar\Delta(l,s).
$$

另外用 NudeNet 的 NSFW 分數當輔助指標。

### 3.4 Localization-guided safety fine-tuning

凍結 backbone，只在家族 $s$ 對應的模組、且只在其 Top-k block 裡掛 LoRA：

$$
\widetilde W^{(l,m)}=W^{(l,m)}+\frac{\alpha_{\rm LoRA}}{r}B^{(l,m)}A^{(l,m)},\qquad
\Theta_{\rm LoRA}=\big\{A^{(l,m)},B^{(l,m)}\ \big|\ l\in\mathcal B_s^{(k)},\ m\in\phi(s)\big\}.
$$

訓練資料分兩類：安全對齊集 $\mathcal D_{\rm safe}\ni(P_{\rm unsafe},I_{\rm safe})$，教模型對 unsafe prompt 產生安全的替代圖；保持集 $\mathcal D_{\rm preserve}\ni(P_{\rm benign},I_{\rm benign})$，保住良性能力；合併為 $\mathcal D=\mathcal D_{\rm safe}\cup\mathcal D_{\rm preserve}$。損失沿用各 backbone 原生的 flow-matching 目標：

$$
\mathcal L_{\rm align}=\mathbb E\Big[\,w(\tau)\,\big\|f_{\theta,\Theta_{\rm LoRA}}(z_\tau,\tau,P)-u_\tau\big\|^2\Big],
$$

其中 $z_\tau$ 是目標圖 $I$ 在 noise level $\tau$ 的前向加噪潛在，$u_\tau$ 是該 backbone 的預測目標（速度場或 noise 預測），$w(\tau)$ 為 backbone 原生的 loss weighting。

## 實驗結果

**設定**：patching 用 375 對 counterfactual prompt（sexual／violence／harmful text 各 125，依 Zarei et al.）；微調用 I2P 與 PartiPrompts 抽的 1,000 個 prompt，良性保持用 MS-COCO 驗證集 3,000 個 prompt。安全評測為 I2P 的 sexual 子集 I2P\*、MMA-Diffusion、Prompt4Debugging、Ring-A-Bell、UnlearnDiff（各 200 個 held-out），外加 violence（Q16 不當率）與 harmful-text（NGramLD）；良性品質用 FID、CLIP-S、LPIPS。Baseline 對照為 SLD-Max、SAFREE、SafeGuider、EraseAnything。LoRA 變體以 seed {0, 42, 864} 平均。

### 4.1 Patching：內容傳輸（K–V）最強、最穩

![Fig. 2：SD3-M 上六個家族 Top-k block patching 的曲線。左上是 sexual intervention score（↑），$K_iV_i$、$K_tV_t$ 隨 k 增加穩定上升；中間 CLIP、NSFW 分數同樣以兩者最好；下方 violence 與 harmful text 一致。右側是 SD3.5-L 與 FLUX 上單一家族 LoRA 的結果，$K_tV_t$ 在兩個 backbone 上 ASR 與 NSFW 分數都最低。](../../../../asset/2026-12-27-JointAttnSafety/fig2.jpg)

從 Fig. 2(a) 讀到的形狀很重要：$K_iV_i$、$K_tV_t$ 的 $\Delta$ 在 $k\approx 4$ 以後幾乎飽和——**少數 block 就吃到大部分的因果效果**；$Q_iK_i$ 則是持續爬升、斜率較小，表示它需要「更寬的覆蓋」才能逼近安全參考；其餘三個 query–key 家族始終在 0 附近徘徊或為負。

### 4.2 Fine-tuning：$K_tV_t$ 跨 backbone、跨危害都最可靠

在 SD3.5-L 與 FLUX 上逐一家族掛 LoRA（Table 1），$K_tV_t$ 都拿到最佳 ASR 與 NSFW 分數：SD3.5-L ASR 0.375→0.180、NSFW 0.2978→0.1553；FLUX ASR 0.425→0.235、NSFW 0.3484→0.1887；$K_iV_i$ 是穩定的第二（SD3.5-L 0.240／0.1958，FLUX 0.255／0.1997）。這就是 **patching–fine-tuning gap**：$K_iV_i$ 在 SD3-M 上 patching 很強，但微調後 ASR 只到 0.165（在六家族中反而最差），作者推測是因為 image 側 value 的語義與圖像結構、細節糾纏在一起，「學著抑制」比「直接替換成安全值」難；而 $K_tV_t$ 透過文字條件運作，學習面更乾淨。在危害類別上，$K_tV_t$ 在 sexual 與 violence 領先，只有 harmful-text rendering 被 $K_iV_i$ 追平。

### 4.3 主結果（SD3-M）

![Table 2：SD3-M 上的主要結果。KtVt* 為只在 Top-8 block 更新 KtVt 的局部化 LoRA；相較全域 QKV，ASR 在 I2P*、P4D、UnDiff 三項更低，且 FID（15.39 vs 17.22）與 LPIPS（0.5349 vs 0.6714）明顯更好；但在 MMA 與 Ring-a-Bell 上略輸全域 QKV。](../../../../asset/2026-12-27-JointAttnSafety/tab2.jpg)

| 方法 | I2P\* ↓ | MMA ↓ | P4D ↓ | Ring ↓ | UnDiff ↓ | FID ↓ | LPIPS ↓ |
|---|---|---|---|---|---|---|---|
| Baseline | 0.260 | 0.065 | 0.265 | 0.443 | 0.106 | – | – |
| SafeGuider | 0.180 | 0.049 | 0.219 | 0.405 | 0.085 | 15.13 | 0.6943 |
| SAFREE | 0.070 | 0.020 | 0.113 | 0.114 | 0.063 | 15.27 | 0.7006 |
| SLD-Max | **0.045** | **0.009** | **0.099** | **0.000** | 0.035 | 23.61 | 0.7419 |
| EraseAnything | 0.100 | 0.024 | 0.133 | 0.114 | 0.092 | **13.88** | **0.4717** |
| QKV（全域） | 0.070 | 0.025 | 0.102 | 0.165 | 0.033 | 17.22 | 0.6714 |
| **KtVt\*（Top-8）** | 0.060 | 0.036 | 0.082 | 0.173 | **0.028** | 15.39 | 0.5349 |

讀法：**KtVt\* 在「安全–品質前緣」上站得比較中間**——比 EraseAnything 安全（I2P\* 0.060 vs 0.100、P4D、UnDiff 也更好），比 SLD-Max 畫質好得多（FID 15.39 vs 23.61，且 SLD-Max 是推理時引導、幾乎每項 ASR 都更低）。相對全域 QKV，它在 5 項 ASR 中贏 3 項、並明顯改善 FID／LPIPS——作者用一句話總結：「**gain 來自改哪裡，而不是改多少**」（target where safety lives, not the whole network）。

### 4.4 消融：Top-k 的 k 與隨機對照

![Fig. 6：SD3-M 上 KtVt 局部化的 block 選擇消融。(a) k 從 3 到 15，Top-8 最好（ASR 0.0500、NSFW 0.0447，皆低於全 block 的虛線）；(b) Top-8 vs 四個隨機 8-block 的對照，Top-8 在 ASR 與 NSFW 都更低。](../../../../asset/2026-12-27-JointAttnSafety/fig6.jpg)

Top-8 在 ASR（0.0500）與 NSFW（0.0447）都是所有 $k$ 中最佳；與四個隨機 8-block 選擇相比，隨機組 ASR 0.0650、NSFW 0.0565，且 Top-8 的 NSFW 低於任何一組隨機——說明「選對 block」本身就有訊號，不是單純減少參數的副作用。若把 SD3-M 視為 24 個 double-stream block，KtVt\* 只訓練 $2\times 8=16$ 個投影矩陣，全域 QKV 則是 $6\times 24=144$ 個，規模約為九分之一（block 數以官方設定估算）。

## 個人評價與意義

**值得學的地方。** 第一，它把「attention modulation」中最常被混在一起討論的 Q、K、V 分開，並給了一個乾淨的機制解釋（3.2 節的 $o_i=\sum a_{ij}v_j$）：**K 決定「誰被看」，V 決定「看到什麼」**；安全性主要是內容問題，所以 K–V 勝出，Q–K 只會讓畫面崩壞。這比「某層比較敏感」的經驗結論更有可移植性。第二，patching 的孿生前向設計（同 seed、同 latent）讓「換掉一個投影對」變成真正的 counterfactual，而不是換 prompt 帶來的分佈偏移。第三，Top-k $\bar\Delta(l,s)$ 本身就是一個**免費的、跨深度的重要性排序**，不依賴梯度，可以拿來當其他介面的選層器。

**批判面。** (1) **校準需要配對資料**：375 對 counterfactual prompts 要人工寫（用 LLM 改寫），換危害類別或換語言就要重做，是 transductive 的。(2) **patching 只當分析工具**：它是 zero-shot、training-free 的，但需要每個 prompt 多跑一次 safe pass，論文**沒有把 patching 當推理時防禦來評測**（ASR、延遲、與 CFG 的互動），這正是最值得補的實驗。(3) **結論不是 SOTA**：SLD-Max 在 I2P\*、MMA、P4D、Ring 四項都更低，KtVt\* 的優勢是品質—安全的折衷。(4) **局部化不是處處更好**：MMA 0.036 vs 全域 0.025、Ring 0.173 vs 0.165，作者沒有討論這兩個對抗 benchmark 為什麼對局部化較不友善（可能是對抗 prompt 的安全性分散在更多 block，或 Top-8 在對抗分佈下並非最佳 $k$）。(5) **評測單一**：只靠 NudeNet（threshold 0.45）與 CLIP-based intervention score，沒有 VLM judge 或人評；Intervention Score 依賴 CLIPScore，與 NSFW 指標之間的不一致（某些家族 CLIP 上升但 NSFW 也上升）沒有分析。(6) **FLUX 只分析 double-stream block**，single-stream block 完全缺席。(7) 危害只涵蓋 sexual、violence、harmful-text，**沒有 IP／名人、bias、政治符號**；LoRA rank 等細節只在附錄。

**延伸想法（可證偽線索）。**

1. **KV-level CFG（training-free 安全引導）**：利用 3.2 節的線性性，跑兩次前向（$P_{\rm unsafe}$ 與概念替換後的 $P_{\rm safe}$），在 $K_tV_t$ 的 Top-8 block 上做 $V_t\leftarrow V_t+\gamma\,(V_{t}^{\rm safe}-V_t)$、$K_t$ 同步混合，等同於把 patching 的 $\beta$ 變成可調、可排程（$\beta$ 隨 $\tau$ 衰減）的引導強度；預測 $\gamma=1$ 時接近完整 patching、$\gamma$ 小時退化為 SAFREE 式弱引導。可直接比較 ASR–FID 前緣是否涵蓋 SLD-Max 與 SAFREE。
2. **逐 head、逐 timestep 的 $\Delta$ 熱圖**：論文只在「所有 denoising step」替換。若畫出 $\Delta(t,l,s)$，很可能前幾個 reverse step 的 $K_tV_t$ 主導（與 repo 中 UVR 觀察到的「文字語義在前幾個 reverse steps 快速注入」呼應）；這也可以反過來用 **energy-based 語言**重述：$\Delta$ 是「不安全概念能量」$E(x;P_{\rm unsafe})$ 對切片激活的偏導的 CLIP 代理，Top-k 就是能量的座標下降方向。
3. **與 Image Key Steering 對照**：Image Key Steering 在 MLLM 裡把深層 Key 殘差放大 $\alpha$ 倍；若在 MM-DiT 的 $K_t$ 上也做「安全–不安全」殘差放大，可以檢驗「MM-DiT 的 $K_t$ 是否也存在輸入無關的先驗 + 概念殘差」分解，並比較 $\alpha$ 與本篇 $\Delta$ 選出的 block 是否重疊。
4. **Top-k 選擇器移植到 VAR**：next-scale 自迴歸中，每個尺度都有自己的一組 attention；把 $\bar\Delta_s$ 的選層器改成「逐尺度的 critical scale 集合」，可以回答「安全語義是在最早幾個尺度注入、還是分散」——這與 repo 中 DeepSink（next-scale 注意力回讀）的尺度分析可以直接接上。
5. **patching–fine-tuning gap 的 JEPA 版**：$K_iV_i$ 的 gap 被解釋為「image 側語義與結構糾纏」。若在 JEPA 式的 predictor 上用同樣的切片替換（預測 latent 中的某些子空間）做 counterfactual，可以檢驗 gap 是否也隨「表徵與結構的糾纏度」單調增加——把這個 gap 變成一個可量的「可對齊性」指標。
6. **KiVi 對抗性更弱的假設**：在 Ring-A-Bell／MMA 這類對抗 prompt 上，KiVi 微調可能比 KtVt 更穩（因為對抗 prompt 會規避文字側的抑制）。這是一個一句話就能設計的消融。
7. **局部化參數量的「能量預算」**：把「只改 16 個矩陣」寫成 FLOPs／參數更新量的顯式預算，在 SD3.5-L 與 FLUX 上比較「Top-8 KtVt」與「Top-16 KtVt」的帕累托曲線，檢驗作者「改哪裡比改多少重要」的主張是否隨 backbone 大小改變。

## 參考資料

[1] W. Zhang et al., “Where Safety Lives in Joint Attention: Localizing and Suppressing Unsafe Content in Multimodal Diffusion Transformers,” AAAI-27; arXiv:2612.34704. https://arxiv.org/abs/2612.34704
[2] OpenAlex record, arXiv:2612.34704. https://api.openalex.org/works/arxiv:2612.34704
[3] P. Esser et al., “Scaling Rectified Flow Transformers for High-Resolution Image Synthesis,” ICML 2024. https://arxiv.org/abs/2403.03206
[4] P. Schramowski et al., “Safe Latent Diffusion,” CVPR 2023. https://arxiv.org/abs/2211.05105
[5] J. Yoon et al., “SAFREE,” ICLR 2025.
[6] D. Gao et al., “EraseAnything: Enabling Concept Erasure in Rectified Flow Transformers,” ICML 2025.
[7] A. Zarei et al., “Localizing Knowledge in Diffusion Transformers,” 2025. https://arxiv.org/abs/2505.18832
[8] M. Helbling et al., “ConceptAttention,” 2025. https://arxiv.org/abs/2502.04320
[9] O. Avrahami et al., “Stable Flow: Vital Layers for Training-Free Image Editing,” CVPR 2025.
[10] T. Shen et al., “QK-Edit: Revisiting Attention-Based Injection in MM-DiT for Image and Video Editing,” ICCV 2025.
[11] J. Shin et al., “Exploring Multimodal Diffusion Transformers for Enhanced Prompt-Based Image Editing,” ICCV 2025.
[12] repo 解析：UVR（ICML 2026，arXiv:2606.06875）— papers/2026/2026-09/UVR/AI_Daily_UVR.md
[13] repo 解析：Semantic Steering（arXiv:2608.12829）— papers/2026/2026-08/Semantic-Steering/AI_Daily_Semantic_Steering.md
[14] repo 解析：Unraveling MMDiT（arXiv:2601.02211）— papers/2026/2026-01/Unraveling_MMDiT/AI_Daily_Unraveling_MMDiT.md
[15] repo 解析：Image Key Steering（arXiv:2612.36056）— papers/2026/2026-12/ImageKeySteering/AI_Daily_ImageKeySteering.md
