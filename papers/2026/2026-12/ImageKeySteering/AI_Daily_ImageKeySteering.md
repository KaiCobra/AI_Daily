# AI Daily

## 2026-12-25｜Image Key Steering：多模態 LLM 的文字→圖像注意力裡，Key 幾乎只剩「與輸入無關的先驗」，Value 卻一路累積個體資訊——把深層圖像 Key 的殘差放大 $\alpha$ 倍（免訓練、只靠一次校準前向），幻覺 CHAIR$_I$ 15.2→9.8、MMVP 3.33→12.0、MME 1529.9→1556.6

> **今日一句話**：在多模態 LLM（MLLM）的解碼器裡，文字 token 看哪一張圖的哪個 patch，由**圖像 Key** 決定；實際讀到的內容，由**圖像 Value** 決定。這篇用 ANOVA 式分解 $h=\mu+r$ 逐層拆開兩者，發現 Key 的能量 78% 以上來自「所有圖共用的先驗 $\mu_K$」（對純噪聲、純色塊圖都幾乎不變，餘弦 > 0.90），而 Value 的能量主要來自「這張圖自己的殘差 $r_V$」、且越深層越富。Key 的殘差 $r_K$ 卻在第 14 層左右到頂，之後**正好在 Value 最豐富的層數一路衰減**。於是作者只做一件事：在深層把 Key 換成 $\tilde h_K=\mu_K+\alpha\,r_K$（$\alpha>1$）。不碰權重、不碰 Value、不碰 Query，四個模型十個 benchmark 全面上升，最需要精細視覺定位的任務漲最多。（Yiyang Liu、Ying Nian Wu（UCLA）等，UMKC × Meta × Purdue × UCLA × UNT，arXiv:2612.36056v1，ICLR 2027 投稿 #7062）

![Fig. S1：Image Key Steering 總覽。(a) 離線一次前向，在凍結 MLLM 上對一小組無標籤圖片平均圖像 Key 投影，得到先驗 $\mu_K$；(b) 推論時在每個選定深層 $l\in\mathcal L$ 把個體殘差放大 $\alpha$ 倍再加回先驗（Eq. 11），修改後的 Key 進入 text-to-image 注意力。文字 Query、所有 Value、其他層與所有權重都不動（灰色），因此是 training-free。](../../../../asset/2026-12-25-ImageKeySteering/iks_figS1_overview.png)

**基本資訊**

- **論文標題**：*Image Keys and Values are Asymmetric in MLLM Text-to-Image Attention*
- **作者／單位**：Yiyang Liu、Cheng Han（University of Missouri–Kansas City）；Qifan Wang（Meta）；Dongfang Liu（Purdue）；James Chenhao Liang（U.S. Naval Research Laboratory）；Tianyang Wang（University of Alabama at Birmingham）；**Ying Nian Wu（UCLA，能量模型／潛變數模型一派的老牌研究者）**；Heng Fan（University of North Texas）。前三位與 Han、Wu 也是同日另一篇 **K-PCD／V-PCD**（2612.36105）的作者，兩篇是同一條研究線的姊妹作。
- **發表狀態**：arXiv v1，2026-12-22 上傳（cs.CV），25 頁含附錄；arXiv 無 venue 註記，但 OpenReview 顯示為 **ICLR 2027 Conference Submission #7062**（已有 Rebuttal_Revision 邀請），姊妹作 K-PCD 為 #3444。關鍵字：Multimodal Large Language Models、Text-to-Image Attention。
- **程式碼**：https://github.com/comeandcode/image-key-steering（論文明示將釋出，截至 2026-12-25 該 repo 只有 LICENSE，MIT）。
- **實驗硬體**：NVIDIA RTX 6000 Ada 48GB；NSF Grant 2450068 資助。
- **引用狀態**：2026-12-25 查詢 Semantic Scholar 觸發限流（429）未取得引用欄位；arXiv v1 上傳 3 天，尚無公開後續引用。
- **repo 內相近主題**：**DeepSink（2612.01437，2026-12-04）**：next-scale VAR 的 attention sink 普查，發現早期尺度的 sink 被模型自己的 2D 網格與 RoPE 相位「錨定」、且仍承載內容——本篇的「input-agnostic Key 先驗」是同一現象在 MLLM 解碼器裡的加性分解版本；**Exploring Attention Sinks in Text-to-Image Transformers（2610.13337，2026-10-13）**：把 T2I Transformer 的 sink 拆成「語義錨點 vs 計算緩衝」；**QuantWM（2609.26425，2026-09）**：KV cache 壓縮＝attention-energy fidelity，同樣把注意力寫成能量的分量；**AlignVid（2512.01334）、TACO-Zero（2611.35430）、RigAttn（2612.14551）、ActivSteer（2611.26627）**：同屬「凍結模型上改注意力／改隱狀態」的免訓練線；**Read It Back（2607.11886）**：拿 MLLM 當 T2I 的零樣本 verifier，可接本篇的延伸。

## 為何選它

本日搜尋路徑：Hugging Face Daily Papers API（`/api/daily_papers`，60 筆）、HF Trending、arXiv API 近十天（2026-12-15～2026-12-24）cs.CV／cs.LG 以 diffusion、autoregressive、JEPA、energy-based、flow matching、attention、training-free、zero-shot、generation 九個關鍵字檢索回傳 500 筆，逐一比對 repo 已收錄的 884 個 arXiv ID 後剩下 499 筆新投稿；再按「有會議錄用註記」、「作者背景」、「主題貼合度」三關排序。值得記錄的候選：

- **Roll-JEPA: Compressing the World Without Losing Control**（2612.37438，HF 當週熱門，RoboTwin／LIBERO 96.7%）：JEPA 用「未來預測換緊湊、動作監督防崩塌」，不靠 target network，未來兩週可單獨深讀（repo 內 JEPA 已非常多篇）。
- **Unifying Latent Denoiser with Decoder Makes Robust Image Generation（DJT）**（2612.36551，**ICLR 2027**，Qixiang Ye 組）：去噪頭與解碼頭共享骨幹，ImageNet-256 gFID 0.97、參數少 30%。
- **CacheFlow**（2612.38695）：few-step 蒸餾＋可學習 feature cache，頻率分帶監督，1.20–1.27× 快於 ArcFlow——training-free caching 的反面（可學習 caching）。
- **Closer is not always better**（2612.35131）：V-JEPA 2 的 latent 誤差 0.76 與「常數預測」0.77 幾乎相同，卻一個 9.9%、一個 87.1% 檢索正確——對 JEPA 評測指標的當頭棒喝。
- **Imprint Learning for Few-Step Generative Modeling**（2612.35006）：4 步 SD3.5-M 學生，延遲 5.2× 降低仍保多樣性。
- **Image Keys and Values are Asymmetric**（2612.36056）——**本日精選**。

選它的理由有三個。第一，它把 **attention modulation** 從「改注意力權重」推進到「改 Key 的**分量組成**」：路由（Key）與內容（Value）各自有一個先驗和一個個體殘差，四個能量可以分開量測，這是 repo 內任何一篇 attention 調變文章（RigAttn 改 RoPE、TACO-Zero 改路由、AlignVid 改權重、NVA 改 softmax 計數）都還沒有的分解視角。第二，它的干預方式是一個乾淨的「**加性場 × 溫度**」：$\alpha$ 只放大 $q^\top r_K/\sqrt d$ 這一項，前驗項 $q^\top\mu_K/\sqrt d$ 原封不動——這正好可以讀成一個**能量式**的兩項勢場（共用偏置勢＋個體溫度），和你近期偏重的 EBT 線直接相通。第三，它是完全 **training-free、zero-shot 遷移**：先驗只需少量無標籤圖、COCO 校準換 benchmark 校準幾乎不掉點，四個模型、兩種 tokenization（固定長度 LLaVA/VILA、動態解析度 Qwen2VL）都成立。

## 背景／相關研究

**MLLM 的 T2I 注意力是什麼。** LLaVA、VILA、Qwen-VL 這類模型把圖像編碼成 $N_i$ 個 visual token，接在文字 token 前送進語言解碼器；解碼器每一層的 self-attention 裡，文字 Query 對圖像 Key 的那一段機率分布，就是本文所謂的 T2I 注意力。過去研究大致分三級：**token 級**（Vissink／Kang et al., ICLR 2025「See what you are told」發現少量無關視覺 token 吸收大量注意力，形成 visual attention sink；VCD 用失真圖對比解碼、OPERA 做 over-trust penalty、EVAS 在淺層提高 sink 注意力、AGLA 合併全域與局部注意力）；**head 級**（Kang et al., CVPR 2025：少數 head 承擔主要 visual grounding 資訊）；**layer 級**（FastV「An image is worth 1/2 tokens after layer 2」：第二層後即可丟棄視覺 token；Kaduri et al., CVPR 2025：跨模態資訊集中在中層；Zhang et al., ICLR 2025「MLLMs know where to look」：特定層對細節感知最關鍵）。這些工作都在描述「注意力被分配到哪裡」，本篇問的是「**圖像 token 的表示本身裡，是什麼訊號在驅動這種分配**」。

**表示分解。** Song & Zhong (2023) 把 LLM 隱狀態拆成 global、positional、contextual 三部分；functional ANOVA 被用來分離輸入因素的加性效應（Märtens & Yau, 2020）；Doshi et al. (2026) 的 bi-orthogonal factorization 把 ANOVA 式分解和 Query-Key 矩陣的 SVD 合起來，研究 ViT 注意力的演化；Pan et al. (2024) 直接對 Query-Key 交互矩陣做 SVD。本篇沿用 ANOVA 的思路，但把對象換成 **MLLM 解碼器裡圖像側的 Key 與 Value 投影**，並把「分解」升級成「干預」。

**推論期免訓練方法。** 對比解碼（VCD、SID、ONLY）、注意力編輯（OPERA、TAME、EVAS）、visual-sink 抑制（Vissink）。它們的共同點是改「輸出的對數機率」或「注意力的形狀」；本篇改的是「Key 這個表示」，屬於更上游、更表示層的干預。

**姊妹作 K-PCD／V-PCD（2612.36105，ICLR 2027 #3444）。** 同一組作者發現多圖推理時，跨圖互動會改變後一張圖的 Key 與 Value（沿前圖定義方向的部分變成負係數），於是在推論時**擾動** Key 或 Value 當對照分支做 contrastive decoding——訓練免費。兩篇合起來看，作者的觀點是：**MLLM 的視覺 KV 可以拆成「先驗／參考」與「個體殘差」兩部分，而推論期只要知道這兩個分量，就能任意做干預**（IKS 放大殘差、K-PCD 反轉負係數）。

## 核心貢獻

1. **定位「路由—內容缺口」（routing–content gap）。** 用 ANOVA 式分解把圖像 Key、Value 拆成 $\mu$（共用視覺先驗）與 $r$（個體殘差），得到兩個不對稱：(1) 同層內，Key 由先驗主導（$\eta_{\rm prior,K}>78\%$）、Value 由殘差主導（深層 72–76%）；(2) 跨層，Value 殘差隨深度單調增長，Key 殘差在約第 14 層（LLaVA）／第 16 層（Qwen2VL）見頂後**衰減**。跨分布檢驗再證明 Key 先驗幾乎與輸入無關（對 Gaussian 噪聲、純色塊圖的餘弦 > 0.90），Value 先驗則隨分布大幅變動（低到 0.55）。
2. **提出 Image Key Steering。** 推論期把深層圖像 Key 的殘差放大：$\tilde h_K=\mu_K+\alpha r_K$。先驗由一小組無標籤圖一次前向估出；無新參數、無梯度、無微調，計算量只在 Key 投影上做一次逐元素縮放。
3. **四個模型、十個 benchmark 的系統驗證。** LLaVA-1.5-7B/13B、VILA-13B（固定長度）、Qwen2VL-7B（動態解析度）；三個任務類別（一般 VQA、視覺中心推理、幻覺）。與八個推論期 baseline 比較，全部自己重跑。最敏感的任務增益最大：LLaVA-1.5-7B 的 MMVP 3.33→12.0，CHAIR$_I$ 15.2→9.8（−35.5%）。
4. **因果消融的設計**：(a) 只改 Key 不改 Value；(b) 只放大殘差不壓抑先驗；(c) 只改深層；(d) 跨圖配範數殘差對照；(e) 校準分布魯棒性。

## 技術方法

### 3.1 前情提要：T2I 注意力（第 3 節）

第 $l$ 層解碼器輸入為 $[\mathbf X^{(l)}_{\rm img};\mathbf X^{(l)}_{\rm text}]\in\mathbb R^{(N_i+N_t)\times d}$，投影

$$
\mathbf Q^{(l)}=\mathbf X^{(l)}\mathbf W_Q^{(l)},\quad \mathbf K^{(l)}=\mathbf X^{(l)}\mathbf W_K^{(l)},\quad \mathbf V^{(l)}=\mathbf X^{(l)}\mathbf W_V^{(l)} . \tag{1}
$$

文字→圖像的注意力與讀出為

$$
\mathbf A^{(l)}_{\rm T2I}=\mathrm{softmax}\!\left(\frac{\mathbf Q^{(l)}_{\rm text}\big(\mathbf K^{(l)}_{\rm img}\big)^\top}{\sqrt d}\right),\qquad
\mathbf O^{(l)}_{{\rm img}\to{\rm text}}=\mathbf A^{(l)}_{\rm T2I}\,\mathbf V^{(l)}_{\rm img}. \tag{2–3}
$$

Key 決定「看哪裡」，Value 決定「讀到什麼」。論文強調：在原生解碼器裡，實際的視覺貢獻還被「每個文字 Query 落在圖像 token 上的總注意力質量」再縮放一次。

### 3.2 ANOVA 式分解：共用先驗＋個體殘差（第 3.1 節）

對每層 $l$ 的圖像側 Key 或 Value 表示 $\mathbf h^{(l)}(\mathbf x)\in\mathbb R^{N_i\times d}$，給定校準集 $\mathcal D_{\rm cal}$：

$$
\mathbf h^{(l)}(\mathbf x)=\boldsymbol\mu^{(l)}+\mathbf r^{(l)}(\mathbf x),\qquad
\mathbf r^{(l)}(\mathbf x)=\mathbf h^{(l)}(\mathbf x)-\boldsymbol\mu^{(l)}. \tag{4–5}
$$

固定長度模型（LLaVA、VILA）**逐位置**取平均：

$$
\boldsymbol\mu^{(l)}=\frac{1}{|\mathcal D_{\rm cal}|}\sum_{\mathbf x\in\mathcal D_{\rm cal}}\mathbf h^{(l)}(\mathbf x)\in\mathbb R^{N_i\times d}; \tag{6}
$$

動態解析度模型（Qwen2VL）先對 token 做全域平均池化再對圖片平均：

$$
\boldsymbol\mu^{(l)}=\frac{1}{|\mathcal D_{\rm cal}|}\sum_{\mathbf x\in\mathcal D_{\rm cal}}\mathrm{GAP}\!\left(\mathbf h^{(l)}(\mathbf x)\right)\in\mathbb R^{d}. \tag{7}
$$

能量以均方 Frobenius 範數計：

$$
E_{\rm prior}^{(l)}=\|\boldsymbol\mu^{(l)}\|_F^2,\qquad
E_{\rm res}^{(l)}=\mathbb E_{\mathbf x\sim\mathcal D_{\rm cal}}\|\mathbf r^{(l)}(\mathbf x)\|_F^2,\qquad
\eta_{\rm prior}^{(l)}=\frac{E_{\rm prior}^{(l)}}{\mathbb E_{\mathbf x\sim\mathcal D_{\rm cal}}\|\mathbf h^{(l)}(\mathbf x)\|_F^2},\quad \eta_{\rm res}=1-\eta_{\rm prior}. \tag{8–9}
$$

Qwen2VL 的池化版（附錄 S4）以 $\boldsymbol\mu\in\mathbb R^{d}$（含 KV-head 維度）計算，並對圖片等權：

$$
E_{\rm prior}=\frac{\|\boldsymbol\mu\|_2^2}{d},\qquad
E_{\rm res}=\frac{1}{|\mathcal D_{\rm cal}|}\sum_{i=1}^{|\mathcal D_{\rm cal}|}\frac{\|\mathbf h_i-\mathbf 1_{N_i}\boldsymbol\mu^\top\|_F^2}{N_i d}. \tag{S4}
$$

由於 $|\mathcal D_{\rm cal}|$ 對 $\mathbf r$ 的樣本均值恆為零（$\mathbb E_{\rm cal}[\mathbf r]=0$），交乘項 $\boldsymbol\mu^\top\mathbb E[\mathbf r]=0$，所以能量分解 $E_h=E_{\rm prior}+E_{\rm res}$ 是**正交分解**——這點是後面所有「分量占比」論證成立的關鍵。值得注意的是，在 LLaVA 裡分解與干預都在 RoPE **之前**，在 Qwen2VL 則在 mRoPE **之後**。

![Fig. 1：LLaVA-1.5-7B 各解碼層圖像 Key／Value 的能量占比（左兩格 MME、右兩格 ScienceQA）。Key 在所有層由先驗主導（$\eta_{\rm prior,K}>78\%$）；Value 則由殘差主導，深層達 72–76%。](../../../../asset/2026-12-25-ImageKeySteering/iks_fig1_energy_fraction.png)

### 3.3 不對稱一：Key 靠先驗、Value 靠殘差（第 3.2 節）

$N=32$ 層中，Key 的先驗占比每層都 > 78%；Value 的殘差占比主導，深層 72–76%。為排除「先驗只是校準分布的統計假象」，作者用 **Gaussian 噪聲圖**與**純色塊隨機色圖**重新估先驗，量測與自然圖先驗的餘弦：

$$
\cos\big(\boldsymbol\mu_K^{\rm nat},\boldsymbol\mu_K^{\rm gauss/color}\big)>0.90\ \ \forall l,\qquad
\cos\big(\boldsymbol\mu_V^{\rm nat},\boldsymbol\mu_V^{\rm gauss/color}\big)<0.70\ \text{(多數層)},\ \min\approx0.55 .
$$

![Fig. 2：跨分布分析（LLaVA-1.5-7B）。Key 先驗在所有輸入分布下方向穩定（> 0.90），Value 先驗則隨分布大幅變動（最低 0.55），證明 Key 先驗是 input-agnostic 的「路由鷹架」。](../../../../asset/2026-12-25-ImageKeySteering/iks_fig2_cross_distribution.png)

換句話說，Key 先驗不是「自然圖統計」，而是模型內部**與輸入無關的結構偏置**；Value 先驗才像資料統計量。

### 3.4 不對稱二：Value 越深越富、Key 越深越淡（第 3.2 節）

LLaVA-1.5-7B 上，Key 殘差能量 $E_{\rm res,K}$ 在前中層緩升，**約第 14 層見頂**，深層下降；Value 殘差 $E_{\rm res,V}$ 幾乎單調上升。作者引用 Zhang et al. (ICLR 2025) 與 Kang et al. (CVPR 2025) 指出，這個峰值層正好是先前研究認定對 T2I 注意力最關鍵的層。

![Fig. 3：絕對能量（LLaVA-1.5-7B，MME／ScienceQA）。Key 先驗能量全程主導、Key 殘差在第 14 層附近見頂後回落；Value 殘差能量隨深度持續增長。](../../../../asset/2026-12-25-ImageKeySteering/iks_fig3_absolute_energy.png)

同家族比較（Fig. 4）：LLaVA-OneVision-7B 在早／中／深三段都比其 0.5B 版的 Key 殘差占比高（9.7→13.8、29.6→33.0、27.0→30.1 %），暗示**更大的模型本身就把更多個體資訊寫進 Key**。

![Fig. 4：同家族比較，LLaVA-OneVision-0.5B（灰）與 7B（藍）在早／中／深三段的平均 Key 殘差占比。](../../../../asset/2026-12-25-ImageKeySteering/iks_fig4_family.png)

### 3.5 用「真實 Query」驗證：先驗主導路由、殘差負責細分（附錄 S3）

單看表示能量不等於看 logit：高能量分量若與 Query 不正交，會主宰注意力；若正交則影響很小。作者把分解後的 Key 投影到模型**實際的 post-RoPE 文字 Query** 上，得到 logit 分解

$$
z_{\rm img}=\frac{\mathbf q^\top\mathbf K}{\sqrt d}=\underbrace{\frac{\mathbf q^\top\boldsymbol\mu_K}{\sqrt d}}_{\text{共用先驗 logit}}+\underbrace{\frac{\mathbf q^\top\mathbf r_K}{\sqrt d}}_{\text{個體殘差 logit}}. \tag{13}
$$

| 層 | 先驗 logit 占比 | 先驗／殘差 RMS 比 | 交乘項 | full-context JS（先驗／殘差） | image-conditional JS（先驗／殘差） |
|---|---|---|---|---|---|
| 全部 | 97.3% | 5.95× | −1.2% | 0.020 / 0.521 | 0.280 / 0.092 |
| 23–31（干預層） | 97.5% | 6.22× | −1.7% | 0.016 / 0.550 | 0.259 / 0.071 |

這張表是全文最精緻的一段：若把注意力限定在**所有 token 之間**比較，原分布最接近「只用先驗」的分布（JS 0.016）；若只看**圖像 token 之間的相對分配**，原分布反而最接近「只用殘差」的分布（JS 0.071）。所以兩個分量分工明確——**先驗決定「整體往圖看多少」，殘差決定「往圖的哪裡看」**。這也是為什麼 $\alpha$ 放大殘差會同時提高 image attention mass 並降低熵（附錄 S8：兩個 MMVP 例子的圖像注意力質量 0.064、0.084 分別 +0.071、+0.104，熵 5.209、5.109 → 1.516、1.423）。

![Fig. S5：MMVP 上的定性例子（LLaVA-1.5-7B）。基線看錯相機角度與空間關係（圖像注意力質量 0.064、0.084，熵 5.209、5.109）；Steer 後注意力質量翻倍以上、熵降到 1.5 左右，兩題都答對。](../../../../asset/2026-12-25-ImageKeySteering/iks_figS5_qualitative.png)

### 3.6 干預：Image Key Steering（第 4 節）

對選定層集合 $\mathcal L$（只取深層）：

$$
\tilde{\mathbf h}^{(l)}_K(\mathbf x)=\boldsymbol\mu^{(l)}_K+\alpha\cdot\mathbf r^{(l)}_K(\mathbf x),\qquad \alpha>1,\quad l\in\mathcal L . \tag{10–11}
$$

三個設計選擇與數據對應：(i) **改 Key 不改 Value**——Value 已經殘差主導；Table 3 顯示只改 Value 幾乎無效（MME 1505.4、MMVP 4.6），Key+Value 聯合改反而在 MMVP／POPE 稍降。(ii) **放大殘差、不壓抑先驗**——先驗是穩定的 input-agnostic 路由鷹架；Table 4 顯示壓抑先驗（$\beta=0.5$：MME 1501.2；$\beta=0$：1463.4）或放大先驗（$\beta=1.5$：1494.0）都變差。(iii) **只改深層**——Table 5 顯示 13B 上淺層改動（$\mathcal L=\{0,\dots,11\}$）**直接讓模型崩壞**，中層（$\{12,\dots,23\}$）MME 1359.6，深層（$\{24,\dots,39\}$）1556.6。

**補一條能量推導（論文沒有寫，但能解釋設計）**：由 $\boldsymbol\mu^\top\mathbf r=0$ 在期望下成立，

$$
\|\tilde{\mathbf h}_K\|^2=\|\boldsymbol\mu_K\|^2+2\alpha\,\boldsymbol\mu_K^\top\mathbf r_K+\alpha^2\|\mathbf r_K\|^2\;\approx\;E_{\rm prior,K}+\alpha^2 E_{\rm res,K},
$$

殘差占比從 $\rho=E_{\rm res}/(E_{\rm prior}+E_{\rm res})$ 變成 $\rho'=\alpha^2\rho/\big(1-\rho+\alpha^2\rho\big)$。以 LLaVA Key 的 $\rho\approx0.22$ 為例：$\alpha=1.5$ 時 $\rho'\approx0.39$；$\alpha=2.4$（幻覺類別用的值）時 $\rho'\approx0.62$——Key 由「先驗為主」被推到接近「殘差為主」。另一方面，$\alpha$ 同時把殘差 logit 乘上 $\alpha$，等效於**對個體項降溫**：$\mathbf q^\top\boldsymbol\mu_K/\sqrt d+\alpha\,\mathbf q^\top\mathbf r_K/\sqrt d$ 是一個「先驗偏置勢場固定、個體勢場溫度 $1/\alpha$」的兩項 logit 場。

**與「整體縮放」的差別**：Table 4 的 joint scaling（$\alpha=\beta=1.5$，即 $\tilde h=1.5h$）只是把整個 Key 放大，logit 全體乘 1.5，等於把 softmax 溫度降到 $1/1.5$，注意力全面銳化——MME 1524.4 最高，但 MM-Vet 只有 29.9（無提升）、CV-Bench$^{\rm 2D}$ 58.3（+1.5），遠輸本方法的 MM-Vet 32.2、CV-Bench 61.4。**增益來自「只放大個體項」，不是來自銳化。**

**跨圖殘差對照**（附錄 S7.1）：

$$
\widetilde{\mathbf h}^{(l)}_K(\mathbf x_i)=\mathbf h^{(l)}_K(\mathbf x_i)+(\alpha-1)\widehat{\mathbf r}^{(l)}_K(\mathbf x_j),\qquad
\big\|\widehat{\mathbf r}^{(l)}_K(\mathbf x_j)\big\|_F=\big\|\mathbf r^{(l)}_K(\mathbf x_i)\big\|_F,\quad j\ne i . \tag{14}
$$

| 干預 | MME | CV-Bench$^{\rm 2D}$ |
|---|---|---|
| Base | 1504.8 | 56.8 |
| 整體 Key 縮放 $\tilde h_K=1.5h_K$ | 1524.4 | 58.3 |
| 配範數的跨圖殘差 | 1504.9 | 56.8 |
| **本圖殘差**（$\alpha=1.5$） | **1520.6** | **61.4** |

![Table S9：在配範數的擾動下，只有「與當前圖片對應」的殘差有效；同樣大小的別張圖殘差回到基線。](../../../../asset/2026-12-25-ImageKeySteering/iks_tableS9_cross_image.png)

這說明有效的是**「這張圖自己的殘差」這個方向**，不只是擾動大小——這是全文最強的因果證據之一。

**實作參數**（附錄 S2）：

| 模型 | 干預層 $\mathcal L$ | $\alpha$ |
|---|---|---|
| LLaVA-1.5-7B（32 層） | {23,…,31} | 一般／視覺推理 1.5；幻覺 2.4 |
| LLaVA-1.5-13B（40 層） | {24,…,39} | [1.8, 2.0] |
| VILA-13B（40 層） | {22,…,39} | 4.0 |
| Qwen2VL-7B（28 層） | {21,…,27} | [1.1, 1.3] |

$\alpha$ 在 MME、CV-Bench$^{\rm 2D}$、POPE 的 10% 隨機子集上選定後，對整個類別凍結；層集合由表示分析一次決定，不用 benchmark 表現。

## 實驗結果

**主表（Table 1）：一般 VLM 與視覺中心推理**

![Table 1：四個模型的八個 benchmark 主結果，粗體為組內最佳、底線為第二；所有 baseline 皆由作者以原文最佳超參重跑。](../../../../asset/2026-12-25-ImageKeySteering/iks_table1_main.png)

| 模型 | 指標 | Base | + Ours | 備註 |
|---|---|---|---|---|
| LLaVA-1.5-7B | MME | 1504.8 | 1520.6 | EVAS 1515.4、Vissink 1513.8 |
| | MMVP | 3.33 | 12.0 | TAME 11.3、EVAS 10.7 |
| | CV-Bench$^{\rm 2D}$ | 56.8 | 61.4 | 全組最高（EVAS 61.3） |
| | SEED | 58.6 | 61.1 | Vissink 60.7 |
| | MM-Vet | 29.9 | 32.2 | EVAS 31.7 |
| LLaVA-1.5-13B | MME | 1529.9 | 1556.6 | 全組最高 |
| | MMVP | 24.7 | 31.3 | EVAS 30.7 |
| | CV-Bench$^{\rm 2D}$ | 58.2 | 62.6 | |
| VILA-13B | MME | 1552.6 | 1578.6 | Vissink 1555.6 |
| | MMVP | 22.7 | 31.3 | Vissink 28.0 |
| | LLaVA-W | 72.7 | 74.3 | |
| Qwen2VL-7B | MME | 1684.6 | 1690.9 | paired bootstrap CI 不含 0 |
| | MMVP | 52.0 | 54.7 | Vissink 55.3（略輸） |
| | CV-Bench$^{\rm 2D}$ | 63.5 | 64.4 | CI 不含 0 |

**幻覺（Table 2）**

![Table 2：POPE 與 CHAIR 的幻覺評估。](../../../../asset/2026-12-25-ImageKeySteering/iks_table2_hallucination.png)

| 模型 | POPE Acc | CHAIR$_I$ | CHAIR$_S$ | Recall |
|---|---|---|---|---|
| LLaVA-1.5-7B | 84.0 → 86.9（全組最高） | 15.2 → 9.8 | 51.0 → 44.2 | 75.2 → 79.4 |
| LLaVA-1.5-13B | 85.5 → 87.5 | 13.6 → 9.5 | 47.2 → 40.8 | 81.4 → 82.5 |
| Qwen2VL-7B | 87.5 → 88.7 | 8.4 → 8.1 | 30.4 → 28.4 | 72.5 → 71.7 |

LLaVA-1.5-7B 上 CHAIR$_I$ 降低 35.5%，且 Recall 同時上升——**不是用少講物體換來的低幻覺**。這是本篇最乾淨的結果。

**消融與魯棒性（Tables 3–5、S5–S8）**

- **只改 Key**（Table 3，LLaVA-1.5-7B，$\alpha=1.5$）：Keys 1520.6／12.0／86.9；Values 1505.4／4.6／84.2；Keys&Values 1522.3／11.3／86.5。
- **$\alpha$ 敏感度**（Table S5，13B，深層）：$\alpha=1.0,1.2,1.4,1.6,1.8,2.0$ → MME 1529.9、1532.6、1541.9、1545.9、**1556.6**、1536.0；POPE Acc 85.47→87.48 到頂；$\alpha=2.0$ 仍高於基線。
- **校準分布**（Table S6，COCO val vs benchmark 自帶圖片，LLaVA-1.5-7B）：MME 1518.9 vs 1520.6、SEED 60.8 vs 61.1、CV-Bench 61.2 vs 61.4——幾乎無差，支持「Key 先驗 input-agnostic」。
- **全固定配置遷移**（Table S8，LLaVA-OneVision-7B，同一組 COCO 校準、同一 $\alpha$ 與層）：MME 1580.0→1595.3、MMVP 32.0→34.0、POPE Acc 84.0→84.7。
- **選層資料留出**（Table S1，LLaVA-1.5-7B 扣掉選 $\alpha$ 的 10%）：MME 1507.3→1522.4、CV-Bench 56.6→61.7、POPE 83.5→86.6。
- **GPT judge 變異**：三次重跑的標準差在 LLaVA-W 上 0.1–0.2 點，增益 1.5–1.7 點；MM-Vet 0.1–0.2 對增益 2.3–2.9 點。

**跨架構一致性（附錄 S4）**

- **Qwen2VL-7B**：Value 殘差占比每層 > 74%、$l\ge13$ 後 > 93%、第 26 層 96.4%；Key 先驗在第 0、1、27 層 > 95%（邊界層 $E_{\rm prior,K}$ 分別 653、1558，比中段 2–3 個數量級），第 13、19 層約 80%。Value 殘差能量 0.019（L0）→ 7.70（L27），最後 7 層就漲約 9×；Key 殘差第 16 層見頂 1.99 後降到 1.1。用位置逐點分解：位置項只占池化 Key 殘差的 14.3%、Value 殘差 6.8%；圖像相關 Key 能量第 14 層見頂、到第 27 層降 41%；逐位置先驗干預 MME-P 1659.6→1670.3，與池化先驗的 1669.0 相當。
- **InternVL3-8B**：Key 先驗 80.5／59.9／58.1／62.6%（四段），Value 殘差 75.7／86.5／89.0／92.6%；Key 殘差能量從第 7–13 段到 21–27 段降 18.0%，Value 殘差漲 9.6 倍。

**不對稱從哪裡來（附錄 S5）**：在 LLaVA 的 ViT 最後第二層輸出，殘差已占 61.0%（MME）／55.6%（SQA）；經過 projector 後 71.6%／67.5%；但一過 $\mathbf W_K$，Key 先驗就跳到約 88%（第 0 層），全程 > 78%——**不對稱是解碼器的 Key 投影「製造」的**，不是視覺前端帶來的。Value 投影則保留了輸入的殘差主導結構。

**與 token pruning 的關係（附錄 S6）**：淺中層 Key 以先驗為主，只有很小的殘差區分 token；深層殘差更小——所以深層丟棄視覺 token 幾乎不掉點（FastV 現象）可以用這個缺口解釋。IKS 走相反方向：主動加強 Key 的個體分量。

## 批判面與需注意之處

1. **標題的「Text-to-Image」是理解、不是生成。** 這裡的 T2I 注意力是「文字 Query 看圖像 token」，屬於 VQA／caption 的解碼器行為；和 diffusion／VAR 的「文字條件圖像生成」無關。標題容易讓人誤以為是生成模型的工作。對 repo 來說，它是一篇「注意力分解」的基礎研究，而不是一篇生成論文。
2. **增益在多數一般 benchmark 上偏小。** MME 滿分 2800，LLaVA-13B +26.7 點是 +0.95%；Qwen2VL +6.3 點是 +0.37%；MMB、SEED 只有 +0.6～2.5。真正大的增益集中在 MMVP（300 題對）與 CHAIR 這兩類「小而敏感」的 benchmark。
3. **LLaVA-1.5-7B 的 MMVP 基線異常低（3.33）。** MMVP 原論文（Tong et al., CVPR 2024）回報的 LLaVA-1.5 為 24.7，與本篇 13B 的基線 24.7 一致，但 7B 只有 3.33——同家族的 7B 不應比 13B 低 7 倍。比較可能是 7B 對 prompt 格式敏感（MMVP 原論文也提過要加 "only choose an option" 前綴）。本方法把它拉到 12.0，但仍是**修復一個異常低基線**的一部分；「3.6×」的說法應該附帶這個背景。
4. **「Key 先驗是路由鷹架」的解釋有循環風險。** 壓抑先驗會變差（Table 4），這能說明先驗有用；但「input-agnostic」只用**方向**餘弦來證明，沒有量測「用隨機固定向量替換先驗」是否同樣保持性能。純色塊圖的先驗向量若幾乎就是 $W_K$ 對「平均 patch」的映射，這種不變性也可以由線性結構直接解釋，而不必是「結構偏置」。
5. **$\alpha$ 仍在校準 benchmark 上選。** 雖然只在 10% 子集、按類別凍結，但三個類別正好對應三種 benchmark 類型；Table S1 的留出驗證有幫助，但屬於同一 benchmark 的 90%，不是新 benchmark。
6. **校準是 transductive 的。** 主協議用 benchmark 自帶的 10,000 張圖（LLaVA-W 用全部 23 張）。COCO 對照（Tables S6、S7）證明掉點很小，但主結果仍用了評測集分布。
7. **干預位置不一致。** LLaVA 在 RoPE 前、Qwen2VL 在 mRoPE 後；對 GQA、Multi-Query Attention 這類跨 head 共享 Key 的架構，逐 KV-head 平均後廣播可能抹掉 head 特化（論文明示 Qwen2VL 是對 KV head 平均後廣播）。
8. **模型範圍只到 13B。** 沒有 Qwen2.5-VL-72B、InternVL3-78B、LLaVA-OneVision-72B 這類更大模型，也沒有 unified 生成型 MLLM（Janus、Emu3、BAGEL、Show-o）。Fig. 4 的 OneVision-7B vs 0.5B 只是一個模型家族。
9. **單一 seed 與 deterministic decoding。** 除了 Qwen2VL 的 paired bootstrap，其他模型沒有多 seed；所有推論都 `do_sample=False`，所以模型內變異為零，但超參與校準圖片的抽樣變異沒有報。
10. **與 token pruning 的互動未測。** 附錄 S6 只有定性論述；「深層 Key 殘差小 → 可剪枝」與「深層放大 Key 殘差 → 更有用」兩者若同時使用是否衝突、是否可互補，都是空白。
11. **程式碼尚未釋出。** repo 目前只有 LICENSE；「negligible overhead」沒有實測 latency 或吞吐。
12. **姊妹作的實驗沒有整合。** IKS 與 K-PCD 用的是同一套「先驗／殘差」語言，但兩篇沒有互比（例如：IKS 的殘差放大是否能取代 K-PCD 的對照分支）。

## 延伸想法（對照你近期偏重的 EBT／JEPA／VAR／training-free／attention modulation／zero-shot）

**一、把 IKS 讀成能量式的「兩項勢場」（EBT）。** 式 (13) 的 logit 可以寫成 $z_i/\sqrt d=\phi_i(\mathbf q)+\alpha\,\psi_i(\mathbf q)$：$\phi$ 是 input-agnostic 的共用偏置勢（所有圖共用），$\psi$ 是這張圖的個體勢，$\alpha$ 是它的逆溫度。這和 energy-based transformer 的 $p(x)\propto e^{-E(x)}$ 只差一個符號：**軟化個體勢 = 讓個體差異在注意力競爭中占更大份額**。可證偽的線索：對每個 head 計算 $\alpha^\star=\arg\max_\alpha\big[\mathrm{FreeEnergy}_{\rm correct}-\mathrm{FreeEnergy}_{\rm wrong}\big]$（以兩張圖的殘差 logit 分布定義自由能），看逐 head 選出的 $\alpha^\star$ 是否與 Table S5 的類別最優值吻合；若不吻合，說明全局 $\alpha$ 太粗。

**二、從「全局 $\alpha$」到「Query-adaptive $\alpha_i$」（training-free attention modulation）。** 既然 $q^\top r_K$ 才是細分項，可以把 $\alpha$ 換成逐 token 或逐維的版本：
$$
z=\frac{\mathbf q^\top\boldsymbol\mu_K}{\sqrt d}+\frac{\mathbf q^\top P_q\mathbf r_K}{\sqrt d}\cdot\big(1+\gamma\,\|P_q\mathbf r_K\|/\|\mathbf r_K\|\big),
$$
$P_q$ 是投影到 $\mathbf q$ 方向的算子。意思是「只在殘差真的和這個問題相關的維度上加溫」。這不需要訓練，且能處理 IKS 的一個弱點：同一個 $\alpha$ 對 OCR 題與顏色題都一樣放大。

**三、把分解搬到 image-to-image 編輯（zero-shot）。** 對一張參考圖，先算 $\mathbf r_K=\mathbf h_K(\mathbf x_{\rm ref})-\boldsymbol\mu_K$，再放大它——讓解碼器更「看」參考圖的個體細節，而不是看它與所有圖共用的先驗。對應到生成線就是：凍結的 MLLM 風格編輯器（Qwen-Image-Edit 這類）在讀參考圖時，Key 若也是先驗主導，同一個分解可以告訴你「模型是記住了參考圖的長相，還是只看了它的平均樣子」。

**四、和 VAR／Infinity 的尺度對齊（VAR）。** DeepSink 已經發現 next-scale VAR 早期尺度的 sink 被 2D 網格與 RoPE 相位「錨定」且承載內容。若用 IKS 的分解去量每個尺度的 $k$、$v$ 的 $\eta_{\rm prior}$，就可以檢驗一個假設：**早期尺度的 sink Key 是先驗主導的（路由），後期尺度的 Value 才累積個體殘差**——如果成立，DeepSink 說的「隨年齡從合成轉為回讀」在能量上就有對應的 $\rho_k$ 曲線。可證偽線索：$\rho_{k}$ 對尺度單調，且只在粗尺度放大殘差（$\alpha_k>1$ 僅限 $k\le2$）能否重現 IKS 式的增益？

**五、JEPA 語言上的對應（JEPA）。** 分解 $h=\mu+r$ 正好是「**預測器輸出常數 vs 目標殘差**」：$\mu$ 是被所有輸入共享、無法由 context 分辨的「無資訊」分量，$r$ 是「這個輸入特有的」分量。Closer is not always better（2612.35131）發現 V-JEPA 2 的預測誤差和「常數預測」幾乎一樣——這其實就是說 V-JEPA 2 的預測輸出**先驗占比非常高**。可以量測 JEPA predictor 輸出的 $\eta_{\rm prior}$，並與它的「檢索正確率」相關起來：$\eta_{\rm prior}$ 越高，latent 誤差越不可信。

**六、IKS 作為零樣本 verifier。** 附錄 S8 顯示 $\alpha$ 放大後「圖像注意力質量升高、熵下降」——這兩個量可以在不改變答案的前提下，於任何一次推論中順帶量出。Read It Back（2607.11886）已用 MLLM 當 T2I reward；IKS 給了一個更便宜的訊號：**對同一張圖做 Base 與 Steer 兩次前向，若 Steer 的 image attention mass 不升或熵不降，說明這張圖已經被模型「看清楚了」，可以跳過 rerank**。

**七、先驗是「每個模型一個常數」的通用 steering vector。** Table S6–S8 顯示 COCO 校準可跨 benchmark、跨模型家族遷移。若 $\boldsymbol\mu_K$ 可以用 100 張 ImageNet 圖算出，那麼對任何新開源的 MLLM（包含 unified 生成型模型）都可以**零樣本套用**，只需要掃一層一層的 $\eta_{\rm prior,K}$ 曲線找深層。這是一個很便宜的「新模型第一件事」實驗。

## 個人評價與意義

這篇是一個**小而乾淨的機制研究**，值得帶走的是它的**分解語言**：在 MLLM 的 T2I 注意力裡，Key 與 Value 各有一個「共用先驗」和一個「個體殘差」，四個能量正交分解、可以逐層量測，而 $\alpha$ 干預把「殘差占比」這個隱藏變數變成可調旋鈕。跨圖殘差對照（Table S9）與「不對稱從 Key 投影產生」（附錄 S5）是兩條最有份量的因果證據。

它的邊界也很清楚：增益在一般 benchmark 上很小，核心證據在 MMVP 這種小樣本敏感 benchmark 上，且 7B 基線異常低；干預只驗證了 13B 以下四個模型；「先驗是結構偏置」仍是一個解釋而非已分離的機制。作為 ICLR 2027 的投稿，它是一篇「方法很簡單、分析很細」的工作；對你的研究方向，它最有價值的地方是：**「表示可以拆成共用先驗＋個體殘差，而干預只需放大殘差」** 這個想法，可以直接搬到 diffusion transformer、VAR、JEPA 與生成型 MLLM 的 KV 上，而且是 training-free 的。

## 參考資料

- 論文：[arXiv:2612.36056](https://arxiv.org/abs/2612.36056)（[HTML](https://arxiv.org/html/2612.36056v1)、[PDF](https://arxiv.org/pdf/2612.36056v1)）；[OpenReview ICLR 2027 #7062](https://openreview.net/forum?id=hbT0LNClOh)
- 程式碼：[comeandcode/image-key-steering](https://github.com/comeandcode/image-key-steering)（目前僅 LICENSE）
- 姊妹作：Perturbed Visual Keys and Values as a Contrastive Reference for Multi-Image Reasoning（[arXiv:2612.36105](https://arxiv.org/abs/2612.36105)，[OpenReview ICLR 2027 #3444](https://openreview.net/forum?id=tcf7EafjbP)）
- Vissink / Kang et al., ICLR 2025：[Visual Attention Sink in Large Multimodal Models](https://arxiv.org/abs/2503.03321)
- Kang et al., CVPR 2025：Your large vision-language model only needs a few attention heads for visual grounding
- Zhang et al., ICLR 2025：MLLMs know where to look；Zhang et al., EMNLP 2025：Shallow focus, deep fixes（EVAS）
- Leng et al., CVPR 2024（VCD）；Huang et al., CVPR 2024（OPERA）；An et al., CVPR 2025（AGLA）；Huo et al., ICLR 2025（SID）；Wan et al., ICCV 2025（ONLY）；Tang et al., ICLR 2025（TAME）
- Chen et al., ECCV 2024（FastV）；Kaduri et al., CVPR 2025；Doshi et al., 2026（bi-orthogonal factorization）；Song & Zhong, 2023
- MMVP（Tong et al., CVPR 2024）：[arXiv:2401.06209](https://arxiv.org/abs/2401.06209)
- repo 內相關：DeepSink（2612.01437）、Exploring Attention Sinks in T2I Transformers（2610.13337）、QuantWM（2609.26425）、AlignVid（2512.01334）、TACO-Zero（2611.35430）、RigAttn（2612.14551）、ActivSteer（2611.26627）、Read It Back（2607.11886）
