# AI Daily

## 2026-12-24｜CoTAG（Code-space Training for Autoregressive Generation）：視覺自迴歸生成器不必「先渲染再評分」——把像素 reward 蒸餾進離散的 BSQ 代碼空間，GRPO 與多教師 on-policy 蒸餾（MOPD）全程不解碼，單一 reward 專家訓練快 3.9×，HPSv2 0.298→0.311、OneIG 0.752→0.812

> **今日一句話**：LLM 的 RLHF／GRPO／OPD 都直接在 policy 自己吐出的 token 上算分，因為 token 就是 policy 的輸出；視覺自迴歸模型其實也一樣——**BSQ 代碼就是 policy 的輸出，SD3 renderer 只是它下游的一個隨機函數**。CoTAG 只用一個「排序保真（rank-fidelity）」論證告訴你：在 GRPO 這種**組內相對**的優化器裡，reward model 只要在**同一 prompt 的一組 rollout 之間**保持排序正確就夠了，而「重複渲染造成的排序翻轉」正是像素端 reward 無法消除的噪聲。於是把 reward 一次性蒸餾成代碼空間的 Code RM，兩階段（專家 GRPO → 逐 token MOPD）全部在代碼上完成，renderer 從訓練臨界路徑上消失。（Chao Tang、Yunhai Tong 等，北京大學多媒體語意分析實驗室（MSAL），arXiv:2612.20154v1，預印本）

![Fig. 1：三種後訓練範式——(1) 舊管線每個 rollout 都要渲染成像素再由 Pixel RM 評分；(2) LLM 直接在文字 token 上做 RL／OPD；(3) CoTAG 一次性蒸餾出 Code RM，之後 GRPO 與 OPD 全在代碼空間進行。右側：DPG 84.1→85.6、GenEval 0.811→0.834、HPSv2 0.298→0.310，單一專家訓練 283.8h→72.5h（3.9×）。](../../../../asset/2026-12-24-CoTAG/cotag_fig1.png)

**基本資訊**

- **論文標題**：*CoTAG: Post-Training Visual Autoregressive Models in Native Code Space*
- **作者／單位**：Chao Tang、Ye Tian、Qingyu Shi、Yueyi Sun、Tian Ye、Jianzong Wu、Wanggui He、Mushui Liu、Aixi Zhang、Jason Li、Hao Jiang、Yunhai Tong（通訊）——北京大學多媒體語意分析實驗室（Multimedia Semantic Analytics Lab），GitHub 組織同名。團隊過去以多模態／影片理解與生成、Vid2Seq、unified multimodal 方向為主，工業化程度較高（生產環境 8×H20 實測）。
- **發表狀態**：arXiv v1，2026-12-12 上傳（cs.CV），21 頁含附錄，無 venue／Comments 註記，屬預印本。附 LLM Usage Statement（用 Codex／Claude Code／Qoder 輔助，等級為「Assist」）；第一作者腳註標明「Work done as an intern at Taobao & Tmall Group of Alibaba」。
- **程式碼**：https://github.com/Multimedia-Semantic-Analytics-Lab/CoTAG（論文明示「Code is available」）；權重（UniAR-SFT、Code RM、專家）未見公開說明。
- **引用狀態**：2026-12-24 查詢 Semantic Scholar 觸發限流未取得引用欄位；arXiv v1 上傳 12 天，以時間判斷尚無公開後續引用。
- **repo 內相近主題**：**Read It Back（2607.11886，2026-10）**：本篇引用的「凍結 MLLM 當零樣本 reward」，CoTAG 的 reward 老師池可以是它的衍生；**VAR RL Done Right（2601.02256）** 與 **DreamVAR（2601.22507）**：VAR 上的 GRPO／DPO 線，但都仍以像素 reward 評分；**Code as Pixels（CaP，2612.17346，2026-12-14）**：同樣把「迴圈裡的判斷」搬進離散空間（Python 程式），與 CoTAG 是「agent 改像素 vs. RM 評代碼」的兩種迴圈外移；**HyperIsing（2611.37755，2026-12）**：離散代碼上的能量模型＋「排序損失就夠了」，與本篇 rank-fidelity 的哲學幾乎相同，可互相比對。

## 為何選它

本日從 arXiv cs.CV 2026-12-22 最新 203 筆投稿（關鍵字：diffusion、autoregressive、generation、JEPA、energy、attention、training-free、zero-shot）、arXiv API 近三日 cs.CV 約 100 筆，加上 Hugging Face Trending Papers 與 repo 既有 260 篇解析交叉篩選。候選包括：

- **CoTAG**（2612.20154，北大 MSAL，12/12）——本日精選。
- **MIRAGE: Generative Modeling Beyond Pixels with Any Pretrained Vision Transformers**（2612.37440，Andrew Bond、Erkut Erdem、Aykut Erdem，Hacettepe）：在凍結 ViT（VGGT、DA V2、DUSt3R）的任務感知特徵空間上用「product-of-spheres latent＋manifold rectified flow＋self-REPA」生成，再由凍結 head 解碼成 depth／camera／point map——**與 repo 內 WorldFlow（V-JEPA 球面 flow）同一條幾何線**，值得另日深讀（16–64× 更小的 latent、取樣 2× 快）。
- **Camsistency: Consistent Multi-Trajectory Video Re-Rendering via Training-Free Attention Routing**（2612.37715，Bar-Ilan 的 Gal Fiebelman、Sagie Benaim）：免訓練，用凍結相機控制影片模型注意力裡隱含的幾何對應，只把「未被觀測區域」的 token 路由到先前生成視角——**training-free＋attention routing** 候選（未觀測區匹配像素最高 2.8×、4D 重建 PSNR +4.2 dB）。
- **360°-JEPA**（2612.22573，HF 287 upvotes）——repo 已於 2026-12-16 收錄；HF 本週熱門仍以 agent harness 為主。

選 CoTAG 有三個理由。第一，它把 **VAR／next-scale 自迴歸線**最實務的瓶頸（RL 後訓練要渲染）直接拿掉，而且論證是**「相對排序就夠」**——這與 repo 內 HyperIsing（排序損失的可辨識性）、Likelihood Is Not Sample Quality（能量 vs 樣本質量）的思路可以直接接起來，對你偏重的 **energy-based** 方向很有啟發：一個在離散代碼空間上「只需組內排序」的 reward model，本質上就是一個**可學習、可驗證的能量函數差分**。第二，Stage 2 的逐 token on-policy 蒸餾是 LLM 圈 2026 年的主流做法，第一次完整搬到視覺 AR，**repo 內還沒有任何「視覺 OPD／MOPD」的解析**。第三，它的 Code RM 可以**免費地當推論端的 verifier**（不用重訓），這正是 training-free、best-of-N、投機解碼（repo 內 EAAR）可以馬上拿去用的零件。

## 背景／相關研究

**離散代碼自迴歸視覺生成。**從 VQGAN（Esser et al., CVPR 2021）起，視覺生成被表述成「離散 token 的序列建模」，LLaMA-based 的 Lumina-mGPT（Sun et al., 2024）、VAR 的 next-scale prediction（Tian et al., NeurIPS 2024）、MAR（Li, Tian, He, NeurIPS 2024）、Emu3（Wang et al., 2024）、Infinity 的 bitwise 代碼（Han et al., CVPR 2025），以及以 **BSQ（binary spherical quantization，Zhao, Xiong, Krähenbühl, ICLR 2025）** 為 tokenizer 的統一模型（Chameleon、Janus、**UniAR**：Peng、Meng、Cai、Zhuang、Bai 等，ICML 2026「Unified multimodal autoregressive modeling with shared context-visual tokenizer is key to unification」）。CoTAG 的骨幹就是 **UniAR-SFT（9B）**：256 個 BSQ token 表徵 512×512 網格，由凍結的 SD3 renderer 上採樣到 1024×1024。

**影像生成的 RL。**DPOK／DDPO（Fan et al., 2023；Black et al., 2024）把擴散去噪當 MDP；Flow-GRPO（Liu et al., NeurIPS 2025）與 DanceGRPO（Xue et al., 2025）把 GRPO 搬到 flow／影片；AR 端有 AR-GRPO（Yuan et al., 2025）、ReasonGen-R1（Zhang et al., 2025）、T2I-R1（Jiang et al., NeurIPS 2025）、X-Omni（Geng et al., 2025）、AlphaGRPO（Huang et al., ICML 2026），以及 Tong et al.（NeurIPS 2025）的 DPO vs. GRPO 對照（本篇的 AR-DPO 基線）。**共同點：reward 一律在渲染後的像素上計算。**

**On-policy 蒸餾（OPD）與多教師融合。**Agarwal et al.（ICLR 2024）的 GKD、MiniLLM（Gu et al., ICLR 2024）確立「學生自己生成、教師逐 token 打分」；MOPD（Ma et al., 2026）把它推廣成多個領域專家用 per-token 信號融合。視覺端只被用在擴散蒸餾與少步生成（Flow-OPD、OPSD-v），**AR 生成上首次使用**是本篇自述的貢獻。

**reward 在潛在／特徵空間。**Dollar（Ding et al., ICCV 2025）、DiffusionNFT（Zheng et al., ICLR 2026）等在 latent 上學 reward 以避開 VAE；但它們仍在擴散網路裡做 denoising。CoTAG 的獨特之處是 **policy 的輸出本身就是離散代碼**，所以 reward 不需要「可微分」，也不需要「去噪網路」——直接是一個序列分類器。

**repo 內相近主題。** **Read It Back**（凍結 MLLM 零樣本 reward）；**VAR RL Done Right**、**DreamVAR**（VAR 上的 RL，像素 reward）；**Code as Pixels**（把迴圈裡的判斷外包給離散 Python）；**HyperIsing**（離散代碼能量模型＋排序損失）；**EAAR**（投機解碼的接受準則可以用能量／機率質量重新表述）。

## 核心貢獻

1. **Code-Space GRPO**：把像素 reward 一次性蒸餾成 Code RM，之後直接套標準 GRPO（不解碼、不需視覺端改動），並提出 **rank-fidelity 分析**，把「reward model 只要在組內保序」寫成可檢查的准入條件 $\rho_{\rm pg}^{\rm code}>\widehat\rho_{\rm pg}^{\rm pixel}$。
2. **Code-Space MOPD**：把 LLM 的多教師 on-policy 蒸餾搬到視覺 AR，用逐 token 的 teacher–student log-likelihood gap 當優勢，融合 HPS／OCR／GenEval 三個專家用 1,000 步取得五個維度同時不低於 SFT。
3. **實測工程效益**：單一 reward 專家 3.9× 快（283.8h→72.5h，含一次性 RM 蒸餾），三專家＋融合的完整管線只要像素版「把三個 reward 混成一個 scalar」所需時間的一半（352.6h→175.7h，2.0×）；新增一個 reward 領域的成本固定約 50h。

## 技術方法

### 3.1 前情提要：policy 輸出代碼、renderer 隨機解碼（3.1 節）

給定文字條件 $c$，AR policy $\pi_\theta$ 生成離散代碼序列：

$$\pi_\theta(\mathbf{x}\mid c)=\prod_{t=1}^{T}\pi_\theta(x_t\mid x_{<t},c),\qquad I=\mathcal{D}(\mathbf{x};\omega),\quad \omega\sim\text{隨機種子} \tag{1}$$

$\mathbf{x}$ 是 policy 的**直接輸出**，$I$ 是它經凍結 renderer $\mathcal{D}$ 的一次**隨機**渲染。GRPO 的組內標準化優勢與截斷代理目標：

$$\hat A^{(k)}=\frac{r^{(k)}-\bar r}{\sigma_r+\epsilon},\qquad \mathcal{L}_{\rm GRPO}=-\,\mathbb E\Big[\tfrac{1}{KT}\sum_{k=1}^K\sum_{t=1}^T\min\big(\rho_t^{(k)}\hat A^{(k)},\ \hat\rho_t^{(k),{\rm cl}}\hat A^{(k)}\big)\Big]+\beta\,D_{\rm KL}(\pi_\theta\|\pi_{\rm ref}) \tag{2,3}$$

$\rho_t^{(k)}=\pi_\theta(x_t^{(k)})/\pi_{\theta_{\rm old}}(x_t^{(k)})$。論文強調兩個結構事實：優勢只取決於組內相對 reward（任何組內正仿射變換都不改變更新），目標只用離散詞表上的逐 token 似然——**不需要像素、不需要 decoder**。

### 3.2 rank-fidelity：為什麼「只保排序」就夠（3.2 節）

設一個 prompt 有 $K$ 個候選，$\mathbf z_g,\widehat{\mathbf z}_g$ 為參考分數與 RM 分數的組內中心化、單位化排序向量，組內 Spearman 相關 $\rho_g=\widehat{\mathbf z}_g^{\top}\mathbf z_g$，對 prompt 平均得 $\rho_{\rm pg}$。平方距離有精確恆等式：

$$\ell_g=\lVert\widehat{\mathbf z}_g-\mathbf z_g\rVert_2^2=2(1-\rho_g),\qquad L_{\rm rank}=\frac{1}{|\mathcal G|}\sum_g\ell_g=2(1-\rho_{\rm pg}) \tag{7,8}$$

![Eq. 7–8：rank error 與組內 Spearman 相關的精確關係。](../../../../asset/2026-12-24-CoTAG/cotag_eq7_11.png)

若把 RM 誤差拆成「prompt 級偏置＋候選級殘差」$\widehat r_{gi}=y_{gi}+b_c+e_{gi}$（取 $b_c$ 為該組誤差均值，拆分精確），則**凍結 RM 的誤差幾乎全在 $b_c$**，在組均值相減時被**精確消去**；而像素端 reward 的隨機性對每個候選獨立，**任何組級操作都消不掉**。再把「排序」與「GRPO 實際用的分數標準化」接起來：$P=I_K-\mathbf 1\mathbf 1^\top/K$、$\mathbf a(\mathbf r)=\frac{P\mathbf r}{s(\mathbf r)+\varepsilon_0}$、$s(\mathbf r)=\big(\lVert P\mathbf r\rVert^2/(K-1)\big)^{1/2}$，

$$\frac{\lVert\mathbf a(\widehat{\mathbf r})-\mathbf a(\mathbf y)\rVert_2}{\sqrt{K-1}}\ \le\ d(\widehat{\mathbf r})+\sqrt{2(1-\rho_g)}+d(\mathbf y) \tag{10}$$

其中方向差距 $d(\mathbf r)=\lVert\mathbf v(\mathbf r)-\mathbf z(\mathbf r)\rVert_2$、$\mathbf v=P\mathbf r/\lVert P\mathbf r\rVert$。再由 $\mathbf g=K^{-1}\sum_i a_i\mathbf h_i$（$\mathbf h_i$ 為 score-function 梯度）與 Cauchy–Schwarz：

$$\lVert\widehat{\mathbf g}-\mathbf g_y\rVert_2^2\ \le\ \Big(\tfrac1K\sum_i\lVert\mathbf h_i\rVert_2^2\Big)\,\frac{\lVert\widehat{\mathbf a}-\mathbf a_y\rVert_2^2}{K} \tag{11}$$

作者誠實指出這不是收斂保證（clipping、KL 錨點、分布偏移都會介入）。最終得到 **Code RM 准入準則**：

$$\rho_{\rm pg}^{\rm code}>\widehat\rho_{\rm pg}^{\rm pixel} \tag{12}$$

**校準實驗（Table 1）**在 2,000 個 prompt、每 prompt 4 個候選、每個候選渲染 20 次上驗證：組內 Spearman 0.7484→**0.8876**、優勢符號一致率 0.8364→0.9215、相對優勢誤差 0.4833→0.2476、**重渲染造成排序翻轉的比例 68.8%→0**、RM 誤差的 **98.0% 是 prompt 級偏置**。

![Table 1：校準實驗——同一批候選上，單次像素評分 vs Code RM 的 rank fidelity。](../../../../asset/2026-12-24-CoTAG/cotag_table1.png)

### 3.3 Code RM：一次性的 ListNet 排序蒸餾（3.2 節後半）

在 SFT policy 的 rollout 上，每個 prompt 4 個 rollout，**各渲染一次**並用像素老師（HPSv2／GenEval／OCR）打分，再以 listwise 的 ListNet 排序損失學一個「從頭訓練」的 Transformer（輸入＝文字 token＋攤平後的 BSQ 代碼，前加 [CLS]，16 層）：

$$\mathcal{L}_{\rm ListNet}=-\sum_g\sum_{k\in g}p_k^{*}\log p_k,\qquad p_k=\frac{\exp(f_k/\tau)}{\sum_{j\in g}\exp(f_j/\tau)} \tag{13,14}$$

$p_k^*$ 是像素老師分數的 softmax。規模：HPS RM 約 173k、OCR RM 約 39k、GenEval RM 約 10k 個標註 rollout。Render-Free GRPO 就是把 $r^{(k)}=R_{\rm code}(\mathbf x^{(k)},c)$ 代回 Eq. 2——**字面上就是 GRPO，decoder 不在迴圈裡**。

### 3.4 Code-Space MOPD：逐 token 多教師蒸餾（3.3 節）

單一 reward 專家只在自家維度最強（Table 3），所以要融合。每個 prompt 帶領域標籤、one-hot 路由到唯一教師 $T(c)$（HPS／OCR／GenEval），學生從自己的 rollout 出發，逐 token 優勢為截斷的教師—學生對數似然差：

$$\hat A_t={\rm clip}\Big({\rm sg}\big[\log\pi_{T(c)}(x_t)-\log\pi_\theta(x_t)\big],\,-\Delta,\,\Delta\Big),\quad \Delta=5 \tag{15}$$

$$\mathcal{L}_{\rm MOPD}=-\,\mathbb E_{c,\ \mathbf x\sim\pi_\theta}\Big[\sum_t\hat A_t\cdot\log\pi_\theta(x_t)\Big] \tag{16}$$

逐 token 的密集信號取代「每個軌跡一個 scalar」，因此不需組標準化，教師似然提供尺度，clip 穩定少數教師學生分歧大的 token。

![Fig. 2：CoTAG 全流程——(a) 一次性 RM 蒸餾：SFT rollout 渲染後由 Pixel RM 打分，ListNet 學 Code RM；(b) 第一階段：每個 reward 一個 Code RM，做 Render-Free GRPO 訓練專家；(c) 第二階段：領域路由教師對學生自己的 token 給逐 token log-likelihood，做 MOPD。](../../../../asset/2026-12-24-CoTAG/cotag_fig2.png)

## 實驗結果

**設定**：骨幹 UniAR-SFT（9B，BSQ 代碼，256 token，凍結 SD3 renderer 輸出 1024²），全參數微調；Stage 1 每個專家 16,000 步、$K=16$，lr $5\times10^{-6}$、KL 係數 $\beta=0.1$；Stage 2 MOPD 1,000 步，42,593 個帶標籤 prompt（BLIP3o-60k：一般 30k／OCR 9,999／GenEval 2,594）；實測在 8×H20。評測：HPSv2、DPG-Bench、GenEval、LongText-Bench、OneIG-Bench。

**Render-Free GRPO vs 像素 GRPO（Table 2）**：同超參數下，BLIP3o prompt 上 HPSv2 0.308→**0.311**、GenEval 0.820→**0.841**、DPG 84.18→**85.49**，都勝過像素版；換到 ShareGPT-4o prompt 分布，BLIP3o 上蒸餾的 Code RM 仍有效（HPS 0.310、DPG 85.36）。

![Table 2／Table 3：Render-Free GRPO 全面勝過配對的像素 GRPO；Table 3 的專家矩陣顯示單一 reward 只能在自家維度最強（GenEval、HPS 專家在文字渲染上退步）。](../../../../asset/2026-12-24-CoTAG/cotag_table2_3.png)

**Code-Space MOPD（Table 4）**：五個維度同時高於 SFT：HPSv2 0.298→0.310（+4.0%）、GenEval 0.811→0.834（+2.8%）、LongText 0.859→**0.873**、DPG 84.12→**85.57**、OneIG 0.752→**0.812（+8.0%）**；只有 OneIG 與 LongText 是全表最高，**HPSv2 仍低於 AR-DPO（0.315）**。成本分解：GRPO 迴圈約 45–50h／領域，RM 蒸餾 1.5–22.2h（隨資料量），新增領域成本固定約 50h；MOPD 融合 5h（<3%）。

![Table 4／Table 5：Code-Space MOPD 與各基線（渲染 vs 免渲染分組）；單一專家的成本分解。](../../../../asset/2026-12-24-CoTAG/cotag_table4_5.png)

**訓練曲線（Fig. 9，附錄）**：邊訓練邊**離線監控真實像素 HPSv2**（須另開 renderer）在 2,000→16,000 步間從 0.285 附近升到 0.305 左右後回落，**最後一步的監控值低於峰值**；而 Code RM 分數則持續緩升到 0.032。這是「RM 代理誤差被 drift 的 policy 利用」的一個輕微訊號，作者在文中也承認代理誤差可能被利用，但沒有深入分析。

![Fig. 9：Code-Space HPSv2 GRPO 的真實像素 HPSv2（左上，離線監控）與 Code RM 分數（右上）曲線；GenEval 與 OCR 專家的 Code reward 曲線。](../../../../asset/2026-12-24-CoTAG/cotag_fig9.png)

**成本（Fig. 4）**：單一 HPS 專家 283.8h→72.5h（3.9×）；三 reward 混合的完整管線 352.6h→175.7h（2.0×）。

![Fig. 4：訓練 wall-clock 對比（藍＝GRPO，橘＝RM 蒸餾，紅＝MOPD）。](../../../../asset/2026-12-24-CoTAG/cotag_fig4.png)

**擴展到九個 reward 領域（附錄 Table 9）**：ImageReward、Aesthetic、PickScore、CLIPScore、SpectraReward、UnifiedReward 等九個專家——各自在最相關維度最好，但**沒有一個能全面提升**，連 DPG 都多數低於 SFT 的 84.12。這其實是「單目標 reward → seesaw（此消彼長）」的量化證據，也說明了 MOPD 的必要性。

![Table 9：九個 reward 領域的單一專家矩陣——只有自家維度提升，其餘大多持平或退步。](../../../../asset/2026-12-24-CoTAG/cotag_table9.png)

**定性（Fig. 3）**：GenEval 的「四隻斑馬」基線常多一隻；DPG 的長 prompt（白天鵝＋三台監視器＋倒影）只有 CoTAG 同時滿足所有條件；OneIG 的品牌 logo「CL／Clara Luxe」CoTAG 與基線都大致正確；LongText 的招牌文字 CoTAG 的「Open Daily: 7 AM - 9 PM」較清楚。

![Fig. 3：定性比較——GenEval（四隻斑馬）、DPG（天鵝＋倒影＋三台監視器）、OneIG（品牌 logo）、LongText（招牌文字）。](../../../../asset/2026-12-24-CoTAG/cotag_fig3.png)

## 批判面與需注意之處

1. **單一 9B 骨幹**：作者自承「beyond a single 9B backbone remains future work」。UniAR 用 BSQ（無 codebook 學習問題），**VAR 的 next-scale（Infinity／STAR）、masked 生成（Muse／MAR）、VQGAN 類 codebook 是否同樣成立完全未知**——而 Code RM 是「從頭訓練的序列分類器」，對 token 結構（層級、空間合併維度）有隱性依賴。
2. **HPSv2 不是 SOTA**：Table 4 中 AR-DPO 0.315 高於 CoTAG 0.310，GenEval 0.834 也只與 Render Mixed GRPO／render-free mixed GRPO 持平；「lifts every dimension over SFT」成立，但「全面最佳」不成立。OneIG 的 +8.0% 是全表唯一亮點，卻沒有解釋為何單一維度對 MOPD 反應特別大。
3. **RM 蒸餾仍要渲染一次**：「render-free」是訓練迴圈免渲染，RM 標註仍需 173k 張圖各渲染一次。對 HPSv2 這類小資料域的 RM 蒸餾（22.2h）已佔專家總成本 30% 以上；真正「零渲染」的做法（直接用凍結 MLLM 讀圖當老師，如 Read It Back）沒有比較。
4. **步數不一致**：正文說 MOPD「1,000 steps」、Fig. 4 也寫 1,000 步，但附錄 Fig. 10 的 caption 寫「The run trains to 16,000 steps; the reported student is its 1,000-step checkpoint」——到底是「1,000 步就夠」還是「報告的是中途 checkpoint」，會直接影響「in a small fraction of the steps」的力度，需要澄清。
5. **RM 漂移／reward hacking 的證據只在一張圖**：Fig. 9 左上真實 HPSv2 在 11,000 步左右到峰後回落，而 Code RM 仍緩升——這正是「代理誤差被利用」的典型徵兆，但作者沒有做 RM 更新（refresh）或 hold-out 驗證曲線的對照。
6. **Code RM 誤差結構的前提**：「組內偏置 $b_c$ 精確消去」只在 **RM 是凍結且組內同 prompt** 時成立；MOPD 不使用組標準化（用教師似然當基準），所以 prompt 級偏置在 Stage 2 **不再被消去**，這部分沒有分析。
7. **領域標籤與 one-hot 路由**：MOPD 假設每個 prompt 有領域標籤；prompt 橫跨多域（例如同時含文字渲染與構圖）時只能歸一類，作者自承為限制。沒有比較「全教師平均（soft routing）」或「以 token 選擇教師」。
8. **基線未做超參數對齊**：附錄 A.3 說明所有基線共用 UniAR-SFT 初始化與同一 prompt pool、只換目標函數；像素 GRPO 的超參數直接沿用，**renderer 成本讓它無法開更大 batch／更多 rollout**，公平性需要額外的「等牆鐘時間」對照（論文的 3.9× 只比「單步」，未比「等預算」）。
9. **只報單次 run**：所有表格沒有 seed 變異或信賴區間（Table 1 的 bootstrap 只針對校準資料）。GRPO 類方法的 run-to-run 變異通常不小。
10. **LongText 增益小**（0.859→0.873），文字渲染專家（OCR）的教師是 OCR 分數——**專家的「自家維度」與評測維度高度重合**，存在評測與優化目標同源的風險（作者沒有做「不優化 OCR 的模型在 LongText 上的表現」作對照）。

## 延伸想法（對照你近期偏重的 EBT／JEPA／VAR／training-free／attention modulation／zero-shot）

1. **Code RM 當免費 verifier：zero-shot best-of-$N$ 與投機解碼**。Rank-fidelity 說明了「組內排序」才是 GRPO 真正用的信號，那麼同一個凍結 Code RM 可以直接搬到**推論端**：Infinity／VAR 每個尺度都抽 $K$ 個尺度代碼，用 RM 給「已生成 prefix＋新尺度」打分做 rerank（partial score），或在 EAAR 的二維接受準則（鄰域成員 × 機率質量）上再加一維「RM 排序」——**訓練完全不需要重做**。可測：RM rerank 對 GenEval 計數錯誤的修正率，對照隨機 rerank。
2. **離散代碼上的能量模型：RM $=-E$**。把 Code RM 視為「$E_\theta(\mathbf x,c)$ 的負值」，組內優勢 $\hat A^{(k)}\propto -(E(\mathbf x^{(k)})-E(\mathbf x^{(j)}))$ 就是**能量差分**；rank-fidelity 正好是「能量只需在組內保序」的可辨識性條件——與 repo 內 HyperIsing（Ising 耦合＋排序損失）與 CEqM 可以直接接。更進一步：把 RM 改寫成「hypernetwork 生成 pairwise 耦合」的 Ising 能量，就能用 **discrete Langevin／Gibbs 取樣**在代碼空間做 EBT 式推論，而不只是 rerank。可測：能量梯度的 Gibbs 取樣能否在 $N$ 步內超越 rerank。
3. **VAR 的逐尺度 credit assignment**。現在 reward 只有「序列末端一個 scalar」。可借 ReVARE 的尺度殘差 $\Delta_k=Z_k-{\rm sg}[P_k(Z_{k-1})]$ 把 RM 改成**逐尺度打分**：$r=\sum_k R_\phi(\mathbf x^{\le k})$，優勢就按尺度分派（在粗尺度給構圖 credit、細尺度給文字 credit）。若 RM 是 Transformer，**最直接的免訓練版本**是用同一 RM 對「在第 $k$ 尺度截斷」的序列打分，$\partial R/\partial k$ 即為尺度的邊際 reward——可用來決定在哪個尺度加長／加寬搜尋（配合 EAAR 的熵排程）。
4. **JEPA 當 code-space reward 的教師**。CoTAG 的老師池是 HPSv2／OCR／GenEval（都要渲染再打分）。可把凍結 V-JEPA 2.1／DINOv3 的**跨幀／跨視角特徵一致性**，或渲染圖與「以文字生成的第一幀」在 DINO 空間的距離當 reward，ListNet 蒸餾進代碼空間——這正是 WorldFlow 的「狀態決定結構、提示決定外觀」的離散版本。可測：以 JEPA 特徵距離為 reward 的專家，是否比 CLIPScore 專家更能提升 GenEval 而不傷 OneIG（CLIPScore 專家 OneIG 只有 0.686）。
5. **Attention modulation 版的 MOPD**。MOPD 的逐 token 優勢 $\hat A_t$ 是一個現成的「token 級重要性」；可以免訓練地把它當注意力偏置：在解碼時對 cross-attention 的 prompt token 加 $\lambda\,\mathrm{sg}[\log\pi_T(x_t)-\log\pi_\theta(x_t)]$ 的 logit 偏置（類似 repo 內 RigAttn／TACO-Zero 的「路由」思路），或按 $\hat A_t$ 調 per-token 的 attention scale（AlignVid 的 ASM）。可測：免訓練的 teacher-steering 能取得 MOPD 增益的幾成。
6. **組基準的替代：能量當 baseline**。GRPO 的 baseline 是組均值 $\bar r$；如果 Code RM 可解讀為能量，可用 $\hat A^{(k)}=-E(\mathbf x^{(k)})+\mathbb E_{\mathbf x'}[E(\mathbf x')]$（或凍結 EBM 的 $Z$ 估計）取代，**組內方差大的 prompt 自動降權**——這正是 Likelihood Is Not Sample Quality 的「能量＋熵」在 GRPO 裡的版本。
7. **Zero-shot 的 RM 遷移**。Table 2 顯示 BLIP3o 上蒸餾的 RM 在 ShareGPT-4o prompt 上仍有效。可測：把這個 RM 直接套到**別的 BSQ 骨幹（不同詞表大小／層級）**的 rollout 上——若「代碼空間的 reward」有跨模型共性，就能為新開源 VAR 模型提供免訓練的 verifier。

## 個人評價與意義

CoTAG 的價值不在於「又一個 RL 後訓練」，而在於**把一個被視為理所當然的工程依賴拆開**：視覺 AR 的 reward 一直綁在渲染上，但 GRPO 只用組內相對排序，而渲染恰恰是排序噪聲的來源。rank-fidelity 這個恆等式 $2(1-\rho_{\rm pg})$ 很簡單，卻乾淨地解釋了為什麼「凍結 RM 的偏置被組均值消掉、像素噪聲消不掉」（68.8% 的重渲染排序翻轉 vs 0），並給出一條可檢查的准入條件。對做 AR 視覺生成的人來說，這是一個「必須知道」的結果。

它的工程價值也很實際：3.9× 加速與「新增 reward 領域成本固定」讓多目標對齊第一次在 AR 上變得便宜，MOPD 的逐 token 蒸餾也證明 LLM 圈的工具可以原封不動搬過來。但它也留下了幾個很乾淨的可證偽缺口：單一骨幹、RM 漂移只有一張監控曲線、MOPD 步數自相矛盾、九個領域的 seesaw 沒有解釋。

對你的研究方向而言，**最值得帶走的三件事**是：(1) 「只需組內保序」等於一個**可學習能量函數的弱可辨識性條件**——與 HyperIsing／CEqM 接起來，就是「離散代碼空間上的 EBT」；(2) 凍結 Code RM 是**免費的推論端 verifier**，可直接用於 VAR 逐尺度 rerank、投機解碼與 best-of-$N$；(3) 逐 token 的 teacher–student gap 是一個**token 級、免訓練可得的注意力／logit 偏置信號**，是 attention modulation 與 training-free steering 的現成原料。

（引用狀態：2026-12-24 查詢，arXiv 發表 12 天，Semantic Scholar 限流未取得引用欄位，預期尚無公開引用。）

## 參考資料

[1] Chao Tang, Ye Tian, Qingyu Shi, Yueyi Sun, Tian Ye, Jianzong Wu, Wanggui He, Mushui Liu, Aixi Zhang, Jason Li, Hao Jiang, Yunhai Tong, *CoTAG: Post-Training Visual Autoregressive Models in Native Code Space*, arXiv:2612.20154v1 — https://arxiv.org/abs/2612.20154 ／ https://arxiv.org/html/2612.20154v1
[2] Code: https://github.com/Multimedia-Semantic-Analytics-Lab/CoTAG
[3] Keyu Tian, Yi Jiang, Zehuan Yuan, Bingyue Peng, Liwei Wang, *Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction*（VAR）, NeurIPS 2024, arXiv:2404.02905
[4] Jinheng Xie et al., *Infinity: Scaling Bitwise Autoregressive Modeling for High-Resolution Image Synthesis*, CVPR 2025
[5] W. Peng, L. Meng, Y. Cai, X. Zhuang, Y. Yang, R. Fang, C. Wu, J. Lin, Z. Wu, S. Bai, *Unified Multimodal Autoregressive Modeling with Shared Context-Visual Tokenizer Is Key to Unification*（UniAR）, ICML 2026
[6] Yue Zhao, Fuzhao Xiong, Nitesh V. Chuang, Saining Xie, *Image and Video Tokenization with Binary Spherical Quantization*（BSQ）, ICLR 2025
[7] Jiazheng Xu et al., *ImageReward*, NeurIPS 2023；Xiaoshi Wu et al., *HPSv2*, arXiv:2306.09341；Dhruba Ghosh et al., *GenEval*, NeurIPS 2023；Chang et al., *OneIG-Bench*, NeurIPS 2025
[8] Rohan Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*, ICLR 2024；W. Ma et al., *MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training*, arXiv:2606.30406
[9] Jiajun Liu et al., *Flow-GRPO: Training Flow Matching Models via Online RL*, NeurIPS 2025；D. Guo et al., *DeepSeek-R1*（GRPO 出處）, Nature 2025；Xue et al., *DanceGRPO*, arXiv:2505.07818；Jiang et al., *T2I-R1*, NeurIPS 2025；Geng et al., *X-Omni*, arXiv:2507.22058
[10] Tong et al., *Delving into RL for Image Generation with CoT: A Study on DPO vs. GRPO*, NeurIPS 2025（AR-DPO 基線）；Yuan et al., *AR-GRPO*, arXiv:2508.06924；Zhang et al., *ReasonGen-R1*, arXiv:2505.24875
[11] repo 內相關解析：Read It Back（arXiv:2607.11886）、VAR RL Done Right（arXiv:2601.02256）、DreamVAR（arXiv:2601.22507）、Code as Pixels（arXiv:2612.17346）、HyperIsing（arXiv:2611.37755）、EAAR（arXiv:2612.09566）、WorldFlow（arXiv:2612.35523）
