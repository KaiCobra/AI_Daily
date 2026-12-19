# AI Daily

## 2026-12-19｜The Jacobian Energy Deficit in Generative Modeling：把「生成有多難」寫成一個數——noise→image 映射的伸縮能量 $JE=\lVert J\rVert_F^2/d$，任務要的伸縮減去網路給的伸縮就是 JE deficit

> **今日一句話**：把所有 push-forward 生成模型（DDPM／SiT／iMF／BigGAN／Drifting）都看成一個映射 $G:z\mapsto x$，用雅可比矩陣的 Frobenius 能量 $JE_G(z)=\lVert J(z)\rVert_F^2/d\approx\frac{1}{dK}\sum_k\lVert v_k^\top J(z)\rVert_2^2$（8 個 Rademacher 探針、8 次反向傳播）量「這個噪聲附近被拉得多開」；把多模態資料從單模態高斯拉出來**需要**大伸縮，而網路有平滑性偏差**供給**小伸縮，兩者之差就是 JE deficit；三個旋鈕——挑低 JE 的噪聲（只動噪聲、1,000 步 pCN 搜尋就能修好爛圖，也能弄壞好圖）、讓模型供給更多 JE（更大、訓練更久、更多步數、CFG、correction、GAN truncation 全部讓 JE 上升且離訓練集更近）、讓資料「需要」更少 JE（WordNet 由粗到細條件化，SiT-S 的 FID@50K 從 96.3 降到 66.3；打亂標籤則完全沒有改善）——都降低 deficit。另外提出 **path stretch** $S(z_0,z_1)=\sqrt{dV}\int_0^1\lVert J_{\phi\circ D}(z_t)u\rVert_2\,dt$，在**訓練任何生成器之前**就預測 20 個 iFID 排行榜 autoencoder 的 SiT-XL FID，LOO Spearman 0.79（iFID 本身 0.76）；CFG 則被推導成「放大類別後驗共變異數」的線性化項 $\sigma^2J_\omega=C_c+w(C_c-W)-wB$。（Konpat Preechakul、Jorge Diaz Chao、Donghoon Ahn、Runqian Wang、A. Sophia Koepke、Nicolas Dufour、Alexei A. Efros，UC Berkeley／TUM／Tübingen／Kyutai，arXiv:2612.27729v1，37 頁 38 圖，程式碼 https://github.com/konpatp/je-deficit ）[1] [2] [3]

![Fig. 1：JE deficit 示意。左：任務要求把單模態噪聲推到兩個模態，中間必須「撕開」，所需 JE 大；右：平滑網路供給的 JE 較小，輸出攤進模態之間的空隙。](../../../../asset/2026-12-19-JEDeficit/jed_fig1_teaser.png)

## 論文基本資料

- **題名**：*The Jacobian Energy Deficit in Generative Modeling*。[1]
- **作者／單位**：Konpat Preechakul\*、Jorge Diaz Chao\*（共同一作）、Donghoon Ahn（核心貢獻）、Runqian Wang、A. Sophia Koepke、Nicolas Dufour、Alexei A. Efros（通訊／指導，BAIR）。單位為 UC Berkeley、Technical University of Munich (MCML)、University of Tübingen（Tübingen AI Center）、Kyutai。[1] [2]
- **作者背景**：Preechakul 是 Diffusion Autoencoders（CVPR 2022）作者；Donghoon Ahn 是 Perturbed-Attention Guidance（ECCV 2024）與 Correction Training（arXiv 2610.14136）作者；Nicolas Dufour（Kyutai）是擴散數值取樣方向的作者；Efros 為 Berkeley BAIR 視覺生成權威。作者群同時覆蓋「分析型」與「推論技巧型」研究，這也是本論文能同時談 theory 與 sampler 的原因。[2] [5] [6]
- **正式 venue／審查狀態**：arXiv:2612.27729v1，cs.CV，2026-12-17 提交（僅兩天前），尚無會議資訊，屬預印本。[1]
- **程式碼／權重**：GitHub `konpatp/je-deficit`（含 `measure/`、`noise_search.py`、`reproduce.py`、`registry.json`，宣稱可用保存的測量重現所有圖，並提供可在自訂生成器上跑的 JE 估計器）；Hugging Face `konpat/je-deficit` 放 26 個條件化模型與 label maps。repo 於 2026-12-13 建立，目前 1 star。[3] [7]
- **引用狀態**：OpenAlex 以標題搜尋於 2026-12-19 尚未回報此文（發表僅 2 天）。以下「相關研究」以論文參考文獻與 repo 既有文章為依據。

## 為何選它

本日從 arXiv cs.CV 2026-12-14 至 12-17 的新投稿（以 image generation、diffusion、autoregressive、flow matching、training-free、energy-based、JEPA、attention、world model 等關鍵字檢索），加上 Hugging Face Daily Papers 近 60 篇，與 repo 既有 255 篇解析交叉篩選。候選包括：

- **The Jacobian Energy Deficit**（2612.27729，UC Berkeley）。
- **Self-Sparsifying Representations in JEPA（S²-JEPA）**（2612.29447，MBZUAI，ICLR 2027）：依 loss 曲率自適應放寬稀疏度，在約 96% 稀疏度下比固定稀疏訓練多 14.4 分，碼檢索快 11.4×。
- **Inside a Visual Token: Walsh Amplitudes（WalshDeg2）**（2612.29435）：不把 BSQ 各位元當獨立，而用二階 Walsh 振幅修正視覺 token 的聯合機率。
- **AutoFlow**（2612.29152）：在凍結 LM 上加條件 normalizing flow head 做「next-vector prediction」。
- **Joint Discrete Diffusion**（2612.29437，哥本哈根大學，ICLR 2027）：凍結擴散骨幹上加 CRF head 建模聯合 token 分佈。
- **C-Looped-DiTs**（2612.23492，Adobe／UCLA，Shufan Li）：壓縮後再 loop，採樣計算量降 40%。

選 JE deficit 有三個理由。第一，它命中的是「energy」這條線的**概念層面**：不是 energy-based model 本身的能量函數，而是把「生成器雅可比被拉伸多少」當成能量，能跟 repo 已寫過的 CEqM、EBR、HyperIsing、Likelihood-FreeEnergy 互補。第二，Efros 組＋Preechakul 的組合代表品質保證，且文中幾乎每個結論都有跨四個模型族群的實測。第三，論文的「挑低 JE 噪聲」本質是一個**training-free 的推理端旋鈕**，而 path stretch 是一個 **zero-shot 的 latent 空間評估器**，非常適合拿來激發新想法（見文末）。

## 背景／相關研究

**Push-forward 生成與 Lipschitz 需求。** DDPM（Ho et al. 2020）[16]、Score SDE（Song et al. 2021）[26]、Flow Matching（Lipman et al. 2023）[17]、Consistency／Shortcut／MeanFlow、GAN、Drifting（Deng, Li, Du, He, NeurIPS 2026）都可以寫成 $G:z\mapsto x$。Issenhuth et al.（ICML 2023）[23]、Tanielian et al.（ICML 2020）[28]、Salmona et al.（NeurIPS 2022）[25] 都指出：把高斯推到分離的模態需要很大的 Lipschitz 常數；Gao et al.（2026）[13] 進一步指出擴散流的 Lipschitz 常數隨噪聲下降指數成長，這正是少步蒸餾難的原因。

**GAN 的平滑正則化正好相反。** 權重裁切、spectral normalization（Miyato 2018）[24]、gradient penalty（Gulrajani 2017）[12]、BigGAN 對 generator 的 SN（Brock 2019）[11]、StyleGAN 的 path-length regularization（Karras 2020）[20]、Jacobian clamping（Odena 2018）[27] 都在**抑制**伸縮。論文據此提出反問：多模態資料的生成器需要的其實是「夠銳」，而不是「夠平滑」。

**噪聲選擇。** BigGAN 的 truncation trick（從截斷常態取樣）[11]、「好種子」（Xu et al., WACV 2025）[29]、Golden Noise（Zhou et al., ICCV 2025）[31]、inversion stability（Qi et al., 2024）[22]、local intrinsic dimension（Sobieski et al., NeurIPS 2026）[27a]、weight sensitivity、ODE solver disagreement（Kong et al., ICLR 2026）[18]、mode interpolation 幻覺（Aithal et al., NeurIPS 2024）[8] 都在挑好噪聲。作者不自稱提出新選擇器，而是給它們一個共同解釋：好噪聲落在 **低 JE 盆地**，遠離模態之間的「決策帶」。最接近的量是 Polarity sampling（Humayun, Balestriero, Baraniuk, CVPR 2022）[15]，它用 generator 的 local volume change（$\log|\det J|$）的冪次重加權噪聲——JE 和它的差別在於「伸縮」與「體積」的不同（見 3.2）。

**CFG 為什麼有用。** CFG（Ho & Salimans 2022）[14]、Perturbed-Attention Guidance（Ahn et al., ECCV 2024）[7a]、Smoothed Energy Guidance（Hong, NeurIPS 2024）[14a]、guiding with a bad version of itself（Karras et al., NeurIPS 2024）[19]、有限區間引導（Kynkäänniemi et al., NeurIPS 2024）[21]、CFG++（Chung et al., ICLR 2025）[10] 等。repo 內也有 **VMG（Guidance as Variance Matching，2611.34801）**、**Residual Guidance（2611.32820）**、**Attention-Scoped Guidance（2609.37492）**、**VAGS（2605.15661）**。JE 給了一個統一的幾何說法：guidance 把平滑網路缺的伸縮補回來，而且**對高 JE 的噪聲作用最強**。

**Repo 內相近主題。** **Sphere Encoders（S3，2612.06311）**：用球面幾何把一步生成的監督換成自我壓縮；**Dino Forcing Flow Models（2610.11751）**：預測 DINO 特徵再反過來條件化；**VPred-PCA（2026-11-17）**：分析預測目標的頻寬與 effective rank；**Likelihood Is Not Sample Quality（2612.07252）**：把「能量低＝樣本好」拆成「能量＋熵」；**TAUE（2511.02580）**：training-free noise transplant。JE deficit 與它們都能對話：JE 與 likelihood 也是**不同的東西**，但方向恰好相反——高 likelihood 偏向平淡背景，高 JE 偏向模態交界的失敗圖。

## 核心貢獻

1. **一個可量測的單一量**：Jacobian Energy，Hutchinson 估計只需 $K=8$ 次反向傳播（對輸入），跨 DDPM、一步擴散（iMF）、GAN、Drifting 都適用。
2. **提出 JE deficit 假說**：任務需求（模態數 × 模態分離程度）與網路供給（容量、訓練、推論技巧）之差解釋「為何難訓練、為何要很多步、為何 guidance 有用」。
3. **三個可操作的旋鈕**：噪聲端（低 JE 選噪聲，純推理端）、模型端（讓供給上升的技巧都已被驗證）、資料端（更細且語意一致的分類條件）。
4. **Path stretch**：在 latent 空間、用 decoder 的鄰居插值路徑來**預測生成 FID**，不用訓練任何生成器；並發現 decoder JE 與 generator JE 呈負相關（Spearman −0.70 左右）。
5. **CFG 的 Jacobian 推導**：在 ideal denoiser＋Tweedie 假設下，把 guidance 對單步伸縮的影響拆成「後驗共變異數放大項」與「類別均值差縮減項」。

## 技術方法

### 3.1 Jacobian Energy 的定義與估計

以輸出維度 $d$、雅可比 $J(z)=\partial G(z)/\partial z$，奇異值 $\sigma_i$：

$$
JE_G(z)=\frac{1}{d}\lVert J(z)\rVert_F^2=\frac{1}{d}\sum_i\sigma_i^2\approx\frac{1}{dK}\sum_{k=1}^{K}\lVert v_k^\top J(z)\rVert_2^2,\qquad v_k\sim\{\pm1\}^d,\ K=8 .
$$

這個量是「對輸入做單位變動，輸出座標平均被推多遠的平方」。舉例（Fig. 4）：$\sigma=(1,1)$ 時 $JE=1$；純伸縮 $\sigma=(2,0.5)$ 時 $JE=2.125$，但 $\log|\det J|=\log 1=0$；等比放大 $\sigma=(2,2)$ 時 $JE=4$、$\log|\det J|=1.39$。**likelihood 只看到體積，看不到「一邊拉長一邊壓扁」**，這就是 JE 與 polarity sampling／NLL 的分野。[1]

![Fig. 4：JE 同時捕捉「伸縮」與「放大」，而 log|det J|（likelihood）只捕捉放大。](../../../../asset/2026-12-19-JEDeficit/jed_fig4_stretch_vs_logdet.png)

對非單位共變異數的輸入（例如 Drifting 的離散碼 $s=\sum_{j=1}^{32}e_{c_j}$）推廣為

$$
JE_\Sigma(w)=\frac{\mathrm{tr}\big(J(w)\Sigma_{\mathrm{in}}J(w)^\top\big)}{d_{\mathrm{out}}},\qquad
JE_\Sigma(z,s)=\frac{\sqrt{\lVert J_z\rVert_F^2+\lVert J_s\Sigma_s^{1/2}\rVert_F^2}}{d_{\mathrm{out}}} .
$$

### 3.2 為什麼任務「需要」高 JE

以線性插值路徑 $x_t=t\,x_1+(1-t)z$ 定義時刻 $t$。理想終點預測為 $\hat x_1^*=\mathbb E[x_1\mid x_t]$，理想速度為 $v^*(x_t)=(\hat x_1^*-x_t)/(1-t)$。作者在附錄 A.1 推導出一個很漂亮的「單位換算」性質：不管網路預測速度、噪聲還是終點，預測目標的雅可比都會在 $t\to1$ 時像 $1/(1-t)$ 一樣爆掉，但換到終點空間誤差後乘上 $1-t$ 就**抵銷**了。具體地，步長 $h$ 的 Euler 更新可以寫成

$$
\hat x_{t+h}(x_t)=x_t+h\,\hat v(x_t)=(1-\lambda)\,x_t+\lambda\,\hat x_1(x_t),\qquad \lambda=\frac{h}{1-t}\le 1 ,
$$

也就是每一步只加入 $\lambda$ 份的終點預測，以及 $\lambda\delta_{x_1}$ 份的終點誤差。多步採樣的總映射是各步雅可比之積 $J=A_K\cdots A_1$，因此「伸縮可以在很多小步裡累積」，這解釋了為什麼少步模型更吃力、多步模型更容易。

### 3.3 網路「供給」低 JE：平滑性偏差與 JE$\Delta$

網路傾向先學低頻、學平滑（Rahaman 2019）[21a]；ReLU 網路即使未訓練也偏向低頻函數（Teney et al., CVPR 2024）[28a]。作者把這個偏差量化為「訓練真正加進去的伸縮」：假設 $u_\theta\approx0$ 起步（殘差塊近單位），一步模型 $x=z-u_\theta(z)$ 的 $J\approx I$，則

$$
JE_\Delta(z)=\frac{\lVert J(z)-I\rVert_F^2}{d}=\frac{\lVert J(z)\rVert_F^2-2\,\mathrm{tr}\,J(z)+d}{d}.
$$

在 iMF-XL/2 上 $\mathrm{median}(\mathrm{tr}\,J/d)=0.58$ 而 $JE\approx10$，所以 $JE_\Delta$ 與 $JE$ 對 100,000 個噪聲的排序 Spearman 為 0.9996——**「訓練學到的伸縮」與「最終映射的伸縮」排序幾乎相同**。

### 3.4 推論技巧＝提高供給：CFG 的雅可比線性化

設 $x=x_1+\sigma\varepsilon$，理想 denoiser $D(x)=\mathbb E[x_1\mid x]$，Tweedie 給出 $\partial D/\partial x=\mathrm{Cov}[x_1\mid x]/\sigma^2$。用全共變異數定律對類別後驗 $p(c'\mid x)$ 分解：

$$
\mathrm{Cov}[x_1\mid x]=\underbrace{\mathbb E_{c'\mid x}\mathrm{Cov}[x_1\mid x,c']}_{W}+\underbrace{\mathrm{Cov}_{c'\mid x}\mathbb E[x_1\mid x,c']}_{B}.
$$

令 guidance $D_\omega=D_c+w(D_c-D_u)$、$w=\omega-1$、$C_c=\mathrm{Cov}[x_1\mid x,c]$，在理想 denoiser、$D_u$ 為後驗混合、小步長三個假設下一階展開得

$$
\sigma^2J_\omega=C_c+w(C_c-W)-wB .
$$

$B$ 半正定、張在「類別均值之差」的方向上，所以 guidance 在這些方向上**只會降低伸縮、甚至變成壓縮**；$w(C_c-W)$ 則在「類別 $c$ 仍有較多未解析變異」的地方提高伸縮。這個推導解釋了 Fig. 9 的現象：**CFG 對高 JE 噪聲改得更多**（它們靠近模態轉換處，正是需要被「推一把」的地方），並用 interpolation（Fig. 8）展示：不加 CFG 時豹從側面慢慢變形成正面，加了 CFG 會「啪」地切換。

### 3.5 資料端：path stretch 與條件化

給 decoder $D$、Inception 特徵 $\phi$，令 $F=\phi\circ D$。取編碼空間的鄰居 $z_0,z_1$、直線 $z_t=(1-t)z_0+tz_1$、單位方向 $u=(z_1-z_0)/\lVert z_1-z_0\rVert_2$：

$$
S(z_0,z_1)=\sqrt{dV}\int_0^1\lVert J_F(z_t)\,u\rVert_2\,dt,\qquad \bar S=\mathrm{median}_{(z_0,z_1)}S(z_0,z_1),
$$

其中 $V$ 是每座標的平均變異數，$\sqrt{dV}$ 讓它在 latent 整體縮放下不變。離散版用 $M=8$ 段折線：$\hat S_i=\frac{r}{\delta_i}\sum_{j=1}^{M}\lVert f_j-f_{j-1}\rVert$。它是 StyleGAN perceptual path length 的「未平方、取中位數」版本，而且是**在 feature 空間量插值路徑的總長**，不需要訓練生成器，每個 autoencoder 只需約 45,000 次 decoder/feature 前向。

條件化端：以 WordNet 階層 $\text{entity}\supset\text{living thing}\supset\text{animal}\supset\cdots\supset1000$ 類，每個深度各訓一個 SiT-S/2（400k updates），觀察「越具體的條件 ⇒ 中位數 JE 與 FID 同步下降」，並用**打亂標籤**與 **iBOT 特徵聚類**做對照。

### 3.6 Training-free 的噪聲搜尋

對凍結生成器，以預條件化 Crank–Nicolson 提案 $z'=\sqrt{1-\beta^2}\,z+\beta\varepsilon$（保持高斯性），每步抽 8 個提案、保留 8-probe JE 最低（或最高）者，$\beta=0.025$、1,000 步。**只動噪聲、不動權重**，就能把圖「往低 JE 修」或「往高 JE 弄壞」（Fig. 3）。

## 實驗結果與性能指標

**噪聲端（Sec. 3、Fig. 3、Fig. 5）。** 七個生成器（SiT-B/2 兩種步數、iMF-B/2、iMF-XL/2、BigGAN-deep、GAT-XL/2、Drifting-B/L）按類內 JE 十分位排序：每一族都是 **JE 越高、離最近訓練圖（DreamSim）越遠、precision 越低**；FID-10k 在 SiT 與 iMF 是第 1 十分位最低，在 GAN 與 Drifting 是中間分位（4–6）最低（多樣性權重造成 U 形）。與其他指標比較（附錄 B.2）：在 guided SiT-B/2 上，likelihood 其實把 typical／atypical 分得至少一樣好（0.024 vs 0.017），但 **likelihood 偏向平淡背景**，JE 則不然；inversion stability 與 likelihood 高度相關（類內 median Spearman 0.88）。

![Fig. 3：在噪聲空間往低 JE 走會修好圖，往高 JE 走會弄壞圖（iMF-XL/2，1000 步 pCN 搜尋）。](../../../../asset/2026-12-19-JEDeficit/jed_fig3_noise_search.jpg)

![Fig. 5：四種模型族群中，低 JE 噪聲產生的圖都離最近訓練圖更近。](../../../../asset/2026-12-19-JEDeficit/jed_fig5_deciles.png)

**模型端（Sec. 4、Fig. 7、Fig. 8、Fig. 9）。** 更大／訓練更久的模型 JE 更高：SiT-B/2 訓練 500k updates 時的中位數 JE 已高於 SiT-S/2 訓練 2M updates，FID-10k 為 **35.2 vs 44.7**。固定權重下，步數（SiT 5→50）、CFG 強度（1.5、2、3、4、8）、correction 迭代數 $K=0..4$、GAN truncation $\psi=0.3$ 都讓 JE 上升、DreamSim 距離下降。高 JE 噪聲受益於額外步數最多：iMF-XL/2、Shortcut-XL、SiT-B/2 上，最高 JE 群比最低 JE 群分別多降 0.0171、0.0103、0.0127（95% bootstrap 區間皆不含 0）。

![Fig. 7：更好的生成器「伸縮更多」。橫軸中位數 JE，縱軸到最近鄰訓練圖的 DreamSim 距離。](../../../../asset/2026-12-19-JEDeficit/jed_fig7_supply.png)

![Fig. 8：CFG 把漸變變成跳變。SiT-B/2 在兩個低 JE 噪聲的球面插值上，$w=1$ 時平滑變形，$w=8$ 時銳利切換。](../../../../asset/2026-12-19-JEDeficit/jed_fig8_cfg_snap.jpg)

![Fig. 9：CFG 對高供給 JE 噪聲的改變量更大（SiT-B/2，10,000 噪聲）。](../../../../asset/2026-12-19-JEDeficit/jed_fig9_cfg_vs_je.png)

**資料端（Sec. 5、Fig. 10、Fig. 12）。** 在 20 個 iFID 排行榜 autoencoder 上，path stretch 預測 SiT-XL 發表的 unguided FID 的 LOO Spearman 為 **0.79**（SiT-B 0.81），iFID 本身是 0.76（0.75）；改用全方向 $\lVert J_F\rVert_F/\sqrt d$ 反而差很多（許多方向離開資料流形）。decoder 在真實圖上的 JE 越高，generator JE 越低：SiT-XL 像素空間 Spearman **−0.705**（以 FID 調整後 −0.744），SiT-B −0.714（−0.741）。條件化：WordNet 深度從 0 到 1000 類，SiT-S 的中位數 JE 與 FID@50K 同步下降，**FID 96.3 → 66.3**；打亂標籤（類別大小相同）則 FID 幾乎不動（Spearman −0.77），iBOT 特徵聚類同樣有效（Spearman 0.94）。Table 4 亦給出 path stretch 與條件層級的 Spearman。

![Fig. 10：path stretch 在訓練生成器之前就能預測生成 FID（20 個 autoencoder）。](../../../../asset/2026-12-19-JEDeficit/jed_fig10_path_stretch_fid.png)

![Fig. 12：越具體且語意一致的條件，JE 與 FID 越低；打亂標籤則無效。](../../../../asset/2026-12-19-JEDeficit/jed_fig12_conditioning.png)

**鎖定時間（附錄 E）。** 在像素空間 T2I 模型 MiniT2I-B/16（GenEval 553 個提示 × 200 噪聲）上，**高 JE 噪聲鎖定更晚**，容易出現兩個紅蘿蔔、湯匙朝向互相競爭之類的結果；扣掉對比度、細節、亮度、飽和度等簡單圖像統計量後，SiT、JiT 也呈同樣趨勢。

## 限制與誠實的地方

作者在結論中主動列出：沒有直接量到「真實資料需要的 JE」；沒有證明「單獨提高 JE 就會變好」；評估集中在 ImageNet；低 JE 選噪聲是**拿多樣性換保真度**。附錄 B.2 也承認在 guided SiT-B/2 上 likelihood 分典型與非典型的能力不輸 JE。Drifting 的離散碼只能「排序」不能量大小（換一個碼的實際影響只有導數預測的 0.016–0.028 倍）。論文也明確說明用了 ChatGPT／Claude 協助部分實驗、寫作與製圖，作者已審閱結果。

## 個人評價與意義

這篇的價值在於「把很多老經驗收斂到一個可算的數」。GAN truncation、好種子、CFG、更多步數、更好的 VAE、更細的 caption，以前都是各自有解釋的獨立技巧；JE 給了一個幾何上很直觀的共同分母：**生成 = 把一團平滑的高斯「撕開」成多個模態，網路天生不喜歡撕，所有讓它撕得開的設計都會改善圖像。** 它和 likelihood 的對比（Fig. 4）尤其重要——伸縮與體積是兩件事，這正好呼應 repo 裡 Likelihood-FreeEnergy 那篇「likelihood 不等於樣本品質」。

我認為比較可議論的地方有三個。第一，CFG 的線性化推導假設 denoiser 理想、$D_u$ 是後驗混合，而 trained CFG 只是近似，所以它解釋「方向」比「大小」可靠。第二，path stretch 只用鄰居對與 8 段折線，對大 latent（如 100k 維）可能低估尖峰；不過它已經贏過 iFID，實用性很夠。第三，JE 在輸出單位裡計算，對比度高的圖 JE 天然偏大（附錄 E 也承認），所以比較 JE 時要固定解析度與條件。

### 延伸想法（結合 Energy-based、JEPA、VAR、attention modulation、training-free、zero-shot）

1. **把 JE 當 energy function 用**：現在 noise 搜尋用的是 1,000 步 pCN + 8 probes（1,000 步 × 8 提案 × 8 probes ≈ 6.4 萬次對輸入的反向傳播）。既然 $JE_\Delta$ 與 $JE$ 排序幾乎一致，可以把「低 JE」寫成一個小 energy head（例如對若干 Rademacher 探針做 MetaViT 式的 learned energy），一次前向預測，做成真正的 zero-shot 噪聲選擇器——這正好接上 repo 的 EBR、HyperIsing。
2. **VAR 的逐尺度 JE**：VAR 是 $p(R_1,\dots,R_K\mid c)=\prod_k p(R_k\mid R_{<k},c)$，可以定義第 $k$ 個尺度 logits 對其採樣噪聲（gumbel／BSQ bit noise）的雅可比能量 $JE_k$。ReVARE 發現殘差在 S3–S4 達峰；推測高 JE 尺度就是「模態分岔」的尺度，可以在那裡多給溫度或做 CFG 式外推，在其他尺度少算。
3. **JEPA 的 JE**：JEPA 目標是潛在空間預測 $\hat z_{t+1}=P_\phi(sg(E(x_t)))$，訓練時幾乎被 stop-gradient 與 EMA 平滑掉。用本論文的方法量 predictor 的 $JE_P$，可以檢驗「JEPA 崩潰是不是 predictor 過平滑」的假說；Short-Hops、DPC 提到的長程失敗，也可能出現在 predictor 的 JE 隨 hop 數暴增的地方。
4. **Attention modulation 的 JE 讀法**：CFG 推導裡的 $\sigma^2J_\omega=C_c+w(C_c-W)-wB$ 說明「引導」在數學上就是「改變後驗共變異數的譜」。ASG、VMG 這類空間化或變異數匹配的 guidance，可以改問：在每個 spatial token 上量局部 JE，只在低共變異數、高伸縮的地方加 guidance？
5. **One-step 模型的 JE 補償**：$JE_\Delta$ 是「訓練要學的伸縮」。可以在蒸餾時加一個 loss $\lambda\cdot\mathrm{ReLU}(JE_{\text{target}}-JE_\theta)$（例如以 few-step teacher 的 $JE$ 為目標），把平滑性偏差變成顯式的監督。Sphere Encoders 的「四步自我壓縮」也適合同樣量測。
6. **Training-free 的 adaptive noise search**：pCN 搜尋 1,000 步太貴，但 Fig. 3 說明只改噪聲就能修圖。可以把 pCN 換成「低秩子空間裡的 Lanczos 方向」（只需 $Jv$、$J^\top u$ 幾次），或只在 SD3 這類 T2I 模型的第一步做搜尋，再接上 Golden Noise 風格的學習式選擇器。
7. **Path stretch 當 zero-shot VAE 篩選器**：對新 VAE（例如 NoLA VAE、TerraZoom-RAE 那類）訓練前先算 $\bar S$，再決定要不要燒 GPU 訓練 SiT-XL；這個想法跟 repo 的 VPred-PCA（頻寬）可以互補成「latent 空間的兩把尺」。

## 參考資料

[1] Preechakul K., Diaz Chao J., Ahn D., Wang R., Koepke A. S., Dufour N., Efros A. A. *The Jacobian Energy Deficit in Generative Modeling*. arXiv:2612.27729, 2026. https://arxiv.org/abs/2612.27729
[2] 專案頁面. https://jedeficit.konpat.me
[3] 程式碼. https://github.com/konpatp/je-deficit ; 權重 https://huggingface.co/konpat/je-deficit
[5] Correction Training for Diffusion Models. arXiv:2610.14136. https://arxiv.org/abs/2610.14136
[6] On the spectral properties of generative denoiser Jacobians（Graikos, Jojic, Samaras）. arXiv:2609.36210. https://arxiv.org/abs/2609.36210
[7] GitHub API 查詢 `konpatp/je-deficit`（建立時間、內容）。
[7a] Ahn D. et al. Self-rectifying diffusion sampling with perturbed-attention guidance. ECCV 2024.
[8] Aithal S. K. et al. Understanding hallucinations in diffusion models through mode interpolation. NeurIPS 2024.
[10] Chung H. et al. CFG++: Manifold-constrained classifier free guidance for diffusion models. ICLR 2025.
[11] Brock A., Donahue J., Simonyan K. Large scale GAN training for high fidelity natural image synthesis (BigGAN). ICLR 2019.
[12] Gulrajani I. et al. Improved training of Wasserstein GANs. NeurIPS 2017.
[13] Gao W. et al. A quantitative approximation framework for flow distillation in diffusion models. arXiv:2606.03820, 2026.
[14] Ho J., Salimans T. Classifier-free diffusion guidance. 2022.
[14a] Hong S. Smoothed energy guidance. NeurIPS 2024.
[15] Humayun A. I., Balestriero R., Baraniuk R. Polarity sampling: quality and diversity control of pre-trained generative networks via singular values. CVPR 2022.
[16] Ho J., Jain A., Abbeel P. Denoising diffusion probabilistic models. NeurIPS 2020.
[17] Lipman Y. et al. Flow matching for generative modeling. ICLR 2023.
[18] Kong I. et al. Error as signal: stiffness-aware diffusion sampling via embedded Runge–Kutta guidance. ICLR 2026.
[19] Karras T. et al. Guiding a diffusion model with a bad version of itself. NeurIPS 2024.
[20] Karras T., Laine S., Aittala M., Hellsten J., Lehtinen J., Aila T. Analyzing and improving the image quality of StyleGAN. CVPR 2020.
[21] Kynkäänniemi T. et al. Applying guidance in a limited interval improves sample and distribution quality in diffusion models. NeurIPS 2024.
[21a] Rahaman N. et al. On the spectral bias of neural networks. ICML 2019.
[22] Qi Z. et al. Not all noises are created equally: diffusion noise selection and optimization. arXiv:2407.14041, 2024.
[23] Issenhuth T., Tanielian U., Mary J., Picard D. Unveiling the latent space geometry of push-forward generative models. ICML 2023.
[24] Miyato T. et al. Spectral normalization for generative adversarial networks. ICLR 2018.
[25] Salmona A., De Bortoli V., Delon J., Desolneux A. Can push-forward generative models fit multimodal distributions? NeurIPS 2022.
[26] Song Y. et al. Score-based generative modeling through stochastic differential equations. ICLR 2021.
[27] Odena A. et al. Is generator conditioning causally related to GAN performance? ICML 2018.
[27a] Sobieski B. et al. Local intrinsic dimension unveils hallucinations in diffusion models. NeurIPS 2026.
[28] Tanielian U., Issenhuth T., Dohmatob E., Mary J. Learning disconnected manifolds: a no GAN's land. ICML 2020.
[28a] Teney D. et al. Neural redshift: random networks are not random functions. CVPR 2024.
[29] Xu K., Zhang L., Shi J. Good seed makes a good crop: discovering secret seeds in text-to-image diffusion models. WACV 2025.
[31] Zhou Z. et al. Golden noise for diffusion models: a learning framework. ICCV 2025.
[75] Xu T. et al. Making reconstruction FID predictive of diffusion generation FID (iFID). arXiv:2603.05630, 2026. https://arxiv.org/abs/2603.05630
[SiT] Ma N. et al. SiT: Exploring flow and diffusion-based generative models with scalable interpolant Transformers. ECCV 2024.
[iMF] Geng Z. et al. Improved mean flows. CVPR 2026.
[Drifting] Deng M., Li H., Li T., Du Y., He K. Generative modeling via drifting. NeurIPS 2026.
