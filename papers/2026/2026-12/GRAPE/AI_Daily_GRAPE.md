# AI Daily

## 2026-12-31｜GRAPE：免反轉 flow 編輯亂改原圖，錯在「兩支速度在不同狀態下評估」與「步長跟著噪聲排程而非編輯進度」——把兩個條件放到同一個 $s_i$ 上算 $u^{\rm GA}=v_{\rm src}(s_i)-v_{\rm tgt}(s_i)$（可證明 $\propto\nabla_z\log\frac{p_\sigma(s_i\mid c_{\rm tgt})}{p_\sigma(s_i\mid c_{\rm src})}$），再用「乾淨狀態進度參照」只加長落後的那一步，SD3 上 Structure Distance 10.99→6.54（$\times10^{-3}$，CLIP-T 26.48→26.56）、PSNR 26.99→29.78，NFE 132→99、4.50→3.41 秒／張，10 步版本就贏過 FlowEdit 完整 33 步

> **今日一句話**：FlowEdit 把「反轉」省掉了，但每一步其實做了兩個未經審視的選擇：**在哪裡**算兩支條件速度、**走多遠**。第一，$v_{\rm src}$ 在 $q_i$ 上算、$v_{\rm tgt}$ 在 $p_i$ 上算，兩個狀態相差 $\sigma_i(z_i-x_{\rm src})$，所以差值裡混進了「對狀態差的去噪響應」——姿勢、背景被順手改掉。把兩支都拿到**當前編輯的同一個噪聲觀測** $s_i$ 上，條件無關項 $-\frac{x}{1-\sigma}$ 相互抵消，剩下的是密度比梯度 $\frac{\sigma}{1-\sigma}\nabla\log\frac{p_\sigma(s\mid c_{\rm tgt})}{p_\sigma(s\mid c_{\rm src})}$（就是 FlowEdit 分解裡的第一項「steering」，但少了不該有的 source-field correction）。第二，編輯進度前半段只完成約 15%（FlowEdit）／24%（GA field），大部分改動擠在最後的低噪聲步；GRAPE 用單步 target 乾淨預測造出「排程應有的進度參照」，只沿同一方向把落後的步長拉長（上限 $M\ell_i$）。兩者合起來：免訓練、免反轉、免遮罩，每步 3 次網路評估（FlowEdit 4 次），在 SD3／FLUX.1-dev／Qwen-Image 三個 rectified-flow 骨幹上都把「改對」與「保真」的帕累托前沿往左上推。（Useok Choi、Sunyoung Jung、Seong Jae Hwang，延世大學 MICV Lab，ICLR 2027 正式論文，arXiv:2612.46980v1）

![Fig. 1：GRAPE 的定性效果。每組左起為來源圖、GRAPE、FlowEdit；「Dog → Leopard dog」「Tree man → Eyes-closed tree man」「Liberty with torch → Liberty with flower」「Black bird → Green bird」等編輯中，FlowEdit 常把姿態、背景、身份一起改掉，GRAPE 則只在被要求的屬性上動手。](../../../../asset/2026-12-31-GRAPE/grape_fig1_qualitative.png)

**基本資訊**

- **論文標題**：*GRAPE: Rethinking the Velocity Field and Integration for Inversion-Free Flow Editing*
- **作者／單位**：Useok Choi、Sunyoung Jung、Seong Jae Hwang（Yonsei University，MICV Lab）。Hwang 組近月另有一篇 *Read Where the Model Reads*（ICLR 2027）與 *ViT Attention Weight as a Hierarchical Tree*（ICLR 2027），偏向「把模型內部機制講清楚」，本篇同樣是「把一個已被接受的做法拆開重寫」的研究風格。
- **發表狀態**：PDF 標註 *Published as a conference paper at ICLR 2027*，arXiv v1 於 2026-12-29 上傳（cs.CV，18 頁正文＋附錄）。Cite 條目為 `inproceedings{choi2027grape, ... ICLR, 2027}`。
- **程式碼**：https://github.com/useok-choi/GRAPE（論文明示）；專案頁 https://useok-choi.github.io/GRAPE/ 有互動式消融與 1024² 結果。實作基於 FlowAlign 官方 repo（其又源自 FlowEdit 參考實作），超參數可直接複現。
- **實驗硬體**：單張 RTX A6000、batch size 1；延遲取 40 張圖平均（前 5 張暖機）。
- **repo 內相近主題**：**VAGS（2605.15661，2026-05）**：velocity adaptive guidance scale——依速度本身調 guidance 強度，本篇則是依「編輯進度」調步長，兩者都屬於「在 flow 編輯裡引入閉環量測」；**OAVC（2609.06288，2026-09）**：Weighted Velocity Guidance，以 source-flow-orthogonal projection 讓修改與來源方向正交，PIE-Bench FLUX Structure Distance 18.87→4.07，是另一條處理「亂改」的路線（加結構約束），而 GRAPE 是**從場的定義本身修正**；**RefineEdit（2609.20633）** 與 **FIA-Edit（2412.08629）** 分別在 GRR 自迴歸與 inversion 路線處理保真；**AttnRouter／AlignVid** 類文章是改注意力，本篇不改任何模組，只改**積分規則**。

## 為何選它

本日搜尋路徑：arXiv cs.CV 最新列表（2026-12-30，158 筆取前 50）＋ Hugging Face Trending ＋ 以 "attention modulation"、"training-free"、"flow matching"、"energy-based" 等關鍵字檢索近期工作，逐一比對 repo 既有 155 個 arXiv ID。入圍的候選有：

- **GRAPE**（2612.46980，ICLR 2027，Yonsei）：免訓練、免反轉的 flow 編輯，**重新定義編輯場並給出密度比梯度證明**——本日精選。
- **PreciseGen**（2612.47191，**Adobe Research × CUHK**，Nanxuan Zhao、Tianfan Xue 等）：統一模態模型 UMM 的 Plan-and-Execute，理解塔輸出 bbox＋caption，生成塔用 **Region-Aware Routing Attention**（每個物件 caption 只被其框內視覺 token 看見，即注意力遮罩調變）＋ **Boundary-Aligned RoPE**（邊界 token 只在對應 caption 上把 RoPE 座標吸附到框邊），零額外參數，COCO-MIG mIoU 82.48%、SpatialEdit-Bench IoU 0.176→0.826。attention modulation 味道很重，值得排進未來深讀。
- **One Step, Many Colors: Pixel Mean Flows**（2612.46793）：one-step flow 的多樣性，與 MeanFlow 線相關。
- **DCR-360**（2612.46459）、**Diffusion Caching with Direct Displacement Calibration**（2612.46935）等：加速與 caching 的小改進。

選 GRAPE 的理由有三個。第一，它給你一個**可以直接帶走的「能量梯度」視角**：在線性機率路徑上，條件速度寫成 $v^*_c=\frac{x+\sigma h_c}{1-\sigma}$，$h_c=\nabla\log p_\sigma(\cdot\mid c)$ 就是負的能量梯度（$E_c=-\log p_\sigma(\cdot\mid c)$）。於是「同一狀態下兩個條件速度相減」＝「兩個能量梯度的差」＝「$\nabla(E_{\rm src}-E_{\rm tgt})$ 的下降方向」——這正是 EBT／score-based 編輯的核心對象，而本篇在 ICLR 審稿層級把它講成了編輯演算法，跟你近期偏重的 **energy-based、training-free、flow matching** 三條線都接得上。第二，它的第二個模組 PAI 是**零額外 NFE 的閉環步長控制**：用單步乾淨預測造參照、投影算出「落後量」$g_i$ 與「單位步長能補多少」$c_i$，這在 VAR 逐尺度、JEPA 潛在空間規劃、甚至 any-order 生成裡都能移植。第三，它是**會議正式論文**，時效性（2026-12-29 v1）與品質都有保障，而且方法乾淨、超參數少（只有 $M$、$\varepsilon$、target guidance），最適合當作想法起點而不是堆料。

## 背景／相關研究

**反轉式編輯與它的代價。** 文字引導編輯的經典流程是「先反轉、再重生成」：DDIM Inversion（Song et al., 2021）、Null-text Inversion（Mokady et al., CVPR 2023）、Direct Inversion（Ju et al., CVPR 2024，PIE-Bench 的提出者）、DDCM 等，或走 attention/feature 注入路線（Prompt-to-Prompt、MasaCtrl、PnP-Diffusion、Stable Flow）。對 rectified-flow 模型（SD3、FLUX、Qwen-Image），反轉被寫成最佳控制問題（Rout et al. 2025）、高階求解器（Wang et al. 2025）、或正向對齊噪聲（DNAEdit，Xie et al. 2025），FireFlow（Deng et al., ICML 2025）專門為 RF 反轉設計求解器，UniEdit-Flow（Jiao et al. 2026）則做 predictor-corrector。共同問題是：多一次反轉成本、且有重建殘差。

**免反轉編輯。** 直接維持「乾淨編輯狀態」$z$，用兩支條件預測的差更新。代表是 **FlowEdit**（Kulikov et al., ICCV 2025）：從反轉式的 $z^{\rm inv}_\sigma=x_{\rm src}+x^{\rm tgt}_\sigma-x^{\rm src}_\sigma$ 出發，把來源軌跡換成隨機狀態 $q_i=(1-\sigma_i)x_{\rm src}+\sigma_i\epsilon_i$、目標側狀態 $p_i=q_i+(z_i-x_{\rm src})$，得到

$$
u^{\rm FE}_\sigma=v_{\rm src}(q_\sigma,\sigma)-v_{\rm tgt}(p_\sigma,\sigma),\qquad \frac{dz_\sigma}{d\sigma}=\mathbb E_\epsilon\left[v_{\rm tgt}(p_\sigma,\sigma)-v_{\rm src}(q_\sigma,\sigma)\right].
$$

後續工作在它之上加修正：FlowAlign（Kim et al., **ICLR 2026**）用最佳控制的終點正則化讓軌跡平滑（repo 未收錄，但其 repo 正是 GRAPE 的實作基礎）；FlowSlider（Endo et al., 2026）把更新拆成 fidelity／steering 兩項做「滑桿式」強度控制；DRFS（Beaudouin et al., CVPR 2026）把此式改成 rectified flow 上的 score distillation 兩支目標。它們都在「修正」FlowEdit，而 GRAPE 指出：**這條式子裡兩支速度都在不同狀態上評估，這件事本身就是亂改的來源**。

**分數蒸餾與 CFG 的密度比視角。** Dhariwal & Nichol（2021）的 classifier guidance 與 Ho & Salimans（2022）的 CFG 都用到「條件與非條件分數之差」，本質是 $\nabla\log\frac{p(x\mid c)}{p(x)}$；本篇的 GA field 是它的「條件對條件」版本 $\nabla\log\frac{p(s\mid c_{\rm tgt})}{p(s\mid c_{\rm src})}$。換句話說，GA field 在數學上等同於**以 target 為正 prompt、source 為負 prompt、在同一狀態做的一次 CFG**——這個等價關係是本篇最值得玩味的地方（見延伸想法）。

## 核心貢獻

1. **對免反轉 flow 編輯動態的分解**：把 FlowEdit 場拆成「在 $p_i$ 上的 target-relative steering」＋「source-field correction（$v^*_{\rm src}(q_i)-v^*_{\rm src}(p_i)$）」，指出後者不是目標函數所蘊含的，而是狀態差引起的去噪響應（第 3.1.2 節）。
2. **Gradient-Aligned (GA) field**：兩支條件速度在同一觀測 $s_i$ 上評估，Proposition 1 證明（population-optimal 速度下）它正比於 $\nabla_{z_i}F_i$，即 target-relative preference 的陡升方向；並討論 CFG 等權重／不等權重時的變體（等權重只放大 $F_i$，不等權重多出一項 target 對非條件分佈的密度比）。
3. **Progress-adaptive integration (PAI)**：以「排程推論的乾淨狀態參照」$a_{i+1}$ 量測落後量，只在落後且 GA 方向有幫助時沿同方向加長步長，且**不增加任何速度評估**（複用已算好的 $v_{\rm tgt}$）。
4. **系統性實驗**：三個骨幹、PIE-Bench 700 張、多解析度（1024²）、降低推論預算、反向編輯重建、起始噪聲層級、人類偏好（21 人 × 20 組盲測），並附完整程式碼。

## 技術方法

### 3.1 前情提要：線性機率路徑上的條件速度（第 2 節）

rectified flow 的速度 $v_\theta(x,\sigma;c)$，$\sigma\in[0,1]$ 由乾淨（$\sigma=0$）到高斯噪聲（$\sigma=1$），機率路徑 $x_\sigma=(1-\sigma)x_0+\sigma\epsilon$，網路學 $\epsilon-x_0$，乾淨預測 $\hat x_0(x,\sigma;c)=x-\sigma v_\theta(x,\sigma;c)$。記 $v_{\rm src}=v_\theta(\cdot,c_{\rm src})$、$v_{\rm tgt}=v_\theta(\cdot,c_{\rm tgt})$（實務上含 CFG）。

### 3.2 問題一：FlowEdit 場混進了「狀態差響應」（第 3.1 節）

![Fig. 2：上排為「a woman with long → short hair」，下排為「(cat) → sitting brown dog」。左三欄為來源、FlowEdit、Ours；右三欄為累積響應熱圖 $v_{\rm src}(q_t)$、$v_{\rm tgt}(q_t)$、$v^{\rm GA}(s_t)$。FlowEdit 兩支的累積響應在整個背景、人物姿勢上都亮起；GA field 的響應集中在下垂的頭髮（上排）與狗的身體（下排）。](../../../../asset/2026-12-31-GRAPE/grape_fig2_fields.png)

條件速度**即使條件固定，也隨評估狀態改變**。FlowEdit 的 $q_i$ 與 $p_i$ 相差 $\sigma_i(z_i-x_{\rm src})$（累積編輯量），所以 $v_{\rm src}(q_i)-v_{\rm tgt}(p_i)$ 同時包含（a）條件改變的響應、（b）狀態差的去噪響應。累積響應圖（Fig. 2）直接顯示：兩支在姿勢、背景區域的響應大小不一致，正是多出來的亂改。

### 3.3 GA field：把兩個條件放在同一個觀測上（第 3.1.1 節）

$$
s_i=(1-\sigma_i)z_i+\sigma_i\epsilon_i,\quad\epsilon_i\sim\mathcal N(0,I),\qquad u_i^{\rm GA}=v_{\rm src}(s_i,\sigma_i)-v_{\rm tgt}(s_i,\sigma_i).
$$

定義 target-relative preference（目標對來源的對數密度比）：

$$
F_i(z_i;\epsilon_i)=\log\frac{p_{\sigma_i}(s_i\mid c_{\rm tgt})}{p_{\sigma_i}(s_i\mid c_{\rm src})}.
$$

**Proposition 1**：令 $v^*_c(x,\sigma)=\mathbb E[\epsilon-x_0\mid x_\sigma=x,c]$ 為 population-optimal 速度，則 $0<\sigma_i<1$、固定 $\epsilon_i$ 時

$$
\nabla_{z_i}F_i=\frac{(1-\sigma_i)^2}{\sigma_i}\left[v^*_{\rm src}(s_i,\sigma_i)-v^*_{\rm tgt}(s_i,\sigma_i)\right].
$$

證明骨架（附錄 B）：條件於 $x_0$ 時 $x_\sigma\sim\mathcal N((1-\sigma)x_0,\sigma^2 I)$，混合高斯的分數是後驗平均，記 $m_c=\mathbb E[x_0\mid x_\sigma=x,c]$：

$$
h_c(x,\sigma)=-\frac{x-(1-\sigma)m_c(x,\sigma)}{\sigma^2},\qquad v^*_c(x,\sigma)=\mathbb E[\epsilon-x_0\mid x_\sigma=x,c]=\frac{x+\sigma h_c(x,\sigma)}{1-\sigma}.
$$

在**同一狀態** $x$ 上，狀態項 $-\frac{x}{1-\sigma}$ 對兩條件相同，相減即消去：

$$
v^*_{\rm src}(x,\sigma)-v^*_{\rm tgt}(x,\sigma)=\frac{\sigma}{1-\sigma}\nabla_x\log\frac{p_\sigma(x\mid c_{\rm tgt})}{p_\sigma(x\mid c_{\rm src})}.
$$

![附錄 B 的推導截圖（eq. 10–13）：分數 $h_c$ 與條件速度 $v^*_c$ 的關係，以及同一狀態上相減後只剩條件分數之差。](../../../../asset/2026-12-31-GRAPE/grape_eq13_density_ratio.png)

**FlowEdit 場的分解**（第 3.1.2 節）：對 $u^{\rm FE,*}_i$ 在 $p_i$ 上加減 $v^*_{\rm src}(p_i)$，得

$$
u^{\rm FE,*}_i=\underbrace{\frac{\sigma_i}{1-\sigma_i}\nabla_{p_i}\log\frac{p_{\sigma_i}(p_i\mid c_{\rm tgt})}{p_{\sigma_i}(p_i\mid c_{\rm src})}}_{\text{steering at }p_i}+\underbrace{v^*_{\rm src}(q_i,\sigma_i)-v^*_{\rm src}(p_i,\sigma_i)}_{\text{source-field correction}}.
$$

GA field 只保留第一項，並把它放在 $s_i$ 上；FlowEdit 的 steering 在 $p_i=s_i+\sigma_i(z_i-x_{\rm src})$ 上，離「當前編輯的觀測」越走越遠，外加一項目標函數不需要的修正項。PAI 關閉時，GA field 在 161 張 PIE-Bench 遮罩上的定位指標全面提升（Table 3）：AUROC 0.666→0.803、IoU 0.245→0.404、Lift 1.164→1.365、Mass-in 0.274→0.293（CLIP-T 幾乎不變 26.48→26.50）。

**CFG 版本**：等權重時 GA field 對應 $\nabla F$ 的正倍數；不等權重時多出一項 $\nabla\log\frac{p(s\mid c_{\rm tgt})}{p(s\mid\varnothing)}$ 型的密度比，即「無條件分佈」的拉扯。工程上還有一個附帶好處：共享觀測讓兩個條件共用同一個非條件預測，有顯式 CFG 的骨幹每步從 4 次評估降到 3 次。

### 3.4 問題二：噪聲排程前進 ≠ 編輯進度前進（第 3.2 節）

![Fig. 3：以 CLIP margin（CLIP-T − CLIP-S，歸一化到最終值）量測編輯進度。FlowEdit 與 GA field 在第 15 步前只完成約 15%／24%，大部分改動擠在最後；GRAPE（PAI 開）沒有多花任何評估，就把進度提前拉平。](../../../../asset/2026-12-31-GRAPE/grape_fig3_progress.png)

反轉式編輯中，噪聲潛變數**就是**沿排程移動的狀態；免反轉編輯則在噪聲觀測上算速度、卻更新另一個乾淨狀態 $z$，兩者不再綁定。若乾淨狀態落後於排程代表的階段，編輯可能在還沒充分改變時就走到低噪聲階段。

### 3.5 PAI：乾淨狀態進度參照（第 3.2.2 節）

理想參照（$\sigma$ 共用線性路徑時）為 $a^\star_{i+1}=\sigma_{i+1}x_{\rm src}+(1-\sigma_{i+1})x_{\rm tgt}$；$x_{\rm tgt}$ 未知，用單步 target 乾淨預測估計：

$$
\hat x_{{\rm tgt},i}=s_i-\sigma_i v_{\rm tgt}(s_i,\sigma_i),\qquad a_{i+1}=\sigma_{i+1}x_{\rm src}+(1-\sigma_{i+1})\,\hat x_{{\rm tgt},i}.
$$

標準更新 $z^{\rm raw}_{i+1}=z_i+\ell_i u^{\rm GA}_i$（$\ell_i=\sigma_i-\sigma_{i+1}$），位移 $d_i=\hat x_{{\rm tgt},i}-x_{\rm src}$，定義「方向性落後」與「單位步長的補足率」：

$$
g_i=\left\langle a_{i+1}-z^{\rm raw}_{i+1},\,d_i\right\rangle,\qquad c_i=\left\langle u^{\rm GA}_i,\,d_i\right\rangle,
$$

$$
\Delta\ell_i=\begin{cases}g_i/c_i,&g_i>0\ \text{and}\ c_i>0\\ 0,&\text{otherwise}\end{cases},\qquad z_{i+1}=z_i+\min\!\left(\ell_i+\Delta\ell_i,\ M\ell_i\right)u^{\rm GA}_i .
$$

實作加 $\varepsilon$ 於分母並以 $M\ell_i$ 封頂。$g_i/c_i$ 正是「沿 $d_i$ 投影需多走多少單位長度才能補齊落後」，且方向與評估噪聲排程都不變。參照複用已算的 $v_{\rm tgt}$，**零額外 NFE**。附錄 B.2 另以「理想位移 $d^\star=x_{\rm tgt}-x_{\rm src}$」定義滯後 $L^*_i$，推得每一步的滯後遞迴 $L^*_{i+1}-L^*_i=\ell_i\left(1-\frac{\langle u_i,d^\star\rangle}{\lVert d^\star\rVert^2}\right)$，說明終點是否補齊取決於整段的投影平均。

![附錄 C 的 Algorithm 1 與 PAI 定義（eq. 8–9）截圖。](../../../../asset/2026-12-31-GRAPE/grape_eq9_pai.png)

![Fig. 4：GRAPE 總覽。(a) FlowEdit 的軌跡導出場：$q$、$p$ 兩狀態各算一支；(b) GA field：兩支都在當前編輯的同一觀測 $s$ 上；(c) PAI：以乾淨狀態參照 $a_{i+1}$ 量測落後，沿 $d_i$ 投影算出 $\Delta\ell_i$。](../../../../asset/2026-12-31-GRAPE/grape_fig4_overview.png)

**演算法流程**：$z_0 \gets x_{\rm src}$；對每步 $i$：取 $\epsilon_i$ 造 $s_i$ → 算 $u^{\rm GA}_i$（3 次評估）→ 算標準更新、參照 $a_{i+1}$、$d_i$ → 算 $g_i,c_i$ → 步長 $\min(\ell_i+g_i/(c_i+\varepsilon),M\ell_i)$ → 更新 $z$。回到 $z_N$ 即編輯結果。

## 實驗結果

**設定**：PIE-Bench 700 張（九類語義編輯＋遮罩），SD3 Medium、FLUX.1-dev、Qwen-Image；33 步（$T=50$；FLUX 為 24/28 步）；來源 guidance SD3 3.5、其餘 1.5；$M=3$（FLUX.1-dev 蒸餾模型為 6）。比較 SDEdit、DDIB、DNAEdit、FlowEdit、FlowAlign、DRFS，皆用官方實作。單點比較在 CLIP-T ≈ 26.5 的等編輯強度下進行。

![Fig. 5：target-guidance 掃描下的 CLIP-T vs Structure Distance（$\times10^{-3}$，對數軸）。GRAPE 在三個骨幹上都構成左上包絡：同 CLIP-T 下結構距離更低，同結構距離下對齊更強。](../../../../asset/2026-12-31-GRAPE/grape_fig5_tradeoff.png)

**主結果（SD3，Table 1，等編輯強度）**：

| Method | CLIP-T | Structure ↓ | DreamSim ↓ | EHF-A ↑ | EHF-P ↑ | EHF-V ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| SDEdit | 26.35 | 51.12 | 0.2882 | 50.53 | 39.71 | 40.64 |
| DDIB | 26.43 | 236.58 | 0.5723 | 46.18 | 34.78 | 32.35 |
| DNAEdit | 26.50 | 36.74 | 0.2769 | 51.17 | 41.62 | 41.77 |
| FlowEdit | 26.48 | 10.99 | 0.1358 | 53.44 | 51.75 | 50.55 |
| FlowAlign | 26.49 | 10.97 | 0.1619 | 53.29 | 51.54 | 49.87 |
| DRFS | 26.29 | 8.09 | 0.1082 | 52.87 | 53.10 | 51.18 |
| **GRAPE** | **26.56** | **6.54** | **0.1034** | 52.95 | **54.00** | **51.44** |

（Structure 單位 $\times10^{-3}$；EHF 為 EditHF 的 alignment／preservation／quality 分數。）

**降低推論預算（Table 2，SD3，FlowEdit / GRAPE）**：

| $T$/updates | NFE | CLIP-T ↑ | Structure ↓ | PSNR ↑ | LPIPS ↓ |
| --- | --- | --- | --- | --- | --- |
| 50/33 | 132 / 99 | 26.48 / 26.56 | 10.99 / 6.47 | 26.99 / 29.78 | 45.1 / 29.7 |
| 20/13 | 52 / 39 | 26.37 / 26.58 | 11.19 / 8.28 | 26.59 / 28.63 | 47.1 / 37.6 |
| 15/10 | 40 / 30 | 26.46 / 26.76 | 13.31 / 9.77 | 25.71 / 27.88 | 54.0 / 43.5 |

**速度**：RTX A6000 上 4.50 → 3.41 秒／張（33 更新），峰值記憶體幾乎不變；10 更新時 1.50 → 1.18 秒。FlowEdit 減步不會變好，GRAPE 每個預算都贏，且 **30 次評估（10 更新）就打贏 FlowEdit 完整 132 次評估**。

**人類偏好（21 人 × 20 組盲測，共 420 次判斷）**：GRAPE 勝 FlowEdit 72%、FlowAlign 57%、DRFS 76%、DNAEdit 76%（其餘為「不確定」或對手勝）。

![Fig. 9：SD3 上的逐步元件消融。從左到右依序拿掉 FlowEdit 的 source-field correction、把 steering 放到 $s_i$、加上 PAI；下排為來源編輯遮罩與累積場響應幅度。Structure Distance（$\times10^{-3}$，等 CLIP-T）10.99 → 8.52（$p_i$ 上純 steering）→ 7.97（$s_i$ 上 GA field）→ 6.54（＋PAI）。](../../../../asset/2026-12-31-GRAPE/grape_fig9_ablation.png)

**其他**：1024² 真實圖集（77 張、280 prompt 對）上同樣較低結構距離；起始噪聲層級 $n_{\max}=33/40/45/50$（Table 10）時 GRAPE 為 6.54/8.19/9.88/19.12，FlowEdit 為 10.99/13.03/32.02/85.60——**從更高噪聲開始編輯時 GRAPE 的優勢急遽放大**；反向編輯重建（Tables 11–13）三個骨幹皆取得最低結構距離；$M$ 的敏感度見附錄 Fig. 15（$M=1$ 即 GA field，$M=3$ 為預設，$M$ 過大時 trade-off 曲線右移）。

## 批判面與需注意之處

1. **理論只對 population-optimal 速度成立**。作者自己也承認 $u^{\rm GA}$ 只是「近似」密度比梯度；預訓練模型（尤其蒸餾／guidance-distilled 的 FLUX.1-dev，$M=6$）的偏差會如何改變場的語義，沒有定量分析。
2. **參照 $a_{i+1}$ 用單步乾淨預測**，在高噪聲時不準（作者列為 limitation）；PAI 的加長步長也可能過衝，靠 $M$ 封頂硬擋。$M$ 沒有自動調整機制。
3. **評測面窄**：單一 benchmark（PIE-Bench，700 張）、三種 rectified-flow T2I 骨幹；沒有 UNet 類 diffusion（SDXL、SD1.5 的 DDIM/Euler）、沒有 instruction-based 編輯模型（Qwen-Image-Edit、FLUX Kontext 類）、沒有 video、沒有 inpainting／遮罩編輯。人類偏好只比較四個 baseline，樣本量 420。
4. **與 FlowEdit 的公平性**：GRAPE 每步少一次評估（3 vs 4），在等步數下計算量較低，表中以等步數比較；雖然作者另給降低預算表，但「GRAPE 的 NFE 99 vs 132」的優勢來自 CFG 共用，與 GA field 本身無關。
5. **GA field 等價於「同狀態的雙條件 CFG」**——這既是優點（有密度比理論）也是限制：若兩個 prompt 差得太少或太多，$u^{\rm GA}$ 的尺度受 $\sigma/(1-\sigma)$ 調控，在低噪聲段極小、高噪聲段極大，PAI 恰好是在補這個問題；但這也意味著**單一全局步長控制**，沒有逐像素／逐區域的自適應。
6. **多作者只有三人、單一團隊**，目前沒有第三方複現；不過程式碼基於 FlowAlign 官方 repo，門檻很低。

## 延伸想法（對照你近期偏重的 EBT／JEPA／VAR／training-free／attention modulation／zero-shot）

1. **GA field 就是「能量梯度差」的 Euler 步**：寫 $E_c(x;\sigma)=-\log p_\sigma(x\mid c)$，則 $u^{\rm GA}=\frac{\sigma}{1-\sigma}\nabla_x(E_{\rm src}-E_{\rm tgt})$。這給 EBT（Gladstone et al. 2025）一個現成的推理期編輯介面：EBT 的 $E(x;c)$ 若學得夠好，可以直接用「$E_{\rm src}-E_{\rm tgt}$ 的梯度下降」做免訓練編輯，且可跨步數積分（EBT 的 System-2 多步）。可證偽點：在人口最優場下，GA 與 EBT 的 $\nabla(E_{\rm src}-E_{\rm tgt})$ 應呈正相關；實測兩者的餘弦相似度與編輯定位 AUROC。
2. **把 PAI 變成「能量上的信賴域」**：$F_i$ 是一條沿編輯軌跡的勢能曲線，PAI 本質是對 $F$ 做一維線搜尋（只用 0 階資訊）。可試 Newton 型步長：以 $\langle u^{\rm GA},d_i\rangle$ 估一階、用 $\langle u^{\rm GA}(s_i+\delta d_i),d_i\rangle$ 估二階，$\delta$ 用同一支 $v_{\rm tgt}$ 的額外評估換取（多 1 次 NFE），或在凍結 EBT 上用能量曲率免梯度。
3. **VAR 逐尺度版本**：VAR 以 $K$ 個尺度殘差金字塔生成（$r_k=\mathrm{up}(\hat z_k)-r_{k-1}$），把 GRAPE 搬到 VAR 編輯即「每個尺度 $k$ 有自己的 $z^{(k)}$、自己的進度參照 $a^{(k)}$、自己的 $\Delta\ell^{(k)}$」——大步補在粗尺度（結構）、小步在細尺度（紋理），可接 repo 的 Edit-VAR（2412.04431）與 ReVARE 的逐尺度能量。
4. **用 JEPA 取代 CLIP margin 做進度度量**：CLIP margin 只是事後診斷，PAI 其實用 $d_i$ 位移投影當代理。JEPA 潛在空間（DINOv2／V-JEPA）能給「語義進度」一個更平滑的代理 $F^{\rm JEPA}=\lVert E_{\rm JEPA}(s_i)-E_{\rm JEPA}(x_{\rm src})\rVert$，可做**閉環**：目標進度曲線與 JEPA 潛在進度曲線的落差直接回饋到 $\Delta\ell_i$，形成 training-free 的 test-time 控制（與 repo 的 JEPA-Guided Diffusion 互補：那篇用 JEPA 雅可比引導，這篇用 JEPA 測進度）。
5. **複合編輯＝多個勢能疊加**：因為 GA field 是梯度，$\sum_j w_j u^{\rm GA}_j$ 仍是某個「加權勢能」的梯度（與 CFG 對 prompt 組合的線性性一致）。這讓「同時改 A 和 B、但保留 C」有原則化做法，再配上 OAVC 的空間遮罩權重 $w(x)$ 就是逐區域能量。
6. **把 attention modulation 看成場的離散化**：既然「改 K/V、改注意力權重」也能實現 prompt 切換，可以量測 cross-attention 層級的 $v_{\rm src}-v_{\rm tgt}$ 響應，找到「哪幾層的 attention 差已經近似 GA field」，只在那些層改 attention（training-free），其餘交給 GRAPE——比全模型速度評估便宜。
7. **Zero-shot 應用到其他模型**：GRAPE 的兩個模組都是積分規則層，可套到任何 rectified flow（含 video、3D、音訊 flow、mean flow 蒸餾模型），也可套到 discrete flow matching（TokenFlow／DFM）——離散的 $\sigma$ 排程與 PAI 的線搜尋在 logit 空間可類比。另一條：在 **Guidance-distilled** 模型（不需 CFG）上，GRAPE 的「共享觀測」不能幫你省評估，但 PAI 的進度控制仍有效。

## 個人評價與意義

這是一篇**小而精確的「重新推導」型工作**：不訓練、不加模組、不引入新 backbone，只問「FlowEdit 每一步的兩個隱含選擇對不對」。答案是有理論支撐的：第一問給出了編輯場的密度比梯度解釋（與 classifier guidance／score editing 的老結果對應，但**用在免反轉編輯上並推出 source-field correction 是多餘的**），第二問給出了零額外成本的步長控制器。它在工程上很有吸引力——**免訓練、免反轉、免遮罩、更省 NFE**，並且在多個骨幹上一致。

從你近期關注的角度看，它最有價值的不是「編輯效果變好」，而是三件事：(a) **編輯速度差 = 兩個條件能量梯度的差**，這是 EBT 推理期編輯的直接數學介面；(b) **PAI 是一種極簡的「閉環步長」**，可以推廣成能量信賴域、JEPA 潛在進度控制、VAR 逐尺度調度；(c) **「共享觀測」這個幾何直覺**——同一狀態上比較兩個條件，比在兩條軌跡上比較更乾淨——在任何「用兩支模型預測相減」的推論期技巧（CFG、對比解碼、negative prompting、Steering vectors、TRACE／Image Key Steering 的方向 bank）都適用，可以拿來作為「差值該在哪裡取」的通用準則。

它的邊界也清楚：只在 rectified flow T2I、單一 benchmark；理論是人口最優近似；$M$ 手工設定；高噪聲起點的 $19.12$ 顯示在難設定下仍有明顯失保真。作為 ICLR 2027 的正式論文，它是「積分規則層」的一類新範式，**最適合作為你想法的骨架，而不是終點**。

## 參考資料

- 論文：[arXiv:2612.46980](https://arxiv.org/abs/2612.46980)（[PDF](https://arxiv.org/pdf/2612.46980)、[HTML](https://arxiv.org/html/2612.46980v1)）；專案頁 https://useok-choi.github.io/GRAPE/
- 程式碼：[useok-choi/GRAPE](https://github.com/useok-choi/GRAPE)
- FlowEdit（Kulikov et al., ICCV 2025）：[arXiv:2410.05970](https://arxiv.org/abs/2410.05970)
- FlowAlign（Kim et al., ICLR 2026）：[arXiv:2505.23145](https://arxiv.org/abs/2505.23145)
- FlowSlider（Endo, Hao, Sumi, 2026）：[arXiv:2604.02088](https://arxiv.org/abs/2604.02088)
- DRFS（Beaudouin et al., CVPR 2026）：Delta Rectified Flow Sampling for Text-to-Image Editing
- DNAEdit（Xie et al., 2025）：Denoising-aware editing via rectified stochastic differential equations
- PIE-Bench（Ju et al., CVPR 2024）：[arXiv:2307.12560](https://arxiv.org/abs/2307.12560)
- Classifier guidance（Dhariwal & Nichol, NeurIPS 2021）；CFG（Ho & Salimans, 2022）
- Energy-Based Transformers（Gladstone et al., 2025）：[arXiv:2507.02092](https://arxiv.org/abs/2507.02092)
- 同批候選：PreciseGen（Adobe Research × CUHK，[arXiv:2612.47191](https://arxiv.org/abs/2612.47191)）
- repo 內相關：VAGS（2605.15661）、OAVC（2609.06288）、RefineEdit（2609.20633）、FIA-Edit（2412.08629）、Edit-VAR（2412.04431）、JEPA-Guided Diffusion（ICML 2026）、JEPA-Steering 系列
