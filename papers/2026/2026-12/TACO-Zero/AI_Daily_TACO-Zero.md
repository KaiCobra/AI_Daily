# AI Daily

## 2026-12-01｜TACO-Zero：把多指令影片編輯變成逐區域注意力路由

> **今日一句話**：TACO-Zero 不替影片編輯器再訓練一個「多任務能力」，而是從凍結模型早期 cross-attention 找出各指令的目標 token，再硬性隔離每個區域能讀取的指令與參考圖；Kiwi-Edit 的逐指令成功率因此提高 12.69 個百分點，但完整多指令成功率仍只有 10%，而且在 JoyAI 的外部基準上沒有重現增益。[1] [2]

## 論文基本資料

- **題名**：*TACO-Zero: Zero-Shot Multi-Reference Compositional Video Editing*。[1]
- **作者／單位**：Samuel Teodoro（VICLab, KAIST）、Soo Ye Kim（Adobe Research）、Jihyong Oh（CMLab, Chung-Ang University）、Munchurl Kim（VICLab, KAIST）；Jihyong Oh 與 Munchurl Kim 為共同通訊作者。[2] [3]
- **正式 venue／審查狀態**：arXiv 預印本 v1，提交日期為 2026-11-26。官方條目只連向作者專案頁，未列 journal reference、會議錄取或期刊資訊；截至 2026-12-01，應稱為**未經同儕審查的預印本**，不是已錄取論文。[1] [2]
- **DOI／專案／程式碼**：可直接核實的識別碼是 arXiv:2611.35430；本次未核實獨立期刊或會議 DOI。作者專案頁已上線，但 Code 與 Dataset 均標為 “soon”，所以目前不能把它們描述成已公開可下載的程式碼或資料集。[1] [3]

## 為何選它

五篇候選都值得讀，但綜合近期性、作者與機構、正式發表證據、方法增量、實驗可信度及偏好契合度，TACO-Zero 是本日最好的交集，而非因為作者名氣最大。它是五篇中提交日期最新的一篇，且把使用者偏好的 **zero-shot、training-free 與 attention modulation** 放進同一個可檢驗的影片任務：不只看注意力熱圖，而是實際把區域 token 可讀取的指令與參考圖做硬式隔離。[1] [2]

形式發表證據並未使候選間出現「已被會議錄取」的勝負：TACO-Zero、MotifFlow、JEPA 幾何研究與 SAVAR 的官方頁面均未列正式 venue；HiT 標示 *Under Review*，那也不是已接受。TACO-Zero 的作者團隊橫跨 KAIST、Adobe Research 與 Chung-Ang University，研究問題與實驗方法有直接的原文支撐；不過其程式和 benchmark 尚未釋出，不能把機構背景當成重現性的替代品。[1] [3] [14] [15] [16] [17]

其餘候選的取捨也不是單看名氣：MotifFlow 同樣高度切中免訓練注意力調制，並有 1,000 組內容—風格配對與使用者研究，但所述資料來源及程式開放情形仍不清楚，跨方法主表也混用 backbone。[14] JEPA 的 Content–Geometry Tradeoff 與世界模型偏好最直接，五項控制任務的設計亦有研究價值；然而它的主要新意是表徵正則與規劃幾何，與本次偏好的 zero-shot attention intervention 不如 TACO-Zero 貼近，且沒有直接對照預訓練 DINO-WM 類模型。[15] HiT 的架構實驗和已公開程式／checkpoint 是候選中的可重現性亮點，但它主要回答 pixel-space 生成的 token 階層問題，與偏好的幾個方法軸連結較弱；*Under Review* 不能升格為錄取證據。[16] SAVAR 則最直接命中 VAR，但其 operating point、tokenizer 與碼率口徑不完全匹配，並比最新候選早近三週。[17]

TACO-Zero 也不是本論文庫既有 attention-routing 主題的重複：AttnRouter 聚焦圖像編輯中的類別路由與來源 K/V 注入；TACO-Zero 則在影片中由每項指令推估時空目標區域，再分別路由該區域的文字 context 與 reference token。兩者可互相對照，但任務、路由單位與訊息路徑不同。[2] [10]

## 背景／相關研究

多指令編輯的失敗常被概括成「模型不會遵循長 prompt」，但 TACO-Zero 把問題拆成兩種注意力錯配。若把所有編輯寫進同一個 prompt，模型或許找到每個目標，卻會讓各區域混讀所有指令，造成內容串線或漏做；若先把指令分開編碼再串接，每個區域仍會把注意力分散到所有 context，於是修改變弱。TACO-Zero 的出發點是：單指令影片編輯器已具備局部化與執行單項編輯的能力，欠缺的是多項編輯同時生成時的路由控制。[2]

方法沿用 Kiwi-Edit 的 cross-attention DiT 與 JoyAI-Video-Edit 的 MMDiT 作凍結骨幹；作者不是重新訓練影片生成器，而是在推論時增加 context 分流與 attention bias。[4] [5] 訓練式 compositional editing（例如 CoinVE-Edit）代表另一條路：用多指令資料學會組合，但其基準設定不支援 reference image，與 TACO 的多參考任務不等價。[2] [6]

基準也有缺口。CoVEBench 與 CoinVE-Bench 著重多指令但沒有相同的參考圖控制；UniVBench 雖含 reference，作者指出其複合指令格式和逐指令評分不利於量測指令數增加時的成功率。TACO-Bench 因而固定每個指令數的樣本量，並把每項指令分開計分。[2] [7] [8]

概念上，TACO-Zero 承接 FoI 等從 cross-attention 找區域、再調制注意力的 training-free 影像編輯工作，但把控制範圍延伸到影片的時空 token，並額外處理每張參考圖與其所屬指令之間的綁定。[2] [9] 與 ReBind、OmniXRef 等透過多模態參照輸入或訓練資料建立 reference binding 的路線不同，TACO-Zero 要驗證的是：單指令編輯器既有的能力能否只靠推論期的區域路由組合起來。[2] [11] [12]

## 核心貢獻

第一，作者用 attention 分析定位失敗來源，而不是只報「多指令 prompt 難遵循」：單獨編碼時各指令可找到目標；聯合 prompt 會讓指令彼此糾纏；分開 context 後雖較不混淆，編輯強度卻被多個 context 分薄。這構成「分析—設計—消融」的因果式論證鏈。[2]

第二，TACO-Zero 在凍結的單指令模型上依推論期 token assignment 組合多項文字指令與 reference，不須額外訓練組合模型。它分別控制 cross-attention 的指令路由，以及 self-attention 中影片區域和參考圖 token 的路由，並可接到 cross-attention DiT 與 MMDiT。[2]

第三，作者提出 TACO-Bench：500 筆影片編輯記錄，涵蓋 2–5 項指令及 1–5 張參考圖，並對每項指令獨立評分。它補足了只評整筆結果、或缺少多參考條件的評測空間；但 benchmark 的合成與篩選流程也構成重要的外部效度限制，後文再談。[2] [3]

## 技術方法

### 從凍結編輯器取得各指令 context

令來源影片為 $V_S$，第 $i$ 項原子指令為 $e_i$，其可選參考圖為 $r_i$。凍結的多模態編碼器 $\mathcal{M}$ 分別處理每項指令，得到獨立 context：

$$
c_i = \mathcal{M}(V_S,e_i,r_i), \qquad C=[c_1;\ldots;c_k].
$$

其中 $k$ 是指令數，$C$ 是將所有分開編碼的 context 串接後的序列；沒有參考圖時，$r_i$ 省略。這一步避免把所有指令壓成同一個語義 context，但單獨串接仍不足以避免注意力分散，故還需要後續路由。[2]

底層影片編輯器採 flow matching。若 $x_0$ 是高斯雜訊 latent，$x_1$ 是目標影片 latent，$t\in[0,1]$ 是流時間，模型沿直線路徑預測速度：

$$
x_t = t x_1 + (1-t)x_0, \qquad v_\theta(x_t,t,c_i)\approx x_1-x_0.
$$

$x_t$ 是時間 $t$ 的混合 latent，$v_\theta$ 是凍結生成器預測的速度場，$c_i$ 是單項指令 context。TACO-Zero 不更新 $\theta$；新增的控制發生在推論時如何提供 context 與 attention mask。[2]

### Locate：以差分 cross-attention 建立區域

在早期去噪步驟，對每個指令 $i$ 與 Transformer block $\ell$，取得正規化 cross-attention map $F_i^\ell$。若不同指令的 map 在某 block 指向不同空間位置，該 block 的區域辨識訊號較清楚；作者以指令兩兩 map 的平均 $L_1$ 距離量化：

$$
\delta_\ell = \operatorname{mean}_{i<j}\left\|F_i^\ell-F_j^\ell\right\|_1.
$$

$\delta_\ell$ 是 block $\ell$ 的指令區分度，$\|\cdot\|_1$ 是絕對值總和；$i,j$ 是不同指令索引。選取 $\delta_\ell$ 最高的 $L$ 個 blocks，按 $\delta_\ell$ 加權平均其 map，得到每項指令的 $F_i$。這裡的 $L$ 是選取的 block 數，不是損失函數。[2]

接著扣除其他指令共同注視的區域，再以時空 Gaussian 核平滑：

$$
D_i = G * \left(F_i-\frac{1}{k-1}\sum_{j\ne i}F_j\right).
$$

$D_i$ 是第 $i$ 項指令的對比注意力圖；$G*$ 表示在影片 latent 的空間與時間格點上做 Gaussian 平滑；$k$ 是指令數。如此可壓低所有指令都關注的共同位置，保留更能區分目標的 token。接著用 Otsu 閾值 $\gamma_i$ 產生候選遮罩 $\tilde M_i=\{p:D_i(p)>\gamma_i\}$，其中 $p$ 是影片 token 位置。若候選遮罩重疊，該位置只分給 $D_i(p)$ 最大的指令，形成互斥的 $M_i$。[2]

### Render：把區域限制在自己的指令與參考圖

一般 scaled dot-product attention 寫成：

$$
\operatorname{Attn}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt d}+B\right)V.
$$

$Q,K,V$ 分別是 query、key、value 矩陣，$d$ 是 attention head 維度，$B$ 是加到注意力 logits 的 bias 矩陣；softmax 對 key 方向正規化。TACO-Zero 以負無窮大遮掉不應讀取的連線。在 cross-attention 中，若影片 query token $p$ 屬於 $M_i$，就禁止它讀取其他指令的 context $c_j$：

$$
B^{\mathrm{cross}}_{p,u}=-\infty
\quad\text{if }p\in M_i,\ u\in c_j,\ j\ne i.
$$

$p$ 是影片區域 token，$u$ 是文字 context token，$j\ne i$ 表示其他指令。負無窮值經 softmax 後使該注意力機率為零；不在任何 $M_i$ 的影片 token 則維持對全部 contexts 可見。[2]

參考圖則在 self-attention 以獨立 token set $\mathcal{T}_i$ 表示。位於 $M_i$ 的影片 token 只讀取自己的參考 $\mathcal{T}_i$，參考圖 token 彼此隔離，並遮掉影片 token 對參考圖 padding 區的注意力。這是 reference assignment；上一個 cross-attention mask 是 instruction assignment。兩者各自處理「改什麼」與「參考哪張圖」，不是同一種路由。[2]

論文設定中，Kiwi-Edit 在 50 個去噪步的第 5 步取 map，使用區分度最高的 10 個 blocks；JoyAI 每個 latent frame 的兩個蒸餾步驟中，在第一步定位。作者以 Otsu 閾值取遮罩，並設至少保留 4 個 token 的群組；完整生成時則在各 block 與去噪步啟用 assignment。以上是論文特定設定，不代表所有 backbone 都能直接照搬同一層數或步數。[2]

## 實驗結果

TACO-Bench 有 500 筆記錄，來自 330 支 Pexels 影片，包含 1,750 項指令、1,122 張參考圖與 17,400 個 checklist 問題。每個 $k=2,3,4,5$ 各有 125 筆；參考圖數 $n$ 從 1 到 $k$ 大致均分。資料選擇要求 SAM 3 找到至少兩個可追蹤且互不重疊的物件；指令與參考描述由 Qwen3-VL 產生，候選參考圖以 Qwen-Image 合成後再用 SigLIP 選取。這些流程讓測試可控，但它不是任意真實使用者照片與重疊目標的代表性樣本。[2] [3]

主比較在兩個凍結 backbone 上執行：Kiwi-Edit 是 5B 級 cross-attention DiT，JoyAI-Video-Edit 是 16B 級 MMDiT；兩者輸出均為 81 frames，實驗在單張 NVIDIA B200 上進行。最有解釋力的公平比較不是不同模型間的總排名，而是同一 backbone 的 joint-prompt baseline 對上加入 TACO-Zero 的差異。[2] [4] [5]

作者將 **LND** 定義為逐指令成功率：執行成功（EXE）、編輯品質（EQ）與不干擾其他目標（BND）都必須通過；**ALL** 則是逐筆記錄的全通過率，該筆所有指令都通過 LND 才算成功。因此 LND 上升不能直接讀成「大多數影片的所有指令都已成功」。[2]

在 Kiwi-Edit 上，LND 從 24.51% 升至 37.20%（增加 12.69 個百分點），ALL 從 5.40% 升至 10.00%；EXE 為 61.27%→74.60%，BND 為 34.46%→59.77%，參考屬性分數 RA 為 32.27%→47.26%。不過未修改區結構保留 SSO 從 0.531 降至 0.505，代表編輯提升伴隨局部保留損失。[2] [3]

在 JoyAI-Video-Edit 上，LND 從 54.11% 升至 57.37%（增加 3.26 個百分點），ALL 從 20.80% 升至 23.00%，SSO 則從 0.740 升至 0.783。這說明路由在第二種注意力架構上可移植，但改善幅度比 Kiwi 小，且兩個 backbone 的絕對分數不應當作同一模型的直接比較。[2]

消融支持兩條路由都不可省略，但呈現不同折衷：Kiwi 的基線 LND 為 24.51%；單項指令編碼為 19.94%；再加 reference assignment 為 23.26%，SSO 由 0.460 升至 0.532；加 instruction assignment 時 LND 達 33.60%，但 SSO 降至 0.438；完整方法為 LND 37.20%、SSO 0.505。兩種 assignment 合用才同時改善編輯落地與部分來源保留，卻沒有消除所有保真代價。[2] [3]

外部 UniVBench 的 438 筆測試更提醒讀者不要把主表寫成穩健 SOTA：Kiwi 八個維度平均為 46.3→49.1；JoyAI 則為 57.1→55.9，配對差 −1.2±1.1。另有不同能力的比較方法：CoinVE-Edit 的 LND 為 61.89%，但不支援 reference image；Bernini 的 ALL 為 25.40%，高於 JoyAI 加 TACO-Zero 的 23.00%。這些不是完全同任務的勝負，反而支持較窄的結論：TACO-Zero 能改善特定凍結 backbone 的多參考指令路由，但未證明整體上勝過所有影片編輯器。[2]

評分以 Qwen3.5-122B-A10B checklist judge 為主。它與單一人工評審的一致率是 81.5%（Cohen’s $\kappa=0.63$），與三位人工評審多數決一致率是 85.2%（$\kappa=0.70$）。這支持自動 checklist 有一定人類一致性，卻不等於 500 筆結果都由人逐段判讀。[2]

推論額外成本不可忽略。作者量得每筆 Kiwi-Edit 約 39–53 秒，對照 joint prompt 的 18–20 秒；JoyAI 約 111–276 秒，對照 joint prompt 的 32–36 秒。JoyAI 的 mask 定位 pass 幾乎與完整生成同樣昂貴，所以「不訓練」不是「零成本」，也不是免除所有 test-time computation。[2]

## 批判性限制

**第一，方法把目標區域互斥當成前提。** 每個影片 token 最多指派給一項指令；若同一物件同時要改色與新增配件，兩項指令會競爭同一批 token。論文示例中，狗的改色指令甚至不如 JoyAI 的 joint prompt。這是路由規則的結構性限制，不是多收一些不重疊物件資料就能消除的問題。[2]

**第二，benchmark 對分離目標與合成 reference 有偏向。** TACO-Bench 先以 SAM 3 找出不重疊且可追蹤的物件，部分參考圖由模型按描述合成；參考數也依照指令排序綁定。這些設計方便控制變因，卻不能代替真實使用者任意上傳的照片、重疊目標、含糊描述與開放世界場景。作者用 Qwen judge 並做人工一致性測試是正面證據，但 checklist 本身仍受到問題生成方式與評分模型的影響。[2] [3]

**第三，增益不普遍且成功率仍有限。** JoyAI 的主基準提升小，外部 UniVBench 反而下降；Kiwi 的 ALL 也只有 10%。這不否定方法的設計價值，但表示「逐指令 LND 提升」不能替代穩定完成整筆編輯的證據。且相對 CoinVE-Edit、Seedance 等基線的排名受 reference 能力及模型差異干擾，不能據此宣稱全面領先。[2]

**第四，品質、速度與可重現性仍待補強。** SSO 在 Kiwi 消融中會隨編輯指標此消彼長；額外定位 pass 可能顯著增加延遲；截至查核日程式與 benchmark 尚未公開，外部研究者因此無法直接重做資料建置、檢查模型版本或驗證 checklist。兩種 backbone 是可貴的跨架構測試，但距離跨資料來源與跨編輯器的獨立複現仍有差距。[2] [3]

## 個人評價與可驗證的延伸想法

我的判斷是：這篇最強的價值在於把「多指令互相干擾」轉成可檢查的 token-to-context 路由問題，並用分開的 ablation 顯示指令隔離與參考隔離各自的效果；它還不是能放心部署的多參考影片編輯解法。它與 EBT、JEPA、VAR 的關係目前是可延伸的研究方向，而非論文已驗證的成果。以下四項都是可證偽假說，不是作者結論：

1. **重疊目標的軟路由或超圖路由。** 把互斥 mask 改成允許同一 token 對多個指令有權重的 assignment，或讓同物件上的指令先組成共享節點，再分別路由屬性與外觀；在同物件雙重編輯、互斥物件編輯兩組測試上比較 LND、ALL、BND、SSO。若軟路由提高 LND 卻增加 reference leakage，便能量化「共享 token」的代價。[2]

2. **用 JEPA 表徵穩定時空區域。** 以凍結 JEPA 的跨影格表徵追蹤物件一致性，作為 attention-derived mask 的第二路定位訊號；和純 TACO mask、SAM 3 mask 比較 mask 時序抖動、動作一致性 MF 與逐指令 LND。這可測試 world-model 表徵能否改善快速運動或遮擋下的區域指派，而不額外訓練影片編輯器。[2]

3. **以 EBT 式能量挑選路由。** 對候選 mask assignment 定義能量 $E=\lambda_{\mathrm{edit}}E_{\mathrm{edit}}+\lambda_{\mathrm{ref}}E_{\mathrm{ref}}+\lambda_{\mathrm{pres}}E_{\mathrm{pres}}$，分別懲罰指令未執行、參考屬性不符與未修改區受損；在推論時比較最低能量路由、目前的逐 token argmax 與人工 oracle。重點是盲測上是否同時提高 ALL 和 SSO，而非只在作者的自動 judge 上最佳化。[2]

4. **把路由由 DiT 搬到 VAR 的尺度 token。** 在視覺自回歸生成／編輯器中測試早期粗尺度能否穩定提供區域歸屬，再於後續尺度用 attention modulation 將每個區域 token 綁到自己的文字與參考條件；以 joint prompt、分尺度 gating、完整路由三種設定比較細節保真、指令交叉洩漏與延遲。若粗尺度定位不能在後續尺度維持，便可直接否證「TACO 式區域路由可自然移植到 VAR」的假設。[2]

## References

[1]: https://arxiv.org/abs/2611.35430 "TACO-Zero: Zero-Shot Multi-Reference Compositional Video Editing — arXiv"
[2]: https://arxiv.org/html/2611.35430v1 "TACO-Zero full paper, version 1 — arXiv HTML"
[3]: https://kaist-viclab.github.io/taco-zero-site/ "TACO-Zero official project page"
[4]: https://arxiv.org/abs/2603.02175 "Kiwi-Edit: Versatile Video Editing via Instruction and Reference Guidance — arXiv"
[5]: https://arxiv.org/abs/2608.03974 "JoyAI-Video-Edit: Real-Time Open-Ended Video Editing with Autoregressive Diffusion — arXiv"
[6]: https://arxiv.org/abs/2608.17566 "CoinVE-200K and CoinVE-Edit — arXiv"
[7]: https://arxiv.org/abs/2606.08415 "CoVEBench — arXiv"
[8]: https://arxiv.org/abs/2602.21835 "UniVBench — arXiv"
[9]: https://arxiv.org/abs/2312.10113 "Focus on Your Instruction: Fine-grained and Multi-instruction Image Editing by Attention Modulation — arXiv"
[10]: https://arxiv.org/abs/2605.01480 "AttnRouter: Per-Category Attention Routing for Training-Free Image Editing on MMDiT — arXiv"
[11]: https://arxiv.org/abs/2607.14681 "ReBind paper, arXiv:2607.14681"
[12]: https://arxiv.org/abs/2610.22744 "OmniXRef paper, arXiv:2610.22744"
[14]: https://arxiv.org/abs/2611.33371 "MotifFlow: Training-Free, Self-Contained Style Transfer from Color to Motif in Rectified Flow Transformers — arXiv"
[15]: https://arxiv.org/abs/2611.35007 "The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps — arXiv"
[16]: https://arxiv.org/abs/2611.22962 "Hierarchical Diffusion Transformer for End-to-End Image Generation — arXiv"
[17]: https://arxiv.org/abs/2611.11200 "Source-Anchored Visual Autoregression for Extreme Image Compression — arXiv"
