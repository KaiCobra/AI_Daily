# AI Daily
## Guiding Visual Autoregressive Models through Spectrum Weakening（SWG）

**作者：** Chaoyang Wang、Tianmeng Yang、Yunhai Tong。**單位：** 北京大學 通用人工智慧國家重點實驗室／智慧科學與技術學院。**狀態：** NeurIPS 2026（正式會議論文）[20]；arXiv:2511.22991v2，v2 於 2026-11-25 上線（v1 為 2025-11-28），全文 16 頁（含附錄）；有 project page [21]，**查無官方程式碼倉庫**；Semantic Scholar 於 2026-11-30 查詢 `citationCount = 0`（索引可能落後）。

選它的理由：這是近期少見地把「弱模型引導」真正搬進**視覺自回歸**、而且同時命中 VAR、training-free、attention modulation 三個座標的會議論文。它的核心操作小到可以一行寫完——在 attention 的 Q/K/V 上做一次通道維 DFT、丟掉 75% 的頻譜係數、再把範數拉回原值——卻換來 NOVA 在 COCO 上 46.86 → 15.80 的 FID 落差，而且**不需要任何無條件分支的訓練**。對想做 EBT／JEPA 的人來說，它的價值不在分數，而在它把「弱模型」從一個需要另外訓練的物件，降級成「同一個網路的第二次前向」；這正好是能量式引導與 contrastive decoding 之間那個還沒被填滿的縫。

![原文 Figure 1](../../../../asset/2026-11-30-swg/fig1-qualitative.png)

*圖 1：原文 Figure 1。上排是 Lumina-mGPT 原始輸出，下排是加上 SWG 之後。(a) 空提示（無條件）；(b) 有提示，第 4–6 欄的提示分別是「A skateboarder performs a trick at sunset near the beach.」「A utility truck is parked on a residential street.」「A heron stands by the water's edge.」。原始模型把 heron 畫成人、把卡車畫成模糊色塊，SWG 之後才出現可辨識的主體。*

### 核心貢獻

先把這篇放在正確的問題位置上。視覺自回歸模型的品質長期靠 CFG 撐著，而 CFG 有一個結構性代價：訓練時必須同時學一個空提示分支。這帶來三個限制——沒有無條件訓練的模型無法使用、無條件生成完全沒有引導可用、而引導的語義被綁在「有條件 vs 沒條件」這條軸上。擴散模型那邊早就走出另一條路：autoguidance 用「訓練不足的自己」當弱模型，SAG／PAG 擾動 self-attention，TSG 擾動時間步，TPG 打亂 token 順序，這些都不需要無條件分支。但它們全部依賴兩個擴散模型才有的前提：**有時間步**、**每一步都握有整張圖的空間佈局**。自回歸生成兩者皆無——KV cache 讓每個 block 只看得到一個可見 token，patch 層級的空間擾動根本無從下手。

SWG 的貢獻就建立在這個缺口上：

第一，它提出一個**不需要空間佈局的弱化算子**：對長度為 $C$ 的通道向量做 DFT，用二元遮罩只保留一部分頻譜係數，再反變換回通道空間。特徵形狀不變、token 位置不動，所以可以插在任何一層的 attention 上，與 KV cache 完全相容。

第二，它把「弱化」的強度做成**連續可調的旋鈕**：保留比例（頻寬）決定弱模型與強模型的距離，$\omega_s$ 決定引導強度。兩者是分開的，這比 autoguidance 只能靠「訓練幾個 epoch」來控制弱化程度細緻得多。

第三，它給了一個**尺度回復**步驟（頻域或空域 renormalization），這是自回歸場景特有的必需品：自回歸的誤差會沿序列累積，特徵範數一旦被遮罩改小，後面每個 token 都在錯的尺度上被預測，實測會出現重複條紋甚至整張圖崩壞。

第四，實證覆蓋面難得地寬：raster-scan（Lumina-mGPT 7B）、random-order（NOVA 0.3B、RandAR 0.7B）、scale-wise（Infinity 2B、VAR-d16）三種順序；離散 token（Lumina-mGPT、Infinity、RandAR、VAR）與連續 token（NOVA）兩種表徵；類別條件（ImageNet）與文本條件（COCO）兩種情境。這種「同一個 operator 打穿五個模型」的覆蓋，比多數 guidance 論文只測 SDXL 一個模型要誠實。

### 技術方法與公式

#### 1. 起點：自回歸的 guidance 到底在做什麼

視覺自回歸把影像切成 $T$ 個 token，條件分布寫成

$$p(x\mid c)=\prod_{t=1}^{T}p(x_t\mid x_{<t},c),$$

第 $t$ 步的 logits 記為 $z_t=f_\theta(x_{<t},c)$。CFG 的做法是再跑一個空提示分支 $z_{t,b}=f_\theta(x_{<t},\varnothing)$，然後

$$z_t \leftarrow z_{t,c}+\omega_c\,(z_{t,c}-z_{t,b}).$$

把 logits 讀成負能量 $z=-\mathcal{E}$，這個式子其實是對能量做一次線性傾斜：

$$\mathcal{E}_{\text{tilt}}=(1+\omega_c)\,\mathcal{E}_{\text{cond}}-\omega_c\,\mathcal{E}_{\text{uncond}},\qquad p_{\text{tilt}}\ \propto\ p_{\text{cond}}^{1+\omega_c}\,/\,p_{\text{uncond}}^{\omega_c}.$$

也就是「正專家乘上一個負專家」。這個視角立刻說明 CFG 為什麼有效：$p_{\text{uncond}}$ 是邊際分布，除掉它就等於把「不管提示都會出現的先驗」壓下去，留下提示真正多出來的訊息。也立刻說明它為什麼脆：分母只要在某些模式上估計不準，除掉之後就會過衝。

SWG 沿用同一個代數形式，只把弱分支換掉：

$$z_t=z_{t,c}+\omega_s\,(z_{t,c}-z_{t,p}),$$

其中 $z_{t,p}$ 來自**同一組權重** $\theta$，但內部表徵在指定層集合 $\mathcal{S}$ 上被頻譜遮罩弱化。所以它繼承了「正專家／負專家」的結構，卻把「負專家」從一個需要訓練的模型換成一個**執行期即可製造的近似邊際**。

#### 2. 通道維 DFT：一個固定正交基底下的投影

對通道向量 $\mathbf{x}\in\mathbb{R}^{C}$ 做 DFT：

$$\hat{\mathbf{x}}=\mathbf{W}\mathbf{x},\qquad W_{k,n}=\omega^{kn}/\sqrt{C},\quad k,n=0,\dots,C-1,\quad \omega\triangleq e^{-\mathrm{i}2\pi/C},$$

其中 $\mathbf{W}^{*}\mathbf{W}=\mathbf{I}$。取對角二元遮罩 $\mathbf{M}=\mathrm{diag}(M_0,\dots,M_{C-1})\in\{0,1\}^{C\times C}$，$M_i=1$ 表示保留第 $i$ 個頻率，於是

$$\hat{\mathbf{x}}'=\mathbf{M}\hat{\mathbf{x}},\qquad \mathbf{x}'=\Re\big(\mathbf{W}^{*}\hat{\mathbf{x}}'\big).$$

因為 $\mathbf{x}$ 是實訊號、頻譜具共軛對稱，虛部只是數值殘留，取實部即可。

這裡有一個作者沒有明說、但決定了整篇論文解釋力的代數事實：定義 $\mathbf{P}=\mathbf{W}^{*}\mathbf{M}\mathbf{W}$，由於 $\mathbf{M}$ 是對角 0/1 矩陣且 $\mathbf{W}$ 正交，$\mathbf{P}$ 的特徵值只可能是 0 或 1、秩等於保留係數的個數。也就是說

$$\mathbf{x}'=\mathbf{P}\mathbf{x},\qquad \|\mathbf{x}'\|_2\le\|\mathbf{x}\|_2,$$

被丟掉的部分恰是 $(\mathbf{I}-\mathbf{P})\mathbf{x}$。這裡有一個容易被略過的細節：若遮罩本身對共軛對稱（$M_{C-k}=M_k$），$\mathbf{P}$ 就是貨真價實的**正交投影**（$\mathbf{P}^2=\mathbf{P}=\mathbf{P}^{\top}$）；但作者實際用的是 0.25–0.5 這段不對稱的連續頻帶，取實部之後 $\mathbf{P}$ 變成「兩個投影的平均」，不再是投影而是一個收縮算子（奇異值落在 $[0,1]$）。無論哪一種，「秩 $\le 0.25C$、$\|\mathbf{x}'\|_2\le\|\mathbf{x}\|_2$」都成立，所以「頻譜選擇」在線性代數上就是**在一個固定正交基底裡截斷座標**；它與「隨機投影到 25% 維子空間」的差別，只在於基底選了 DFT 而不是隨機矩陣。

這一點為什麼重要？因為 DFT 的索引 $k$ 描述的是「沿通道序列振盪幾次」，而**通道本身沒有空間排序**。所以摘要與引言裡「低頻是粗結構、高頻是細節」的那套影像頻譜直覺，在通道維上並不成立——作者自己在 Fig. 4(c) 也幾乎承認了：固定頻寬、只移動保留頻段的位置，熵差曲線幾乎重合；決定弱化程度的自變量是**頻寬**，不是**位置**。換句話說，這個算子更像「固定子空間的維度截斷」，而不是「頻率濾波」。

![原文 Figure 4](../../../../asset/2026-11-30-swg/fig4-spectrum-analysis.png)

*圖 4：原文 Figure 4。(a) 保留頻段（起點 × 終點）的 15 種組合，左下到右上是頻寬由大到小；頻寬越窄圖越「乾淨」但細節越少（作者形容為「房間變得更整齊」）。(b) 固定起點、改變頻寬時的熵差（弱分支減去基線分支）：頻寬 0.2 時差距最大，0.8 時幾乎貼零。(c) 固定頻寬、只移動位置：曲線形狀高度相似，說明位置幾乎不影響弱化程度。*

#### 3. 弱分支的資訊論辯護，以及它辯護不了的事

作者給的理論只有一行：令 $\mathbf{Z}$ 為任何可能依賴 $\mathbf{x}$ 的隨機變數，$\mathbf{x}'$ 是 $\mathbf{x}$ 的確定函數，由資料處理不等式（DPI）

$$\mathsf{I}(\mathbf{x}';\mathbf{Z})\le\mathsf{I}(\mathbf{x};\mathbf{Z}).$$

這當然是對的，但它只保證「不會變強」，不保證「弱得剛好」。DPI 對任何確定映射都成立，包括恆等映射與常數映射；它無法區分「丟掉 75% 的座標」與「丟掉 99% 的座標」哪個才是好的弱模型，也無法解釋 $\omega_s$ 應該取多少。作者真正的證據是經驗性的：弱分支的預測熵顯著高於基線分支（Fig. 4b），且熵差與視覺上的引導效果同向變動。這是**相關性**，不是機制。

如果要用一句話補上缺掉的機制，我會這樣寫：好的弱分支應該近似**邊際分布** $p(x)$，而不是單純「變笨」。因為 guidance 的代數本質是除掉先驗，若弱分支仍帶著提示訊息（只是變模糊），那麼 $z_{t,c}-z_{t,p}$ 裡就混進了「同一個條件的兩種解析度」，引導會變成自我銳化（sharpening），而不是條件強化。這正好對應觀察到的副作用：$\omega_s$ 一大，precision 從 0.76 升到 0.85，但 recall 從 0.68 掉到 0.59——這是典型的銳化權衡，而不是「更聽話」。所以這篇論文真正缺的測量不是熵，而是**條件洩漏** $\mathsf{I}(\mathbf{x}';\mathbf{c})$：一個熵很高、但條件資訊仍在的弱分支，是個壞的邊際近似。

#### 4. Renormalization：Parseval 與自回歸的誤差累積

遮罩會讓範數變小，這在擴散模型裡只是數值問題，在自回歸裡卻是致命的：第 $t$ 步的特徵尺度錯了，第 $t+1$ 步就在錯的輸入上預測，誤差沿序列複利。作者的解法是把範數拉回原值，提供兩種等價寫法。頻域版是

$$\tilde{\hat{\mathbf{x}}}'=\hat{\mathbf{x}}'\cdot\frac{\|\hat{\mathbf{x}}\|_2}{\|\hat{\mathbf{x}}'\|_2+\epsilon},\qquad \tilde{\mathbf{x}}'=\Re\big(\mathbf{W}^{*}\tilde{\hat{\mathbf{x}}}'\big),$$

空域版是

$$\tilde{\mathbf{x}}'=\mathbf{x}'\cdot\frac{\|\mathbf{x}\|_2}{\|\mathbf{x}'\|_2+\epsilon}.$$

依據是 Parseval：$\|\mathbf{y}\|_2=\|\mathbf{M}\mathbf{W}\mathbf{x}\|_2\le\|\mathbf{W}\mathbf{x}\|_2=\|\mathbf{x}\|_2$，等號只在被丟棄的成分能量為零時成立。所以這個步驟的作用是把弱分支的差異**從範數搬到方向**：兩個分支的尺度一樣，差別只剩「哪些子空間被保留」。消融很直接——不做 renormalization，Lumina-mGPT 的無條件生成會出現重複條紋，接近序列末端時整張圖崩掉（Fig. 5）。

順帶一個容易忽略的細節：$\epsilon$ 的位置決定了極端情況的行為。當保留比例很小、$\|\mathbf{x}'\|_2\to0$ 時，$\|\mathbf{x}\|_2/(\|\mathbf{x}'\|_2+\epsilon)$ 會爆掉，等於把殘存的少數座標放大到原尺度——這時弱分支不再是「模糊版」，而是「把 25% 的座標重新拉伸成完整向量」，其幾何意義與原本的 $\mathbf{x}$ 相差很遠。這也解釋了為什麼頻寬太窄時引導會過頭（Fig. 4a 左上角那些「乾淨到沒有細節」的圖）。

#### 5. 演算法與超參數配置

每個 token 走兩次前向：強分支照常，弱分支在 $\mathcal{S}$ 內的層插入「遮罩 → 反變換 → renormalize」，得到 $z_{t,p}$；然後 $z_t=z_{t,c}+\omega_s(z_{t,c}-z_{t,p})$，若還要疊 CFG 就再加 $\omega_c(z_{t,c}-z_{t,b})$。預設保留 25% 的頻譜成分，$\mathcal{S}$ 取第 4–7 層（Lumina-mGPT、RandAR、Infinity）或第 8–11 層（NOVA）；附錄另外說明保留的是 0.25–0.5 這一段頻帶，$\omega_s$ 分別為 Lumina-mGPT 2、NOVA 3、Infinity 4；RandAR 疊 CFG 時用 $\omega_c=4$、$\omega_s=0.2$；VAR-d16 則把 $\mathcal{S}$ 放在第 0–3 層，無條件用 $\omega_s=2.0$、有條件用 $5.5$。

成本方面，DFT 只作用在少數層的通道維，$O(C\log C)$，RandAR 0.7B 的吞吐由 12.59 降到 11.62 images/s（−7.7%）；全部實驗在單節點 8×A100 上完成，**無任何訓練**。

### 實驗與量化結果

主表是 COCO 的文本生圖，30K 張取樣、FID 對 10K 張計算，涵蓋無條件（空提示）與有條件兩種設定。

| 模型（COCO） | 設定 | FID ↓ | IS ↑ | CS ↑ | AS ↑ |
|---|---|---|---|---|---|
| NOVA（0.3B，連續 token，random-order） | 無條件 | 85.34 | 12.25 | — | 4.03 |
| ＋SWG | 無條件 | **50.37** | **19.12** | — | **5.75** |
| Lumina-mGPT（7B，離散，raster） | 無條件 | 103.53 | 9.71 | — | 5.82 |
| ＋SWG | 無條件 | **101.46** | 9.33 | — | **6.85** |
| Infinity（2B，離散，scale-wise） | 無條件 | 142.61 | 5.45 | — | 5.52 |
| ＋SSG（ICLR 2026） | 無條件 | 157.27 | 4.76 | — | 5.65 |
| ＋SWG | 無條件 | **133.45** | **6.42** | — | **5.75** |
| NOVA | 有條件 | 46.86 | 19.46 | 26.62 | 4.21 |
| ＋SWG | 有條件 | **15.80** | **31.27** | **29.86** | **5.78** |
| Lumina-mGPT | 有條件 | 37.33 | 24.50 | 28.07 | 5.98 |
| ＋SWG | 有條件 | **29.91** | **28.43** | **29.28** | **6.70** |
| Infinity | 有條件 | 33.92 | 35.43 | 31.21 | 6.23 |
| ＋SSG | 有條件 | **31.49** | 35.84 | 31.22 | 6.24 |
| ＋SWG | 有條件 | 30.50 | **38.76** | **31.49** | **6.34** |

NOVA 的落差最大（無條件 −34.97、有條件 −31.06），作者歸因於連續 token 的採樣空間比離散碼本更「鬆」，弱分支能移動的距離更大。離散模型（Lumina-mGPT、Infinity）的增益較小但方向一致，其中 Lumina-mGPT 的 CLIP score 升了 1.21，是唯一一個「文字對齊」也被明確改善的案例。

類別條件（ImageNet 256）的結果要小心讀。RandAR 在**已有 CFG** 的情況下，FID 只從 2.25 走到 2.23，IS 反而由 317.77 掉到 303.96——這基本上是打平甚至略退，作者把它寫成「相容」而非「增益」，措辭是準確的。真正大的落差出現在 VAR-d16：無條件 54.43 → 41.96，有條件 14.49 → 8.74（IS 104.15 → 188.24）。但 VAR-d16 的 14.49 這個基線明顯低於該模型在文獻中的常規水準，所以這個對比的絕對值不宜直接引用，能引用的只有「同一套評估管線下、SWG 讓它變好」這個相對結論。

![原文 Figure 3](../../../../asset/2026-11-30-swg/fig3-guidance-sweep.png)

*圖 3：原文 Figure 3。RandAR 在類別條件下對 $\omega_s$ 的掃描（左至右：FID、IS、Precision、Recall）。FID 由 8.1 降到 6.55 後回升，最佳點在 $\omega_s=3.0$；IS 從 166.56 單調升到 255.27；precision 由 0.76 升到約 0.85；recall 由 0.68 降到 0.59。曲線的形狀與 CFG 的掃描曲線同構，這是「SWG 本質上仍是銳化」最直接的證據。*

消融提供了這篇論文最有價值的部分。第一組是**弱分支的建構方式**（NOVA，無條件，1K 張）：不引導 139.75、對特徵做平均 112.79、剪掉整層 110.87、空間 renormalization 105.98、頻譜 renormalization 104.51。也就是說「遮罩 + 拉回範數」比「平均」與「剪層」都好，但差距在 6–8 個 FID 的量級，不是壓倒性的。

第二組是**遮罩插在哪裡**（Fig. 6）：單獨作用在 Q、K、V 上，或三者聯合，全部都能生成合理影像，只是佈局與上下文重點不同。這個結果其實比作者自己說的更強：它意味著引導效果**不依賴特定的結構位置**，因此也不太可能依賴「頻譜」的語義——任何能讓表徵「少一點資訊、但方向不歪」的算子，大概都能達到類似效果。

第三組是**層的選擇**（Fig. 7）：越靠前的層影響越大，越靠後越弱；但放在最前面又會讓強弱差距過大，導致細節全失。這與頻寬的結論一致——弱化程度需要一個中間值，太大太小都壞。

第四組是與 CFG 的相容性：NOVA 在已有 CFG 時 FID 67.59 → 67.02（1K 張），最佳組合是 $\omega_c=3.8$、$\omega_s=0.4$ 得到 FID 5.26；Infinity 的 DPG-Bench 由 73.43 升到 77.03，GenEval 由 0.67 升到 0.68（colors 0.84 → 0.86、color attribute 0.58 → 0.62、counting 0.62 → 0.60）。這些增益都在 1–4 分的量級，屬於「可用但不驚豔」。

最後一個附錄實驗值得單獨提出：SWG 也能用在擴散模型上。在 SDXL 上對中間層的 query 保留最後 10% 頻譜成分，無條件 FID 由 185.76 降到 137.75（SEG 138.14），有條件由 108.03 降到 68.94（SEG 75.02），IS 14.58 → 23.89（SEG 20.06）。這說明「在通道子空間上截斷」這個算子本身與生成範式無關，真正與範式相關的只是「要在哪一層、用多大的 $\omega$」。

### 相關研究脈絡

把這篇放進譜系裡，它站在三條線的交會點。

第一條是 **CFG 與弱模型引導**。CFG [1] 用訓練時學到的無條件分支當負專家；autoguidance [2] 把負專家換成「訓練不足的自己」，效果更好且不需要條件；SAG [3]、PAG [4] 擾動 self-attention map；SEG [5] 從能量曲率的角度平滑 attention 的能量景觀；TSG [6] 擾動時間步；STG [7] 剪掉部分層；TPG [8] 打亂 token 順序。SWG 的位置很清楚：它是**唯一一個同時適用 raster、random-order、scale-wise 三種自回歸順序**的成員（原文 Table 1 就是這張對照表），代價是它必須放棄「空間擾動」這整類手段，改用通道維的線性投影。

第二條是 **VAR 專用的引導**。SSG [9]（ICLR 2026）是目前最直接的對手：它同樣是 training-free、同樣在頻域操作，但它的論證是「每個尺度必須貢獻前一個尺度解釋不了的高頻殘差（semantic residual）」，因此需要完整的多尺度空間結構，只能用在 scale-wise 模型。實測上兩者互有勝負——Infinity 有條件時 SSG 31.49 略勝 SWG 30.50，但無條件時 SSG 反而把 FID 從 142.61 推到 157.27，而 SWG 降到 133.45。這個對照其實點出了兩條路線的分工：SSG 修的是「尺度間漂移」，SWG 修的是「模型本身不夠自信」，前者需要結構，後者只需要一個弱分支。同一個團隊（Shahabadi 等）稍早的 ATLAS [10] 與 VISTA [11] 走的是第三條路：用 cross-attention 分數或 test-time 組合對齊在候選之間做選擇，屬於「搜尋式」而非「擾動式」的引導。

第三條是**頻域與自回歸的交集**。Frequency AR [12] 把頻域係數當成生成目標，FreeU [13] 在 U-Net 的 skip 上做頻譜重加權，兩者都在「訊號的頻率」這個意義上使用頻譜；SWG 借用同一套數學，但作用對象是**通道**，語義已經不同。這個挪用是否合理，取決於一個尚未做的實驗：把 DFT 換成 Hadamard 或隨機正交基底，結果會不會一樣。

實驗台上的五個模型也值得記下它們的來歷，因為這決定了結論的外推範圍。VAR [15] 是 next-scale 預測的起點；Infinity [16] 把碼本推到 bitwise 的 $2^{32}$ 級別，是 scale-wise 目前最強的開源基線之一；RandAR [17] 證明 decoder-only 模型可以用任意順序生成，因此對「空間佈局」的依賴最低；NOVA [18] 不用向量量化、直接在連續空間做自回歸，是本文增益最大的模型；Lumina-mGPT [19] 則是 raster-scan 的大模型代表。這五個模型橫跨 0.3B 到 7B，但全部是 2024–2025 年的架構——Emu3.5、Janus-Pro 這一代統一模型沒有被測到，這是把結論外推到「現在的模型」時要保留的地方。

與本庫既有的閱讀連起來看，還有兩條線。一是 VMG（Guidance as Variance Matching）[14] 給了 $\omega$ 的閉式估計：引導的本質是把後驗均值的變異數缺口補回來，而「弱分支」的協方差結構決定了需要多大的 $\omega$；SWG 用掃描選 $\omega_s$，恰好是 VMG 想取代的那件事，兩者可以合流。二是 ATLAS／Any-Order-AR／G-STAR 這幾篇分別處理「候選選擇」「解碼順序」「token 容量」，SWG 處理的是「同一組權重的前向擾動」，四者其實是 VAR 推論期的四個正交旋鈕。

### 限制與個人評價

先說它站得住的部分。這篇論文的實驗紀律在 guidance 類論文裡算好的：五個模型、三種順序、兩種表徵、兩種條件，主表與附錄表格的數字能對上，負面結果（RandAR 疊 CFG 只 −0.02 FID、IS 反而掉）也照實寫出來，沒有把它包裝成「全面提升」。附錄還把 SDXL 的擴散實驗一起做了，說明算子本身與範式無關。這些都是加分項。

再說它站不住的部分，我認為有三處。

**第一，頻譜的敘事大於它的內容。** 通道維 DFT 沒有「低頻＝粗結構」的物理意義，而作者自己在 Fig. 4(c) 的結果（位置幾乎不影響熵差）已經暗示了這一點，卻仍在摘要與引言裡沿用影像頻譜的語言。缺少的關鍵對照是：**保留同樣 25% 維度、但用通道連續切片或隨機正交基底**。如果兩者打平（我認為很可能），那麼這篇論文真正的方法貢獻就該被重述為「在固定子空間上做維度截斷 + 尺度回復」，而「頻譜」只是其中一個任意選擇的基底；如果不打平，那才證明通道頻譜真有語義。這個實驗成本極低，卻能決定整篇論文的定位，缺席是有點可惜的。

**第二，理論與效果之間沒有橋。** DPI 只說「不會更強」，對「多弱才好」完全沉默。$\omega_s$ 在五個模型上分別取 0.2、2、3、4、5.5，跨了將近 30 倍，這說明它不是 hyperparameter-free，而是「每個模型都要重掃一次」。真正該給的是「弱化程度」與「條件洩漏」之間的定量關係：如果弱分支的 $\mathsf{I}(\mathbf{x}';\mathbf{c})$ 還很高，guidance 就退化成銳化，這正好解釋 recall 為什麼會從 0.68 掉到 0.59。作者量了熵，卻沒量條件資訊，這是機制層面最明顯的缺口。

**第三，評估口徑有點鬆。** 同一篇論文裡 NOVA 的無條件基線在 Table 2 是 85.34（30K 張），在 Table 4 是 139.75（1K 張）；1K 張的 FID 本身變異就大，用在小樣本上比較「弱分支建構方式」時，6–8 分的差距有多少是雜訊並不清楚。全篇沒有 seed、沒有標準差，也沒有說明 FID 的參考統計量是怎麼算的（這在自回歸模型上尤其敏感，因為樣本數直接影響 FID 的偏低程度）。主表的增益（NOVA −31 FID）方向應該是真的，但幅度不宜當成精確值引用。

**我怎麼評價它的意義。** 這不是一篇機制突破的論文，而是一篇「把一個已知想法搬到對的地方，並且搬得很乾淨」的論文。它最漂亮的一點是把弱模型的成本結構改了：autoguidance 需要多訓一個模型、CFG 需要多訓一個分支，SWG 只需要**多一次前向**，而且這次前向與強分支共享權重與 KV cache 的前綴。對實務而言，這意味著任何一個已經開源、但沒有無條件分支的 VAR 模型，都可以立刻獲得「不需要重訓的引導」；對研究而言，它把「弱模型」變成一個可以在執行期任意製造的物件，而製造方式（遮罩哪一層、丟多少維、用什麼基底）本身就是一個新的設計空間。

對你的研究方向，它的價值在三個地方。一是**能量視角**：$z_{t,c}+\omega_s(z_{t,c}-z_{t,p})$ 就是 $\mathcal{E}_{\text{tilt}}=(1+\omega_s)\mathcal{E}_{\text{strong}}-\omega_s\mathcal{E}_{\text{weak}}$，如果 $\mathcal{E}$ 是 EBT 的純量能量，這個 tilt 不需要第二個模型，只需要同一個網路在兩個 latent 狀態上讀兩次能量——這正是 EBR 那種「一個能量、多個讀數」的設計思路可以接上的地方。二是**JEPA 視角**：弱分支的本質是「讓表徵失去一部分可預測性」，這與 JEPA 的遮罩預測目標是同構的；如果把弱分支換成 predictor 在遮罩 latent 上的預測，guidance 方向就變成「實際表徵減去預測表徵」，也就是預測誤差本身，這是一個可以直接驗證的替代方案。三是**VAR 視角**：目前 $\omega_s$ 是全域常數，但 scale-wise 模型本來就有「哪個尺度該承擔多少細節」的預算問題（SSG 的 semantic residual 論證、G-STAR 的容量代數都在講同一件事），逐尺度的 $\omega_s(s)$ 與 bandwidth$(s)$ 是一個明顯還沒有人做的排程問題。

### 可驗證的延伸問題

**一、基底不變性測試。** 固定保留 25% 維度，把 DFT 換成 DCT、Hadamard、隨機正交矩陣、以及「通道索引連續切片」，在 NOVA 與 Infinity 上各跑一次 $\omega_s$ 掃描。若四者曲線重合，則「頻譜」可被刪除，方法退化為 rank-0.25 投影，論文的正確定位應改寫；若 DFT 顯著較好，則通道頻譜確實攜帶與生成難度相關的結構，值得進一步做「哪些通道頻段對應哪些語義」的歸因。這個實驗不需要訓練，一天可以做完。

**二、條件洩漏的定量測量。** 對弱分支的輸出做兩件事：(a) 用凍結的 CLIP／SigLIP 計算 $\mathbf{x}'$ 與提示 $c$ 的相似度，與基線分支比較；(b) 在 $\mathbf{x}'$ 上訓練一個線性 probe 預測 $c$ 的類別（ImageNet 設定下可直接做），得到 $\hat{\mathsf{I}}(\mathbf{x}';\mathbf{c})$。若引導增益與「熵差」的相關性弱、而與「條件洩漏」的相關性強，則本文的機制解釋需要改寫，且 $\omega_s$ 可以從洩漏量直接推算，不必掃描。

**三、能量版 SWG（不需要弱模型）。** 在 EBT 式模型上，把同一個網路在「乾淨 latent」與「遮罩後 latent」上各讀一次能量 $E(z)$ 與 $E(z')$，用 $\nabla_z[(1+\omega)E(z)-\omega E(z')]$ 做 $K$ 步下降，檢驗是否能复現 SWG 的增益。關鍵預測：若能量面在遮罩方向上近似線性，兩者等價；若非線性，能量版應該更好，因為它是在能量空間做 tilt 而不是在 logits 空間做外插。

**四、JEPA 版的「預測弱化」。** 取 V-JEPA 2 或 I-JEPA 的 predictor，對當前 latent 餵入被遮罩的 context，得到 $\hat{z}$，用 $z-\hat{z}$ 當引導方向（乘上 $\omega$），檢驗 (a) 是否比頻譜遮罩更有效、(b) predictor 的誤差是否能當「引導強度」的自動門控（誤差大代表表徵不穩，此時應降低 $\omega$）。這條線的額外好處是把 JEPA 從「表徵學習」帶進「生成控制」，目前幾乎沒有人做。

**五、逐尺度的排程。** 在 Infinity／VAR 上把 $\omega_s$ 與 bandwidth 都做成尺度的函數，比較三種排程：全域常數（現況）、粗尺度強／細尺度弱、以及由 SSG 的 semantic residual 大小反推的 $\omega_s(s)\propto 1/\|\text{residual}_s\|$。同時量測每個尺度的熵差，檢驗「熵差曲線」是否真能預測「該尺度的最佳 $\omega_s$」——這是把 Fig. 4(b) 從診斷工具升級成控制器的關鍵一步。

**六、與 VMG 合流，把 $\omega_s$ 變成算出來的。** 用 VMG 的變異數缺口框架，把弱分支視為「協方差被壓縮的 checkpoint」，估計 $\operatorname{Cov}(\Delta)$ 與 $\operatorname{Cov}(x_0)$ 的比值，得到閉式 $\omega_s^\star$。若預測值與掃描值吻合（VMG 在 11 個模型上報 Spearman 0.96），則 guidance 超參數的問題在自回歸上也被解決；若不吻合，則說明自回歸的誤差累積讓「後驗變異數」的假設失效，這本身就是一個有價值的負面結果。

**七、失敗模式的線上偵測。** 作者觀察到頻寬太窄時會出現「乾淨但沒有細節」的圖，$\omega_s$ 太大時會出現重複紋理。把這兩個症狀做成零參數感測器：用連續 token 的預測熵（或離散 token 的 top-1 機率）與相鄰 token 的自我相似度當特徵，線上調整 $\omega_s(t)$，檢驗是否能同時拿到高 precision 與不掉 recall。這與 EBR 用 $\|\nabla E\|$ 當停止準則、用 $p_n$ 當崩壞感測器是同一種設計語言。

**八、嚴格 zero-shot 的邊界。** SWG 是 training-free，但不是 zero-shot：它需要對每個模型重掃 $\omega_s$，也需要知道哪幾層該遮。可做一個「跨模型轉移」實驗——用 NOVA 掃出的 $\omega_s$ 直接套到 Lumina-mGPT 與 Infinity，量測需要重新校準的倍率。若倍率與模型的隱藏維度或有效秩有系統性關係，就能把「重掃」變成「按公式換算」，這才是真正的 zero-shot 推論算子。

## References

[1]: https://arxiv.org/abs/2207.12598 "Classifier-Free Diffusion Guidance"
[2]: https://arxiv.org/abs/2406.02507 "Guiding a Diffusion Model with a Bad Version of Itself"
[3]: https://arxiv.org/abs/2210.00939 "Improving Sample Quality of Diffusion Models Using Self-Attention Guidance"
[4]: https://arxiv.org/abs/2403.17377 "Self-Rectifying Diffusion Sampling with Perturbed-Attention Guidance"
[5]: https://arxiv.org/abs/2408.00760 "Smoothed Energy Guidance: Guiding Diffusion Models with Reduced Energy Curvature of Attention"
[6]: https://arxiv.org/abs/2407.02687 "No Training, No Problem: Rethinking Classifier-Free Guidance for Diffusion Models"
[7]: https://arxiv.org/abs/2411.18664 "Spatiotemporal Skip Guidance for Enhanced Video Diffusion Sampling"
[8]: https://arxiv.org/abs/2506.10036 "Token Perturbation Guidance for Diffusion Models"
[9]: https://arxiv.org/abs/2602.05534 "SSG: Scaled Spatial Guidance for Multi-Scale Visual Autoregressive Generation"
[10]: https://arxiv.org/abs/2610.25390 "ATLAS: Attention-Guided Test-Time Latent Selection for Compositional Visual Autoregressive Generation"
[11]: https://arxiv.org/abs/2608.22521 "VISTA: Test-Time Compositional Alignment for Visual Autoregressive Generation"
[12]: https://arxiv.org/abs/2503.05305 "Frequency Autoregressive Image Generation with Continuous Tokens"
[13]: https://arxiv.org/abs/2309.11497 "FreeU: Free Lunch in Diffusion U-Net"
[14]: https://arxiv.org/abs/2611.34801 "Guidance as Variance Matching"
[15]: https://arxiv.org/abs/2404.02905 "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"
[16]: https://arxiv.org/abs/2412.04431 "Infinity: Scaling Bitwise Autoregressive Modeling for High-Resolution Image Synthesis"
[17]: https://arxiv.org/abs/2412.01827 "RandAR: Decoder-only Autoregressive Visual Generation in Random Orders"
[18]: https://arxiv.org/abs/2412.14169 "Autoregressive Video Generation without Vector Quantization"
[19]: https://arxiv.org/abs/2408.02657 "Lumina-mGPT: Illuminate Flexible Photorealistic Text-to-Image Generation with Multimodal Generative Pretraining"
[20]: https://arxiv.org/abs/2511.22991 "Guiding Visual Autoregressive Models through Spectrum Weakening"
[21]: https://wang-chaoyang.github.io/project/swg "SWG project page"
