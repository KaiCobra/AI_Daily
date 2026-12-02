# AI Daily

## 2026-12-02｜Native View Attention（NVA）：把「每個影像區域只算一次」變成免訓練的線性注意力算子

> **今日一句話**：NVA 不調整位置編碼、不重新訓練、也不做稀疏近似，而是直接改寫 softmax 裡每個鍵的「計數」——把遠方區域池化成一個鍵、近場與少數路由區塊保留目標解析度的 token，再用原生面積當權重；FLUX.1-dev 在 4096² 上 FID 133.9、HPS 31.43、182 秒，比同一條串聯流程的稠密注意力快 2.5 倍，注意力層在 16384² 上快 108 倍。[1] [2]

## 論文基本資料

- **題名**：*Native View Attention: Training-Free Ultra-High-Resolution Image Generation in Linear Time*。[1]
- **作者／單位**：Xuanming Shang、Weijia Zhang、Yuehao Liu、Xiangxuan Ren、Chao Ma；上海交通大學人工智慧學院（Institute of AI）與教育部人工智慧重點實驗室（MoE Key Lab of Artificial Intelligence），Chao Ma 為通訊作者。[2] [3]
- **正式 venue／審查狀態**：arXiv 預印本 v1，提交時間為 2026-11-30 15:45 UTC，分類 cs.CV。官方條目沒有 Comments、沒有 journal reference，專案頁也標示為 “Preprint 2026”；截至 2026-12-02，它是**尚未經同儕審查的預印本**，不能稱為 ICCV／CVPR 錄取論文。[1] [3]
- **程式與專案**：專案頁已上線（`nvattention.github.io` 會轉址到 `xuanmingshang.github.io/NVA/`），但 Code 與 Paper 連結都標為 “coming soon”，因此目前無法復現實驗，也沒有可下載的權重或 kernel。[3]

## 為何選它

今天掃到的候選裡，VUM（2611.40327，12-01）把遮罩式影像建模與擴散去噪統一成「資料恢復」的兩面，題目大但與偏好的方法軸距離較遠；JEPA4R（2611.19771，11-15）用單眼深度點雲做 4D 潛在規劃，JEPA 味道最純，但重點在具身規劃與解碼視覺化；Where Structure Enters a World Model（2611.27149，11-20）比較守恆量監督與 JEPA 風格模型，屬於分析型工作。[16] [17] [18] NVA 則同時命中使用者近期最在意的三個關鍵字：**training-free、attention modulation、image generation**，而且它是候選中最新的一篇（11-30）。[1] [2]

形式發表證據在候選之間沒有差別：四篇都是預印本，沒有任何一篇列出正式會議或期刊。NVA 的優勢不在於機構名氣，而在於它把「為什麼高解析度會壞」與「為什麼成本是平方」收斂成同一個可量測的量——每個影像區域被 softmax 數了幾次；這個量既能在 Fig. 2 上量，也能在 Eq. (4) 上改。[2]

它也不是本論文庫既有主題的重複。庫中已有的 SEGA 從頻譜能量重分配注意力、SWG 對通道做頻譜弱化、VMG 用變異數缺口決定引導尺度，處理的都是「權重或分數怎麼調」；NVA 調的是**鍵的度量**（每個鍵代表多少面積），概念層級不同，且與 PixelRush 這類單步高解析度蒸餾、plan-big-paint-small 這類影片模型分工都不重疊。截至今日，庫內 241 篇報告中沒有 NVA 或高解析度注意力度量的專文。[2] [10]

## 背景／相關研究

免訓練高解析度生成目前有四條主要路線，NVA 的論文把前三條都列為對照。第一條是位置外插，把 RoPE 或位置插值延伸到目標解析度，代表是 DyPE、SigMa 與語言模型脈絡延伸的 YaRN 家族；第二條是注意力溫度或縮放，用 token 數調整 softmax 尖銳度，早期 U-Net 時代的 training-free 變尺寸工作與後來的 SEGA、TIDE 都屬於此類；第三條是串聯與窗注意力，先產生 1024² 佈局，再放大重噪並在目標解析度精修，HiFlow、I-Max、ScaleDiff、HRDiT 都採這個骨架；第四條是直接在高解析度資料上微調或預訓練，例如 Diffusion-4K、UltraFlux 與 PixArt-Σ。[6] [7] [8] [9] [10] [11] [12]

效率路線則是另一條平行線。SpargeAttn 這類免訓練稀疏注意力跳過低權重的 query–key 區塊，目標是逼近稠密注意力的輸出；NATTEN 這類鄰域注意力把感受野限制在固定窗內；Token Merging 在 ViT 上合併相似 token，並在 logit 上加上合併大小的對數，使合併後的 token 仍然「算作」它取代的那些 token；FMMformer、H-Transformer-1D 與 focal attention 則沿用快速多極子法的近場／遠場分解。[13] [14] [15]

NVA 的位置要從這個縫隙看。稀疏注意力想**重現**稠密注意力，所以繼承了稠密注意力的計數錯誤；窗注意力為了省成本乾脆**不算**窗外的區域，於是每個窗都像獨立圖片、內容重複；位置外插與溫度縮放只動 logit 的形狀，不動鍵的數量，所以文字注意力仍然被稀釋。Token Merging 的 log 大小修正與 NVA 的 $m_j$ 是同一種數學裝置，但目標相反：前者要保存稠密注意力的比例，後者要把比例還原成訓練時的值。[2] [13]

## 核心貢獻

第一，論文把兩個症狀歸因到同一個原因。訓練時每個 token 對應固定面積，softmax 中每個面積只出現一次；在 4096² 上，同一個面積被切成 16 個內容幾乎相同的 token，稠密注意力就把它數了 16 次。作者用文字注意力佔比把這件事量出來：在 FLUX.1-dev 上，影像 query 分給文字的注意力從原生解析度的約 16% 掉到 2–4%。[2]

第二，NVA 把「每個面積只算一次」寫成一個可以直接套在預訓練 DiT 上的算子：遠場池化、近場保留、少數路由區塊保留，並用原生面積給每個鍵一個乘數 $m_j$。它在 $\alpha=1$ 時嚴格退化成原本的稠密注意力，在 $\alpha>1$ 時把每個 query 的鍵數固定住，因此成本隨 token 數線性成長。[2]

第三，實驗在兩個骨幹、兩個基準上同時報品質與延遲，並且做了逐元件消融。這在免訓練高解析度文獻裡並不常見——多數工作只報 FID 與幾張視覺對照，很少把「哪個元件貢獻哪個指標」拆開。[2]

## 技術方法

### 原生注意力的計數不變量

令影像在原生解析度有 $s_0\times s_0$ 個 token，在目標解析度有 $s\times s$ 個，放大倍率 $\alpha=s/s_0$。對一個 query $t$，單一 head 的輸出是

$$
o_t=\sum_{j\in\mathcal{K}}\frac{e^{\ell_{tj}}}{\sum_{i\in\mathcal{K}}e^{\ell_{ti}}}\,v_{j},
\qquad
\ell_{tj}=\frac{\langle R(p_t)\,q_t,\;R(p_j)\,k_j\rangle}{\sqrt{d}},
$$

其中 $q_t,k_j,v_j$ 是 QK 正規化後、套用 RoPE $R(p)$ 前的 query、key 與 value，$d$ 是 head 維度，$p$ 是位置。作者把目標解析度上對應同一個原生 token 的 $\alpha\times\alpha$ 個 token 稱為一個 **cell**。訓練時每個 cell 只有一個鍵，所以每個影像面積在 softmax 中恰好出現一次；這是 NVA 想要還原的不變量。[2]

### 稠密注意力為何「數錯」

設某個 cell 內 $\alpha^2$ 個 token 的 logit 幾乎相同，記為 $\ell_c$。稠密注意力把這個 cell 的總權重放大成 $\alpha^2 e^{\ell_c}$，而文字的鍵數不隨解析度增加、權重仍是 $e^{\ell_{\text{txt}}}$。若原生解析度下文字佔比為 $\tau$，在目標解析度下就近似變成

$$
\tau'=\frac{\tau}{\tau+\alpha^{2}(1-\tau)} .
$$

代入 $\tau=0.16$，$\alpha^2=16$ 得 $\tau'\approx 1.18\%$，$\alpha^2=64$（8192²）得 $0.30\%$。實測是 2–4%，比理想值高，正好說明 cell 內的 logit 並不完全相同、稀釋不是嚴格的 $\alpha^2$ 倍；但方向與量級都對，這也是論文敢說「位置外插與溫度縮放不會修好它」的依據——它們不改變鍵的個數，所以 $\tau'$ 的分母不變。[2]

![Fig. 1：同一個 query 在三種注意力下的計數方式，以及 4096² 的實際輸出。稠密注意力把每個面積數 16 次，窗注意力完全不數窗外，NVA 每個面積只數一次。](../../../../asset/2026-12-02-NVA/nva_fig1_attention_counting.jpg)

![Fig. 2：各免訓練方法在 4096² 上相對原生 1024² 的注意力變化。橫軸是距離 16 個原生 token 以上的區域所分到的注意力變化，縱軸是文字注意力佔比的變化。除了 I-Max 複製文字 token 之外，所有稠密方法都把文字佔比壓到 2–4%。](../../../../asset/2026-12-02-NVA/nva_fig2_attention_shift.png)

### 三層鍵集合：近場、路由區塊、遠場

NVA 沿用串聯骨架：第一階段用原生解析度產生 1024² 影像，把它的 latent 上採樣、重噪到 $\sigma^{*}=0.89$，第二階段在目標解析度去噪，所有注意力層都換成 NVA。影像 query 先被分成 $8\times 8$ 的 query 區塊，同一個區塊的 64 個 query 共用一組鍵，這樣 Triton kernel 才能把整塊當成一個稠密單元處理。[2]

鍵集合由三部分組成。**近場** $\mathcal{W}$ 是 query 區塊本身加上周圍區塊（$3\times 3$ 個區塊，邊界向內平移），保留目標解析度的 token。**路由區塊**是固定 42 個遠處區塊，由第一階段的一次原生解析度前向傳播選出：把第一階段的最終 latent 重噪到第二階段的起始噪聲水準，記錄每層每 head 的注意力，每個 query 區塊保留近場以外注意力最高的區塊；這個選擇對每張圖、每層、每 head、每個 CFG 分支只做一次，之後所有去噪步都重用。**遠場**是剩下的所有 cell，每個 cell 平均池化成一個鍵與一個 value：

$$
\bar{k}_{c}=\frac{1}{\alpha^{2}}\sum_{i\in c}k_{i},
\qquad
\bar{v}_{c}=\frac{1}{\alpha^{2}}\sum_{i\in c}v_{i},
$$

位置取 cell 中心 $\bar{p}_c$。三部分不重疊，加上全部文字 token，就是完整的鍵集合。[2]

這裡可以直接驗算鍵數。近場是 $3\times3\times64=576$ 個 token，路由區塊是 $42\times64=2688$ 個，剩下的 $7156-576-2688=3892$ 個是池化鍵，上限則是原生 token 數 $(1024/16)^2=4096$。稠密注意力在 4096² 上有 $(4096/16)^2=65{,}536$ 個影像鍵，所以每個 query 的鍵數被壓到約九分之一，而且這個數字不隨解析度改變。[2]

### 由原生面積決定權重

鍵代表的面積大小不同，所以每個鍵要帶一個乘數 $m_j$，代表它在 softmax 中「算幾次」。池化鍵與文字 token 取 $m_j=1$；目標解析度的單一 token 只覆蓋 $1/\alpha^2$ 個原生 token，取 $m_j=\alpha^{-2}$，等價於在 logit 上加一個 $-\log\alpha^{2}$ 的偏置。這一項就足以讓文字在影像面前的相對權重回到訓練時的水準。[2]

近場不能逐 token 加權，因為它的 logit 用目標解析度的位置，逐 token 乘 $\alpha^{-2}$ 之後總和不保證等於原生注意力給同一批 cell 的總權重。作者改成兩段式：窗內保留目標解析度的內部比例

$$
\bar{o}_{t}=\sum_{j\in\mathcal{W}}\mathrm{softmax}_{j}(\ell_{tj})\,v_{j},
$$

整個窗則領取原生注意力給這些 cell 的總權重

$$
L_{t}=\operatorname*{LSE}_{c\in\mathcal{C}(\mathcal{W})}
\frac{\langle R(p_{t}/\alpha)\,q_{t},\;R(\bar{p}_{c})\,\bar{k}_{c}\rangle}{\sqrt{d}},
$$

其中 $\mathrm{LSE}$ 是在窗的 cell 集合 $\mathcal{C}(\mathcal{W})$ 上取 log-sum-exp，query 用未平移的原生位置，這些池化 cell 只拿來算 $L_t$、本身不是鍵。最後所有鍵共用一個 softmax：

$$
o_{t}=\frac{e^{L_{t}}\,\bar{o}_{t}+\sum_{j\in\mathcal{K}_{t}\setminus\mathcal{W}}m_{j}\,e^{\ell_{tj}}\,v_{j}}
{e^{L_{t}}+\sum_{j\in\mathcal{K}_{t}\setminus\mathcal{W}}m_{j}\,e^{\ell_{tj}}} .
$$

等價的寫法是：把每個近場 logit 平移 $L_{t}-\operatorname{LSE}_{i\in\mathcal{W}}\ell_{ti}$，Eq. (4) 就變成所有鍵上的單一 softmax。這個形式也解釋了為什麼 $\alpha=1$ 時會嚴格退化：此時每個 cell 只有一個 token、所有 $m_j=1$、位置與平移都重合，$L_t$ 就是近場 logit 的 log-sum-exp，Eq. (4) 化回 Eq. (1)。[2]

![論文 Eq. (3) 與 Eq. (4)：近場總權重用 log-sum-exp 取得，其餘鍵用面積乘數加權，最後併進同一個 softmax。](../../../../asset/2026-12-02-NVA/nva_eq3_eq4_fused_softmax.png)

![Fig. 3：NVA 的流程。(a) 第一階段產生 1024² 佈局，上採樣重噪後在 4096² 上用 NVA 去噪；疊圖是一個 query 的原生注意力，用來選路由區塊。(b) 該 query 區塊的鍵集合，橙色是路由區塊。(c) 每個鍵依它覆蓋的原生面積決定權重，近場以整體領取 $e^{L_t}$。](../../../../asset/2026-12-02-NVA/nva_fig3_overview.jpg)

### 與既有做法的差異

位置外插（DyPE、SigMa）與溫度縮放（SEGA、TIDE）只改 logit，不改鍵，所以 $\alpha^2$ 倍的影像質量仍然存在；窗注意力（HRDiT、ScaleDiff）把窗外質量設為零，於是每個窗獨立生成、內容在窗與窗之間重複；稀疏注意力（SpargeAttn）以逼近稠密輸出為目標，因此把計數錯誤一起保留下來。NVA 是唯一把「每個面積算一次」當成約束、並且同時保住全圖視野與線性成本的做法。[2] [6] [7] [8] [9] [10] [15]

## 實驗結果

實作細節如下：骨幹是 FLUX.1-dev 與 Qwen-Image，兩者都在約 1024² 訓練；第一階段與第二階段分別用 28 與 20 步、guidance 4.5（FLUX.1-dev），以及 40 與 29 步、CFG 6 與 4（Qwen-Image）；query 區塊 $8\times8$、近場 $3\times3$ 個區塊、42 個路由區塊，NVA 以 block-sparse Triton kernel 實作，計時在單張 A800 上。[2]

主表在 Aesthetic-Eval@4096（A4K，195 組提示與參考圖）上比較。FLUX.1-dev 上 NVA 的 FID 是 133.9、IS 7.72、CLIP 29.28、HPS 31.43、MUSIQ 62.3、每張 182 秒；最強的免訓練串聯 HiFlow 是 137.5／7.09／29.10／30.74／51.3／375 秒，窗注意力的 ScaleDiff 在 pIS 上以 9.93 勝過 NVA 的 9.38，HiFlow 則在 pFID 上以 54.6 勝過 57.2。NVA 也超過在 4096² 微調的 Diffusion-4K（七項指標全勝）與 UltraFlux（除 pFID 外全勝）。Qwen-Image 上 NVA 的 FID 134.4、HPS 33.13、561 秒，對照 SEGA 的 137.8／32.30／2018 秒與 SigMa 的 1905 秒。[2]

![Table 1：A4K 上的主結果。粗體與底線分別是免訓練方法的最佳與次佳；最後一欄是單張 A800 的端到端延遲。](../../../../asset/2026-12-02-NVA/nva_table1_main_results.png)

較大的 LAION-1K（1,000 條提示、10,000 張不重疊參考圖）給出同樣的排序，而且數字更穩定：NVA 的 FID 46.3、pFID 38.7、pKID 8.57（$\times10^3$）、CLIP 27.53、MUSIQ 57.6，HiFlow 是 47.0／39.7／10.17／26.89／43.0，HRDiT 是 47.7／40.4／10.52／26.89／41.6。MUSIQ 領先第二名 10.9 分，是這組實驗裡差距最大的一項。[2]

![Fig. 4：4096² 的視覺比較（FLUX.1-dev）。上排是整張圖，紅框標出同一個物件；下排是該區域 512² 的原尺寸裁切。SEGA 讓臉佈滿斜線、山變成馬賽克；HiFlow 與 HRDiT 把皺紋變成硬刻線、岩石變成條紋；NVA 同時保住佈局與皮膚、鬍鬚、日照岩石的細節。](../../../../asset/2026-12-02-NVA/nva_fig4_qualitative_flux.jpg)

消融在 FLUX.1-dev 的 A4K 上逐項移除元件。只留近場與文字時，每個窗像獨立的小圖，畫面變成重複扇子與人物的馬賽克，FID 由 133.9 升到 223.4、HPS 由 31.43 掉到 21.17，但 MUSIQ 仍有 61.7——因為它量的是局部銳利度，不是全局一致性，這個細節正好說明單看無參考品質分會誤判。移除 42 個路由區塊後 HPS 掉到 29.85、MUSIQ 掉到 58.1，遠方的關鍵內容（另一側臉頰、鏡片、頭髮、衣服）散成碎片；移除遠場後畫面仍連貫（HPS 30.82），但細節消失，pFID 由 57.2 升到 60.4。[2]

![Table 3：逐元件消融。最後一列把近場改成逐 token 乘 $\alpha^{-2}$，即不採用 Eq. (3) 的 $L_t$。](../../../../asset/2026-12-02-NVA/nva_table3_ablation.png)

最值得注意的是「w/o $L_t$」那一列：pFID 由 57.2 升到 77.5、pIS 由 9.38 掉到 6.84，袖口、皮膚與背景出現規則的區塊格紋。Fig. 7 用原生近場佔比分組說明原因——沒有 $L_t$ 時，近場在原本注意力就很集中的 query 上拿到太少權重，在注意力本來分散的 query 上拿到太多；$L_t$ 把兩端都拉回原生比例（原生 0.60 對上 with $L_t$ 的 0.60，w/o $L_t$ 只有 0.40）。[2]

![Fig. 7：近場佔比的分布。灰是原生 1024² 的參考，淺藍是移除 $L_t$，深藍是完整 NVA；括號內是各組 query 區塊的比例。](../../../../asset/2026-12-02-NVA/nva_fig7_nearfield_share.png)

效率方面，單層注意力時間每加倍邊長成長 4.1–4.2 倍，已接近線性成本的 4 倍因數；稠密 FlashAttention-2 的因數是 16–19 倍。換算下來，NVA 在 4096²、8192²、16384² 上分別比稠密注意力快 6.2、24、108 倍（16384² 上是 0.79 秒對 85.0 秒）；SpargeAttn 每加倍仍成長 14–17 倍，在 16384² 上比 NVA 慢 63 倍；NATTEN 雖然也是線性，但 NVA 在每個解析度上都快 3.9–4.3 倍，因為 64 個 query 共用一組鍵。端到端則受第一階段、非注意力層與 VAE 解碼限制，4096² 上只快 2.5 倍（FLUX.1-dev）與 2.7 倍（Qwen-Image），8192² 上快 8.4 倍。[2]

![Fig. 5：單層注意力在 4096² 到 16384² 的耗時（對數座標）。NVA 的斜率最平，右側箭頭標出 16384² 上的 108 倍差距。](../../../../asset/2026-12-02-NVA/nva_fig5_linear_scaling.png)

## 批判性限制

第一個限制是理論只到「不變量」為止，沒有誤差界。論文說 NVA「像訓練時一樣分配注意力」，但遠場是 cell 平均的池化鍵、近場只保證總權重相等、路由區塊只保證選到注意力最高的 42 塊；這些近似與真正原生注意力之間的差距有多大、會不會在某些 prompt 上放大，文中沒有給 bound，也沒有用 $\alpha$ 掃描去檢驗近似誤差是否隨解析度惡化。[2]

第二個限制是超參數沒有被掃描。$8\times8$ 的 query 區塊、$3\times3$ 的近場、42 個路由區塊都是固定值，消融只做了「有／沒有」，沒有做「多少」。42 這個數字尤其可疑：它直接決定每個 query 能看到多少遠方細節，卻沒有任何曲線說明 21 或 84 會怎樣。[2]

第三個限制是速度優勢有一部分不是來自計數，而是來自區塊共享。64 個 query 共用一組鍵，讓 kernel 能把整塊當稠密單元處理，這也是 NVA 比同樣線性的 NATTEN 快 3.9–4.3 倍的原因（鍵數其實相近：6,400 對 7,156）。換句話說，Fig. 5 的斜率證明的是「鍵數不隨解析度長」，而相對 NATTEN 的倍率證明的是「共享鍵集合的工程效益」，兩件事被放在同一句話裡陳述。[2]

第四個限制是關鍵消融的差距太小、沒有統計檢定。最後一列把近場改成逐 token 乘 $\alpha^{-2}$，HPS 是 31.39、MUSIQ 是 62.7，與完整版的 31.43、62.3 幾乎相同（MUSIQ 甚至更高）；完整版的優勢主要落在 pFID（57.2 對 59.5）與 pIS（9.38 對 8.87）。作者自己寫「HPS 幾乎不變」，但沒有給 seed、信賴區間或 bootstrap，因此「$L_t$ 讓分配更像原生注意力」這個機制解釋，目前只有一組 195 張圖的點估計支撐。[2]

第五個限制是實驗規模。所有數字都是作者自己跑的（包含微調基線），每個方法每個提示只生成一張、共用一個 seed；A4K 只有 195 組，Qwen-Image 只比了 5 個基線。這在預印本階段可以接受，但不足以支撐「在所有免訓練方法中最佳」這種全稱句。[2]

第六個限制是「training-free」不等於便宜。182 秒對上微調模型 Diffusion-4K 與 UltraFlux 的 146 秒，NVA 其實慢了約 1.25 倍；論文標題強調 linear time，但沒有報 8192² 與 16384² 的峰值記憶體，也沒有報 VAE 在 268 百萬像素上的解碼時間，而這兩項在實務上往往先撞牆。[2]

第七個限制是骨幹與模態都窄。兩個骨幹都是在 1024² 訓練的 DiT，沒有視覺自回歸（VAR）、沒有像素空間模型、也沒有影片；Qwen-Image 上的路由與近場設定直接沿用 FLUX.1-dev 的數值，沒有重新校準。此外 Table 3 的註解透露一個設計不對稱：文字 query 只能透過池化遠場看到影像，看不到近場與路由區塊的細節。[2]

最後，Code 標示為 coming soon，表示上面所有數字目前都無法獨立復算；對一個靠自訂 Triton kernel 取得速度優勢的方法，這一點會直接影響社群採用的意願。[3]

## 個人評價與可驗證的延伸想法

我的判斷是：NVA 的價值不在於它又是一個高解析度技巧，而在於它把「注意力」重新定義成影像上的一個**積分**，而解析度只是求積點的密度。稠密注意力在 $\alpha$ 倍解析度上等於用 $\alpha^2$ 倍密的格子做黎曼和，卻沒有把格子面積一起除下去，所以影像的測度被放大了 $\alpha^2$ 倍；$m_j=\alpha^{-2}$ 就是那個面積權重，Eq. (4) 則是一個帶測度的 softmax。這個角度比「計數」更精確，也直接指出可推廣的地方：**任何 token 密度不均勻的 Transformer，都會有同樣的測度問題**。以下是五條我認為可證偽的延伸，沒有一條是作者已驗證的結論：

1. **VAR 的逐尺度面積權重。** VAR 的 next-scale prediction 在 $h_s\times w_s$ 的 token 圖上做 attention，不同尺度的 token 覆蓋面積相差數十倍；若 NVA 的測度觀點成立，跨尺度注意力應該對每個尺度的鍵加權 $m_s=(h_sw_s)^{-1}$（或等價的 $-\log(h_sw_s)$ logit 偏置），而且文字／條件 token 的注意力佔比在尺度之間應該更穩定。可在同一個 VAR 骨幹上比較三種設定——原樣、逐尺度面積權重、加上 NVA 式近場保留——量測每個尺度的條件注意力佔比變異數與 FID。若面積權重讓佔比變異數下降但 FID 不變，就說明這個測度修正對自回歸只是「解釋」而非「改進」，那本身也是有用的負結果。[2]

2. **用能量挑路由區塊，取代 top-attention。** NVA 的路由來自第一階段一次前向傳播的注意力排名，這是貪心的、與後續去噪步脫鉤的選擇。若把路由寫成最小化能量 $E(\mathcal{R})=-\log\sum_{c\in\mathcal{R}}\exp(\mathrm{LSE}_{j\in c}\ell_{tj})+\lambda|\mathcal{R}|$，就能用能量梯度或座標下降在每個 query 區塊上選出一組互相補充（而非彼此重複）的區塊。可檢驗的預測是：在低步數（例如第二階段只跑 10 步）時，能量路由的 pFID 應優於 top-attention 路由，因為它會避開重複選到同一塊高注意力區域；若兩者在所有步數下打平，就說明路由訊號主要來自第一階段佈局、與選擇準則無關。[2]

3. **用 JEPA predictor 的誤差圖當路由訊號。** 既然路由的目的是「告訴 query 該看哪裡」，那麼一個能預測潛在表徵的模型應該比注意力排名更穩定，尤其是在遮擋或大位移時。做法是拿凍結的 JEPA（例如 V-JEPA 2.1）在第一階段 latent 上跑 predictor，取每個區塊的預測誤差，選誤差最高（最不可預測、資訊量最大）的 42 塊。比較注意力路由與誤差路由在 A4K 上的 FID、HPS 與 pFID；若誤差路由只在有遮擋的提示上勝出，就說明兩種訊號其實在補不同的資訊，而不是互相取代。[2] [18]

4. **測度修正的最小充分條件。** 論文只在 $\alpha=1$ 證明嚴格等價，沒有回答「哪些修正才是必要的」。可以做一個 2×2×2 的因子實驗：近場用不用 $L_t$、遠場用不用池化、路由用不用原生位置，共八個變體，量測與原生注意力分布的 KL 距離以及 FID。若 KL 最小的變體不是 FID 最好的變體，就表示「像訓練時一樣分配」不是品質的充分條件，NVA 的理論敘事需要降級為「一個有效的歸一化技巧」。[2]

5. **把測度觀點搬到影片與 CFG。** 影片 DiT 的 3D 位置編碼讓時間軸與空間軸的面積意義不同（時間的「面積」是長度而非平方），可以檢驗 NVA 的面積權重是否要改成 $m=\alpha_t^{-1}\alpha_{xy}^{-2}$。另一個更便宜的實驗是診斷 CFG：條件與無條件分支在同一層的影像測度是否相同；若不同，CFG 的差值其實混合了兩個不同的測度，這會給出一種新的、免訓練的 CFG 校正。[2]

對這個論文庫的意義是：NVA 補上了「training-free + attention modulation」這條線裡最乾淨的一塊——它不改權重、不改位置編碼、不改 prompt，只改注意力該有的度量。它和 SEGA 的頻譜能量重分配、SWG 的頻譜弱化、VMG 的變異數缺口剛好構成四種不同的「免訓練修正」：分別修正鍵的度量、能量的分布、頻譜的支撐與引導的尺度。四者都只動推論期的一個量，這條路線的共通弱點也一樣——缺乏跨模型的超參數自動化，NVA 的 42 與 3×3 目前還是手選的。[2] [10]

## References

[1]: https://arxiv.org/abs/2611.41443 "Native View Attention: Training-Free Ultra-High-Resolution Image Generation in Linear Time — arXiv"
[2]: https://arxiv.org/html/2611.41443v1 "Native View Attention full paper, version 1 — arXiv HTML"
[3]: https://xuanmingshang.github.io/NVA/ "Native View Attention official project page"
[4]: https://github.com/black-forest-labs/flux "FLUX official repository — Black Forest Labs"
[5]: https://arxiv.org/abs/2508.02324 "Qwen-Image Technical Report — arXiv"
[6]: https://arxiv.org/abs/2504.06232 "HiFlow: Training-free High-Resolution Image Generation with Flow-Aligned Guidance — arXiv"
[7]: https://arxiv.org/abs/2510.25818 "ScaleDiff: Higher-Resolution Image Synthesis via Efficient and Model-Agnostic Diffusion — arXiv"
[8]: https://arxiv.org/abs/2608.07003 "HRDiT: Training-Free High-Resolution Image Generation with Off-the-Shelf Diffusion Transformer Models — arXiv"
[9]: https://arxiv.org/abs/2510.20766 "DyPE: Dynamic Position Extrapolation for Ultra High Resolution Diffusion — arXiv"
[10]: https://arxiv.org/abs/2605.22668 "SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers — arXiv"
[11]: https://arxiv.org/abs/2503.18352 "Diffusion-4K: Ultra-High-Resolution Image Synthesis with Latent Diffusion Models — arXiv"
[12]: https://arxiv.org/abs/2511.18050 "UltraFlux: Data-Model Co-Design for High-quality Native 4K Text-to-Image Generation — arXiv"
[13]: https://arxiv.org/abs/2210.09461 "Token Merging: Your ViT But Faster — arXiv"
[14]: https://arxiv.org/abs/2108.02347 "FMMformer: Efficient and Flexible Transformer via Decomposed Near-field and Far-field Attention — arXiv"
[15]: https://arxiv.org/abs/2502.18137 "SpargeAttention: Accurate and Training-free Sparse Attention Accelerating Any Model Inference — arXiv"
[16]: https://arxiv.org/abs/2611.40327 "VUM: Visual Unified Model for Image Generation and Perception — arXiv"
[17]: https://arxiv.org/abs/2611.19771 "JEPA4R: Embodied JEPA World Models with 4D Point Planning — arXiv"
[18]: https://arxiv.org/abs/2611.27149 "Where Structure Enters a World Model: From Predictive Fit to Physical Rollout — arXiv"
