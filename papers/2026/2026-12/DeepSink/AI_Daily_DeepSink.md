# AI Daily

## 2026-12-04｜Anchored and Aging（DeepSink）：next-scale 自回歸的注意力匯不是排水口，而是模型回讀自己過去的通道

> **今日一句話**：語言模型的 attention sink 被解釋成「閒置排水口」，於是有 gpt-oss 的學習式 sink bias、Qwen 的 gated attention 這類「給每個 head 一個不花注意力的選項」的架構補丁。這篇把同樣的問題搬進 next-scale 視覺自回歸，結論卻相反：Infinity-2B 全部 512 個 head 的普查顯示，早期 sink 被模型自己的 2D 網格與 RoPE 相位**錨定**（圖像左右翻轉不動、把 query 相位鏡像就整排搬走，192/192），但它們仍承載影像內容（9.2% 的 slot 承擔 60.2% 的可轉移效果）；後期那批「多而弱」的 sink 更不是空槽，每一份凍結的 KV 快取會隨**年齡**從「合成新內容」逐步轉成「回讀影像已有的粗參考」，12×12 快取的參考對齊從 0.27 升到 0.83。這解釋了為什麼 SparVAR、HACK、AMS-KV 這些免訓練快取方法都必須保留最早的幾個尺度——不是因為它們是數值緩衝，而是因為它們是資訊通道。[1] [2] [3]

![Fig. 1：論文總覽。左側是 next-scale 生成：每個尺度只寫一次 K/V，之後所有更細的尺度都讀同一份快取，13 步從 1×1 走到 64×64。右上（A）是本文第一個發現：以「個數」計，最新的 64×64 網格佔 92–93% 的 sink；以「注意力質量」計，最早的 1×1 與 2×2 在最後一步仍佔 65–69%，而且兩張圖由不同層畫出來（當前尺度的 sink 多來自第 0–7 層，早期 sink 的質量多來自第 24–31 層）。中右（B）是第二個發現：圖像鏡像後內容移到鏡像格，但 2×2 的 sink 留在原格（96/96 個 prompt）；只把 query 的水平 RoPE 相位鏡像，sink 就整排搬到另一列。右下（C）是第三個發現：同一份凍結的 s₅ 快取，年齡 0 時是「當前尺度」，年齡 1 時換了一批讀它的 head（86–91% 的 sink 位置換了 top-1 reader），年齡 5 時被當成影像的粗參考（對齊 0.81–0.84）。](../../../../asset/2026-12-04-DeepSink/deepsink_fig1_teaser.png)

## 論文基本資料

- **題名**：*Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression*。[1]
- **論文連結**: https://arxiv.org/abs/2612.01437（abs）、https://arxiv.org/pdf/2612.01437v1（PDF）。
- **作者／單位**：Ziyang Wang、Chenxu Yao、Yu Tian、Qixi Lu、Lei Huang、Xinyi Zeng、Xianlin Zhang、Xiang Gao、Jiahao Zhu、Xuling Zhang、Xueming Li、Yue Zhang，共 12 人。第一作者與多數作者來自北京郵電大學（BUPT），Yu Tian 與 Xuling Zhang 來自奇虎 360，Xinyi Zeng 來自清華大學。[1] [2]
- **發表狀態**：arXiv 預印本 v1，2026-12-01 提交，cs.CV，21 頁、14 張圖，CVPR 雙欄模板，但沒有 Comments 欄位、沒有 journal reference、PDF 頁尾沒有會議名。截至 2026-12-04 是未經同儕審查的預印本，不能算 CVPR／ICCV／NeurIPS 錄取論文。[1]
- **程式碼與資料**：GitHub `g1239/DeepSink`（Apache-2.0，2026-11-27 建立，5 個 commit），含分析鏡頭 `deepsink/`、Figure 2 的一鍵復現腳本、COCO-96 與 Parti-96 的 512-head 普查資料（76 MB，CC BY 4.0）、CPU 測試，以及附錄 J 的 tiny 模型訓練程式。專案頁另附互動式 head browser。[2] [3]
- **被引用情況**：Semantic Scholar 查詢在本次執行中被限流（HTTP 429），未能取得引用數；論文發表僅 3 天，推測仍為 0，檢索也未見後續引用文獻。這是判斷「是否值得跟進」時必須自己承擔的風險，而不是文獻共識。[4]
- **實驗規模**：主模型 Infinity-2B，32 層 × 16 head = 512 個 head、13 個尺度、兩條 CFG 分支全部普查；分布性結論用 80 個 discovery 輸入，並在 COCO-96（96 張未用過的 val2017 影像，歷史由真實影像編碼）與 Parti-96（96 個未用過的 PartiPrompts，歷史由模型自己生成）上確認；另在 STAR、Switti、HART、Infinity-8B 四個預訓練模型上重複，並在兩個 GPU 型號（RTX 4090D、A800-SXM4）上重跑對硬體最敏感的結論。[1]

## 為何選它

今天掃到的候選有四篇都碰到本庫的主軸，但只有一篇是**機制解剖**，其餘三篇是「訓練流程」或「工程策略」。

**JudgeJEPA**（2612.04116，12-02）把 JEPA 的未來表徵預測接上條件流匹配解碼器，把預測軌跡渲染成影像，再讓多模態大模型打分，並用 group-relative preference（JudgeGRFO）把「物理合理性」與「任務相關性」的判斷回傳成 reward-weighted flow matching 的權重。它在 EgoDex、Physion、Maze 上報 SOTA，對 JEPA 的「均勻監督問題」是一個有意思的解法，但它是訓練管線，沒有回答「JEPA 的 predictor 到底讀了什麼」。[5]

**SedimentKV**（2612.04959，12-03）是 training-free 的自回歸影片 KV 快取策略：在 sink 與最近窗口之間的中段 KV 裡，注意力是廣布的，而且中段 KV 是「連續的視覺參考」，用相似度挑選會把累積的視覺漂移鎖進去，因此改為保留較早、漂移較少的參考。它的結論與本文幾乎是同一個命題在影片端的翻版，但它只做工程，不做機制。[6]

**GOT-FM**（2611.40590，11-30）問的是 flow matching 的 coupling 選擇：兩個 coupling 可以有相同的邊際、相同的幾何成本、每個時間點的預測誤差也相同，卻導致不同的學習效果；作者把「更新後損失對 coupling 的導數」當成成本，排序有限的 coupling 池。數學乾淨，但實驗規模小，而且與 VAR 的距離較遠。[7]

選 DeepSink 的理由有三個。第一，它直接回答本庫已經累積的待解問題：2026-10 的 AttentionSinks 報告量到 Infinity-2B 的 global token position 0 有 37.52% 的 top-1 sink ratio，並發現從 s₁ 起移除 position-0 會讓 GenEval 從 64.56 掉到 11.37，但沒有解釋「為什麼是它、它承載什麼」；DeepSink 用位置、寫入時間、內容三個可分離的控制補上這一塊。[8] 第二，它把「快取該保留哪一段」從經驗規則變成可量測的幾何量：參考對齊、共享寫入回收率、每單位寫入的參考投影，這些都是可以直接接到 SparVAR、HACK++、AMS-KV 的選擇準則上的。[9] [10] [11] 第三，它的實驗設計有真正的反事實控制（鏡像、固定快取、捐贈者 V 替換、匹配訓練），而不是只報相關係數，這在本庫近期的 sink 相關報告中是最紮實的一篇。

它也不是既有主題的換皮。本庫 2026-12-02 的 NVA 談的是「一個影像面積在 softmax 裡被數了幾次」，用平均池化與 log-sum-exp 讓遠場只算一次；DeepSink 談的是「同一個鍵在不同年齡被讀成什麼」，兩者共用「softmax 的計數幾何」這個母題，但一個作用在空間維度、一個作用在時間（尺度）維度，而且 DeepSink 的判準本身就是在對抗「跨尺度共同歸一化」造成的誤讀。[12]

## 背景／相關研究

要理解這篇的位置，得先分清楚四條一直在互相靠攏的路線。

第一條是**語言模型的 sink 帳本**。Xiao 等人在 StreamingLLM 裡把「視窗化生成時吸收大量注意力的最初幾個 token」命名為 attention sinks，並用「保留它們就能讓串流生成穩定」來實作；Sun 等人把成因追到 massive activations，也就是少數維度出現極大值、在殘差流裡充當偏置；Gu 等人則把 sink 描述成 key bias，專門儲存多餘的注意力而不貢獻 value；Bondarenko 等人主張 sink 讓 head 可以「什麼都不做」，以吸收離群值、方便量化；Barbero 等人問「LLM 為什麼要看第一個 token」，答案是防止過度混合、保留一個可回退的錨點；Guo 等人則在 dormant head 裡看到 value-state 的排空。Fesser 等人把這些說法整理成「自適應 no-op」與「廣播」兩類，並指出架構干預應該分開處理。旗艦模型現在已經把處理方式寫進設計：gpt-oss 與 DeepSeek-V4.1 在 softmax 分母加一個可學習的 per-head sink bias，Qwen3.8-Next 用 gated attention 給每個 head 一個輸出閘，Mamba 與 Gated DeltaNet 這類線性注意力則根本沒有 softmax 競爭。[13] [14] [15] [16] [17] [18] [19] [20] [21]

第二條是**視覺模型裡的 sink 與 register**。Darcet 等人發現 ViT 會在背景 patch 上長出高範數 token，並提議用 register token 吸收它們；Kang 等人則在多模態大模型裡量到視覺 sink，移除後答案幾乎不變。這些模型都用 2D 網格，但沒有「寫一次、讀多次」的快取結構，所以它們的 sink 與 next-scale 的 sink 不是同一個物件。[22] [23]

第三條是**next-scale 視覺自回歸**。VAR 把逐像素的 next-token 預測換成由粗到細的 next-scale 預測，Infinity 用 bitwise token 把它推到文字生圖與高解析度；每個尺度的 K/V 在寫入後不再更新，所有更細的尺度在同一個 softmax 裡讀它。這帶來了語言模型沒有的經濟學：快取是昂貴的，但每個尺度對後續尺度的價值會隨時間改變。[24] [25]

第四條是**快取與稀疏化**。SparVAR 在 CVPR 2026 把前五個尺度當成稠密 sink 保留、其餘做稀疏加速；HACK 在 AAAI 2026 用 head-aware 的方式壓縮 KV，HACK++ 進一步改進；AMS-KV 保留前兩個尺度。它們的共同假設是「早期尺度重要」，但沒有人問「為什麼重要、重要在哪個位置、能不能用更少的位元保留同樣的資訊」。[9] [10]

在這個背景下，唯一一篇直接碰過同一塊的是 Li 等人 2026-10 的 *Exploring Attention Sinks in Text-to-Image Transformers*（arXiv:2610.13337）。它定位了 sink、量了跨階段的漂移、做了 logit 懲罰、value 替換與 head 剪枝的干預，並報了 Infinity-2B 在移除早期 global token 後的大幅退化。但它留下三個沒有回答的問題：早期尺度為什麼會變成 sink、sink 到底承載什麼、以及凍結的快取隨時間被怎麼讀。DeepSink 的整篇論文就是這三題。[8] [26]

## 核心貢獻

第一個貢獻是**分析鏡頭**：把「位置」、「寫入時間」、「內容」這三個在 1D 序列裡綁死的性質，各自給一個獨立的控制。鏡像影像（在 tokenizer 之前翻轉）讓內容移到鏡像格，而模型的座標不動；追蹤同一份凍結快取（從它是當前尺度的那一步，一路跟到最後一步）讓寫入固定、只讓讀取端改變；把 sink 的 K/V 換成另一張圖的，只改變它們承載的內容。這三個控制在 1D 序列裡都沒有對應物，而它們共用一個尺度無關的判準：所有可見鍵的注意力份額。[1]

第二個貢獻是**兩個族群的區分**。以「個數」計，sink 看起來淹沒了最新的網格；以「質量」計，最早的兩個尺度在最後一步仍佔 65–69%。兩張圖由不同的層畫出來：當前尺度的 sink 有 60–62% 來自第 0–7 層，早期 sink 的質量有 67–68% 來自第 24–31 層。這意味著「按位置出現頻率排序」量到的是網格大小，而不是注意力本身；也意味著早期與後期的 sink 是兩種不同的物件，必須分開處理。[1]

第三個貢獻是**早期 sink 的錨定與內容**。2×2 尺度的四個 cell 在出生時輸入完全相同（都是 1×1 code 的上採樣），因此在第一層裡，它們的差異只能來自 RoPE 的**位置相位**。作者把這件事寫成一個精確的式子 $o_i=V_1+\alpha_i(V_0-V_1)$（誤差 $7\times10^{-4}$，bf16 精度），並用兩個方向相反的干預證明：鏡像影像，sink 不動（96/96）；鏡像 query 相位，sink 整排搬走（192/192），而兩個無參考品質指標（MUSIQ、MANIQA）的變化都落在原生 seed-to-seed 差距之內。錨定不等於空：2×2 的 sink 集合佔該尺度 9.2% 的 slot、53% 的注意力，其 value 承載 60.2% 的可轉移內容效果，而 key 只佔不到 5%。[1]

第四個貢獻是**後期 sink 的老化**。從 4×4 到 24×24，每一份被追蹤的凍結快取都走同一條路：出生時與「捐贈者在這一步的新內容」對齊 0.62–0.73，到最後一步掉到 0.03–0.29；與「影像在寫入時已有的粗佈局」對齊則升到 0.69–0.98。16×16 以前，這份參考集中在 sink 上；20×20 與 24×24 則流到從未通過 sink 判準的位置。作者用「年齡」（$r-s$，當前步減去快取寫入的尺度）把這個過程切成當前、前一、歷史三段，並量到讀它的 head 在角色邊界整批換人：從當前變成前一時，讀得最多的 head 100% 換掉，在完全相同的位置上也有 86–91% 換掉。[1]

第五個貢獻是**控制實驗**。匹配訓練的 tiny next-scale 模型（40.5M）與 tiny raster next-token 模型（45.4M）在相同的 COCO 曝光序列上訓練：前者最早的鍵佔 57.6% 的 sink 質量，後者只有 1.8%；把最早的 sink value 歸零，前者多付 0.569 nats/position，後者幾乎不變（−0.005）。在 tiny 模型上加一個可學習的 per-head sink bias，它只分到 0.145% 的注意力，早期尺度的質量份額只從 58.7% 掉到 48.1%，而歸零的代價反而上升。這直接反駁了「把語言模型的 sink 補丁搬過來就好」的想法。[1]

## 技術方法

### 1. 先把 attention 寫清楚：一個 softmax、一萬個鍵

Infinity-2B 產生 13 個 token map，邊長依序是 $1,2,4,6,8,12,16,20,24,32,40,48,64$。第 $r$ 步並行預測第 $r$ 個尺度的所有位置；它的 query 在**同一個 softmax** 裡讀取 $s_0,\dots,s_{r-1}$ 的快取鍵與當前尺度自己的鍵。最後一步的可見鍵數是

$$N=\sum_{s=0}^{12}|s|^2=1+4+16+36+64+144+256+400+576+1024+1600+2304+4096=10{,}521.$$

對第 $r$ 步而言，一個尺度 $s$ 有三種角色：當前（$s=r$）、前一（$s=r-1$）、歷史（$2\le s\le r-2$）；$s_0$ 與 $s_1$ 是早期尺度。**年齡**定義為 $\mathrm{age}=r-s$，也就是在這份快取之上又疊了幾個更細的尺度。這個定義是整篇論文的時間軸：同一份 K/V 不變，變的只有「上面疊了幾層」。[1]

每個尺度的 K/V 是在它自己的 token 被採樣**之前**、由累積到 $s-1$ 的影像算出來的，寫入後不再更新。這一點讓「追蹤一份凍結快取」成為可能：如果把某個尺度當成當前尺度時測一次，再把它當成歷史尺度時測一次，兩次之間唯一的差別就是讀取端。

### 2. sink 判準與它的幾何

注意力權重寫成

$$a_{ij}=\frac{\exp\!\left(\mathbf q_i^\top\mathbf k_j/\sqrt d+b_j\right)}{\sum_{l=1}^{N}\exp\!\left(\mathbf q_i^\top\mathbf k_l/\sqrt d+b_l\right)},\qquad i\in Q,\ j=1,\dots,N,$$

其中 $Q$ 是當前尺度的 query 集合，$b_j$ 是（若有的）加性偏置。鍵 $j$ 被定義為 sink，若且唯若

$$\frac{1}{|Q|}\sum_{i\in Q}a_{ij}\ \ge\ \frac{4}{N}\qquad\text{且}\qquad \frac{1}{|Q|}\sum_{i\in Q}\mathbf 1\!\left[a_{ij}>\frac{2}{N}\right]\ \ge\ \frac{1}{2}. \tag{1}$$

![Eq. (1)：sink 的兩個條件。左邊是「平均而言足夠強」——對所有 query 平均後的注意力至少是均勻份額的 4 倍；右邊是「多數 query 都給它超過 2 倍」——至少一半的 query 讓它的注意力超過均勻份額的兩倍。兩個門檻都以 $1/N$ 為單位，N 是最後一步的 10,521 個可見鍵。](../../../../asset/2026-12-04-DeepSink/deepsink_eq1_sinkrule.png)

這個判準有兩個刻意的設計。第一，**分母是全部可見鍵，不是單一尺度**。若在某個尺度內部歸一化，一個只拿到全部注意力 0.076% 的 8×8 尺度，內部峰值仍可達到它自己均勻水平的 5 倍；作者在單 head 稽核裡找到 234 個通過「尺度內部規則」的位置，它們全部不通過全局規則，而它們所屬的尺度中位數只拿到 0.067% 的注意力。在 8×8 網格上，兩種定義只共享 1 個 sink（共 2,054 個候選）。第二，**門檻隨 $N$ 縮放**，因此可以跨四個數量級的鍵數比較。[1]

**個數與質量是兩個量。** 令 $\bar a_j=\frac{1}{|Q|}\sum_i a_{ij}$、$S$ 為 sink 集合、$C=|S|$、$M=\sum_{j\in S}\bar a_j$、$\mu=M/C$，則

$$M=C\mu\quad\Longrightarrow\quad C=\frac{N\,M}{N\mu}.$$

$N\mu$ 是「一個 sink 比均勻強幾倍」。這個恆等式解釋了為什麼兩個地圖會分道揚鑣：在最後一步，$N$ 比第 8 步大 7.03 倍，門檻的**絕對值** $4/N$ 就小了 7.03 倍；只要舊鍵的質量不變，能跨過門檻的鍵數自然變多。作者量到當前尺度的可見鍵數成長 7.03 倍、sink 個數成長 6.29 倍，而 sink 質量完全不變（1.00 倍），單一 sink 的強度只從 5.6 倍升到 6.2 倍。也就是說，**「sink 變多」不是「注意力變集中」，而是「候選變多、門檻變低」**。[1]

反過來，質量的分母也是 $N$，所以早期鍵的份額不會因為分母變大而膨脹：$s_0$ 與 $s_1$ 在第 2 步佔 98%，到第 12 步仍有 65%（COCO）與 69%（Parti）；以 $3/N$ 到 $8/N$ 的平均門檻、或把 query 覆蓋率提高到 75% 重算，這個份額都落在 60–77%。64×64 網格在最後一步佔 46% 的 sink 個數，卻只佔 10% 的質量。[1]

作者把門檻敏感度也量了：把平均門檻從 $4/N$ 提到 $8/N$，8×8 的 sink 個數從 2,054 掉到 8；把覆蓋率從 50% 提到 75%，仍有 2,052 個。因此**個數是描述性的，論證必須建立在質量與干預上**——這一點在後面會變成一個重要的限制。

### 3. 2×2 的解析解：位置相位如何無中生有

2×2 尺度是整篇論文最漂亮的一段，因為它可以被精確寫下來。四個 cell 在出生時的輸入完全相同：每一個都是 1×1 code 的上採樣。因此在套用位置相位之前，四個 cell 的 query、key、value 都相同。把 2D RoPE 寫成旋轉 $R(\theta_i)$（$\theta_i$ 是 cell $i$ 的網格座標對應的旋轉），則

$$\mathbf q_i=R(\theta_i)\mathbf q,\qquad \mathbf k_j=R(\theta_j)\mathbf k,\qquad \mathbf v_j=\mathbf v,$$

$$\mathbf q_i^\top\mathbf k_j=\mathbf q^\top R(\theta_j-\theta_i)\mathbf k .$$

令 $V_0$ 是 1×1 快取的 value、$V_1$ 是四個 cell 共享的 value、$s_{i0}$ 是 cell $i$ 對 1×1 鍵的 logit、$s_{ij}$ 是它對第 $j$ 個 cell 的 logit。第一層的注意力輸出是

$$\mathbf o_i=\alpha_i V_0+(1-\alpha_i)V_1=V_1+\alpha_i\,(V_0-V_1),\qquad \alpha_i=\frac{e^{s_{i0}}}{e^{s_{i0}}+\sum_{j=1}^{4}e^{s_{ij}}}. \tag{2}$$

![Eq. (2)：第一層的 2×2 輸出。四個 cell 的 value 相同（$V_1$），唯一能讓它們不同的是 1×1 快取的權重 $\alpha_i$；而 $\alpha_i$ 只透過位置相位依賴於 cell 的位置。論文的實測誤差是 $7\times10^{-4}$（bf16 精度）。](../../../../asset/2026-12-04-DeepSink/deepsink_eq3_attention.png)

因為 $s_{ii}=\mathbf q^\top\mathbf k/\sqrt d$ 對四個 cell 都相同（自己對自己的相對相位是 0），四個 cell 的差異只能來自**對角線以外**的相對相位，尤其是對 1×1 快取的那一項 $s_{i0}$。於是 $\alpha_i$ 是位置的函數，輸出 $o_i$ 落在 $V_0$ 與 $V_1$ 的線段上，取樣位置由 $\alpha_i$ 決定。這就是「空間結構從位置長出來」的機制：不是因為那裡有什麼內容，而是因為那裡的相位讓它對 1×1 code 的取用比例不同。[1]

這個推導有一個可證偽的推論，作者也做了：如果相位是唯一的原因，那麼拿掉位置編碼（NoPE）應該讓四個 cell 完全均分。他們在 tiny 模型上看到正是如此——NoPE 把四格**精確地**均分，鏡像後的同格優勢從 0.076 掉到 0，代價是預測 NLL 上升 0.018 nats/bit。反過來，把 query 的水平相位鏡像，sink 就從右列搬到左列（192/192），而 MUSIQ 的變化是 −0.25（95% 區間 −0.90 到 0.40）、MANIQA 是 −0.005（−0.012 到 0.001），都在原生 seed-to-seed 差距內。[1]

這裡有一個作者沒有解釋的缺口，值得標記：他們報告**改 query 相位會搬、改 key 相位不會**（Table 4）。但從上式看，把四個 key 的相位一起鏡像，會同時改變 $s_{i0}$ 與 $s_{ij}$ 的相對相位，照理說也應該搬。除非「key 相位鏡像」在實作上讓四個 key 的相對幾何與 1×1 錨點的關係保持不變（例如只翻轉高頻那一半、或四個 key 共享同一個位移），否則這個不對稱性需要一個比 Eq. (2) 更細的推導。這不是致命問題，但它是「機制已被寫下來」這個宣稱的一個洞。

### 4. 為什麼 massive activation 的解釋在這裡失效

語言模型的 sink 常被歸因於 key norm 極大：少數維度的極值讓某些鍵的內積天然變大，於是 softmax 把多餘的注意力倒進去。Infinity 的實作把 query 與 key 做 $\ell_2$ 正規化後再做 RoPE，所以 $\|\mathbf k_j\|=1$ 對所有鍵成立；「大 key norm」這條路被架構封死。這讓 2×2 的相位解釋成為唯一合理的候選，也讓 Eq. (2) 的誤差可以小到 $7\times10^{-4}$。[1]

這同時解釋了為什麼語言模型的補丁搬不過來。gpt-oss 的 sink bias 是在 softmax 分母加一個可學習的 logit，等於給每個 head 一個「不花注意力」的選項；但如果 sink 承載的是內容與共享寫入，這個選項只是把注意力趕到別處，並不會讓早期尺度的資訊消失。他們在 tiny 模型上驗證：加了 sink bias 之後，它只分到 0.145% 的注意力，早期尺度的質量份額只掉 10.7 個百分點（58.7% → 48.1%），而把早期 sink 的 value 歸零，代價反而從 0.0090 升到 0.0107 nats/bit。register 也不吸收早期 sink：兩種 register 都讓 $s_0+s_1$ 在視覺鍵中的質量份額**上升** 8.5–23.3 個百分點。[1]

### 5. 干預代數：zero V、mean V、delete、donor V 各自減掉什麼

注意力輸出對 value 是線性的：$\mathbf o_i=\sum_j a_{ij}\mathbf v_j$。因此把 sink 集合 $S$ 的 value 換成 $\mathbf v'_j$，輸出變化精確地是

$$\Delta\mathbf o_i=\sum_{j\in S}a_{ij}\,(\mathbf v'_j-\mathbf v_j).$$

三種編輯對應三種「減掉什麼」：

- **zero V**：$\Delta\mathbf o_i=-\sum_{j\in S}a_{ij}\mathbf v_j$，把 sink 的直接寫入整個拿掉，但保留它們的注意力權重（因此其他鍵的競爭結構不變）。
- **mean V**：$\Delta\mathbf o_i=-\sum_{j\in S}a_{ij}(\mathbf v_j-\boldsymbol\mu_j)$，只拿掉「這張圖特有的部分」，保留跨影像共享的寫入 $\boldsymbol\mu_j$（同位置在其他影像上的平均）。
- **delete**：連權重一起拿掉，其他鍵按比例放大，改變的是競爭結構。
- **donor V**：換成另一張圖在同一層、同一 head、同一位置的 value，只改變內容。

把 $\mathbf v_j=\boldsymbol\mu_j+\boldsymbol\delta_j$ 代入，並令 $w_S=\sum_{j\in S}a_{ij}$（sink 的總權重），

$$\Delta_{\text{zero}}=-w_S\,\boldsymbol\mu-\sum_{j\in S}a_{ij}\boldsymbol\delta_j,\qquad \Delta_{\text{mean}}=-\sum_{j\in S}a_{ij}\boldsymbol\delta_j.$$

作者定義的共享寫入回收率

$$R=1-\frac{\|Z_{\text{mean}}-Z_{\text{native}}\|}{\|Z_{\text{zero}}-Z_{\text{native}}\|}$$

就是在問「跨影像平均的 V 能取代多少」。$R\to1$ 表示共享寫入主導（zero V 的傷害幾乎全被 mean V 補回），$R\to0$ 表示影像特有的部分主導。這個量在後面會隨年齡上升：以 $s_4$ 為例，當前尺度時 $R=0.10$，老化後升到 0.90，也就是同一份快取越老，它的作用越接近一個跨影像共享的「粗參考」。[1]

內容的效果則用 Shapley 份額拆開。對兩組位置 $S$（sink）與 $O$（其餘），

$$\phi_S=\tfrac12\left[(\ell_S-\ell_\varnothing)+(\ell_{S\cup O}-\ell_O)\right],$$

其中 $\ell$ 是中心化後的條件位元 logit，$\phi_S+\phi_O=\ell_{S\cup O}-\ell_\varnothing$ 精確成立。為了避免「sink 只是寫得多」的混淆，作者另外做**等量寫入**比較：把兩邊的直接寫入 $\mathbf U_l=\gamma_l\mathbf W_O^{(l)}\sum_j a_{lj}\Delta\mathbf v_j$ 縮放到相同的 $\sum_l\|\mathbf U_l\|_2$，再看哪一邊把預測推得更遠。這個控制是整篇論文最關鍵的方法論細節之一，因為它把「sink 有效」與「sink 權重大」分開了。[1]

### 6. 讀者是誰：grid-mean query 的一階／二階分解

角色邊界那一段有一個很漂亮的數字：把 step $r$ 的 query 換成 step $r+1$ 的**網格平均 query**（$Q_r-\bar Q_r+\bar Q_{r+1}$），就能解釋 94% 的讀者切換；只換殘差（$Q_r-\bar Q_r$）幾乎什麼都解釋不了。這件事可以從 sink 判準的結構直接推出來。

把 query 分解成網格平均與殘差：

$$\mathbf q_i=\bar{\mathbf q}+\tilde{\mathbf q}_i,\qquad \sum_{i\in Q}\tilde{\mathbf q}_i=0.$$

Logit 也跟著分解成 $\ell_{ij}=\bar\ell_j+\tilde\ell_{ij}$，其中 $\bar\ell_j=\bar{\mathbf q}^\top\mathbf k_j/\sqrt d+b_j$、$\tilde\ell_{ij}=\tilde{\mathbf q}_i^\top\mathbf k_j/\sqrt d$。對 $\tilde\ell$ 做一階展開：

$$a_{ij}=a_j^{(0)}\left[1+\frac{\tilde{\mathbf q}_i^\top(\mathbf k_j-\bar{\mathbf k}^{(0)})}{\sqrt d}\right]+O\!\left(\|\tilde{\mathbf q}_i\|^2\right),\qquad \bar{\mathbf k}^{(0)}=\sum_l a_l^{(0)}\mathbf k_l .$$

對 $i$ 平均時，一階項是 $\left(\sum_i\tilde{\mathbf q}_i\right)^\top(\mathbf k_j-\bar{\mathbf k}^{(0)})/\sqrt d=0$，所以

$$\bar a_j=\frac{1}{|Q|}\sum_i a_{ij}=a_j^{(0)}+O\!\left(\|\tilde{\mathbf q}\|^2\right).$$

換句話說，**sink 判準本質上是網格平均 query 的函數**：殘差只以二階的量進入。這解釋了為什麼只換 $\bar Q$ 就能重現 94% 的切換，也解釋了為什麼作者在附錄 E 看到 L2H12 的週期性 sink 幾乎完全由「跨位置共享的 query 分量」決定。這是一個可以拿去做設計的結論：如果你想調節 sink 的行為，調 $\bar Q$ 比調個別 query 有效得多。[1]

### 7. 老化：年齡、角色邊界、粗參考與 DCT

「參考」這個詞需要一個可操作的定義。作者取捐贈者與接受者在尺度 $s$ 寫入**之前**的累積硬 latent 之差，當成「這張圖在寫入時已經有的內容」的方向：

$$\mathbf D_s=\mathbf z^{\text{donor}}_{<s}-\mathbf z^{\text{recipient}}_{<s}.$$

把輸出變化 $\Delta\mathbf Z$ 上採樣到 64×64，做正交的 DCT-II，只保留去掉 DC、徑向頻率 $0<f\le 2$ cycles/image 的粗頻帶：

$$\mathrm{align}(\Delta\mathbf Z,\mathbf D_s)=\frac{\langle P_{\mathcal B}\Delta\mathbf Z,\ P_{\mathcal B}\mathbf D_s\rangle}{\|P_{\mathcal B}\Delta\mathbf Z\|\,\|P_{\mathcal B}\mathbf D_s\|},\qquad \mathcal B=\{(\omega_x,\omega_y):0<\sqrt{\omega_x^2+\omega_y^2}\le2\}.$$

「新內容對齊」則用全頻帶，方向是捐贈者在同一步的原生期望更新減去接受者的。兩個方向彼此不相關（$|\rho|\le0.01$），所以可以把「合成」與「回讀」分開量。[1]

判讀時要分清楚兩個集合。**重新偵測的 sink 集合**是每個步驟各自套 Eq. (1) 選出來的，它會隨門檻變動；**固定集合 $F_{12}$** 是在第 12 步選出的 sink 位置，回填到更早的每一步，用來把「這份快取被怎麼讀」與「哪些鍵被標成 sink」分開。這個區分抓到了一個容易誤讀的現象：$s_5$ 的重新偵測集合在 step 9 到 10 之間，粗參考對齊從 0.01 跳到 0.47（96/96 個輸入）；但 $F_{12}$ 的對齊從年齡 1 就開始慢慢上升，而且 step 9 只有 4% 的 $F_{12}$ 通過平均門檻、step 10 有 60%。所以那個「跳躍」是**選了哪些位置**造成的，不是「固定位置被讀的方式」突然改變。這是一個很誠實的自我檢查。[1]

## 實驗結果

### 位置普查：count 與 mass 分道揚鑣

![Fig. 2：同一組 512 個 head 的注意力，用兩種方式看會得到相反的圖。左（a）是各尺度 sink 的注意力質量：1×1 與 2×2 從第 2 步的 98% 一路守到第 12 步的 65%（COCO）與 69%（Parti）。中（b）是 sink 的個數：從第 9–10 步開始，最新的 64×64 網格佔 46%。右（c）把兩者疊在一起：早期尺度的質量份額只從 98% 掉到 65–69%，個數份額卻從 97% 掉到 7–8%。](../../../../asset/2026-12-04-DeepSink/deepsink_fig2_count_mass.png)

這張圖是整篇論文的入口。以質量計，早期尺度主導；以個數計，最新網格主導。兩張圖由不同的層畫出來：當前尺度的 sink 有 60–62% 來自第 0–7 層，早期 sink 的質量有 67–68% 來自第 24–31 層。因此「按位置出現頻率排序」量到的是網格大小，而不是注意力本身。一個早期 sink 在最後一步佔 2.41% 的注意力，是當前尺度單一 sink 的 41（COCO）到 47（Parti）倍。[1]

作者釋出的普查資料讓這件事可以獨立復現：專案頁與 GitHub 的一鍵腳本在 CPU 上跑 76 MB 的 512-head 普查，印出 COCO-96 第 12 步的早期份額是質量 65.44%、個數 7.26%，Parti-96 是 68.82% 與 8.05%。[3]

### 早期 sink：鏡像不動，相位一動就動

![Fig. 3：早期 sink 跟的是網格，不是內容。左（a）是在 tokenizer 之前把影像左右翻轉，內容移到鏡像格，模型的座標不動；問題是 sink 跟不跟。中（b）是翻轉後最強 sink 的落點：左右翻 81% 留在同格，上下翻 71%，旋轉 180° 68%。右（c）是「同格假設」相對「鏡像格假設」在預測注意力質量上的優勢：全部 sink 是 0.858，只算 2×2 是 2.394，4×4 以上只剩 0.020——98.7% 的效果住在 2×2。](../../../../asset/2026-12-04-DeepSink/deepsink_fig3_mirror.png)

鏡像實驗的結果非常乾淨：翻轉後每個 sink 的注意力質量，用原格預測的誤差是 0.0007，用鏡像格預測是 0.0093，96/96 個 prompt 都是原格更好；上下翻與 180° 旋轉在 2×2 上也一致（96/96）。最強的 sink 有 68–81% 落在同格，只有 4–8% 落在鏡像格。而且這不是「第一個 token」效應：最頻繁的 sink 是 2×2 的右列（右上 34.8%、右下 35.8%），左上最少（20.5%）；1×1 token 成為 sink 的頻率不比右列高，但每次成為 sink 時吸收的注意力是右列的 2–7 倍（3.2% 對 0.5–1.4%）。[1]

錨點是每個 head 的穩定屬性：在 16 張圖上凍結每個 head 偏好的位置，可以在 64 張新圖上以 86% 的準確率預測 2×2 的峰值。它也跨影像共享：換 seed 讓 2×2 的 value 改變，最強格仍有 93% 留在原位；把每個 key 換成另外 16 張圖的平均 key，峰值在 32/32 張新圖上不動；把第一層的空間差異抹掉，後面的層會把它重建回來（7/8 與 8/8）。[1]

![Fig. 4：用 query 相位操縱早期 sink。左（a）是 2×2 四個 cell 在 step 4、第 27 層第 4 個 head 的注意力質量：原生時右列是 14.2% 與 12.3%，把 query 的水平 RoPE 相位鏡像後，左列變成 14.5% 與 12.1%。這個搬移在 192/192 次生成中發生，而右側的 MUSIQ 與 MANIQA 變化都落在原生 seed-to-seed 差距（灰色帶）內。最右邊是「兩個紅盒子」的例子：相位鏡像後左邊盒子的佈局改變，但整體品質沒有可測的退化。](../../../../asset/2026-12-04-DeepSink/deepsink_fig4_qphase.png)

這張圖同時是機制證據與一個現成的**免訓練佈局旋鈕**：只改 2×2 這一步的 query 相位（第 0–27 層、所有 head），就能把粗佈局換一個鏡像版本，而不需要重訓、不需要 CFG 掃描。作者自己也指出，個別影像的構圖會變——這正是它可以被當成控制手段的原因。[1]

### 錨定但不清空：內容承載

![Fig. 5：位置錨定的 sink 仍然承載內容。左（a）是 24 組只差一個字的 prompt：整條文字通路解釋了 0.982 的 A→B 位移，早期快取（1×1 + 2×2）只解釋 0.021，其中 sink 位置解釋 0.002。中（b）是把指定尺度的 K/V 換成「背景模糊雙胞胎」後的損失上升：2×2 尺度在 step 3 的交換有明顯效果，20×20 在 step 8 的效果大 15 倍，但那是整份快取的效果，不是 sink 的。右（c）是原始圖與模糊圖的 sink 集合重疊：2×2 是 0.95/0.92，64×64 只剩 0.46/0.37——錨定不動，內容在流動。](../../../../asset/2026-12-04-DeepSink/deepsink_fig5_content.png)

內容實驗用「同一個場景、背景模糊、前景不動」的雙胞胎當捐贈者。只換 2×2 歷史在 step 3 的 sink 集合，預測就往捐贈者移動（$9.3\times10^{-3}$）；只換 value 得到同樣的 $9.3\times10^{-3}$，只換 key 只有 $0.4\times10^{-3}$（不到 5%），兩條路可加。sink 集合佔該尺度 9.2% 的 layer–head–position slot、53% 的注意力，其 value 的 Shapley 份額是 60.2%（95% 區間 58.0–62.6）；這個份額高於它們 58.0% 的直接寫入份額，也就是說在**等量寫入**下，sink 仍比該尺度其餘位置推得更遠。文字方面，早期快取只承載 2.1% 的 A→B 位移，其中 sink 位置 0.24%——早期快取是影像內容的通道，不是文字條件的主通道。[1]

反過來，細網格不是這樣。20×20 的整份快取交換效果是 2×2 的 15 倍，但該步偵測到的 sink 只有 70 個（共 204,800 個 slot），佔 0.35% 的注意力，單獨交換它們只給出整份快取效果的 0.04%。**影像特有的細節走的是從未通過 sink 判準的那些位置**；要追它，得追整份快取與整個 head，不能只看 sink 標籤。[1]

### 後期 sink 不是 no-op

![Fig. 6：拿掉後期 sink 寫入的東西，預測就變。三種編輯（mean V、zero V、delete）在三種角色上一起施加（step 5–10），點是 COCO-96 與 Parti-96 的輸入中位數，每個編輯都對照同一條注意力路徑的未編輯重播。對歷史尺度，zero V 把預測推得比 mean V 遠 6–7 倍（0.29/0.35 對 0.047/0.050），delete 更遠，192/192 個輸入都是如此。](../../../../asset/2026-12-04-DeepSink/deepsink_fig6_edits.png)

語言模型的「no-op」說法是：sink 的 value 很小，它只是佔住權重、壓低其他更新，拿掉它沒有後果。這裡的檢定就是最後一句。作者檢查了 192 個輸入裡全部 2,885,201 個後期 sink 位置：**沒有一個**的 value 範數低於同層、同 head、同尺度其他 token 的三分之一，中位數比值是 1.00。一個權重為 $w$ 的 sink 會把其他鍵按 $1-w$ 縮放；97.5% 的後期 sink 的 $w<1\%$，對比之下一個早期 sink 在最後一步是 2.41%。它們是很多個小份額，不是一個吸收更新的大份額。[1]

但「很多個小份額」加起來是有作用的。對歷史尺度的 sink 集合，zero V 把下一步預測推得比 mean V 遠 6–7 倍，192/192；delete 更遠。也就是說，這批 sink 寫入了一個計算真正用到的**共享寫入**，同時也在競爭權重。這是「通道」與「排水口」的差別：排水口拿掉不痛，通道拿掉會痛。[1]

![Table 1：next-scale 的 sink 與語言模型的「自適應 no-op」帳本對照。位置：前者是網格上少數強的早期 sink 加大量弱的後期 sink，後者是第一個 token；成因：前者是相同輸入上的位置相位（原圖標為 Eq. (3)，即本文的 Eq. (2)），鍵範數被 $\ell_2$ 固定，後者是 massive activation 與大 key norm；value：前者是正常範數、承載內容與共享寫入，後者小、可移除而無後果；時間：前者是同一份凍結快取隨年齡被讀成不同東西，後者的角色綁在 slot 上。](../../../../asset/2026-12-04-DeepSink/deepsink_table1_compare.png)

### 讀者更替與老化

![Fig. 7：凍結快取的讀者在它不再是當前尺度時被換掉。左（a）是相鄰兩步的 head 讀取剖面餘弦：用重新偵測的 sink 集合比（灰），從當前變前一時只有 0.05，歷史內部是 0.82–0.99；用完全相同的 sink 位置比（藍），對應值是 0.56、0.94、0.99。中（b）是「讀得最多的 head」改變的比例：當前→前一是 100%，同一批位置上也有 88%；前一→歷史是 96%，但同一批位置上只有 18%。右（c）是把 step $r$ 的 query 拆開替換後，sink 質量剩下的誤差：只換網格平均 query 就解釋了 94% 的切換，只換殘差幾乎沒有解釋力。](../../../../asset/2026-12-04-DeepSink/deepsink_fig7_readers.png)

讀者切換的結構很清楚：一個尺度從「當前」變成「前一」時，讀它的 head 整批換掉（100%），而且在完全相同的位置上也換（86–91%）；再往後從「前一」變成「歷史」時，head 大致留任（14–24% 改變），但**在尺度內部選哪些位置**改變了；一旦進入歷史，兩者都穩定。切換由網格平均 query 承載：只換 $\bar Q$ 就重現 94%，每個替換後的 query 保留原生範數時是 93.7%。這與第 6 節的推導一致——sink 判準是 $\bar Q$ 的函數。[1]

位置也跟著角色走：把當前輸入平移一格，66–73% 的當前 sink 地圖跟著移動；歷史 sink 則有 84% 的質量留在原地。**當前尺度跟內容，歷史尺度跟網格**——這與早期 2×2 的錨定是同一件事的不同側面。[1]

![Fig. 8：同一份凍結快取，隨年齡被讀成不同的東西。左（a）是同一個尺度的 sink 集合（每步重新偵測）的粗參考對齊：作為當前尺度時（灰）接近 0，到第 12 步（黑）在 s₂–s₆ 上升到 0.60–0.84，s₇ 之後仍為 0。中（b）是共享 V 回收率 $R$：s₄ 從 0.10 升到 0.90，表示越老越像跨影像共享的寫入。右（c）是固定集合 $F_{12}$ 的粗參考隨年齡的上升：s₅ 從年齡 1 的 0.42/0.39 升到年齡 3 的 0.68/0.65、第 12 步的 0.84/0.81，s₇ 與 s₈ 則始終在 0 附近。最右（d）是第 0 層讀取固定集合質量的份額：s₄–s₆ 在離開當前尺度後，由第 0 層接手（51–73% 升到 85–99%）。](../../../../asset/2026-12-04-DeepSink/deepsink_fig8_aging.png)

整份快取的年齡曲線是這篇論文的主結果。從 $s_2$ 到 $s_8$，每一份快取被當成整體編輯時都走同一條路：新內容對齊從出生時的 0.62–0.73 掉到第 12 步的 0.03–0.29，粗參考對齊則升到 0.69–0.98。以 $s_5$ 為例，固定集合 $F_{12}$ 的粗參考在年齡 1 是 0.42/0.39，年齡 3 是 0.68/0.65，第 12 步是 0.84/0.81；$s_3$、$s_4$、$s_6$ 走同一條路，$s_2$ 上升得較晚也較慢。[1]

參考的**位置**隨尺度改變。16×16 以前，sink 集合自己就承載這份參考：作為當前尺度時它們忽略這個方向，第 12 步時對齊升到 0.60–0.84，且 192/192 個輸入都上升。這個方向是影像特有的：它落在 200 個相位隨機化方向的第 99.7 百分位以上，而換一個不匹配的捐贈者、或把方向做空間置換，對齊都在 0.04 以內。到 20×20 與 24×24，參考流到 sink 之外：$s_7$、$s_8$ 的固定集合在每個年齡都停在 0.03 以內，與相位隨機方向同級。[1]

等量寫入的檢定更細：$s_4$–$s_6$ 的固定集合在每個測試年齡、92–96/96 個輸入上，都把預測沿參考推得比同尺度的其餘位置遠；$s_3$ 從年齡 3 開始；$s_7$ 則相反，其餘位置在 96/96 個輸入上獲勝（第 12 步時其餘位置縮放到 sink 的寫入量後仍有 0.96/0.93 的對齊，sink 是 −0.02/−0.02）。$s_8$ 的固定集合幾乎沒有質量，等量寫入的匹配誤差達 70%，作者明確說這一列不解釋。[1]

第 0 層在 $s_4$–$s_6$ 老化時接手：固定集合只佔該尺度 0.3–1.4% 的 slot，卻接到 9–43% 的注意力；其每單位寫入的參考投影是第 1–31 層其餘位置的 7–18 倍。$s_2$ 是例外，它 66–72% 的固定 sink 質量在第 0 層之外，仍能達到 0.66/0.60；$s_7$ 的第 0 層則在 sink 之外讀（其餘位置 0.86/0.84，sink 接近 0）。[1]

自由生成也確認參考會走到最終影像：在第 10 步或第 12 步換掉 $s_5$ 的條件 V 一次，之後用原生噪聲生成完，解碼後把 RGB 變化投影到捐贈者較早影像的粗頻帶。整份快取的交換在 step 10 是 0.84（95/96 個 prompt），step 12 是 0.81；換錯捐贈者只有一半不到；step 12 的 sink 集合是 0.56，回歸係數約是等量寫入的其餘位置的 5 倍（0.009 對 0.002）。不過在 step 10 編輯後再採樣兩步，局部編輯的效果（sink 集合 −0.09、其餘位置 0.08）就被軌跡變化蓋過去了。兩個品質指標的變化不超過 0.18 與 0.004，Grounding DINO 的主物件框在任何編輯下都不往捐贈者移動——**參考設定的是粗佈局，不是物件位置**。[1]

### 跨模型與匹配訓練

| 模型 | 最早兩個尺度的質量／個數份額 | 鏡像後 2×2 留在同格 | 12×12 新內容對齊（出生→最後一步） | sink 領先其餘位置的網格 | 交棒網格 |
|---|---|---:|---|---|---|
| STAR-T2I D30-1024 | 73.1% / 7.4% | 96/96 | 0.62 → 0.19 | 4×4、5×5 | 7×7 |
| Switti-1024-AR | 75.5% / 15.3% | 96/96 | 0.63 → 0.04 | 4×4–7×7 | 9×9 |
| HART-0.7B-1024 [34] | 11.7% / 3.1%（僅視覺） | 96/96 | 0.51 → 0.11 | 4×4–12×12 | 16×16 |
| Infinity-8B-1024 | 16.4% / 1.5% | 96/96 | 0.55 → 0.03 | 6×6 | 12×12 |
| Infinity-2B | 65–69% / 7–8% | 96/96 | 0.69 → 0.10 | 4×4–16×16 | 20×20 |

四個額外模型的共同點是：最早兩個視覺尺度佔的質量份額是它們個數份額的 4–11 倍；2×2 的 sink 在鏡像後留在原格（96/96）；只換 value 就把預測往捐贈者推（四個區間都排除 0），只換 key 最多只走 7%；每份快取都從新內容轉向參考（出生時 0.46–0.88，最後一步 0.02–0.35）；最粗的快取把參考集中在 sink 上。[1]

差異在**交棒網格**：STAR 在 5×5 之後、Switti 在 7×7 之後、HART 在 12×12 之後、Infinity-8B 在 6×6 與 12×12 之間、Infinity-2B 在 16×16 之後。這也解釋了為什麼正文那個「固定 12×12 集合」的讀數在其他四個模型上都復現不了（最後一步都在 0.07 以下）：在 STAR、Switti、Infinity-8B 裡，12×12 已經過了交棒點，參考移到更粗的網格去了。HART 的 300 個文字條件 slot 佔了 84% 的 sink 質量，它的視覺份額必須另外算；而且它的第一份視覺快取是 2×2，交棒在 16×16。Infinity-8B 把 2×2 個 VAE cell 打包成一個位置，所以它的 6×6 其實覆蓋 12×12 的 VAE 網格，與 Infinity-2B 的 $s_5$ 對應。[1]

匹配訓練是另一個層次的控制。作者從頭訓練兩個小模型：tiny Infinity（40.5M，8 層、寬 512、4 個 head、7 個尺度到 16×16、32 bit/位置）與 tiny LlamaGen-T2I（45.4M，8 層、寬 512、8 個 head、16×16 raster、16,384 個 code 之一），用同一條曝光序列、batch 128、2,365,824 次曝光。結果是：next-token 模型的最早五個視覺鍵只佔 1.8% 的 sink 質量，sink 坐在文字 token 與最近的鍵上；next-scale 模型的最早兩個尺度佔 57.6%，質量與個數的落差是 25.1 個百分點（next-token 只有 0.2）。把最早 sink 的 value 歸零，next-scale 多付 0.569 nats/position，next-token 幾乎不變（−0.005）。第二對 seed（C）完全復現：49.0% 對 1.5%，落差 22.1 對 0.1，ΔNLL +0.406 對 −0.002。[1]

這組數字的意義是：**固定早期 sink 是 next-scale 預測這個訓練目標的產物，不是「視覺 token」本身的性質**。而且語言模型式的補丁救不了它：加一個可學習的 per-head sink bias，它只分到 0.145% 的注意力，早期份額只掉 10.7 個百分點，歸零代價反而上升（0.0107 對 0.0090）；加 register 反而讓早期份額上升 8.5–23.3 個百分點；只有 NoPE 能精確均分四格，但代價是 NLL +0.018。位置偏好可以拿掉，但不是免費的。[1]

## 批判性限制

第一，**單一主模型與單一訓練目標**。所有 512-head 的細粒度結論都來自 Infinity-2B；其他四個模型只重複了「早期份額、鏡像、V-only 捐贈、新內容→參考」這幾條主線，而且交棒網格各不相同。跨模型那一欄的 12×12 讀數在四個模型上都沒復現，作者用「交棒點不同」解釋，這是合理的，但也意味著標題式的「same pattern holds」其實是**圖案層級**的相似，不是同一個尺度的同一個數字。要把它當成 next-scale 的普遍定律，還需要一個在同一個 tokenizer、同一個解析度、同一個尺度排程上做的受控掃描。[1]

第二，**sink 的定義會決定結論**。作者自己量到：把 query 覆蓋率從 50% 提到 75%，$s_4$、$s_5$、$s_6$ 的第 12 步參考對齊就掉到 0.37、0.54、接近 0，因為更嚴格的規則把參考依賴的位置刪掉了（$s_6$ 剩下的集合只佔 1.0% 的注意力，第 0 層的份額從 90% 掉到 46%）。他們誠實地寫下「這些尺度的參考來自被 50–75% 的 query 讀到的位置」，但這也意味著「sink 承載參考」這個說法，在某種程度上是「一群被廣泛讀取的位置承載參考，而 sink 標籤是它們的代理」。如果把判準換成別的形式（例如以 value 範數或梯度重要性定義），結論可能不一樣。[1]

第三，**參考方向的循環性**。粗參考方向 $\mathbf D_s$ 是捐贈者與接受者在寫入前的累積 latent 之差；而捐贈者的 V 之所以不同，正是因為它的 latent 不同。這兩件事在定義上就相關。作者用三個控制來擋：不匹配的捐贈者（對齊 −0.01 到 0.04）、把方向做空間置換（−0.04 到 0.01）、以及 200 個相位隨機化方向（真實方向在 99.7 百分位以上）。這些控制很好，但更強的做法是把方向對「捐贈者 latent 差」做正交化，再看對齊是否還存在；目前沒有做。這不表示結論錯，但表示「參考」與「內容」在度量上還沒有完全分離。[1]

第四，**大部分結果是單步、teacher-forced 的讀數**。作者明確說，因為所有尺度最後會加總成一個 latent，編輯中段的 sink 幾乎不改變最終輪廓，而自由延續會混入軌跡分歧，所以他們固定前綴、只讀被干預的那一步。自由生成只做了 $s_5$ 的兩個編輯點（step 10、12），而且 step 10 的局部編輯效果在兩步採樣後就被蓋過。這讓「參考會走到最終影像」的證據集中在整份快取的交換（0.84/0.81），而不是 sink 本身（0.56）。[1]

第五，**沒有端到端的快取策略或品質指標**。論文量了很多幾何量，但沒有提出一個「照這些量去剪枝／量化」的策略，也沒有在 FID、GenEval、DPG 上比較「保留 $F_{12}$」與「保留前兩個尺度」的差異。品質指標只有 MUSIQ 與 MANIQA 兩個無參考指標，而且只用來證明「干預沒有把圖弄壞」，不是用來證明「參考有用」。刪除歷史 sink 造成 38.5% 的取樣位元改變、可見的車體與窗戶變形，這是傷害的證據，不是參考被使用的證據。[1]

第六，**統計與硬體**。96 個輸入、聚類區間、多次比較沒有做多重比較校正；sink 位置在 RTX 4090D 與 A800 上會因數值差異而略有不同，作者重跑了最敏感的結論（讀者重組、$s_5$ 的跳躍、相位搬移、L2H12 的形成路徑），都通過，但這仍表示「哪些鍵被標成 sink」對硬體有依賴。[1]

## 個人評價與可驗證的延伸想法

這篇論文的價值不在於「又一個 sink 現象」，而在於它把一個被當成數值現象的東西，重新描述成**資訊通道的年龄結構**。語言模型的 sink 是靜態的：一個 slot 從頭到尾做同一件事，所以可以設計一個 bias 把它關掉。next-scale 的 sink 是動態的：同一份 K/V 在年齡 0 時是合成器，在年齡 5 時是參考書，而讀它的 head 會在角色邊界整批換人。這個區別對架構設計的含義很直接：**你不能用一個靜態的 no-op 開關，去處理一個隨時間改變語義的通道**。[1]

它對本庫的幾個主軸也有具體的接口。

**對 energy-based transformer（EBT／TEM／CEqM）**：本文的「共享寫入」$\boldsymbol\mu_j$ 是一個跨影像的常數，這在能量語言裡就是一個 gauge 項——它不改變影像之間的相對能量，但改變輸出的基準。CEqM 的整個故事是「顯式能量版本多了一個必須對稱的約束，導致品質落後」；DeepSink 則顯示，next-scale 的後期 sink 在老化後，$R$ 從 0.10 升到 0.90，也就是它的作用越來越像一個 gauge。這兩件事可以接起來：如果一個能量模型的多層能量頭（TEM 的 local texture 到 global semantics）真的在學不同頻帶的約束，那麼「老化後 sink 的共享寫入」應該對應到能量函數中最低頻、最接近常數的那一項。可驗證的做法是：在 TEM 的每個能量頭上，用本文的捐贈者 V 交換協定量「每單位寫入的粗參考投影」，預測早期層的能量頭會與 $s_2$–$s_6$ 的參考方向對齊，而深層能量頭會與新內容方向對齊。如果成立，能量頭的加總就不是任意設計，而是有頻帶語義的。[27] [28]

**對 JEPA**：本文的「粗參考」是一個**從模型自己的過去讀回來的預測目標**，這正是 JEPA predictor 在做的事——給定過去的表徵，預測未來的表徵。差別是 JEPA 的 predictor 是被訓練出來的，而 next-scale 的「讀者」是注意力自己長出來的。這給了一個乾淨的實驗：在 V-JEPA 的 predictor 裡，把「過去」的定義從「時間步」換成「尺度」（或兩者混合），量同一個凍結表徵在不同「年齡」下被讀成什麼。如果 JEPA 的 predictor 也出現「越老越粗」的現象，那就表示「回讀自己的過去」不是 next-scale 的特例，而是聯合嵌入預測的一般性質；如果沒有，那就表示 next-scale 的層級結構（每個尺度只寫一次、所有更細的尺度都讀）才是關鍵。本庫 2026-11 的 CWM 已經用「殘差搬運」處理反事實，這裡可以沿用同一個思路：把「參考」寫成一個可加的殘差，測它在不同年齡下的可搬運性。[29] [30]

**對 VAR-based 的免訓練加速**：本文給了一個可以直接寫成演算法的資源分配規則。如果 sink 位置每單位寫入的參考投影是其他位置的 3–6 倍（$s_4$–$s_6$），那麼在固定快取預算下，應該**保留 $F_{12}$ 的高精度、把其餘位置量化得更兇**，而不是均勻地保留前兩個尺度。SparVAR 目前把前五個尺度當稠密 sink，HACK 用 head-aware 壓縮；本文的資料顯示，真正該保護的是「每單位寫入的參考投影」高的位置，而不是整個早期尺度。可驗證的預測是：在同樣的 KV 位元預算下，按本文的投影排序分配位元，應該比按尺度分配在 FID 與佈局一致性上都更好；如果沒有，那就表示參考對最終影像的貢獻小於它在單步讀數裡看起來的樣子。[9] [10] [31]

**對 training-free attention modulation**：query 相位鏡像是一個現成的、零訓練的佈局旋鈕：只改 2×2 那一步、只改水平相位，就能把粗佈局換成鏡像版，而 MUSIQ／MANIQA 的變化落在 seed 噪聲內。這比 CFG 掃描便宜得多，也比 SWG 的頻譜弱化更局部。可驗證的做法是把它接到 GenEval 的空間關係子集：預測「左／右」類指令的成功率會上升，而「上／下」與物體計數不變；如果「左／右」也下降，那就表示相位搬移改的是構圖而不是關係。[1] [32]

**對 zero-shot 與長序列生成**：本文的刪除實驗顯示，拿掉歷史 sink 會造成大面積鬼影；這反過來給了一個「參考地板」的點子：在長序列或高解析度生成時，對 $F_{12}$ 的注意力質量設一個下限 $m_{\min}$，低於就把它重新歸一化上去：

$$a'_{j}=\begin{cases}a_j+\lambda, & j\in F_{12},\\ a_j, & j\notin F_{12},\end{cases}\qquad \text{s.t.}\ \sum_{j\in F_{12}}a'_j=m_{\min}.$$

這是一個兩行的免訓練補丁，可以在不重訓的情況下測「參考地板」是否真的能抑制長 rollout 的漂移。SedimentKV 在影片端用「保留較早的參考」達到同樣的目的，兩者可以互相對照：如果本文的 $m_{\min}$ 在圖像端有效，而 SedimentKV 的「保留中段」在影片端有效，那就表示「參考的年齡結構」是跨模態的。[6]

**對 any-order 生成**：本庫 2026-11 的 Any-Order-AR 讓預訓練的自回歸模型可以任意順序生成。本文的「年齡」是定義在尺度索引上的（$r-s$），一旦順序可變，年齡就不再等於索引。這提供了一個乾淨的實驗：在同一個模型上，讓生成順序改變但保持相同的「距離」，看角色是跟著**年齡**走還是跟著**距離**走。如果是前者，那「回讀自己的過去」就是一個依序結構的性質；如果是後者，那它只是一個相對位置的性質，與自回歸無關。[33]

最後是一個方法論上的收穫。這篇論文最值得學的不是任何一個數字，而是它的**三個控制**：把內容移走（鏡像）、把寫入固定（追蹤凍結快取）、把內容換掉（捐贈者 V）。任何一個「某個位置很重要」的宣稱，都應該問這三件事是否被分開了。本庫過去幾篇 sink 與快取報告裡，這三件事常常是混在一起的；DeepSink 提供了一個可以直接套用的模板。

## References

[1]: https://arxiv.org/abs/2612.01437 "Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression"
[2]: https://g1239.github.io/DeepSink/ "DeepSink project page"
[3]: https://github.com/g1239/DeepSink "DeepSink code and 512-head census"
[4]: https://api.semanticscholar.org/graph/v1/paper/arXiv:2612.01437 "Semantic Scholar record for arXiv:2612.01437"
[5]: https://arxiv.org/abs/2612.04116 "JudgeJEPA: Outcome-Aware Latent World Modeling via Group-Relative Feedback"
[6]: https://arxiv.org/abs/2612.04959 "What to Cache for Consistent Autoregressive Video Generation"
[7]: https://arxiv.org/abs/2611.40590 "Gradient-Aware Optimal Transport for Flow Matching"
[8]: https://arxiv.org/abs/2610.13337 "Exploring Attention Sinks in Text-to-Image Transformers from Diffusion and Autoregressive Models"
[9]: https://arxiv.org/abs/2602.04361 "SparVAR: Exploring Sparsity in Visual AutoRegressive Modeling for Training-Free Acceleration"
[10]: https://arxiv.org/abs/2606.08302 "HACK++: Towards More Effective Head-Aware Key-Value Compression for Efficient Visual Autoregressive Modeling"
[11]: https://arxiv.org/abs/2412.04431 "Infinity: Scaling Bitwise AutoRegressive Modeling for High-Resolution Image Synthesis"
[12]: https://arxiv.org/abs/2611.41443 "Native View Attention"
[13]: https://arxiv.org/abs/2309.17453 "Efficient Streaming Language Models with Attention Sinks"
[14]: https://arxiv.org/abs/2402.17762 "Massive Activations in Large Language Models"
[15]: https://arxiv.org/abs/2410.10781 "When Attention Sink Emerges in Language Models: An Empirical View"
[16]: https://arxiv.org/abs/2306.12929 "Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing"
[17]: https://arxiv.org/abs/2504.02732 "Why do LLMs attend to the first token?"
[18]: https://arxiv.org/abs/2410.13835 "Active-Dormant Attention Heads: Mechanistically Demystifying Extreme-Token Phenomena in LLMs"
[19]: https://arxiv.org/abs/2606.08105 "A Unifying View of Attention Sinks: From Mechanisms to Architectural Interventions"
[20]: https://arxiv.org/abs/2508.10925 "gpt-oss-120b and gpt-oss-20b Model Card"
[21]: https://arxiv.org/abs/2505.06708 "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free"
[22]: https://arxiv.org/abs/2309.16588 "Vision Transformers Need Registers"
[23]: https://arxiv.org/abs/2503.03321 "See What You Are Told: Visual Attention Sink in Large Multimodal Models"
[24]: https://arxiv.org/abs/2404.02905 "Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction"
[25]: https://arxiv.org/abs/2406.10797 "STAR: Scale-wise Text-conditioned AutoRegressive Image Generation"
[26]: https://arxiv.org/abs/2412.01819 "Switti: Designing Scale-Wise Transformers for Text-to-Image Synthesis"
[27]: https://arxiv.org/abs/2610.31889 "Scaling Transformer Energy-based Models For High Quality Image Synthesis"
[28]: https://arxiv.org/abs/2611.36846 "Give Me a Brake! Bridging Implicit and Explicit Energy Landscapes with Conformal Equilibrium Matching"
[29]: https://arxiv.org/abs/2611.24778 "Counterfactual World Models: JEPAs That Reason About What If"
[30]: https://arxiv.org/abs/2506.09985 "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"
[31]: https://arxiv.org/abs/2611.08989 "LEF-JEPA: Denoising-Trained Latent Energy Fields for Spatial Representation Learning"
[32]: https://arxiv.org/abs/2511.22991 "Guiding Visual Autoregressive Models through Spectrum Weakening"
[33]: https://arxiv.org/abs/2610.39293 "Unlocking Any-Order Generation in Pretrained Autoregressive Image Models"
[34]: https://arxiv.org/abs/2410.10812 "HART: Efficient Visual Generation with Hybrid Autoregressive Transformer"
