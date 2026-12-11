# AI Daily

## 2026-12-11｜Rig Attention（RigAttn）：把相機標定寫進 RoPE 位置，讓凍結影片 Transformer 零訓練同步多鏡頭

> **今日一句話**：RigAttn 不改任何權重，只把鄰居相機的 key 重新標記到「它的射線在讀者畫面中會落到的位置」，就讓一個凍結的單視角影片 Transformer 生成同一個多鏡頭場景；在六鏡頭無重疊環上，seam correlation 0.824、MUSIQ 0.644，擊敗全景拼接的 0.821/0.431，代價是每台相機約 2.15 倍延遲與多 5.4 GB 記憶體。[1] [2]

![Fig. 1：RigAttn 的三個賣點。上方是六鏡頭無重疊環：獨立生成得到互不相關的畫面，RigAttn 則把它們接成同一個街景；左下方是逐視角控制，每台相機可保有自己的 prompt 或空間條件；中間是「只改 self-attention、不改任何權重」的訓練免費（雪花）介面；右下方是不規則、非全景的 open-set rig。](../../../../asset/2026-12-11-RigAttn/rigattn_fig1_overview.jpg)

## 論文基本資料

- **題名**：*Rig Attention: Training-Free Multi-Camera Video Generation*。[1]
- **作者／單位**：Or Greenberg（Hebrew University of Jerusalem、GM AI Research）、Michael Green（GM AI Research）、Eran Kishon（GM AI Research）、Dan Levi（GM AI Research）、Dani Lischinski（Hebrew University of Jerusalem）。[1] [3]
- **正式 venue／審查狀態**：arXiv 預印本 v1，提交日期 2026-12-09，分類 cs.CV；官方條目未列會議、期刊或 journal reference。截至 2026-12-11，應稱為**未經同儕審查的預印本**，不是已錄取論文。[1]
- **arXiv／專案頁／程式碼**：arXiv:2612.14551；專案頁已上線並附影片、demo 與 BibTeX。論文說「Code, videos and demos are on the project page」，但本次在專案頁未見可下載的程式碼連結，因此不能把程式碼描述成已公開；可重現性應以「影片與設定已公開、程式碼待確認」來寫。[1] [3]
- **引用狀態**：Semantic Scholar 於 2026-12-11 回報 citationCount = 0；論文發表僅兩天，尚無可核實的後續引用。以下「相關研究」以論文參考文獻與同期鄰近工作為主，不把零引用寫成「沒有影響」。[4]

## 為何選它

本日先從 arXiv cs.CV 的 12-05 至 12-10 新投稿、Hugging Face Papers trending 與 repo 既有 250 篇解析做交叉篩選，再依「近期性、作者／機構、方法增量、實驗可信度、與你偏好軸的契合度」排序。候選包括：Unifying Reasoning and Planning through Energy Minimization（EMS，2612.07853）、EAAR 的視覺自回歸投機解碼驗證（2612.09566）、CoordAE 的座標潛在表徵（2612.10521）、Denoising Residuals 的跨去噪步注意力殘差（2612.11920）、RePhase Forcing 的長影片 RoPE 重相位（2612.15158）、JEPA-CTS 的零訓練控制（2612.09657），以及本篇 RigAttn。

RigAttn 勝出的理由不是作者名氣最大，而是它同時命中 **training-free、attention modulation、zero-shot** 三條線，而且提供了一個可檢驗的**失敗機制**：共享注意力在 RoPE Transformer 上不是「不夠強」，而是會把鄰居 token 疊到自己相同的位置上，讓相同畫面成為聯合更新的固定點。這個診斷比再堆一個 adapter 更有移植性；它也把「相機標定」變成一個純推論期的注意力介面，而不是新的生成架構。[1] [2]

其他候選的取捨：EMS 把 reasoning 與 planning 收進同一個時間無關能量地形，概念很漂亮，但 repo 已有 EBR（2611.08977）與 CEqM（2611.36846）兩篇把「能量＋梯度下降＋停止判據」講得很細的報告，短時間內第三篇的邊際資訊遞減；EAAR 是 verifier 端的工程策略，與你偏好軸只命中「VAR」一條；CoordAE 是 tokenizer／表徵效率，與 attention、JEPA、EBT 的連結較弱；Denoising Residuals 的「時鐘」概念有趣，但主戰場是多模態推理，影像生成只是附帶；RePhase 同樣是 training-free 的 RoPE 調變，但範圍限於長影片的暫存錨點，沒有 RigAttn 這種「幾何即位置」的普適性；JEPA-CTS 則與 repo 的 Short-Hops 在「用離線資料圖取代長程 rollout」上高度重疊。[5] [6] [7] [8] [9] [10]

RigAttn 也不是既有 attention-routing 主題的重複：TACO-Zero 路由的是「哪個區域讀哪個文字／參考 context」，NVA 調變的是「每個鍵被數幾次」，DeepSink 分析的是「早期尺度如何被回讀」，而 RigAttn 改的是「同一個鍵在讀者的座標系裡應該被放在哪裡」。四者分別對應路由、計數、回讀與位置四種不同的注意力介面，正好可以放進同一張分類表。[11] [12]

## 背景／相關研究

多鏡頭生成目前大致有四條路線。第一條是**訓練式多視角模型**：SynCamMaster 在凍結的 text-to-video 骨幹上訓練同步模組，DiVE 把影片 Transformer 的注意力跨相機膨脹，MagicDrive-V2、DiST-4D、DriveDreamer-2、OpenDWM 則在大量環景資料上訓練，通常還會吃 3D box、地圖或 ego motion。這些模型對訓練過的 rig 很強，但被 rig 與域繫結，換一組相機就要重訓。[13] [14] [15] [16] [17] [18]

第二條是**全景 canvas**：先把整個 360° 場景畫成一張等距柱狀投影，再切成透視視角。SpheRoPE 把 RoPE 的寬度軸對映到球面座標，PanoWan 用 LoRA 把 Wan 抬到 360°，SphereDiff 用球面潛在表徵，CubeComposer 把立方體六面放進同一次注意力。這條路線的優點是無縫，缺點是每個視角只分到 canvas 的一小塊解析度，且通常只能接受一個全域條件。[19] [20] [21] [22]

第三條是**重疊區編輯**：SyncTweedies 在共享射線上平均去噪估計，LanPaint 用 inpainting sampler 從鄰居補重疊區。兩者都只約束「相機真的共享的畫素」；若相機彼此看不到，就退化為獨立生成。重疊區看起來一致，也不等於整張畫面屬於同一個場景。[23] [24]

第四條是**共享注意力**：每個視角的 self-attention 直接讀鄰居的 key/value。這在 U-Net 或 SANA 這類「位置藏在卷積裡、注意力只比內容」的骨幹上有效，DreamCube、ConsiStory、Text2Video-Zero、StyleAligned、MasaCtrl、FrozenDrive 都屬於這個家族。但現代影片 Transformer（Wan、LTX、LongCat）用 RoPE 把 frame、row、column 寫進 q/k；每台相機都用同一組網格座標，鄰居的 token 就會被當成「自己畫面同一個位置」的 token，而不是「旁邊那台相機」的 token。[1] [25] [26] [27] [28] [29] [30] [31]

幾何感知的位置編碼本身不是新問題。GTA 把相對相機變換放進注意力，PRoPE 把完整相機幾何寫成相對位置編碼，RayRoPE 用射線與預測深度做 query-frame 投影，URoPE 把相對位置推廣到不同幾何空間，SpheRoPE 則把球面座標寫進 RoPE。這些方法大多**在訓練時**把幾何放進模型；RigAttn 問的是另一個問題：一個只見過單視角網格的凍結模型，能不能在推論時直接讀懂「被投影到讀者座標」的位置？[32] [33] [34] [35] [19]

## 核心貢獻

第一，作者先把「共享注意力為何在 RoPE 上失效」說清楚，而不是隻報一個 empirical failure。因為每台相機都用相同的 $(t,y,x)$ 網格，鄰居在 $(i,j)$ 的 token 與讀者在 $(i,j)$ 的 token 取得相同的旋轉；若兩台相機的內容相同，鄰居的 key/value 就是讀者自己的 key/value 的複本，softmax 在重複的鍵上只會把權重分給相同的值，輸出完全不變。**相同畫面因此是聯合更新的一個固定點**，共享注意力不但不能把視角推開，還會把畫面拉向「互相複製」的吸引子。[1] [2]

第二，RigAttn 只用相機標定（內參與相對旋轉）把鄰居的 key 重新標記到讀者網格中的投影位置；query 與 value 不動，text cross-attention 與 FFN 也不動。兩次注意力（自己與鄰居）用 log-sum-exp 精確合併，等於一次 softmax 同時看兩組鍵，沒有新增任何引數、gating、bias 或溫度。[1] [2]

第三，作者把「位置」拆成三種情況：投影落在讀者畫面內時，直接放到投影點；投影落在畫面外時，以最近的內點為錨，保留鄰居網格的相對位移，讓鄰居的格子「剛性地」延伸到讀者邊界之外；完全沒有重疊時，整個鄰居平移一個由角度決定的中位偏移。這個設計讓無重疊的相機也能互相耦合，而不是隻能靠共享畫素。[1] [2]

第四，實驗覆蓋無重疊環、重疊環、nuScenes 真實車載 rig、逐視角 prompt／VACE 條件、不規則與窄縫 rig，以及 FLUX.1-dev 影像、LTX-2.3 音訊、Wan2.2／LTX-2.3／LongCat 三種影片骨幹。這種「同一機制、多骨幹、多模態」的測試，比只在一個模型上報 SOTA 更能支撐「這是架構層級的位置介面」的主張。[1] [2]

## 技術方法

### 3.1 問題設定與 RoPE 的相對位置

一個 camera rig 是 $N$ 台同步相機，每台有內參 $K_r$ 與相對旋轉 $R_r$，並假設相機共光心（或近共光心）。對讀者相機 $r$，鄰居集合記為 $\mathcal N(r)$；在生成時，每台相機各自跑一份凍結模型、各自從高斯噪聲初始化，但在每一個 Transformer block、每一個去噪步，讀者的 self-attention 會額外讀鄰居的 key/value。[1]

現代影片 Transformer 把 latent 切成 $f\times h\times w$ 的 token 網格，每個 token $i$ 有座標 $p_i=(t_i,y_i,x_i)$。RoPE 用一個 block-diagonal 的旋轉矩陣 $\mathcal R_p$ 旋轉 query 與 key，注意力 logit 為

$$
\ell_{ij}
= \frac{(\mathcal R_{p_i}q_i)^\top(\mathcal R_{p_j}k_j)}{\sqrt d}
= \frac{q_i^\top \mathcal R_{p_j-p_i}k_j}{\sqrt d}.
\tag{1}
$$

因為旋轉可合成，$\mathcal R_{p_i}^\top\mathcal R_{p_j}=\mathcal R_{p_j-p_i}$，所以 logit 只依賴**相對位移** $p_j-p_i$。這也意味著：key 的位置標籤是模型唯一的顯式空間訊號；一旦兩台相機給同一個 $(i,j)$ 相同的標籤，模型就沒有辦法從位置本身知道「這是鄰居，不是我」。[1] [2]

### 3.2 共享注意力為何失效：位置碰撞與固定點

一般共享注意力把讀者自己的 key/value 與鄰居的 key/value 直接串接，鄰居仍使用原生位置 $P_N$：

$$
O_r
= \operatorname{softmax}\!\left(
\frac{\tilde Q_r[\tilde K_r;\tilde K_N]^\top}{\sqrt d}
\right)[V_r;V_N],
\qquad
\tilde K_N=\mathcal R_{P_N}(K_N).
\tag{2}
$$

若鄰居與讀者看的是同一個場景、內容幾乎相同，則 $K_N\approx K_r$、$V_N\approx V_r$，且因為 $P_N=P_r$，鄰居的每個鍵都與讀者同位置的鍵取得相同的旋轉。對某個 query，softmax 在兩份相同的鍵上只會把原本的權重拆成兩半，但兩份 value 相同，加權和仍然是同一個輸出。換句話說，**「兩台相機畫面一樣」是這個聯合更新的一個固定點**；共享注意力不會把視角推開，只會把畫面拉向互相複製。[1] [2]

論文用三個量證實這個診斷：在重疊環上，共享注意力的 SIFT 匹配中位數從 stock 的 16 個暴增到 213 個，但沒有一組符合 rig 的對極幾何；鄰居畫面「內部」（彼此沒有共享射線的區域）的 DINOv2 餘弦相似度從 stock 的 0.781 升到 0.963；per-view 品質 MUSIQ 從 0.702 掉到 0.497。這三個數字放在一起，說明模型不是「融合得不好」，而是「把鄰居複製成自己」。[1] [2]

### 3.3 Rig Attention：只重標記 key 的位置

RigAttn 保留同一個 softmax 形式，但把鄰居的 key 重新旋轉到「它在讀者座標系中應該出現的位置」$\hat P_N$：

$$
O_r
= \operatorname{softmax}\!\left(
\frac{\tilde Q_r[\tilde K_r;\hat K_N]^\top}{\sqrt d}
\right)[V_r;V_N],
\qquad
\hat K_N=\mathcal R_{\hat P_N}(K_N).
\tag{3}
$$

只有 key 被重標記；query、value、text cross-attention、FFN 全部不動。這一點很重要：RigAttn 不是再學一個 cross-view 融合模組，而是把「鄰居在哪裡」這個幾何事實，寫進模型本來就懂的相對位置語言裡。[1] [2]

實作上，讀者對自己與鄰居做兩次 flash-attention，再用 log-sum-exp 精確合併。若兩次的正規化輸出為 $O_r$、$O_n$，對應的 log-sum-exp 為 $L_r$、$L_n$，則

$$
O
= \frac{e^{L_r-m}O_r+e^{L_n-m}O_n}
       {e^{L_r-m}+e^{L_n-m}},
\qquad
m=\max(L_r,L_n),
\tag{4}
$$

這個合併與「把所有鍵放進同一個 softmax」在數學上完全等價，因此不會因為拆成兩次呼叫而改變分佈；它也讓實作可以直接複用 flash-attention 的核心，不需要把鄰居的 key/value 真的拼成一個巨大的張量。[1] [2]

![Fig. 2：RigAttn 的單層結構。讀者相機的 $Q_r,K_r,V_r$ 走原本的 self-attention；鄰居的 $K_n,V_n$ 先經由「RoPE placement」重標記到 $\hat P_n$，再與讀者一起做一次 softmax；兩次注意力用 log-sum-exp 精確合併。右下的 inset 是 placement 的幾何：重疊區的 token 放到投影點，畫面外的 token 以最近的內點為錨，把鄰居網格剛性延伸出去。](../../../../asset/2026-12-11-RigAttn/rigattn_fig2_mechanism.png)

### 3.4 Placement：從射線投影到網格延續

對鄰居 $n$ 的第 $j$ 個 token，原生畫素座標為 $u_{n,j}$。假設 $R_n$ 是 camera-to-world 旋轉，則該畫素對應的世界射線方向為

$$
d_{n,j}
= \frac{R_n K_n^{-1}\tilde u_{n,j}}
       {\left\|R_n K_n^{-1}\tilde u_{n,j}\right\|_2},
\qquad
\tilde u_{n,j}=(u_{n,j},1)^\top.
\tag{5}
$$

把這條射線投到讀者 $r$ 的畫面，得到一個可能有小數、也可能落在畫面外的位置：

$$
\pi_r(d)
= \Pi\!\left(K_r R_r^\top d\right),
\qquad
\Pi([x,y,z])=\left(\frac{x}{z},\frac{y}{z}\right).
\tag{6}
$$

因為相機共光心，位置只取決於相對旋轉，不需要深度；這也是為什麼作者可以只用 calibration 就把鄰居放進讀者座標。實際的 placement 規則為

$$
\hat u_{n,j}=
\begin{cases}
\pi_r(d_{n,j}), & j\in\mathcal I_n,\\[4pt]
\pi_r(d_{n,m})+u_{n,j}-u_{n,m}, & \text{otherwise},
\end{cases}
\tag{7}
$$

其中 $\mathcal I_n$ 是射線落在讀者網格內（含兩個 token 的 margin）的 token 集合，$m$ 是 $\mathcal I_n$ 中離 $j$ 最近的錨點。直覺是：**看得到的部分**放在它真正投影的位置，讓兩台相機對同一個內容得到同一個位置；**看不到的部分**不要硬投影（畫面外的投影會失真），而是以最近的內點為錨，保留鄰居網格的相對位移，讓鄰居看起來像「讀者畫面的自然延伸」。[1] [2]

若完全沒有重疊，$\mathcal I_n=\varnothing$，整個鄰居平移一個中位偏移：

$$
\Delta_n
= \operatorname{median}_{j\in\partial n}
\left(\pi_r(d_{n,j})-u_{n,j}\right),
\tag{8}
$$

其中 $\partial n$ 是鄰居中靠近讀者邊緣的 token。這個偏移由兩台相機的夾角決定，會把鄰居放在讀者旁邊，而不是疊在讀者身上。重疊區用 per-token 投影、非重疊區用剛性延續，這個「內外有別」的設計，正是 RigAttn 能同時處理有重疊與無重疊 rig 的關鍵。[1] [2]

這裡也藏著論文最重要的假設：**共光心**。若相機之間有位移，同一個畫素的內容會隨深度改變，單靠旋轉無法決定它應該落在讀者的哪個位置；論文說小位移（nuScenes）可以容忍，寬基線則留給未來工作。這個假設是後面批判的重點。[1] [2]

### 3.5 跨模態與跨骨幹

RigAttn 只要求骨幹有「可合成的相對位置編碼」，因此可以推廣到其他模態。對 text-to-image（FLUX.1-dev），位置向量只剩 row/column，把時間軸拿掉，式 (7) 直接適用；text token 不跨視角交換。對 text-to-audio（LTX-2.3 的音訊分支），位置是 1D 時間；兩條 stream 覆蓋同一段時間，placement 是時間軸上的恆等對映，式 (3) 直接變成「兩條 stream 的聯合 softmax」。對其他影片骨幹（LTX-2.3、LongCat-Video），只需要改「怎麼讀該模型的 RoPE 佈局」，rig、射線與鄰居圖都不變。[1] [2]

## 實驗結果

### 4.1 無重疊六鏡頭環：把「接得起來」與「畫質」分開量

主實驗是一個六鏡頭、無重疊的環：六個共光心的 60° pinhole，彼此轉 60°，合起來剛好鋪滿 360°；相鄰視角不共享任何畫素。骨幹是凍結的 Wan2.2-T2V-A14B，每台相機生成 49 幀、832×480、16 fps；用 60 個 VBench prompt，所有方法共用同一組 seed。比較物件包括全景拼接（SpheRoPE、SphereDiff、PanoWan、CubeComposer）、重疊區編輯（SyncTweedies、LanPaint）與訓練式多鏡頭模型（SynCamMaster）。[1] [2]

評估分成三組：**接縫**（seam correlation、gradient correlation）、**per-view 品質**（MUSIQ、CLIP-IQA+）、**文字對齊**（CLIP）；最後把三組 min-max 正規化後平均成 overall，另外做人類與 AI 使用者研究。這種拆法的好處是：全景方法可以「接得很順」但「每個視角很糊」，重疊編輯可以「每個視角很清楚」但「根本沒接起來」，RigAttn 要證明的是「兩者同時做到」。[1] [2]

| 方法 | Seam corr. ↑ | Seam grad. ↑ | MUSIQ ↑ | CLIP-IQA+ ↑ | CLIP ↑ | Overall ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Stock（獨立生成） | 0.264 | 0.005 | 0.702 | 0.656 | 0.239 | – |
| SpheRoPE（全景） | 0.821 | 0.628 | 0.431 | 0.362 | 0.215 | 0.58 |
| SphereDiff（全景） | 0.883 | 0.550 | 0.319 | 0.316 | 0.180 | 0.31 |
| PanoWan（全景，fine-tuned） | 0.933 | 0.686 | 0.324 | 0.276 | 0.209 | 0.50 |
| CubeComposer（全景，fine-tuned） | 0.861 | 0.583 | 0.476 | 0.390 | 0.217 | 0.62 |
| SyncTweedies（重疊編輯） | 0.237 | 0.001 | 0.718 | 0.662 | 0.237 | 0.68 |
| LanPaint（重疊編輯） | 0.266 | 0.006 | 0.707 | 0.657 | 0.239 | 0.69 |
| SynCamMaster（訓練式多鏡頭） | 0.152 | 0.005 | 0.670 | 0.575 | 0.229 | 0.56 |
| **RigAttn（Ours）** | **0.824** | 0.391 | **0.644** | **0.586** | **0.231** | **0.80** |

RigAttn 的 seam correlation 0.824 與 SpheRoPE 的 0.821 幾乎相同，但 MUSIQ 0.644 遠高於 SpheRoPE 的 0.431；SphereDiff 的 seam 0.883 更高，但 MUSIQ 只有 0.319。也就是說，RigAttn 不是靠「把畫面糊在一起」換取接縫分數，而是在保留 per-view 品質的前提下把視角接起來。重疊編輯的 MUSIQ 0.707–0.718 最高，但 seam 只有 0.237–0.266，因為它們只作用在共享畫素上，對無重疊環無能為力。[1] [2]

值得注意的是 **gradient correlation**：RigAttn 只有 0.391，低於 SpheRoPE 的 0.628、PanoWan 的 0.686、CubeComposer 的 0.583。這表示 RigAttn 的接縫在「亮度剖面」上很連續，但「邊緣／梯度」的幾何延續不如全景方法。論文用 overall 把三組平均，RigAttn 仍然第一，但讀者不應把「seam correlation 0.824」讀成「幾何完全對齊」；它更像是「同一個場景的色調與內容接得起來」，而不是「每一條邊都精確對齊」。這是後面批判的第一個切入點。[1] [2]

![Fig. 3：無重疊環的前 180°（FRONT LEFT、FRONT、FRONT RIGHT 並排），三角形標記接縫。LanPaint 的每個視角很清楚，但三台相機各畫各的；SpheRoPE 把視角接起來了，但畫面變成模糊的特寫；RigAttn 則在同一個場景裡保留細節。](../../../../asset/2026-12-11-RigAttn/rigattn_fig3_no_overlap.jpg)

![Fig. 4：接縫分數與 per-view 品質的取捨。左上角是重疊編輯（畫質高、接不起來），右下角是全景方法（接得起來、畫質低），RigAttn 在右上角（0.80），是唯一同時靠近兩軸的方法。](../../../../asset/2026-12-11-RigAttn/rigattn_fig4_tradeoff.png)

人類研究由 20 位評分者、每人約 10 個 prompt，對「cross-view consistency」與「per-view quality」各打 1–5 分；RigAttn 的兩項分別是 3.88 與 4.21，overall 0.92，是唯一兩項都高於 3.8 的方法。兩個 AI rater（Claude Opus 5.5、GPT-6.1）也把 RigAttn 的 overall 排在 0.88/0.82；但 AI rater 在「consistency」上與人類不一致，兩者都把 PanoWan 排第一。這個細節很重要：AI rater 可以複製「畫質」的排序，但沒有複製人類對「幾何一致性」的判斷。[1] [2]

### 4.2 重疊環與消融：共享注意力真的在複製

重疊環的消融把方法拆成四步：獨立生成、共享注意力、每個鄰居一個剛性平移、per-token placement。結果如下（MEt3R 越低越好，TSED 越高越好，MUSIQ 越高越好）：[1] [2]

| 設定 | MEt3R ↓ | TSED ↑ | MUSIQ ↑ |
|---|---:|---:|---:|
| Stock（獨立） | 0.588 | 0.000 | 0.702 |
| + shared attention | 0.567 | 0.000 | 0.497 |
| + one shift | 0.292 | 0.483 | 0.631 |
| + per-token（Ours） | **0.254** | **0.745** | 0.627 |

共享注意力幾乎沒有改善 MEt3R（0.588→0.567）、TSED 仍是 0，還把 MUSIQ 從 0.702 打到 0.497；它的 SIFT 匹配變多，但沒有一組符合對極幾何，鄰居內部 DINOv2 相似度 0.963（stock 0.781），等於「複製」。一個剛性平移就能把 TSED 拉到 0.483、MEt3R 降到 0.292，因為它至少把鄰居放到「旁邊」而不是「身上」；per-token placement 再把 TSED 拉到 0.745、MEt3R 降到 0.254，MUSIQ 與 one shift 幾乎相同（0.627 對 0.631）。這說明 per-token 的增益主要來自幾何對齊，而不是用畫質換來的。[1] [2]

### 4.3 nuScenes：零訓練對上訓練式車載生成器

nuScenes 實驗用六台有重疊的車載相機，骨幹是 Wan2.2-I2V-A14B；每台相機只吃第一幀、calibration 與一段 caption，生成 49 幀、12 Hz（約 4 秒）。比較物件是 MagicDrive-V2、DiST-4D、DreamForge [46]、DriveDreamer-2、OpenDWM 等訓練式模型；這些模型多數還吃 future 3D boxes、地圖或 ego motion，RigAttn 完全不吃這些 layout 輸入。[1] [2]

| 方法 | FID ↓ | FVD ↓ | KID ↓ | MEt3R ↓ | KPM₄ ↑ | KPM₈ ↑ |
|---|---:|---:|---:|---:|---:|---:|
| MagicDrive-V2 | 36.2 | 294 | 0.017 | 0.398 | 0.603 | 0.056 |
| DiST-4D | 38.7 | 231 | 0.011 | 0.398 | 0.582 | 0.054 |
| DreamForge | 33.6 | 328 | 0.014 | 0.437 | 0.486 | 0.024 |
| DriveDreamer-2 | 41.9 | 297 | 0.015 | 0.426 | 0.502 | 0.045 |
| OpenDWM | 49.9 | 213 | 0.029 | 0.441 | 0.470 | 0.026 |
| OpenDWM（no layout） | 74.4 | 265 | 0.050 | 0.488 | 0.249 | 0.014 |
| Stock（同骨幹、無 rig attention） | 31.7 | 211 | 0.007 | 0.552 | 0.162 | 0.015 |
| **RigAttn（Ours）** | **38.4** | **272** | **0.011** | **0.306** | **0.638** | **0.072** |

RigAttn 的 MEt3R 0.306 是所有方法中最低（訓練式模型 0.398–0.488，stock 0.552），KPM₄ 0.638、KPM₈ 0.072 都是最高；KID 0.011 與 DiST-4D 並列最低（MagicDrive-V2 為 0.017）。代價是 FID 38.4，比 stock 的 31.7 差，但仍在訓練式模型的 33.6–49.9 範圍內；FVD 272 屬於中段。這個結果支援一個較窄的結論：**在沒有 layout 輸入的零訓練設定下，RigAttn 用跨視角一致性換到一點 per-frame 保真度，但整體競爭力仍在訓練式專家的區間內**；它不是全面 SOTA，而是「輸入更少、彈性更大」的另一個 operating point。[1] [2]

### 4.4 逐視角控制、未來條件的「預先對齊」與不規則 rig

因為 text cross-attention 不動，每台相機可以有自己的 prompt；因為每台相機保有自己的模型副本，也可以有自己的空間條件。圖 5a 是六台相機各自給不同 prompt（後方城市、兩側海濱步道、前方海灘），再接成 360° 場景；圖 5b–d 只在 FRONT 給 VACE 的 skeleton 或 depth 條件，其他相機沒有條件，但會把同一個場景延續下去。[1] [2]

![Fig. 5a：六台相機各自給不同 prompt，後方是城市街景、兩側是海濱步道、前方是海灘；RigAttn 讓海灘、步道與城市在接縫處過渡成同一個 360° 場景，而不是六張獨立的圖。](../../../../asset/2026-12-11-RigAttn/rigattn_fig5_per_view.jpg)

![Fig. 5b：只在 FRONT 給 VACE skeleton 條件（左為條件幀），沒有條件的 LEFT 仍把同一位行人接續下去；綠線是 LEFT／FRONT 接縫，色框標出對應的行人與骨架。這張圖說明逐視角控制可以只作用在一台相機，卻透過共享注意力影響鄰居。](../../../../asset/2026-12-11-RigAttn/rigattn_fig5b_control.jpg)

最有趣的是圖 5c：skeleton 在 1.8 秒才進入 FRONT，但沒有條件的 LEFT 從第一幀就出現那個人，並朝 FRONT 走去，所以當 skeleton 真的出現時，兩邊的畫面已經對齊。作者把這解讀成「LEFT 在每一個 latent time 都讀 FRONT 的 token，包括後面的時間」，也就是鄰居會「預先」為未來的條件做準備。[1] [2]

這個現象同時是優點與警訊。優點是：離線生成時，跨視角的條件可以提前傳播，讓接縫更自然。警訊是：這是**非因果的未來資訊洩漏**；如果要做 streaming 或 autoregressive 的即時多鏡頭生成，LEFT 不應該看到 FRONT 還沒發生的 frame。論文沒有測 streaming，所以這個效果目前只能算「離線生成的特性」，不能直接推廣到即時系統。[1] [2]

不規則 rig 也測了：相機可以有不同的轉向與俯仰，甚至可以留出 5° 的窄縫（六台 55° 相機、彼此轉 60°，中間有 5° 沒人看到）。RigAttn 可以把牆、地板、光線與地平線接過窄縫，影片中的人走出一個視角後，幾幀後會從下一個視角出現。這說明 placement 不是隻能處理「剛好鋪滿球面」的理想環。[1] [2]

### 4.5 跨模態：影像、音訊與三個影片骨幹

在 FLUX.1-dev 上，六張獨立生成的圖被接成一個 360° 場景；作者說重疊區「layout 一致，但不是 pixel 一致」。這是質性結果，沒有像影片那樣的定量表。[1] [2]

在 LTX-2.3 的音訊分支上，兩條 stream 用同一個 prompt、不同噪聲生成，placement 在時間軸上是恆等對映；耦合後，兩條 stream 的響度包絡相關從 0.291 升到 0.742，10 個 prompt-seed 配對全部上升。把其中一條 stream 提前 40 ms（約一個 latent step）後，相關從 0.125 升到 0.47（68/80 配對）、0.115 升到 0.61（37/40 配對），但波形相關仍只有 0.1，量到的 lead 也沒有可靠地跟著 40 ms 移動（斜率 0.33，95% CI −0.18 到 0.76）。這是一個誠實的負面結果：RigAttn 能讓兩條 stream「同時發生同一件事」，但不能精確控制 40 ms 等級的時間偏移。[1] [2]

影片骨幹方面，Wan2.2-T2V-A14B、LTX-2.3 22B、LongCat-Video 13.6B 都用同一套 placement，只改「怎麼讀該模型的 RoPE 佈局」；在 20 個 prompt、同一組 seed 下，三個骨幹都能把場景接過接縫。這支援「RigAttn 不是 Wan 的專利」，但仍是同一種 rig 與同一種評分，離「任意 Transformer 都能用」還有一段距離。[1] [2]

### 4.6 成本：training-free 不等於免費

六鏡頭環、480×832、49 幀、50 步的設定下，每台相機跑在自己的 H100 上，每一個 self-attention 層都要從鄰居的 GPU 收集 key/value。結果是：RigAttn 每台相機 555 秒、38.3 GB peak；stock 是 258 秒、32.9 GB。也就是約 **2.15 倍延遲、+5.4 GB 記憶體**。在 40 步的正式結果設定下，一台相機 420 秒、38.4 GB。[1] [2]

這個成本結構很重要：RigAttn 不是「在一個模型裡多加一個注意力頭」，而是「N 台相機各自跑一份模型，並且在每一層、每一步交換 K/V」。它省下了訓練，但把成本移到推論期的通訊與記憶體；對 6 台相機已經需要 6 張 H100，對 12 台或更多相機會更難 scale。論文沒有報單 GPU 批次化的版本，也沒有報通訊頻寬的瓶頸，這是實務化前必須補的工程細節。[1] [2]

## 批判性限制

**第一，共光心假設是硬限制。** placement 只用旋轉，不用深度；對共光心（或近共光心）的 rig 是精確的，對有明顯基線的相機會失真。nuScenes 的相機彼此有小的位移，論文說「可以容忍」，但沒有做「基線多寬會壞」的系統性掃描；寬基線、手持、可移動的 rig 都沒有測。這是從「車載環景」走向「任意多鏡頭」最大的障礙。[1] [2]

**第二，缺少 calibration 敏感度分析。** 真實 rig 的內參與旋轉有標定誤差；RigAttn 的位置完全由 calibration 決定，卻沒有報「旋轉錯 1°、2°、5° 會怎樣」或「內參錯 1%、5% 會怎樣」。如果一個小角度誤差就讓 seam 掉到 stock 以下，那這個方法的實用性會比論文呈現的窄很多。這是目前最值得補的實驗，也是最容易做的。[1] [2]

**第三，「training-free」不等於低成本。** 2.15 倍延遲、+5.4 GB、每層每步的跨 GPU K/V 收集，對即時或大規模部署都不便宜。論文沒有報通訊量、沒有報多相機的 scale 曲線、也沒有報單 GPU 批次化的替代方案。對學術 demo 來說 6 張 H100 可接受，對產品來說則是另一個故事。[1] [2]

**第四，比較的公平性有限。** fine-tuned 的全景 baseline（PanoWan、CubeComposer）與 SynCamMaster 跑在較小的骨幹上（Wan2.1-1.3B、Wan2.2-5B），RigAttn 則跑在 Wan2.2-A14B；overall 又是對「這幾篇方法」做 min-max 正規化，不是絕對分數。無重疊環只有 60 個 VBench prompt、沒有 seed 變異數；使用者研究 20 人、每人約 10 個 prompt，AI rater 還是模型。這些設計足以支撐「在這個設定下有效」，但不足以支撐「全面優於所有多鏡頭方法」。[1] [2]

**第五，接縫指標偏亮度，幾何延續沒有贏。** seam correlation 是 8 px 帶狀區域的平均灰階相關，對「同一片天空、同一個地平線」很敏感；gradient correlation 才是邊緣延續，而 RigAttn 的 0.391 低於 SpheRoPE 的 0.628、PanoWan 的 0.686。論文有做 seam margin（扣掉非相鄰控制）與加權消融，但沒有在無重疊環上報 FID/FVD，也沒有報時間一致性、動作或身份指標。對影片生成來說，「接得起來」不等於「動得對」。[1] [2]

**第六，逐視角控制依賴非因果的未來資訊。** 圖 5c 的 LEFT 在 skeleton 進入 FRONT 之前就「預先」出現那個人，因為它讀到 FRONT 後面的 latent token。離線生成可以接受，streaming 或 autoregressive 則不行；論文沒有測 causal mask 下的版本，所以這個亮點不能直接搬到即時系統。[1] [2]

**第七，程式碼與可重現性仍待確認。** 專案頁有影片、demo、BibTeX，但本次未見程式碼下載連結；論文說 code 在專案頁，實際是否釋出、釋出到什麼程度，需要之後再查。沒有程式碼，外部研究者很難重做 placement、LSE 合併與跨 GPU 通訊的細節。[1] [3]

**第八，跨模態的證據強度不一。** 影片有三個骨幹與多組定量；影像只有質性；音訊有定量但沒有感知研究，40 ms 的 lead 也無法可靠控制。這些結果足以說「機制有通用性」，但還不足以說「每個模態都已經被驗證」。[1] [2]

## 個人評價與可驗證的延伸想法

我的判斷是：RigAttn 的真正貢獻不是「又一個多鏡頭生成器」，而是把**幾何**變成一個**位置測度**（positional measure）的推論期介面。它沒有學新的 cross-view 模組，而是讓凍結模型用自己已經懂的 RoPE 語言去讀「鄰居在哪裡」；這個視角比「再加一個 adapter」更乾淨，也更容易解釋為什麼共享注意力會失敗。對你正在累積的「免訓練的推論期旋鈕」這條線來說，它提供了一個新的旋鈕型別：不是改 logit bias、不是改 gating、也不是改 value，而是改**鍵的位置標籤**。[1] [2]

它和 EBT、JEPA、VAR 的關係目前是可延伸的研究方向，不是論文已驗證的成果。以下六項都是可證偽假說，不是作者結論：

1. **Calibration 誤差預算。** 對 nuScenes 的 calibration 施加旋轉擾動 $\sigma\in\{0.5^\circ,1^\circ,2^\circ,5^\circ\}$ 與內參擾動 $\{1\%,2\%,5\%\}$，量測 seam correlation、TSED、MEt3R 的變化，找出「RigAttn 仍贏過 stock」的誤差上限。若 1° 就崩，則這個方法只適用於實驗室級標定；若 5° 仍可用，則有機會推到消費級 rig。這個實驗不需要重訓，是最快能做的關鍵補強。[1] [2]

2. **Calibration-free RigAttn。** 用 VGGT、MASt3R 或 Depth Anything 從第一幀估計相對旋轉與內參，取代人工 calibration，再餵給 placement；在 nuScenes 上與 ground-truth calibration 對照，量測 pose error 與 MEt3R 的關係。若 pose error 主導誤差，則需要一個「placement 的魯棒版」——例如對多組候選 pose 做邊緣化，或讓模型自己選最一致的位置。這會把「zero-shot」從「零訓練但已知標定」推進到「零標定」。[1] [32] [33]

3. **Depth-aware placement 用於寬基線。** 把式 (5) 的旋轉射線換成「畫素 + 深度」的 3D 點，投影到讀者座標；在兩台相機相距 0.5 m、1 m、2 m 的 rig 上比較 rotation-only 與 depth-aware。預測：小基線時兩者差不多，寬基線時 depth-aware 明顯較好；若 depth 噪聲太大反而更差，則需要一個「深度不確定性加權」的 placement。這是論文自己指出的 future work，也是一個清楚的可證偽實驗。[1] [2]

4. **把 RigAttn 搬到 VAR 的尺度軸。** next-scale VAR 的每一個尺度也是一個網格；對多視角 VAR，把鄰居在某個尺度的 token 依射線放到讀者同尺度的位置，再在每個尺度做跨視角 K/V 共享。測試 Infinity、STAR 或 Switti 的多視角版本，量測跨視角一致性與 gFID。若 coarse scale 的 placement 就能主導一致性，則「尺度即網格」的類比成立；若每個尺度都要單獨調，則這個類比不成立。這是把你的 VAR 偏好與 RigAttn 的幾何介面直接接起來的最小實驗。[1] [12]

5. **RigAttn 作為 JEPA 的跨視角對齊器。** 把 placement 放進 JEPA predictor 的 cross-view attention，讓 predictor 在預測鄰居 latent 時看到「被放到正確位置」的 key/value；測試這是否能改善多視角世界模型的檢索、規劃或跨視角一致性。若 JEPA 的 latent 已經對視角不變，placement 不會有增益；若 latent 仍保留視角幾何，placement 應該有幫助。這個實驗可以直接連到 repo 裡的 V-JEPA 2.1、LeWM、Short-Hops 系列。[1] [36]

6. **Causal／streaming RigAttn。** 把鄰居的 K/V 限制在「已經生成的 frame」，重做圖 5c 的逐視角控制實驗；量測接縫一致性是否還能維持。若一致性大幅下降，則 RigAttn 的離線優勢依賴未來的資訊洩漏，streaming 版本需要一個「向前預測鄰居 token」的模組；若仍可維持，則這個方法比看起來更適合即時系統。這是對論文最直接的概念挑戰。[1] [2]

另外，值得把 RigAttn 放進一張「注意力介面」的分類表：TACO-Zero 改的是**路由**（哪個區域讀哪個 context），NVA 改的是**計數**（每個鍵被算幾次），DeepSink 分析的是**回讀**（早期尺度如何被讀），RigAttn 改的是**位置**（同一個鍵在讀者座標的哪裡），而 AlignVid 改的是**權重／偏置**。這五種干預分別對應「誰被讀、讀幾次、何時被讀、在哪裡被讀、讀多重」，可以作為你日後快速定位新論文的座標系。[11] [12] [37]

## References

[1]: https://arxiv.org/abs/2612.14551 "Rig Attention: Training-Free Multi-Camera Video Generation — arXiv"
[2]: https://arxiv.org/html/2612.14551v1 "Rig Attention full paper, version 1 — arXiv HTML"
[3]: https://orgreenberg.github.io/RigAttention/ "Rig Attention official project page"
[4]: https://api.semanticscholar.org/graph/v1/paper/arXiv:2612.14551 "Semantic Scholar record for Rig Attention"
[5]: https://arxiv.org/abs/2612.07853 "Unifying Reasoning and Planning through Energy Minimization — arXiv"
[6]: https://arxiv.org/abs/2612.09566 "EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding — arXiv"
[7]: https://arxiv.org/abs/2612.10521 "CoordAE: Representing Images as Coordinates for Efficient Reconstruction and Generation — arXiv"
[8]: https://arxiv.org/abs/2612.11920 "Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models — arXiv"
[9]: https://arxiv.org/abs/2612.15158 "RePhase Forcing: Training-Free Long Video Generation via Temporal RoPE Rephasing — arXiv"
[10]: https://arxiv.org/abs/2612.09657 "Zero-Shot Control from Latent World Models via Compiled Transition Memory — arXiv"
[11]: https://arxiv.org/abs/2611.35430 "TACO-Zero: Zero-Shot Multi-Reference Compositional Video Editing — arXiv"
[12]: https://arxiv.org/abs/2611.41443 "Native View Attention: Training-Free Ultra-High-Resolution Image Generation in Linear Time — arXiv"
[13]: https://arxiv.org/abs/2412.07760 "SynCamMaster: Synchronizing Multi-Camera Video Generation from Diverse Viewpoints — arXiv"
[14]: https://arxiv.org/abs/2504.19614 "DiVE: Efficient Multi-View Driving Scenes Generation Based on Video Diffusion Transformer — arXiv"
[15]: https://arxiv.org/abs/2411.13807 "MagicDrive-V2: High-Resolution Long Video Generation for Autonomous Driving with Adaptive Control — arXiv"
[16]: https://arxiv.org/abs/2503.15208 "DiST-4D: Disentangled Spatiotemporal Diffusion with Metric Depth for 4D Driving Scene Generation — arXiv"
[17]: https://arxiv.org/abs/2403.06845 "DriveDreamer-2: LLM-Enhanced World Models for Diverse Driving Video Generation — arXiv"
[18]: https://arxiv.org/abs/2606.03159 "NVIDIA OmniDreams: Real-Time Generative World Model for Closed-Loop Autonomous Vehicle Simulation — arXiv"
[19]: https://arxiv.org/abs/2606.32033 "SpheRoPE: Zero-Shot Optimization-Free 360 Panorama Generation with Spherical RoPE — arXiv"
[20]: https://arxiv.org/abs/2505.22016 "PanoWan: Lifting Diffusion Video Generation Models to 360° with Latitude/Longitude-aware Mechanisms — arXiv"
[21]: https://arxiv.org/abs/2504.14396 "SphereDiff: Tuning-free 360° Static and Dynamic Panorama Generation via Spherical Latent Representation — arXiv"
[22]: https://arxiv.org/abs/2603.04291 "CubeComposer: Spatio-Temporal Autoregressive 4K 360° Video Generation from Perspective Video — arXiv"
[23]: https://arxiv.org/abs/2403.14370 "SyncTweedies: A General Generative Framework Based on Synchronized Diffusions — arXiv"
[24]: https://arxiv.org/abs/2502.03491 "LanPaint: Training-Free Diffusion Inpainting with Asymptotically Exact and Fast Conditional Sampling — arXiv"
[25]: https://arxiv.org/abs/2506.17206 "DreamCube: 3D Panorama Generation via Multi-plane Synchronization — arXiv"
[26]: https://arxiv.org/abs/2402.03286 "ConsiStory: Training-Free Consistent Text-to-Image Generation — arXiv"
[27]: https://arxiv.org/abs/2303.13439 "Text2Video-Zero: Text-to-Image Diffusion Models are Zero-Shot Video Generators — arXiv"
[28]: https://arxiv.org/abs/2312.02133 "Style Aligned Image Generation via Shared Attention — arXiv"
[29]: https://arxiv.org/abs/2304.08465 "MasaCtrl: Tuning-Free Mutual Self-Attention Control for Consistent Image Synthesis and Editing — arXiv"
[30]: https://arxiv.org/abs/2606.20110 "FrozenDrive: Zero-Shot Text-Guided Driving Scene Generation and Data Augmentation with Parameter-Free Frozen Diffusion Model — arXiv"
[31]: https://arxiv.org/abs/2503.20314 "Wan: Open and Advanced Large-Scale Video Generative Models — arXiv"
[32]: https://arxiv.org/abs/2310.10375 "GTA: A Geometry-Aware Attention Mechanism for Multi-View Transformers — arXiv"
[33]: https://arxiv.org/abs/2507.10496 "Cameras as Relative Positional Encoding (PRoPE) — arXiv"
[34]: https://arxiv.org/abs/2601.15275 "RayRoPE: Projective Ray Positional Encoding for Multi-view Attention — arXiv"
[35]: https://arxiv.org/abs/2604.18747 "URoPE: Universal Relative Position Embedding across Geometric Spaces — arXiv"
[36]: https://arxiv.org/abs/2612.11606 "Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models — arXiv"
[37]: https://arxiv.org/abs/2512.01334 "AlignVid: Training-Free Attention Scaling for Semantic Fidelity in Text-to-Video Generation — arXiv"
[38]: https://arxiv.org/abs/2510.22200 "LongCat-Video Technical Report — arXiv"
[39]: https://arxiv.org/abs/2601.03233 "LTX-2: Efficient Joint Audio-Visual Foundation Model — arXiv"
[40]: https://arxiv.org/abs/2503.07598 "VACE: All-in-One Video Creation and Editing — arXiv"
[41]: https://arxiv.org/abs/2501.06336 "MEt3R: Measuring Multi-View Consistency in Generated Images — arXiv"
[42]: https://arxiv.org/abs/2311.17982 "VBench: Comprehensive Benchmark Suite for Video Generative Models — arXiv"
[43]: https://arxiv.org/abs/1903.11027 "nuScenes: A Multimodal Dataset for Autonomous Driving — arXiv"
[44]: https://arxiv.org/abs/2104.09864 "RoFormer: Enhanced Transformer with Rotary Position Embedding — arXiv"
[45]: https://arxiv.org/abs/2304.10700 "Long-Term Photometric Consistent Novel View Synthesis with Diffusion Models — arXiv"
[46]: https://arxiv.org/abs/2409.04003 "DreamForge: Motion-Aware Autoregressive Video Generation for Multi-View Driving Scenes — arXiv"
