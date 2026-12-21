# AI Daily

## 2026-12-21｜PixelPrism：像素空間裡的「粗分支＋細節分支」——凍結的 512 像素擴散模型在低解析度決定語義，只有一個 250M 的輕量 prism 分支在 4×4 元素上加高頻細節；兩條分支靠池化推導出的閉式時間步對應 $t'=\dfrac{t}{r-(r-1)t}$ 在同一個 Euler 迴圈裡同步去噪，4K 上比 PRX-Pixel 直接生成快 $7.3\times$，輸出回池化後與預覽的一致性 37 dB（DemoFusion 只有 21 dB）

> **今日一句話**：高解析度像素擴散的瓶頸是「patch 越小細節越多、token 越多注意力越貴」。PixelPrism 指出像素空間允許**跨解析度精確解耦**：平均池化 $r\times r$ 塊後，噪聲方差剛好縮成 $1/r^2$，除以係數 $c_t=1-t+t/r$ 之後，高解析度噪聲圖 $x^H_t$ 正好變成一張「標準噪聲等級」的低解析度噪聲圖，只是時間被拉成 $t'$；於是 $L^2$ 速度誤差可以**精確拆成**「塊均值項」與「細節項」（Eq. 2）。塊均值項就是低解析度的 flow-matching loss（凍結的 DeCo／PixelGen／PixelDiT／PRX-Pixel 直接在 $512^2$ 上最小化它），細節項留給 prism 分支：以零初始化的殘差 $\hat x^H_0=\mathrm{up}(\hat x^L_0)+R_\theta(x^H_t,t,s)$ 預測，只訓練這 250M 參數（82 H100 小時）。1K 上 pFID$_{4o}$ 14.40（DeCo 直接生成 1K 為 22.61、patch-32 為 23.76），輸出池化回 $512^2$ 與 DeCo 樣本一致 36.99 dB；預覽就是凍結 base 自己的樣本，使用者先用預覽挑 prompt／seed，再讓 prism 只對留下的圖跑後半段（PixelPrism$_7$ 1.33 s／圖）。（Lehan Yang、Haitian Zheng、Zhifei Zhang、Daniel Lin、Yiwei Hu、Xin Lin、Zhe Lin、Sheng Li，University of Virginia／Adobe Research／UC San Diego，arXiv:2612.27478v1，cs.CV，2026-12-16）[1] [2]

![Fig. 1：一張 4K 夜景貓——凍結的 1K 像素擴散模型在 2K 上池化去噪得到預覽（9.8× 快），prism 分支在 4K 上加毛髮細節（2.8× 快）；右側黃框／紅框放大顯示預覽與 4K 輸出的眼睛與毛髮。](../../../../asset/2026-12-21-PixelPrism/pixelprism_fig1_teaser.png)

## 論文基本資料

- **題名**：*PixelPrism: Efficient High-Res Pixel Diffusion with High-Fidelity Preview*。[1]
- **作者／單位**：Lehan Yang（University of Virginia，Adobe Research 實習，共同主作者，腳註「Work done during an internship at Adobe Research」）、Haitian Zheng（Adobe Research）、Zhifei Zhang（Adobe Research）、Daniel Lin（Independent Researcher）、Yiwei Hu（Adobe Research）、Xin Lin（UC San Diego）、Zhe Lin（Adobe Research）、Sheng Li（University of Virginia，通訊）。[1]
- **作者背景**：Zhe Lin 是 Adobe Research 的 Generative AI 研究總監，長期做 Matting／遮罩式辨識與生成模型工程化；Haitian Zheng、Zhifei Zhang 也是 PixelDense（arXiv:2610.00483）的原班人馬——Lehan Yang 的上一作 Pixeldense 用 dense prediction 特徵對齊來改進像素擴散，PixelPrism 可視為同組「像素擴散怎麼更便宜」的續作。團隊的取向明顯是**部署成本**（Adobe 的生成式產品要對「使用者試 10 個 seed 只留 1 張」這件事算錢）。[1]
- **正式 venue／審查狀態**：arXiv 預印本 v1（2026-12-16，cs.CV），尚未標註會議；從投稿節奏看應是 CVPR 2027 或 SIGGRAPH 2027 的投稿版本。[1] [2]
- **程式碼／權重**：arXiv 頁面沒有程式碼連結；實驗用的 3B in-house 像素 DiT 與 2K 訓練資料（in-house images）都不公開。外部骨幹 DeCo、PixelGen、PixelDiT、PRX-Pixel 皆為公開模型。[1]
- **引用狀態**：發表 5 天，尚無可用引用資料；以下「相關研究」以論文參考文獻、本週 arXiv／HF Daily Papers 的同主題投稿，以及 repo 既有文章為依據。

## 為何選它

本日從 arXiv cs.CV 近一週新投稿（12/16–12/18 共 120 筆，關鍵字：diffusion、flow、pixel、DiT、high-resolution、training-free、JEPA、energy、looped、attention、autoregressive），加上 Hugging Face Trending Papers 與 Daily Papers，和 repo 既有 257 篇解析交叉篩選。候選包括：

- **PixelPrism**（2612.27478，Adobe Research，12/16）——本日精選。
- **LoopHR**（2612.09152，12/05）：免訓練的高解析度取樣器，用凍結的 Looped-DiT、每一次網路呼叫都停在 $512^2$，以「參考軌跡 cascade＋低通引導」解決窗格拼接的 layout 不一致，以「detail-aware loop allocation」只讓未收斂的窗格多跑幾圈。和 PixelPrism 是同一個問題（如何不在目標解析度上跑大模型）的兩條路線：LoopHR 完全免訓練、PixelPrism 只訓一個小分支。[3]
- **360°-JEPA**（2612.22573，HF 279 upvotes）：JEPA 路線已於 2026-12-20 收錄（repo 內 `papers/2026/2026-12/360JEPA`），今日不再重複。
- **MICA**（2612.27995，12/17，中山大學／阿里巴巴／浙江大學）：以軌跡曲率排程解析度階段與積分步數、以注意力熵決定哪些層保留稠密注意力（Wan2.1-14B 720p 最高 $12.42\times$）——attention modulation 線的影片版。
- **OptLoop**（2612.28420）：Looped DiT 的免訓練「跳步／跳 loop」聯合排程（DP 解出 $O(1)$ 查表）；**GenLoop**（adaptive looped DiT, video）——12/20 已在 EAAR 篇列為候選。
- **LoopFit**（2611.32175，HKUST 等）：把預訓練 DiT 改造成 recurrent depth，以「殘差注意力調製 RAM」與「殘差接力損失 RRL」修正跨 loop 的局部錯誤（12 個視覺謎題平均 89.8%）。attention modulation＋retrofit 線。
- **Understudy**（2612.27258，Sony AI）：免訓練的 IP 保護（早期 audit＋逐級修補）。

選 PixelPrism 有三個理由。第一，它來自 Adobe，屬於本流程「頂尖研究單位優先」的一手工業研究，而且回答的是圖像生成最實際的成本問題。第二，它把「池化會降低噪聲等級」這條數學關係用到了極致：**一個閉式時間步對應**同時給出「兩分支同步取樣」「$L^2$ loss 精確拆分」「免重噪的預覽一致性」三件事，是一個乾淨到可以搬去其他地方用的結構性觀察。第三，它和 repo 的 MrFlow（免訓練多解析度流匹配）、HRDiT（免訓練高解析度 DiT）、PixelRush（單步 4K）、MS-pDiT（scale as modality）以及本週的 LoopHR 接成同一條「**不在目標解析度上跑全模型**」的線，但角度不同：那些方法都在改 sampler，PixelPrism 改的是**模型分工**——誰負責低頻、誰負責高頻。

## 背景／相關研究

**像素擴散模型。** 不做 VAE、直接在像素上訓練的擴散模型（DeCo [37]、PixelDiT [61]、PixelGen [38]、Ligen 的 JiT [31]、MiniT2I [55]、HiDream-O1 [4]、L2P [10]）近一年在 1K 上已追上隱空間模型；它們的核心取捨是 **patch 大小**：每個 $p\times p$ patch 是一個 token，patch 小細節多、token 多；PixelDiT 選 16、HiDream-O1／L2P 選大 patch 以壓 token 數。PixelPrism 的觀察是：單一解析度下調 patch 無法兩全（DeCo 改 patch 32 快 $2.3\times$，但 pFID 10.9→23.8），所以要把「結構」與「細節」**分到兩個解析度**上。

**高解析度生成。** 原生路線在目標尺寸重訓（PixArt-Σ、Sana、UltraFlux、Diffusion-4K、ScaleCrafter）；免訓練路線讓預訓練模型「超界生成」，改感受野（ScaleCrafter [20]）或以小樣本引導大圖（HiFlow [2]、DemoFusion [12]、DiffuseHigh [28]）——但每一條都**在每一個高解析度 token 上跑全模型**。

**預覽、階梯式生成與超解析。** 級聯模型（Ho et al.、DALL-E 2、Imagen、Würstchen、PID）用另一個網路放大；重噪式流程（DemoFusion、CascadeDiffusion、MrFlow）先完成低解析度樣本再重噪去噪；超解析模型（Real-ESRGAN、OSEDiff、PiSA-SR、ODTSR、SeedVR2、Inf-DiT、ResShift）只看完成品像素，必須重新推論每個區域「畫的是什麼」，所以細節少或會幻覺。PixelPrism 的立場是：**看完成品永遠無法同時保一致與加細節**，因為一致需要的語義資訊（哪些 patch 該變、怎麼變）在像素裡已經丟掉了，只剩在模型的 token 裡。

**多解析度擴散。** Relay diffusion、Pyramidal Flow、PixelFlow 在取樣中切換解析度並**每次重噪**；Matryoshka、Laplacian multi-scale flow 從頭訓練所有解析度；simple diffusion、SD3 依解析度**平移噪聲排程**（shift），Upsample Guidance [26] 推導出池化關係——PixelPrism 直接沿用這條關係，但把它從「引導」升級成「**兩個解析度在同一個時間上同步跑**」。

**Repo 內相近主題。** **MrFlow（2607.01642）**：免訓練多解析度流匹配，完成 $512$ 後重噪再跑 $1024$（PixelPrism 的 Table 1 直接拿它當階梯式基線，但 FLUX 上 33.55 dB 一致性）；**HRDiT（2608.07003）**：免訓練高解析度 DiT；**PixelRush（2602.12769）**：單步 4K；**MS-pDiT（2611.08802）**：把尺度當模態的多尺度像素 DiT；**JE-Deficit（2612.27729）**：把「生成難度」寫成伸縮能量；**Dino Forcing Flow（2610.11751）**：預測 DINO 特徵再反過來條件化 flow。PixelPrism 的 prism 分支與 **Cascade Diffusion（self-cascade）** 的差別在於：self-cascade 的第二階段是「完成後再重噪」，prism 是「**每一步**都讀 base 在對應時間的 token」。

## 核心貢獻

1. **跨解析度解耦的精確性**：證明像素空間中「池化＋係數歸一化」把高解析度噪聲圖變成標準低解析度噪聲圖，時間對應有閉式解（Eq. 1）；同時證明 $L^2$ 速度誤差可精確拆成塊均值與細節兩項（Eq. 2）。
2. **PixelPrism 架構**：凍結的低解析度像素 DiT（coarse branch）＋ 250M 輕量 prism 分支，兩者在同一個 Euler 迴圈中以對應時間同步去噪；預覽就是 coarse 分支的樣本。
3. **課程式訓練**：先訓低解析度 base（預訓練模型則跳過）再凍結，只訓 prism 分支；加上「低解析度模糊（LR blur）」解決 base 樣本偏平滑的分佈偏移。
4. **生成預覽的工作流**：先跑 base、快取 token，使用者只對留下的圖跑 prism；並在 1K／2K／4K、五種像素 base、六個超解析模型上做系統比較。

## 技術方法

### 3.1 記號與流匹配

乾淨圖 $x$、噪聲 $\varepsilon\sim\mathcal N(0,I)$，flow matching 的線性插值

$$
x_t=(1-t)\,x+t\,\varepsilon,\qquad t\in[0,1],\qquad v=\varepsilon-x .
$$

網路預測速度 $\hat v$，乾淨圖估計 $\hat x_0=x_t-t\,\hat v$；取樣從 $t=1$ 積到 $t=0$（Euler，25 步），CFG 尺度 $w$。像素 DiT 把 $p\times p$ patch 嵌入成一個 token；每次呼叫輸出兩樣東西：$\hat x_0$ 與最後一層的 token $s$（prism 分支的條件）。

![Fig. 2：PixelPrism 的兩條分支。(a) 訓練：高解析度噪聲圖 $x^H_t$（$1024^2$，$t=0.45$）被池化到 $512^2$、在對應時間 $t'=0.29$ 餵進凍結的 coarse branch；prism 分支把每個 coarse token 拆成 $r^2=4$ 個 children（$16\times16$ px），每個 child 內以 $4\times4$ 元素工作，預測上採樣粗估計的殘差。(b) 同步取樣：同一組初始噪聲，兩條分支在對應時間 $t'_k$／$t_k$ 上同步，預覽即 coarse 分支樣本。](../../../../asset/2026-12-21-PixelPrism/pixelprism_fig2_architecture.png)

### 3.2 時間步對應（Timestep matching）

令 $x^H$ 為高解析度圖、$A$ 為 $r\times r$ 塊的平均池化、$x^L=A(x^H)$。因為 $A$ 平均 $r^2$ 個獨立 $\mathcal N(0,1)$，池化後的噪聲標準差是 $1/r$：

$$
A(\varepsilon^H)=\frac{\varepsilon^L}{r},\qquad
A(x^H_t)=(1-t)\,x^L+\frac{t}{r}\,\varepsilon^L .
$$

兩項係數和 $c_t=1-t+\dfrac{t}{r}$ 不等於 1，直接餵給 coarse 分支會被當成「噪聲等級不同的圖」。除以 $c_t$：

$$
x^L_{t'}:=\frac{A(x^H_t)}{c_t}=(1-t')\,x^L+t'\,\varepsilon^L,\qquad
t'=\frac{t}{r-(r-1)\,t}\iff t=\frac{r\,t'}{1+(r-1)\,t'} .
$$

**推導**：歸一化後 $x^L$ 的係數是 $\dfrac{1-t}{c_t}$，要求它等於 $1-t'$；$\varepsilon^L$ 的係數 $\dfrac{t}{r c_t}$ 要等於 $t'$。兩者相加恰為 $\dfrac{c_t}{c_t}=1$，所以只需一條條件：

$$
t'=\frac{t}{r\,c_t}=\frac{t}{r(1-t)+t}=\frac{t}{r-(r-1)t} .
$$

**反解**：由 $t'(r-(r-1)t)=t$ 得 $t\,(1+(r-1)t')=r t'$，即 $t=\dfrac{r t'}{1+(r-1)t'}$。

![Eq. (1)（左）與 loss 拆分 Eq. (2)（右）：PixelPrism 用來同步兩條分支與切分訓練目標的核心關係。](../../../../asset/2026-12-21-PixelPrism/pixelprism_eq1_eq2.png)

這條對應有幾個值得記住的性質：

- **$t'\le t$**：池化是平均，噪聲被平均掉一部分，所以低解析度看到的噪聲永遠「比較乾淨」。$r=2$ 時 $t=0.9\to t'=0.818$、$t=0.6\to0.429$、$t=0.3\to0.176$、$t=0.1\to0.053$——**噪聲越大，兩邊時間差越大**，池化抹掉的相對噪聲越多。
- **與 SD3 的 resolution shift 同族**：一般形式 $t'=\dfrac{\alpha t}{1+(\alpha-1)t}$；這裡 $\alpha=1/r$（或反過來，低→高是 $\alpha=r$）。差別在於 SD3 的 $\alpha$ 是**調出來的**（$256^2$ 用 1.0、$1024^2$ 用 3.0），PixelPrism 的 $\alpha$ 是**由池化推出來的**。所以 prism 分支不需要自己的噪聲排程。
- **同步取樣**：兩條分支共用一次噪聲抽取，$x^H_1=\varepsilon^H$、$x^L_1=r\,A(\varepsilon^H)$，之後每一步在對應時間 $t'_k\leftrightarrow t_k$ 上各跑一次網路。coarse 分支跑它**自己的**取樣器（自己的時間格、solver、guidance），prism 在每步讀同一次呼叫的 token $s$ 與 $\hat x^L_0$，預測高解析度速度，同一個 solver 把 $x^H$ 推到 $t_{k+1}$。

### 3.3 Loss 拆分：$L^2$ 速度誤差 = 塊均值 + 細節

論文 Eq. (2) 的證明放在附錄，筆者在此補上完整推導（這是本篇最值得搬走的數學）。

**第一步：低解析度速度是池化速度的線性函數。** 對任一高解析度速度 $u$（真值 $v^H$ 或估計 $\hat v^H$），記 $M(u)=A(u)$（每塊的 $r\times r$ 平均）。由 $x^H_t=x^H_0+t\,u$ 得 $A(x^H_t)=x^L+t\,M(u)$，又 $A(x^H_t)=c_t x^L_{t'}$，所以

$$
c_t\,x^L_{t'}=x^L+t\,M(u)\;\Longrightarrow\;
u^L:=\frac{x^L_{t'}-A(\hat x^H_0)}{t'}=\frac{t}{t'}\,M(u)
$$

（第二個等號用了 $A(\hat x^H_0)=A(x^H_t)-t\,M(u)=c_tx^L_{t'}-t\,M(u)$）。代 $t/t'=r-(r-1)t$，對真值：

$$
v^L=(r-1)\,x^L+r\,M(v^H)=(r-1)x^L+(\varepsilon^L-r x^L)=\varepsilon^L-x^L ,
$$

正好是粗圖自己的速度，自洽。因此估計誤差 $e=\hat v^H-v^H$ 傳到粗層級是 $e^L:=\hat v^L-v^L=\dfrac{t}{t'}\,M(e)$，即 $M(e)=\dfrac{t'}{t}\,e^L$。

**第二步：正交分解。** 算子 $Q=I-M$（每塊減去塊均值）與 $M$ 正交投影，$\|e\|^2=\|Me\|^2+\|Qe\|^2$。而 $M(e)$ 在每塊是常數，所以

$$
\|Me\|^2=r^2\sum_{b}\overline{e}_b^{\,2}=r^2\|e^L\|^2 .
$$

合併 $\dfrac{r\,t'}{t}=\dfrac{r}{r-(r-1)t}=\dfrac{1}{c_t}$（因為 $r-(r-1)t=r\,c_t$），得

$$
\boxed{\;\|\hat v^H-v^H\|^2=\frac{1}{c_t^2}\,\|\hat v^L-v^L\|^2+\|Q(\hat v^H-v^H)\|^2\;}
$$

與論文 Eq. (2) 一致。

**這條式子的三個讀法：**

1. **目標可拆，所以訓練可拆**：第一項正是「把估計池化到 $r\times r$ 倍小」的 flow-matching loss，權重 $\dfrac{1}{c_t^2}$ 只依賴 $t$。低解析度 base 在 $512^2$ 上最小化它（每張圖少 $r^2$ 個 token：$r=2$ 少 4 倍、$r=4$ 少 16 倍），剩下的細節項 $Q(\cdot)$ 就是 prism 分支要學的東西。
2. **噪聲越大，責任越偏低頻**：$\dfrac{1}{c_t^2}$ 在 $t\to1$ 時 $\to r^2$（$r=2$ 為 4），在 $t\to0$ 時 $\to1$。也就是說高噪聲階段誤差的主體在塊均值（結構），低噪聲階段細節項的比重相對上升——與「先定結構、後加細節」的直覺一致，也是 §4.4「prism 可以晚點加入」的理論伏筆。
3. **$Q$ 是一個免費的高頻能量泛函**：$\|Q(\hat v-v)\|^2$ 可以當成**不需要任何額外模型的高頻殘差能量**，在取樣中即時計算（見延伸想法 2、3）。

### 3.4 Prism 分支

$$
\hat x^H_0=\mathrm{up}\big(\hat x^L_0\big)+R_\theta\big(x^H_t,\;t,\;s\big),\qquad R_\theta \text{ 零初始化} .
$$

$\mathrm{up}$ 是雙線性上採樣；零初始化讓訓練一開始就等於「bilinear 上採樣的 DeCo」，prism 只學「上採樣缺的東西」。結構上：

- **一個 coarse token 拆成 $r^2$ 個 children**（每個是輸出的一個 $p\times p$ patch；DeCo $p=16$、$r=2$ 時 coarse token 對應 $32\times32$ 像素、child 為 $16\times16$）。一個卷積上採樣器從周圍 coarse token 算出每個 child 的條件，**同一個 token 的不同 children 會拿到不同條件**。
- **child 內以 $4\times4$ 像素的元素工作**（每個 child 內 16 個元素，從噪聲像素嵌入）。每塊：以 child 條件 adaLN 調製每個元素 → 對 children 做自注意力（每個 child 一個向量）→ SwiGLU FFN。只有 4 塊、約 250M 參數。注意力跨 child 讓紋理能延續跨 patch 邊界。
- **注意力 token 數與 base 相同**：$1024^2$ 輸出的 children 數 $=\left(\frac{1024}{32}\right)^2=1024$，正好等於 DeCo 在 $512^2$ 的 token 數；直接生成 $1024^2$（patch 16）則有 $\left(\frac{1024}{16}\right)^2=4096$ 個 token，注意力配對 $4096^2\approx1.7\times10^7$ 對，PixelPrism 只有 $1024^2\approx10^5$ 對，**注意力成本降 16 倍**。4K 時差距更大（直接生成 $256\times256=65536$ 個 token，注意力配對數是 PixelPrism 的 256 倍）。prism 貴的是逐元素的 FFN／調製（線性），不是二次注意力——這正是它便宜的原因。
- **prompt 只透過 coarse token 進入 prism**。

### 3.5 課程式訓練與 LR blur

訓練目標是 prism 參數上的高解析度 flow-matching loss：

$$
\mathcal{L}(\theta)=\mathbb E_{x^H,\varepsilon^H,t}\big\|\hat v^H-v^H\big\|^2,\qquad \hat v^H=\frac{x^H_t-\hat x^H_0}{t} .
$$

流程：先訓練 base（或直接用預訓練模型）→ 凍結 → 只訓 prism。若兩者都從隨機初始化，PixelPrism 在同等算力下 loss 一直較低，達到直接訓練 $1024^2$ 的最終 loss 只需 **$1.4\times$ 較少的算力**；低噪聲段（決定細節的地方）差距更大（Fig. 4b）。DeCo base 上 prism 只花 **82 H100 小時**。

**LR blur**：base 的樣本通常比真實照片池化後更平滑；只用「真實照片池化圖」訓練的 prism 會**加太少細節**。所以訓練時對一半樣本，先把乾淨的粗圖 $x^L$ 用隨機寬度的高斯核模糊再噪聲化——目標仍是銳利的 $x^H$，噪聲在兩個解析度上相同。這一步讓 pFID$_{4o}$ 25.62→24.30、NIQE 5.01→4.60（Table 3）。本質上是**讓訓練輸入分佈靠近 base 的樣本分佈**，避免「分配偏移」。

### 3.6 同步取樣、預覽與引導

- **無漂移**：在一階 solver（Euler）下，「取一步」與「池化」可交換；兩分支從同一個噪聲開始、用對應時間，所以兩分支的粗層級軌跡一致，迴圈中**不會累積漂移**（實測 36.99 dB，見限制 9）。
- **預覽即 base 樣本**：coarse 分支從不讀高解析度圖，所以它取樣的結果與單獨跑 base **逐位元相同**（在 1,000 個消融提示上驗證）。使用者可以先看預覽，留下的圖再讓 prism 從**快取的 $\hat x^L_0$ 與 token $s$** 生成。
- **只引導 coarse**：prompt 資訊已在 coarse 估計裡，所以
  $$
  \hat x^H_0=\mathrm{up}\big(\hat x^L_{0,w}\big)+R_y ,
  $$
  $\hat x^L_{0,w}$ 是 CFG 後的 coarse 估計，$R_y$ 由**條件式** coarse token 算出，殘差不再做 CFG——這就是「殘差引導尺度 $w_R=1$」，prism 每步只跑一次。$w_R=4$（殘差也做完整 CFG）pFID$_{4o}$ 略降（24.30→23.76），但強邊緣的過衝（RMS overshoot）2.81→5.33、時間 1.89→2.43 s（Table 4）。
- **更高解析度**：Eq. (1) 對任意 $r$ 成立。2K 用較大 $r$ 訓練或讓 coarse 在略高於訓練解析度取樣；4K 則把同一支 prism **套兩次**（不需再訓練），第二次保持第一次的一致性（38.85 dB）。

## 實驗結果與性能指標

**設定。** 主 base 為 DeCo（$512^2$ 像素 DiT）；prism 250M。其他 base：PixelGen、PixelDiT、PRX-Pixel（1K）與 3B in-house 像素 DiT。1K 在 BLIP3o-60k 訓練、2K 用 in-house 圖。評估用 G10k（ShareGPT-4o-Image 的 10,000 個 prompt），1K 全量、高解析度與消融只抽 1,000 個（作者聲明**不可與 Table 1 直接比較**，patch FID 在小樣本上偏高）。指標：patch FID（原生解析度裁切的局部細節，參考為 GPT-4o 生成圖 pFID$_{4o}$ 與真實照片 pFID$_{\text{photo}}$）、DINOv2 距離 pFD、NIQE（無參考品質）、對 base 的保真（池化後與 base 圖的 FID$_b$／PSNR，即 Cons.）、DPG-Bench／GenEval（prompt 對齊），時間為 A100 batch 1。

### 4.1 1K 解析度（$512^2\to1024^2$）

![Table 1：$1024^2$ 文字生圖（G10k）。PixelPrism 在忠於 DeCo 的 $512^2$ 圖、保持一致的前提下，局部細節 pFID$_{4o}$ 14.40 是所有方法最低，一致性 36.99 dB 最高；直接生成 $1024^2$ 的 DeCo 語義結構被改寫（Cons. 14.89 dB），DPG／GenEval 也下降。](../../../../asset/2026-12-21-PixelPrism/pixelprism_table1_1k.png)

| 方法（$1024^2$，來自 DeCo@512） | 時間 (s) | pFID$_{4o}$ ↓ | NIQE ↓ | Cons. (dB) ↑ | DPG ↑ | GenEval ↑ |
|---|---|---|---|---|---|---|
| DeCo@512 + bilinear | 1.12 | 22.96 | 6.67 | 42.02 | 82.25 | 0.826 |
| DeCo@1024（免訓練直接生成） | 3.91 | 22.61 | 4.90 | 14.89 | 80.04 | 0.721 |
| DeCo-FT@1024（同算力） | 3.90 | 10.93 | 4.39 | 13.14 | 81.30 | 0.832 |
| DeCo-FT@1024（patch 32） | 1.73 | 23.76 | 5.27 | 12.34 | 81.15 | 0.844 |
| MrFlow（FLUX.1-dev） | 3.02 | 23.21 | 5.43 | 33.55 | 81.03 | 0.643 |
| OSEDiff（SR） | 1.75 | 15.92 | 5.23 | 3.09 | 81.00 | 0.809 |
| Inf-DiT（SR） | 51.70 | 19.40 | 4.87 | 0.48 | 82.21 | 0.821 |
| **PixelPrism** | 1.89 | **14.40** | 4.43 | **36.99** | 81.98 | 0.818 |
| PixelPrism$_{13}$（prism 只跑後 13 步） | 1.50 | 15.74 | 4.68 | 39.86 | 81.88 | 0.822 |
| PixelPrism$_7$ | **1.33** | 16.89 | 5.23 | 41.45 | 81.93 | 0.826 |

- **速度**：1.89 s 對 DeCo@1024 的 3.91 s，$2.1\times$；PixelPrism$_{13}$ 1.50 s 比所有擴散式 SR 都快、pFID 也比六個都低。
- **細節**：pFID$_{4o}$ 14.40，次佳 OSEDiff 15.92；DINOv2 距離 127.9（次佳 PiSA-SR 157.4）。
- **一致性**：池化回 $512^2$ 與 DeCo 樣本 36.99 dB；DeCo@1024 直接生成只有 14.89 dB（語義結構被改）。
- **跟直接 fine-tune 比**：DeCo-FT@1024 的 pFID 10.93 更低，但它生成的是**另一張圖**（與 $512$ 樣本 13 dB）、沒有預覽、慢 $2.1\times$。PixelPrism 的定位是「**同細節下最快、同速度下最忠於預覽**」，不是細節紀錄保持者。
- **真實照片**：池化到 $512$ 的照片再由 prism 還原，LPIPS 0.094，最佳 SR 為 0.192（附錄 Table 8）。

![Fig. 3：prism 加上 DeCo 缺少的毛髮、絨毛、沙、皮膚紋理，構圖不變；$4\times$ 放大對照。](../../../../asset/2026-12-21-PixelPrism/pixelprism_fig3_texture.png)

### 4.2 其他 base 與 2K／4K

![Table 2：五種像素 base 上 PixelPrism 都加得比 Real-ESRGAN 多、且與 base 圖保持 35–42 dB；隱空間 base 上的免訓練級聯（DemoFusion、DiffuseHigh、HiFlow）從預覽漂移到 20–25 dB。PRX-Pixel 4K 直接生成 1163.11 s，PixelPrism 160.42 s。](../../../../asset/2026-12-21-PixelPrism/pixelprism_table2_hires.png)

| 案例 | 直接生成 | PixelPrism | 一致性 |
|---|---|---|---|
| DeCo $512^2\to2048^2$ | 19.86 s（無可用圖） | 4.67 s | 38.67 dB |
| PRX-Pixel $1024^2\to2048^2$ | 143.95 s | 23.23 s（$6.2\times$，記憶體 < 一半） | 38.85 dB |
| PRX-Pixel $1024^2\to4096^2$（prism 套兩次） | 1163.11 s | 160.42 s（$7.3\times$） | 38.85 dB |
| In-house $512^2\to2048^2$ | 108.33 s | 13.99 s | 42.37 dB |
| SDXL 1024→2048 DemoFusion / DiffuseHigh | — | 73.99 / 40.13 s | 21.45 / 24.91 dB |
| SDXL 1024→4096 DemoFusion / DiffuseHigh | — | 664.0 / 239.8 s | 20.51 / 25.34 dB |
| FLUX.1-dev 自己的預覽（512 跑、20 步、第 20 步中間估計） | 25–35 s | — | 15.60–23.48 dB |

直接生成在這些尺寸上也會**壞掉**：DeCo、PixelDiT 在 $2048^2$ 給不出可用圖；PRX-Pixel 在 $2048^2$ 主體重複、$4096^2$ 崩潰。注意隱空間 base（SDXL、FLUX）上 PixelPrism **沒有**被套用（見限制 1），那兩列只是「隱空間免訓練級聯的預覽一致性」對照。

![Fig. 5：同一預覽的兩種放大。DemoFusion（SDXL，$1024^2\to2048^2$）把椅子靠背、座位與杯上圖案重畫；PixelPrism（DeCo，$512^2\to1024^2$）保留預覽內容只加細節。](../../../../asset/2026-12-21-PixelPrism/pixelprism_fig5_preview.png)

![Fig. 6：每個尺寸都快，且沒有更快的方法有更多細節。(c) 時間 vs pFID$_{\text{photo}}$：PixelPrism 在左下角，DeCo@1024、DeCo-FT、ODTSR、Inf-DiT 都在右下。](../../../../asset/2026-12-21-PixelPrism/pixelprism_fig6_speed.png)

![Fig. 4：從隨機初始化開始，PixelPrism（先 $512^2$ 再凍結、再訓 prism）在同等算力下 loss 一直較低；(b) 低噪聲段差距最大。](../../../../asset/2026-12-21-PixelPrism/pixelprism_fig4_training_cost.png)

### 4.3 消融

![Table 3：prism 分支設計（$512^2\to1024^2$，DeCo，1,000 個 G10k 提示）。](../../../../asset/2026-12-21-PixelPrism/pixelprism_table3_design.png)

![Table 4：取樣與時間步對應的消融。](../../../../asset/2026-12-21-PixelPrism/pixelprism_table4_sampler.png)

- **必須是「一個迴圈、對應時間」**：讓 base 跑在高解析度時間格上，coarse 圖本身會漂移，Cons. 36.93→19.02 dB；先完成 $512$ 再重噪則 NFE 加倍（100）、pFID$_{4o}$ 最差（31.61）——prism 從「完成品」起步，就退化成超解析。訓練時 coarse 噪聲與高解析度噪聲獨立，pFID 24.30→26.53。
- **讀 token 而非像素**：只用 coarse 像素不用 token，pFID$_{4o}$ 24.30→25.88（token 編碼了 prompt 與整張圖對該 patch 的含義）。
- **pixel-transformer 塊勝 DiT 塊**：同尺寸下 pFID$_{4o}$ 25.88 vs 28.03、NIQE 5.02 vs 5.22（單像素元素設定）。
- **$4\times4$ 元素**：$2\times2$ pFID 稍好（23.96）但取樣慢 $1.8\times$、訓練慢 $3.2\times$；$16\times16$ 最快但 pFID 28.03。

## 限制與誠實的地方

作者自己坦白的點很少，主要只有兩點：「配對指標（DPG、GenEval）由 base 決定，不參與排名」「高解析度實驗只用 1,000 個提示，與 Table 1 不可比」。筆者另外標出九處保留：

1. **只適用於像素擴散，隱空間模型完全沒測**。作者用「VAE 對空間縮放不等變（EQ-VAE）」來論證解耦在隱空間不精確——但這同時意味著 **SDXL／FLUX／SD3.5 這些真正的主流基線無法受益**。Table 2 裡 SDXL、FLUX 只出現 DemoFusion／DiffuseHigh／HiFlow 這幾個隱空間級聯，PixelPrism 在隱空間的對照是空白。
2. **像素 base 本身不是最強生成器**。DeCo@512 的 DPG 82.25、GenEval 0.826，但 FLUX.1-dev 級別的 prompt 對齊與美學並未比較；PixelPrism 的上限被 base 鎖死（$w_R=1$、prompt 只經 coarse token），**構圖錯了無法在 prism 階段補救**。
3. **細節不是 SOTA**：DeCo-FT@1024 pFID 10.93 明顯低於 14.40。本篇賣的是「同預覽、更快」，不是「最好細節」；論文沒有把這點寫得夠清楚。
4. **評估偏「參考式」**：pFID$_{4o}$ 以 GPT-4o 生成圖為參考、pFID$_{\text{photo}}$ 以照片為參考，兩者都很依賴參考集；1,000 個 prompt 估計 patch 統計量本身就不穩；NIQE 是無參考指標；**沒有人類研究**，而「細節是否真實」正是生成式 SR 最常幻覺的地方。
5. **一致性指標只看塊均值**：Cons. 只把輸出池化回 $512^2$ 與 base 圖比較，無法捕捉「同一塊內部語義被改寫」；而且這個指標對「什麼都不做（bilinear）」本來就最高（42 dB），所以 36.99 dB 的意義要搭配 pFID 一起看。
6. **LR blur 是分佈對齊的權宜手段**：比較乾淨的做法是直接以 base 的**自採樣結果**當粗輸入（self-cascade、蒸餾式做法），或做幾步帶噪的擴散反演；論文只比了「blur vs 不 blur」，沒有比「用 base 樣本訓練」。
7. **可重現性**：3B in-house base、2K 訓練資料、1K 用的 BLIP3o-60k 的子集細節都不公開；沒有程式碼。
8. **4096² 的第二趟會掉細節**：PRX-Pixel 區塊 $2048^2$ 的 pFID$_{\text{photo}}$ 52.25，套兩次到 $4096^2$ 變 65.25；一致性保持 38.85 dB，但細節退化了。「套兩次免訓練」的說法需要更細的證據。
9. **「無漂移」不嚴格**：殘差 $R$ 的塊均值一般不為零（LR blur 恰恰要求它把塊均值補回去），所以池化後的軌跡與 coarse 軌跡只差「累積的塊均值殘差」——36.99 dB 而不是無窮大。重噪版可以達到 57 dB，但細節變差（31.61），作者沒有正面拆解這個取捨。

## 個人評價與意義

這篇最值錢的不是 7.3 倍，而是 **Eq. (1) + Eq. (2) 這一組關係**。池化降低噪聲方差（$\sqrt{r^2}=r$）、除以係數和 $c_t$ 後重新標準化，就得到「同一張圖在另一個解析度、另一個時間」——這把「多解析度生成」從工程拼裝（級聯、重噪、切窗）變成了**一個座標變換**。由此導出的 loss 拆分更是漂亮：$L^2$ 速度誤差**恰好**分解成「塊均值誤差（低頻）」與「細節誤差（高頻）」，前者正是低解析度 FM loss（權重 $1/c_t^2$），後者交給小分支。換句話說，PixelPrism 是在**證明**「凍結低解析度模型 + 訓練高頻殘差」這件事**沒有丟失目標**，而不是「差不多」。

工程面也有三點值得學：**(1)** prism 的注意力放在「與 base 同 token 數的 children」上，二次成本跟 base 一樣，細節運算放進逐元素 FFN——這是一個「把昂貴的放到粗層級、把便宜的放到細層級」的乾淨設計；**(2)** 預覽＝base 樣本的逐位元一致，讓「試 10 個 seed 只留 1 張」的成本從 $10\times$ 降到 $10\times$（預覽）$+1\times$（prism），這是產品層面很實在的優化；**(3)** 一個 prism 可換 base（DeCo／PixelGen／PixelDiT／PRX-Pixel／3B in-house），說明高頻殘差是**跨 base 可轉移的**先驗。

我認為可以議論的有四點。第一，**塊均值殘差（限制 9）**：如果讓 $R$ 顯式拆成 $M R + Q R$、強制 $MR\approx0$（例如在 loss 中加 $\|Q(R)-R\|$ 或對塊均值項做 stop-gradient 交給 base），預覽一致性可以接近無限大 dB，prism 就真的只學「細節」。這是一個很便宜的改進，論文的 loss 拆分其實已經給了鑰匙。第二，**$1/c_t^2$ 的權重是在假設 $L^2$ 速度誤差**下推出的；如果用 $x_0$-prediction、v-prediction 或 perceptual loss（PixelGen、PixelDense 的做法），拆分會怎麼變？第三，**噪聲越大越偏低頻（§3.3 讀法 2）** 意味著 prism 在**高噪聲階段應該少花算力**——但論文做的是相反的「晚點加入」（後 13 步），兩者一致但沒有被顯式利用成一個排程。第四，**和擴散以外的範式**：VAR 的 next-scale 本質上就是「$r$ 倍解析度的級聯」，PixelPrism 的對應關係可以直接寫出 VAR 的「尺度間時間對應」。

### 延伸想法（結合 Energy-based、JEPA、VAR、attention modulation、training-free、zero-shot）

1. **VAR 版的「尺度時間對應」**。VAR／Infinity 的 next-scale prediction 用「各尺度獨立標準化」的噪聲表，等價於一個隱式的解析度平移。PixelPrism 給了一個可檢驗的假設：尺度 $k$（$h_k$ 解析度）到尺度 $k+1$（$2h_k$）的「正確」對應是否就是 Eq. (1) 的 $r=2$？若是，可以訓練一個**凍結 VAR 核心＋輕量尺度殘差頭** $R_k=Z_k-\mathrm{up}(Z_{k-1})$（ReVARE 的殘差），最後一個尺度只由殘差頭生成，推論成本可以砍掉最貴的尺度。這是「VAR 版的 PixelPrism」，而且和 repo 的 ReVARE、DeepSink（next-scale 的 sink 回讀）直接接得上。
2. **Eq. (2) 的高頻項當零參數能量**。$\mathcal E_{HF}=\|Q(\hat v-v)\|^2$ 在取樣中**免費可算**，不需要任何額外模型。用法：(a) **prism 的自適應深度**——每步算 $\|Q R\|$ 或與上一 step 的變化，低於門檻就跳過 prism（與 LoopFit 的 noise-dependent depth、OptLoop 的 step/loop 排程、LoopHR 的 detail-aware loop allocation 是同一件事的不同訊號）；(b) **能量引導**——在細節子空間（$Q$ 值域）上做能量修正，$\hat v\leftarrow\hat v-\eta\nabla_{Q}\mathcal E_{HF}$，相當於「只在高頻空間做 Langevin 的 guidance」；(c) 與 Likelihood-FreeEnergy 篇的「能量＋熵」框架連接：$\mathcal E_{HF}$ 是「細節的 surprisal」，$1/c_t^2$ 是它的溫度排程。
3. **Attention modulation：用細節能量分配注意力**。prism 目前對所有 children 做全注意力。但 §3.3 說細節誤差集中在少數塊（Fig. 1 的眼睛、毛髮）。可以用 $\overline e_b$ 或 $\|Q R\|_b$ 當每個 child 的「細節溫度」，決定它是否參與 top-k 注意力（Diagonal／稀疏線性注意力，MICA 的 entropy-aware sparse linear attention），或調整其 adaLN 調製強度——這就是 **LoopFit 的 RAM**（用 signed feature update 調製下一次 attention 輸入）在**跨解析度殘差**上的版本：把「上一次 loop 的殘差」換成「低頻→高頻的殘差」，同一條「殘差調製注意力」的機制。
4. **JEPA 視角的 prism**：coarse token $s$ 是「context embedding」，prism 目前預測像素殘差 $R$。改成正解 JEPA 問題——讓 prism 預測**高解析度圖的 momentum teacher 特徵**（DINOv3／V-JEPA 2 的 dense 特徵），再由輕量 decoder 輸出像素：低頻由像素 base 決定、高頻語義由 JEPA predictor 決定，高頻像素只是「渲染」。這與 Dino Forcing Flow（先預測 DINO 特徵再反過來條件化 flow）構成「**高解析度版的 JEPA＋flow**」，而且 JEPA 預測誤差可以直接當作 §3.3 的高頻能量。
5. **Training-free 版本**：Eq. (1) 告訴你「池化後該在什麼時間去噪」，所以就算不訓練 prism，也可以拿**任何**凍結的 $512$ 模型做「coarse 分支」、在 $Q$ 值域上用一個免訓練的高頻注入（DemoFusion 式逐塊放大＋Upsample Guidance 的 $t'$ 對應）補細節——這正好是 LoopHR 的路線，兩者可以互相驗證：PixelPrism 的一致性優勢有多少來自「讀 token」而非「同步時間」？
6. **Zero-shot 的「通用高頻殘差先驗」**：同一支 prism（在 BLIP3o-60k 上訓練）在四種 base 與 3B in-house base 上都有效，在真實照片上也把 LPIPS 做到 0.094。這強烈暗示 $R_\theta$ 學到的是**自然圖像高頻統計的通用先驗**（毛髮、織物、皮膚、水面），可以當作 zero-shot 的「高頻去噪器／銳化器」：JPEG 振鈴、ISP 過銳、低光噪聲、低劑量 CT 的條紋，都可能在 $Q$ 子空間上適用。值得檢驗：跨域（醫療、衛星、動漫）時它會幻覺出什麼樣的高頻？
7. **預覽作為「speculative」的工作流**：預覽 = draft，prism = target，這和 EAAR 篇的投機解碼是同一個結構。可以引入「預覽層級的接受規則」：如果使用者對預覽不滿意，直接丟棄（省掉 prism）；若 prompt 包含極細的細節要求（文字渲染、局部物件），先用 §3.3 的高頻能量預測「這個 prompt 需要多少 prism 步數」，再決定算力。這把「使用者試錯」變成一個可以量化的**資源分配問題**。

## 參考資料

[1] Yang L., Zheng H., Zhang Z., Lin D., Hu Y., Lin X., Lin Z., Li S. *PixelPrism: Efficient High-Res Pixel Diffusion with High-Fidelity Preview*. arXiv:2612.27478, 2026. https://arxiv.org/abs/2612.27478
[2] arXiv PDF v1（2026-12-16）. https://arxiv.org/pdf/2612.27478v1
[3] Liu C., Zhang Y., He Y., Ma Y., Rao A., Jin Y. *LoopHR: Efficient High-Resolution Image Generation via Detail-Aware Loop Allocation*. arXiv:2612.09152, 2026. https://arxiv.org/abs/2612.09152
[4] Liu H., Zhao W., Diao L., et al. *MICA: Multi-resolution Inference via Curvature-adaptive Scheduling and Entropy-aware Attention*. arXiv:2612.27995, 2026.
[5] Esser P., Kulal S., Blattmann A., et al. Scaling rectified flow transformers for high-resolution image synthesis (SD3). ICML 2024（resolution-dependent shift $t'=\alpha t/(1+(\alpha-1)t)$）。
[6] Hoogeboom E., Heek J., Salimans T. simple diffusion: End-to-end diffusion for high resolution images. ICML 2023.
[7] Hwang J., Park Y.-H., Jo J. Upsample Guidance: Scale up diffusion models without training. arXiv:2404.01709, 2024（池化關係的來源）。
[8] Ma Z., Wei L., Wang S., Zhang S., Tian Q. DeCo: Frequency-decoupled pixel diffusion for end-to-end image generation. CVPR 2026（PixelPrism 主 base）。
[9] Yu Y., Xiong W., Nie W., Sheng Y., Liu S., Luo J. PixelDiT: Pixel diffusion transformers for image generation. CVPR 2026.
[10] Bertoin D., Frigg R., Almazán J., Andres E. PRX: An open-source text-to-image model, 2026（PRX-Pixel，4K 實驗的 base）。
[11] Li T., He K. Back to basics: Let denoising generative models denoise (JiT). CVPR 2026.
[12] Du R., Chang D., Hospedales T., Song Y.-Z., Ma Z. DemoFusion. CVPR 2024；Kim Y., Hwang G., Zhang J., Park E. DiffuseHigh. AAAI 2025.
[13] Zheng X., Liu X., Ding Y., et al. Multi-resolution flow matching: Training-free diffusion acceleration via staged sampling. arXiv:2607.01642, 2026（MrFlow，repo 2026-07 已收錄）。
[14] Teng J., Zheng W., Ding M., et al. Relay diffusion: Unifying diffusion process across resolutions for image synthesis. ICLR 2024；Jin Y. et al. Pyramidal flow matching. ICLR 2025；Chen S. et al. PixelFlow. 2025.
[15] Ho J., Saharia C., Chan W., et al. Cascaded diffusion models for high fidelity image generation. JMLR 2022；Gu J. et al. Matryoshka diffusion models. ICLR 2024；Lu Y. et al. PID: Fast and high-resolution latent decoding with pixel diffusion. 2026.
[16] Kouzelis T., Kakogeorgiou I., Gidaris S., Komodakis N. EQ-VAE: Equivariance regularized latent space for improved generative image modeling. ICML 2025（隱空間不等變）。
[17] Wang X., Xie L., Dong C., Shan Y. Real-ESRGAN. ICCVW 2021；Wu R. et al. OSEDiff. NeurIPS 2024；Sun L. et al. PiSA-SR. CVPR 2025；Fang Y. et al. ODTSR. CVPR 2026；Wang J. et al. SeedVR2. ICLR 2026；Yang Z. et al. Inf-DiT. ECCV 2024.
[18] Ho J., Salimans T. Classifier-free diffusion guidance. 2022.
[19] Repo 相關篇：MrFlow（2026-07）、HRDiT（2026-08）、PixelRush（2026-03）、MS-pDiT（2026-11）、JE-Deficit（2026-12）、Likelihood-FreeEnergy（2026-12）、Dino Forcing Flow（2026-12）、EAAR（2026-12-20）、LoopFit（2611.32175）、OptLoop（2612.28420）。
