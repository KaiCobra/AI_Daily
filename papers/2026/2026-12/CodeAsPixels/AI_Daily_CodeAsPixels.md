# AI Daily

## 2026-12-14｜Code as Pixels（CaP）：不改一個權重，把「精確控制」從潛在空間搬到像素空間——coding agent 在去噪中途寫 Python 改像素，凍結的 flow model 只重繪被改的區域

> **今日一句話**：CaP 不訓練、不微調、不改取樣器，只把「精確控制」從糾纏的潛在空間搬到顯式的像素空間——在去噪中途解出一步乾淨估計 $\hat x_0^{(k)}$，讓 coding agent 直接寫 Python 改這張預覽的像素，再把差異當遮罩、只重繪被改的區域。Qwen-Image 的七項文生圖平均由 69.90 升到 79.88（贏過 Nano-Banana-Pro 的 76.44），MiniMax-H3 在 GEditBench v2 單跑 1109.6 Elo、測試時擴展到 1134.1 奪冠，十輪 LME-Bench 仍維持 96–98% 成功率，而骨幹一個參數都沒動。[1] [2]

![Fig. 1：CaP 的三個任務共用同一個迴圈。左邊是 agent 寫的 Python（T2I、單輪編輯、十輪編輯），中間是凍結的 flow model 只去噪遮罩內的區域，右邊是四個骨幹在文生圖、單輪編輯、多輪編輯上的雷達圖與 GEditBench v2 的 Elo 長條圖。](../../../../asset/2026-12-14-CodeAsPixels/fig1_overview.png)

## 論文基本資料

- **題名**：*Code as Pixels: Language Model Programs for Better Image Diffusion*（Code as Pixels，簡稱 CaP）。[1]
- **作者／單位**：Hongyang Du、Yunfei Xie、Cheng Wan、Xiaoyan Cong、Shihang Gui、Shitian Zhao、Vitor Guizilini、Chen Wei、Junjie Ye、Yue Wang；USC Physical Superintelligence Lab、Brown University、Rice University、Cornell University、Toyota Research Institute。Du 與 Xie 為共同第一作者，Wei、Ye、Wang 為共同指導，通訊作者 Hongyang Du（Brown）。[1] [3]
- **正式 venue／審查狀態**：arXiv 預印本 v1，2026-12-10 提交（PDF 標註 "Preprint. December 11, 2026"），主分類 cs.CV，25 頁；arXiv 條目未列 journal reference 或正式 venue。截至 2026-12-14，它是**尚未經同儕審查的預印本**，不能稱為任何會議的錄取論文。[1]
- **程式與資料**：GitHub `Hongyang-Du/code_as_pixels`（MIT，81 個 commit）已釋出完整 CLI（`t2i`、`ti2i`、`studio`）、四個骨幹的封裝、VLM 後端、遮罩與沙箱、benchmark 腳本；另釋出 Hugging Face 資料集與專案部落格（含互動軌跡與 $\lambda$ 取樣器）。[3] [4] [5]
- **資助**：論文未列 funding；但從專案頁與程式庫可看出它高度依賴商用 VLM（GPT-6.2 Sol、Claude Fable 5.2）與開源 flow 骨幹。[3]

## 為何選它

12-10 到 12-11 這兩批 arXiv 裡，與你偏好軸直接重疊的候選有四篇，但每一篇都各缺一角。

**MIRAI（Think Like Doctor Strange，2612.16972）** 把「想像多個未來、再對未來邊際化」寫成一個可證明的測試時程序：video world model 先採樣 $N$ 個潛在未來，凍結的 latent action model（當 inverse dynamics）把每個未來映射成潛在動作，最後用 Minimum Bayes Risk 取 medoid（$\arg\min_i\sum_j\lVert z^{(i)}-z^{(j)}\rVert_2$）；LIBERO 平均 98.8%、LIBERO-Plus 零樣本 79.3%、CALVIN ABC→D 由 3.73 升到 4.34。[6] 它同時命中 **JEPA/世界模型** 與 **zero-shot** 兩個關鍵字，但屬於機器人控制，且庫內已有 Short-Hops、La-JEPA、DPC、UniJEPA 等多篇世界模型解析，邊際資訊較小。

**PixelProbe（Do Generators Think in Pixels?，2612.17285）** 用 1,800 道題、十個基準，把「推理發生在像素還是文字」拆成三種對照視圖（解題並畫、畫出給定答案、用自己的話回答），結論是今天的生成器幾乎都在文字裡推理，最成功的那個模型也只是把題目改寫成「寫下數字 12」再畫出來。[7] 這是很好的**診斷**，但沒有提出方法。

**Imago（2612.16496）** 是線上 RL 的文生圖後訓練配方：用小型 MLLM 的零樣本機率加權分數 ProbScore 當獎勵、用場景圖控制的語料當環境、用前綴共享樹採樣與 DAVE 特徵調制降低 rollout 成本，6B/8B 開源 SOTA、8B 距 Nano-Banana 2 只差 0.4 分。[8] 它與你關心的 training-free 相反（是重訓練），但「零樣本獎勵模型」那一段值得單獨讀。

**FlowRDM（2612.16508）** 把 flow model 的後訓練寫成「在固定特徵空間裡做分布匹配」：一組樣本同時估計當前分布與其獎勵加權目標，於是不需要獎勵梯度也能得到更新方向；SD3.5/FLUX 的總獎勵分別升 59.7%/14.1%。[9] 這是後訓練的另一條軸，與 CaP 的推論期控制互補，但實作門檻高。

最後選 CaP，理由有三。第一，它把「training-free」推到一個很少人走的位置：**不改取樣器、不改損失、不改架構，改的是「控制訊號的介面」**。第二，它的實驗覆蓋四個骨幹、14 個基準、三種任務，且程式碼可跑，對一個推論期方法來說覆蓋面罕見。第三，它提出一個值得反駁的命題——「開源與商用模型的差距，很大一部分來自文字條件介面，而不是生成能力」；這個命題可以直接用實驗拆開，對你的研究方向有啟發性。[1]

庫內沒有重複。以 `.existing_reports_inventory.txt` 比對，「Code as Pixels」「CaP」「Pixel as Code」「GenClaw」「FlowEdit」「MT-Forcing」「VINCIE」在 251 篇報告中都是 0 次命中；既有的 training-free 文章（NVA、ProbFormer、RigAttn、TACO-Zero、AlignVid）動的都是**潛在空間或注意力**，CaP 動的是**像素空間與工具介面**，兩者正好互補。

## 背景／相關研究

影像編輯這條線可以分成四個介面，CaP 是第四個。

**（a）潛在空間的免訓練編輯。** SDEdit 從某個噪聲水準起點、只跟目標速度走，允許大改但細節會漂；ODE Inversion 先反演再重建，保真但慢；RF-Inversion 用隨機 SDE 做語義反演；FlowEdit 用共享噪聲的對照速度 $v_{\text{tar}}-v_{\text{src}}$，保結構但抗拒大形變。[10] [11] [12] [13] 這四者的共同點是：**編輯發生在糾纏的潛在表示裡**，局部修改很難隔離，多輪之後誤差累積。

**（b）配對資料的微調編輯器。** InstructPix2Pix 開啟了指令編輯；FLUX.1 Kontext、Step1X-Edit、OmniGen2、LongCat-Image-Edit、Qwen-Image-Edit 則把單輪編輯做到商用級。[14] [15] [16] [17] [18] 多輪那條線有 VINCIE（從影片學 in-context 編輯）、MT-OPSD（on-policy 自蒸餾）、MT-Forcing（自迴歸擴散的多輪一致性）。[19] [20] [21] 它們的瓶頸是配對資料與「每輪重編碼整張圖」的重建誤差。

**（c）純程式合成。** 讓 LLM 寫 SVG、HTML 或 Python 繪圖，再由確定性渲染器輸出。Pixel as Code（Nemotron-Labs VisualCreation）、GenClaw、Who Drew That Pixel 都屬於這類。[22] [23] [24] 優點是座標、字型、數量精確；缺點是沒有自然影像先驗，照片看起來像貼上去的。

**（d）提示層的 agent。** T2I-Copilot、EditAgent、EditRefiner、BluePixel、GenDAG 讓 VLM 規劃、檢查、重寫提示，再叫生成模型重採樣。[25] [26] [27] [28] [29] 因為只透過文字條件，每次重試都重採樣全部像素，成本高且不保證收斂。

CaP 的位置在（c）與（d）之間：**用（c）的精確性去改（d）的候選，但把重採樣限制在遮罩內**。它與 RePaint 式的遮罩重採樣共享同一個數學骨架，差別在於遮罩不是外部給定，而是由 agent 的程式編輯自動產生，且候選來自模型自己的中途預覽。

## 核心貢獻

第一，**像素空間的程式控制**。agent 直接在解碼出的預覽上寫 Python：畫文字、改數量、調位置、換顏色、做 inpainting。這些是離散約束，文字提示本質上無法精確指定；程式則可以精確到像素。

第二，**一個迴圈統一生成與編輯**。文生圖是在第 $k$ 步解出 $\hat x_0^{(k)}$、改像素、再從 $x^{(k)}$ 續跑；編輯是把同一套換成「源圖 + 目標提示 + 統一速度 $v_\lambda$」；多輪編輯則是把上一輪輸出當下一輪輸入。三者只差在輸入影像、噪聲與 $\lambda$。

第三，**不需要微調就能做單輪與多輪編輯**，且因為遮罩外的像素逐位元不變，多輪不會漂移。

第四，**測試時擴展**。因為每一步都留下可檢查的草稿、遮罩與評語，推論算力可以在凍結權重上單調堆疊：多軌跡跨家族驗證、自我批評反思、長尾針對性反思。[1]

## 技術方法

### 中途預覽：把「一步乾淨估計」寫成可逆的代數式

設 $\mathcal E$、$\mathcal D$ 為凍結 flow model 的 VAE 編碼器與解碼器，速度網路 $v_\theta(x_\sigma,\sigma,c)$ 以提示 $c$ 與噪聲水準 $\sigma\in[0,1]$ 為條件。線性路徑

$$
x_\sigma=(1-\sigma)x_0+\sigma\epsilon,\qquad \epsilon\sim\mathcal N(0,I),
$$

的精確速度是 $\mathrm d x_\sigma/\mathrm d\sigma=\epsilon-x_0$。標準生成從 $\sigma=1$ 積分到 $0$。在第 $k$ 步、潛在 $x^{(k)}$、噪聲水準 $\sigma_k$ 時，把未知的 $\epsilon-x_0$ 換成網路輸出 $v_\theta=v_\theta(x^{(k)},\sigma_k,c)$，就得到一步乾淨估計與其隱含噪聲：

$$
\hat x_0^{(k)}=x^{(k)}-\sigma_k v_\theta,\qquad
\hat\epsilon^{(k)}=x^{(k)}+(1-\sigma_k)v_\theta .
$$

由構造可直接驗證

$$
(1-\sigma_k)\hat x_0^{(k)}+\sigma_k\hat\epsilon^{(k)}
=(1-\sigma_k)(x^{(k)}-\sigma_k v_\theta)+\sigma_k(x^{(k)}+(1-\sigma_k)v_\theta)=x^{(k)},
$$

所以**用 $\hat\epsilon^{(k)}$ 重新加噪 $\hat x_0^{(k)}$ 會精確回到暫停時的 $x^{(k)}$**。這是整個方法的地基：編輯不會把軌跡推離原路徑，續跑時遮罩外仍是同一條軌跡。

估計誤差也可以寫出來。若網路速度有誤差 $\delta$（$v_\theta=v^\star+\delta$），則

$$
\hat x_0^{(k)}=x_0-\sigma_k\delta,\qquad \hat\epsilon^{(k)}=\epsilon+(1-\sigma_k)\delta,
$$

也就是**預覽的誤差正比於當下的噪聲水準**。越早解（$\sigma_k$ 越大）預覽越粗，但可改的餘地越大；越晚解越準，但模型已經把結構定死。論文在 50 步骨幹上取第 15、25、34、42 步（$\sigma_k\approx0.70,0.50,0.32,0.16$），在 6 步的 MiniMax-H3 上取第 2、3、4、5 步，最多兩輪程式編輯。[1] 這個排程本身是一個未被充分研究的設計點（見批判）。

![Fig. 3：一個 pixel-code 迴圈。上半是文生圖：在第 $k$ 步解出 $\hat x_0^{(k)}$ 與 $\hat\epsilon^{(k)}$，agent 改像素、抽遮罩，遮罩外保留 $x^{(k)}$，遮罩內重新加噪後續跑。下半是編輯：從源圖 $x_0^{\text{src}}$ 出發，速度換成 $v_\lambda$。](../../../../asset/2026-12-14-CodeAsPixels/fig3_loop.png)

### 統一速度：把 SDEdit 與 FlowEdit 接成一條 $\lambda$ 軸

免訓練編輯的兩個極端是 SDEdit 與 FlowEdit。SDEdit 只跟目標速度 $v_{\text{tar}}=v_\theta(x_\sigma,\sigma,c_{\text{tar}})$，改得動但細節漂；FlowEdit 沿著共享噪聲的源路徑 $x_\sigma^{\text{src}}=(1-\sigma)x_0^{\text{src}}+\sigma\epsilon$ 減去源速度 $v_{\text{src}}=v_\theta(x_\sigma^{\text{src}},\sigma,c_{\text{src}})$，保結構但抗拒大改。CaP 用一個權重 $\lambda\in[0,1]$ 把兩者接起來：

$$
v_\lambda=(1-\lambda)v_{\text{tar}}+\lambda\bigl(v_{\text{tar}}-v_{\text{src}}+\epsilon-x_0^{\text{src}}\bigr)
=v_{\text{tar}}-\lambda\bigl(v_{\text{src}}-(\epsilon-x_0^{\text{src}})\bigr).
$$

括號裡那一項 $d:=v_{\text{src}}-(\epsilon-x_0^{\text{src}})$ 是**模型在源路徑上的速度誤差**；$\lambda$ 控制要抵銷多少這個漂移。$\lambda=0$ 退化成 SDEdit，$\lambda=1$ 退化成共享噪聲的 FlowEdit。

為什麼這個插值是「乾淨」的？定義移位軌跡

$$
z_\sigma=x_\sigma-\sigma(\epsilon-x_0^{\text{src}})=x_\sigma+x_0^{\text{src}}-x_\sigma^{\text{src}},
$$

它在 $\sigma=0$ 時滿足 $z_0=x_0$。對 $\sigma$ 微分：

$$
\frac{\mathrm d z_\sigma}{\mathrm d\sigma}
=v_\lambda-(\epsilon-x_0^{\text{src}})
=(1-\lambda)\bigl(v_{\text{tar}}-(\epsilon-x_0^{\text{src}})\bigr)+\lambda(v_{\text{tar}}-v_{\text{src}}).
$$

$\lambda=1$ 時 $\mathrm d z/\mathrm d\sigma=v_{\text{tar}}-v_{\text{src}}$，且 $x_\sigma=z_\sigma+x_\sigma^{\text{src}}-x_0^{\text{src}}$，正是 FlowEdit 的 ODE；$\lambda=0$ 時 $\mathrm d z/\mathrm d\sigma=v_{\text{tar}}-(\epsilon-x_0^{\text{src}})$，而 $x_\sigma=z_\sigma+x_\sigma^{\text{src}}-x_0^{\text{src}}$ 對 $\sigma$ 微分後 $\mathrm d x/\mathrm d\sigma=v_{\text{tar}}$，正是 SDEdit。兩端都被精確復原，中間是線性混合。[1]

有一個實作細節值得記：在 6 步蒸餾的 MiniMax-H3 上，論文**固定 $\lambda=0$**，因為蒸餾模型的無引導源速度沒有為對照相減校準；它改用原生的多模態條件把 $I_{\text{in}}$ 與 $I_{\text{edit}}$ 一起餵進去。[1] 這等於承認 $\lambda$ 的可調範圍取決於骨幹的校準狀態，不是每個模型都能用同一套旋鈕。

![Fig. 4：$\lambda$ 從 0 到 1 的連續過渡。$\lambda=0.02$ 換森林背景、$0.27$ 換雪景、$0.54$ 線稿上色、$1.00$ 換秋色；越靠 FlowEdit 越保結構，越靠 SDEdit 越能大改。](../../../../asset/2026-12-14-CodeAsPixels/fig4_lambda.png)

### 遮罩：把「不改的地方」變成硬約束

令 $x_\sigma^{\text{edit}}=(1-\sigma)\mathcal E(I_{\text{edit}})+\sigma\epsilon$ 為草稿在**同一個 $\epsilon$** 下的加噪潛在。在起始水準 $\sigma_k$，遮罩內以 $\beta$ 混合源與草稿、遮罩外保留源：

$$
x_{\sigma_k}=m\odot\bigl((1-\beta)x_{\sigma_k}^{\text{src}}+\beta x_{\sigma_k}^{\text{edit}}\bigr)+(1-m)\odot x_{\sigma_k}^{\text{src}} .
$$

$\beta$ 越大，初始化越貼近草稿；$\beta=0$ 則把全域風格或表情的改變交給 $v_\lambda$。接著從 $\sigma_k$ 積分到 $0$，且**每一步都把遮罩外重設回源的加噪潛在**：

$$
x_\sigma\leftarrow m\odot x_\sigma+(1-m)\odot x_\sigma^{\text{src}} .
$$

這是一個投影：去噪器在遮罩外的輸出每一步都被丟掉，遮罩外永遠是源軌跡。到 $\sigma=0$ 解碼 $\mathcal D(x_0)$ 後，再用**羽化的像素遮罩**與 $I_{\text{in}}$ 合成，於是遮罩外的像素與輸入完全相同，連 VAE 重建誤差都沒有。

遮罩本身不是外部給的：比較 $I_{\text{edit}}$ 與 $I_{\text{in}}$ 的 RGB 絕對差，閾值取 $2/255$，生成時膨脹 8 像素、編輯時膨脹 16 像素，再最大池化到 8 倍下採樣的潛在網格，得到二元遮罩 $m\in\{0,1\}$。[1] 這個設計的好處是**不需要分割模型**；代價是「語義上該改、但像素差很小」的編輯（例如整體色溫）幾乎不會進遮罩，只能靠 $\beta$ 與 $v_\lambda$ 的全域效果，或改成 $m=1$ 的全圖模式。

### 閉環：四個動作與六個旋鈕

每一輪去噪後，agent 拿輸出與 $I_{\text{in}}$、指令比對，檢查接縫、改動強度與漂移，然後四選一：

1. **提早停止**：輸出已滿足指令且品質夠好就停。
2. **調超參數**：保留 $I_{\text{edit}}$，更新 $(\sigma_k,\lambda,\beta)$、提示、引導尺度或空間範圍。改動太弱就降 $\lambda$ 或升 $\sigma_k$；結構漂移就反向。
3. **改程式**：數量、位置、幾何錯了，就重寫 Python 腳本、在 $I_{\text{in}}$ 上重跑。
4. **後處理**：在渲染輸出上再跑一次小範圍的 Python 編輯，修局部瑕疵。

最多三輪；若三輪都沒有提早停止，就從三輪輸出中挑最好的，避免重試反而變差。每張圖的旋鈕包括：來源／目標提示 $(c_{\text{src}},c_{\text{tar}})$、起始噪聲 $\sigma_k$、保真權重 $\lambda$、草稿錨定 $\beta$、引導尺度、空間範圍（遮罩或全圖）、渲染模式（flow 去噪或純程式輸出）。[1]

這裡有一個容易被忽略的設計：**渲染模式可以選「純程式輸出」**。對文字、圖表、幾何疊加這類需要銳利邊緣的內容，直接輸出程式結果（0 NFE、0 VAE 模糊）比去噪更好。後面的消融會看到，文字分數幾乎全部來自這條路徑。

### 三個任務其實是同一個迴圈

**文生圖**：在第 $k$ 步令 $(x_0^{\text{src}},\epsilon)=(\hat x_0^{(k)},\hat\epsilon^{(k)})$，由一步估計的恆等式，遮罩外的 $x_{\sigma_k}^{\text{src}}$ 正好等於 $x^{(k)}$，於是可以無縫續跑，且 $\lambda=0$（沒有源圖，不需要對照相減）。**單輪編輯**：$I_{\text{in}}$ 是源圖，$\epsilon\sim\mathcal N(0,I)$，agent 調 $\lambda\in[0,1]$。**多輪編輯**：每一輪跑一次單輪編輯，上一輪輸出當下一輪輸入。

## 實驗結果

### 文生圖：離散約束被修好，稠密描述幾乎不動

七個基準、四個骨幹。Qwen-Image 的平均由 69.90 升到 79.88（+9.98），FLUX.1-dev 由 55.59 升到 74.86（+19.27），LongCat 由 67.47 升到 78.31（+10.84），MiniMax-H3 由 63.58 升到 77.21（+13.63）。開源最佳的分數在六個基準上被刷新，Qwen 版的 79.88 贏過 Nano-Banana-Pro 的 76.44，但仍低於 GPT-Image-2 的 81.29。[1]

增益的來源很集中：**GenEval 2 升 36.8–45.3 分**（FLUX 22.72→68.05、MiniMax 28.19→72.47、LongCat 31.40→72.35、Qwen 41.18→77.98），**WISE 升 16.3–31.0 分**，**CVTG-2K 文字渲染升 2.2–27.9 分**（Qwen 83.32→86.77 最少、FLUX 50.90→78.82 最多）；而稠密描述的 DPG-Bench 幾乎不動（Qwen 88.99→88.86、FLUX 83.81→84.56）。這正好對應「程式修的是數量、位置、字型、世界知識，不是光影與質感」。[1]

![Table B：七個文生圖基準。GenEval 2 與 WISE 的增益最大，DPG 幾乎持平；這說明 CaP 補的是離散約束，不是生成品質。](../../../../asset/2026-12-14-CodeAsPixels/tableB_t2i.png)

### 單輪編輯：凍結的文生圖模型贏過微調編輯器

在 GEditBench v2 的 20 模型競技場，CaP（MiniMax-H3）單跑 1109.6 Elo，贏過 Nano-Banana-2（1089.8）與 GPT-Image-2 medium（1085.4），輸給 Nano-Banana-3（1133.6）；加上測試時擴展後 1134.1，以 0.5 Elo 之差排第一。[1] 在 RISEBench++（多步因果、物理、反事實）上，開源基線全部低於 14%，CaP 單跑 42.0%、擴展後 42.5%，贏過 Nano-Banana-3 的 40.6% 與 GPT-Image-2 的 31.9%。ImgEdit-Bench 的 Macro 3.972 仍略低於 GPT-Image-2 的 4.074，GEdit-Bench v1 的 $Q_O$ 7.006 也略低於 Qwen-Image-Edit 的 7.100。[1]

值得單獨看的是「純程式」那一列：RISEBench++ 31.6%（贏過 Nano-Banana-2 的 29.8%），但 ImgEdit Macro 只有 3.243、GEdit-Bench v1 的人類評分只有 3.31。加上遮罩去噪後，人類評分升到 6.37、$Q_O$ 升到 6.89。**換句話說，程式負責「答對」，擴散負責「看起來像真的」**；這兩件事在 RISEBench++ 這種以狀態轉移為主的評分裡被混在一起，在人類評分裡才分開。

![Table 1：四個單輪編輯基準。CaP 在 GEditBench v2 與 RISEBench++ 領先，ImgEdit 與 GEdit v1 仍略輸給最強的商用／微調模型；「純程式」一列的人類評分只有 3.31，說明去噪不是裝飾。](../../../../asset/2026-12-14-CodeAsPixels/table1_edit.png)

### 多輪編輯：遮罩外不動，所以不漂

十輪 LME-Bench 上，順序套用的單輪編輯器最後一輪成功率崩到 0–7%（連獨立的 MiniMax-H3 都是 0%），CaP 在凍結的 MiniMax-H3 上維持 96%、Qwen 上 98%，贏過微調的 MT-Forcing（83%）與商用的 Nano-Banana-2（92%）、Nano-Banana-3（86%）；五輪 MSE-Bench 把 MiniMax-H3 由 34% 拉到 96%，贏過 MT-Forcing（90%），只輸 GPT-Image-2 的 97%；三輪 EdiVal-Bench 的最終成功率 40.0%（FLUX 版），僅次於 Nano-Banana-3 的 42.1%，但在物件與背景的 DINOv3 一致性上排前三（FLUX 版物件 90.64、LongCat 版背景 96.56）。[1]

這個結果的機制很單純：遮罩外的像素每一輪都是**逐位元複製**，所以背景、文字、未被指令碰到的物件不可能漂；漂移只可能發生在遮罩內，而遮罩是由「這輪想改哪裡」的像素差決定的。這也是為什麼單輪編輯器會崩、CaP 不會——前者每輪都重新編碼整張圖，後者只重編碼被改的區域。[1]

![Fig. 8：三種多輪基準的成功率對輪數。單輪編輯器（灰線）在 LME 第 5 輪就掉到 80% 以下，CaP（彩色實線）在第十輪仍有 90–98%；EdiVal 的 Turn 3 由 CaP 的 40.0 領先所有開源模型。](../../../../asset/2026-12-14-CodeAsPixels/fig8_multiturn.png)

### 消融：遮罩與逐圖 $\lambda$ 都是必要的

在凍結的 Qwen-Image、GEdit-Bench v1 上（Table 2）：純程式 $Q_O$ 6.06、人類 3.31；固定 FlowEdit（$\lambda=1,\sigma=0.85$）6.67/5.52；遮罩 SDEdit（$\lambda=0$）在 $\sigma=0.64/0.78/0.86$ 下分別 6.70/6.75/6.71，人類 5.81/5.90/6.23；全圖不去噪遮罩（$\sigma=0.89$）$Q_O$ 6.58、人類 6.30；逐圖自適應（遮罩 + 調 $\sigma_k,\lambda$）$Q_O$ 6.89、人類 6.37、文字 7.82。[1]

三個觀察。第一，**遮罩本身值 0.31 的 $Q_O$**（全圖 6.58 → 遮罩 6.89），主要來自文字與背景不被改壞。第二，**固定 $\lambda$ 的兩種極端各有所短**：FlowEdit 保結構但改不動風格（Style 6.14），SDEdit 改得動但保真差（$\sigma=0.64$ 時 Text 只有 6.98）；自適應在 $Q_O$ 與文字上最好，但 Style 6.43 反而低於 SDEdit $\sigma=0.86$ 的 6.66。第三，**文字分數幾乎是程式給的**：純程式 7.71、自適應 7.82，差距只有 0.11，而人類評分從 3.31 跳到 6.37——擴散改善的是「看起來自然」，不是「字寫對」。

多輪精修（Table J）：三輪內 $Q_O$ 最多升 0.72 分（Fig. 10；FLUX 版 6.166→6.611 為 +0.445、Qwen 版 +0.295），平均 2.11–2.63 輪；MiniMax-H3 有一半在第一輪就停（平均 1.72–1.80 輪），且第一輪就停的分數高於重試後的分數，說明提早停止的門檻校準得不錯。[1]

### 測試時擴展：+24.5 Elo，但競技場換了

在凍結的 MiniMax-H3 上，單跑三輪是 1127.4 Elo（19 模型嚴格損失競技場），加多軌跡跨家族驗證（$K=3$）升到 1134.1（+6.7，其中指令跟隨 +29.2），加全量自我批評反思升到 1137.1（+3.0），加長尾針對性反思（147 個案例）升到 1139.3（+2.2，勝率 68.63%），以 0.4 Elo 贏過 Nano-Banana-3 的 1138.9。[1]

方法上，$K=3$ 是三個互補軌跡（兩個 GPT-6.2 Sol 規劃策略、一個 Claude Fable 5.2），由兩個跨家族 VLM 評審在三個循環槽位排列上打分，取 z 正規化共識最高的；全量反思是把內部評審的批評與最弱軸回灌，用 best-of-4 重採樣，只有交換槽位的成對比較嚴格偏好才替換；長尾反思只跑分數最低的 147 個案例，並保留五個「先前凍結 H3 跑出的視覺品質修復」。[1]

![Table I：凍結 MiniMax-H3 上的逐級測試時擴展。1127.4 → 1134.1 → 1137.1 → 1139.3，最後一級以 0.4 Elo 贏過 Nano-Banana-3；代價是每一級都要多輪 VLM 呼叫與驗證。](../../../../asset/2026-12-14-CodeAsPixels/tableI_tts.png)

### 成本：論文沒有報

這是這篇論文最大的空白。論文只說「多輪查詢外部 VLM 會增加延遲」，並在限制裡承認；但沒有給每張圖的 wall-clock、VLM token 數、GPU 小時或美元成本。[1] 從設定可以粗估：單輪編輯四個基準共 1,200 + 1,000 + 737 + 606 = 3,543 個案例，平均 2.4 輪，光 Table 1 的一個骨幹就約 8,500 次 VLM 呼叫；測試時擴展的 $K=3$ 再乘三，加上兩個評審與反思，成本是單跑的數倍。GitHub 的 CLI 甚至內建 `--budget 20.0` 的美元上限守衛，說明作者自己也知道成本是實務瓶頸。[3]

## 批判

**一、「training-free」只對生成器成立，不對整個系統成立。** 骨幹確實凍結，但代理是 GPT-6.2 Sol（medium），測試時擴展還用 Claude Fable 5.2 當第二規劃器與評審。整個系統的訓練成本被轉移到商用 VLM 上，論文沒有揭露這部分的價格與延遲。對「免訓練」這個詞，讀者應該理解成「不更新生成模型」，而不是「零成本」。

**二、評審是 VLM，商用分數是「引用」而非「重跑」。** GEdit-Bench v1 用 Qwen2.5-VL-72B、ImgEdit 用 ImgEdit-Judge、GEditBench v2 用 PVC-Judge + Qwen2.5-VL，都是同家族或同類的 VLM；Table B 的 Nano-Banana 系列與 GPT-Image-2 分數明確寫著「follow published reports」，只有 GenAI-Bench 是作者自己重跑的 1,106 條提示。[1] 跨模型比較因此不是完全受控，尤其商用模型的分數可能來自不同的提示集與後處理。

**三、「第一名」取決於競技場。** Table 1 的 1134.1 是 20 模型競技場、$K=3$ 階段；Table I 的 1139.3 是 19 模型嚴格損失競技場，且長尾反思那級包含「五個先前跑出的視覺品質修復」。兩個競技場的對手與基準不同，卻都被用來宣稱「first overall」。嚴格說，CaP 在 20 模型競技場是 1134.1（第一，但只贏 0.5 Elo），在 19 模型競技場是 1139.3（+0.4）；兩個差距都在雜訊邊緣，需要多個 seed 才能判斷。

**四、文字分數主要來自程式，不是擴散。** 純程式 7.71、自適應 7.82，差距 0.11；人類評分 3.31 → 6.37。這不否定方法，但標題「Better Image Diffusion」對文字的貢獻有夸大之嫌：對文字與圖表，CaP 其實是「用程式渲染、用擴散補質感」，而不是「讓擴散去寫字」。

**五、自適應旋鈕的比較混淆了「搜尋」與「回饋」。** Table 2 的「Adaptive」是 agent 看過輸出後逐圖調 $(\sigma_k,\lambda)$，而固定排程只試了幾個點。公平的對照應該是「同樣的 VLM 呼叫預算下，對 $(\lambda,\sigma_k)$ 做隨機搜尋或貝氏優化」，看自適應是否真的比盲目搜尋好；論文沒有做。而且自適應在 Style 上（6.43）反而輸給遮罩 SDEdit $\sigma=0.86$（6.66），說明它不是每個軸都最好，只是加權總分最高。

**六、預覽步數的選擇沒有分析。** 方法的核心是「在第 $k$ 步解預覽」，但論文只說取了 15/25/34/42 四步、最多兩輪，沒有報每個案例實際選了哪一步、也沒有報「預覽的 $\hat x_0$ 誤差」與「編輯成功率」的關係。由 $\hat x_0=x_0-\sigma_k\delta$，預覽誤差正比於 $\sigma_k$；早步的預覽可能已經把數量畫錯，agent 改的是一個「錯誤的草稿」，而晚步的預覽雖然準，卻沒有足夠的噪聲讓模型重新合成紋理。這是一個可以用單一變數掃描回答的問題，論文沒回答。

**七、多輪的成功指標對「不動」有結構性偏好。** 遮罩外逐位元不變，所以任何以「與上一輪一致」為主的指標都會偏袒 CaP。論文用 GPT-4o 做成對轉移驗證，另外報了 DINOv3 的物件／背景一致性（CaP 在前三），這部分相對可信；但 LME 的 96–98% 與單輪編輯器的 0–7% 差距太大，難免讓人懷疑指標把「沒改」也算成「成功」。需要一個「指令要求的改動是否真的發生」的獨立召回率，而不只是成功率。

**八、只做靜態 2D，且沒有安全評估。** 影片與 3D 都沒測；agent 在雜亂場景的視覺定位仍是瓶頸；程式碼執行雖然有 AST 驗證的子程序沙箱，但沒有評估「圖片提示注入」或「沙箱逃逸」的風險。對一個會自動寫並執行程式碼的系統，這是實務上必須回答的問題。

**九、缺少同預算的提示層 agent 基線。** 論文在相關工作裡討論 T2I-Copilot、EditAgent、EditRefiner、GenDAG，但實驗裡沒有把它們放在同一個代理、同樣輪數、同樣 VLM 預算下比較。要證明「像素介面優於文字介面」，這是最直接的控制組。

## 個人評價與可驗證的延伸想法

這篇論文的真正貢獻不是取樣器。$v_\lambda$ 是 SDEdit 與 FlowEdit 的線性插值，遮罩重採樣是 RePaint 的老骨架，一步估計是 flow matching 的標準恆等式；單獨看每一塊都不新。**新的是「介面」與「迴圈」**：把離散約束從連續潛在空間搬到可執行的程式，把「哪裡該改」交給像素差而不是分割模型，把「改得夠不夠」交給視覺回饋而不是固定排程。這個組合讓凍結的生成器長出了一個「符號引擎 + 視覺渲染器」的雙層結構，而這個結構正好是 agent 時代的通用範式。

我認為最值得帶走的一句話是：**「控制應該發生在表示最稀疏的地方。」** 文字、數量、座標在像素空間是稀疏且精確的，在潛在空間是稠密且糾纏的；把控制放在稀疏端，生成模型就只需要負責它最擅長的事——合成光影與紋理。這個觀點可以推廣到影片（時間軸上的事件）、3D（物件姿態）、甚至程式碼生成（AST 節點），是這篇論文最「可遷移」的部分。

對這個論文庫的意義是：CaP 補上了「training-free」這條線裡最缺的一塊——**控制的位置**。NVA 改的是注意力的度量、ProbFormer 量的是 token 的不確定性、RigAttn 改的是相機的位置編碼、TACO-Zero 改的是區域路由，四者都在潛在空間裡找一個更好的「哪裡」；CaP 則直接跳到像素空間，說「不用找，讓 agent 畫給你看」。這與 DF 的「預測 DINO 特徵、再用預測條件化自己」形成有趣的對照：DF 把表徵當條件，CaP 把像素當條件，兩者都在問「什麼樣的條件最容易被模型使用」。

以下是八條可證偽的延伸線索，優先順序由高到低。

1. **用能量差決定 $\lambda$，取代 agent 的逐圖手調。** 目前 $\lambda$ 是 agent 看過輸出後調的；若用一個凍結的能量模型（EBT/TEM 或 CEqM 的顯式能量）計算 $\Delta E=E(x_{\text{edit}})-E(x_{\text{src}})$，定義 $\lambda=\mathrm{clip}(a\,\Delta E+b,0,1)$，就能把「要改多少」變成一個可計算的量。可檢驗的預測是：$\lambda_{\text{energy}}$ 與 agent 調出的 $\lambda$ 的 Spearman 相關 $>0.5$，且用前者初始化可以讓平均輪數從 2.4 降到 1.8 以下；若相關 $<0.3$，這條線就不成立。

2. **VAR 版本：在尺度軸上做 pixel-code 迴圈。** VAR 的生成是 coarse-to-fine，第 $s$ 個尺度的解碼圖正好是「中途預覽」的天然對應物。把 CaP 搬到 VAR：在尺度 $s$ 解碼、改像素、重編碼、從 $s+1$ 續跑。可檢驗的預測是：數量與佈局的修正只需要動前 3–4 個尺度，且比在最後一層改更不容易產生接縫；若在 $s\ge5$ 才改，成功率應顯著下降（因為後面的尺度已經把結構定死）。這也能接上 DeepSink 的「早期尺度是語義通道」觀察。

3. **JEPA 當遮罩提案器，取代 VLM 的視覺批評。** 用凍結的 JEPA predictor 對「預覽」與「指令對應的目標」做潛在預測，殘差大的區域就是「該改的地方」。可檢驗的預測是：JEPA 殘差圖與 agent 手繪遮罩的 IoU $>0.6$，且在 0 次 VLM 呼叫下就能達到 CaP 八成的編輯成功率；若 IoU $<0.4$，說明 JEPA 的潛在空間對「局部像素差」不敏感。

4. **用注意力調制取代硬遮罩，讓接縫自己消失。** 目前的遮罩是硬的（潛在層面 $m\in\{0,1\}$），接縫靠羽化像素遮罩補。若把「遮罩內的 query 只能 attend 到遮罩內的 key 與目標提示、遮罩外的 query 只能 attend 到源」寫成一個區域限制的 cross-attention（TACO-Zero 的路由、RigAttn 的位置重標記都是現成工具），就能在注意力層面做軟邊界。可檢驗的預測是：在同樣 NFE 下，邊界梯度相關係數比硬遮罩高 0.1 以上，且人類評分的「接縫」維度顯著改善。

5. **零代理版本：用確定性 DSL 隔離「程式」與「VLM」的貢獻。** 把 agent 換成一個固定的 DSL（數數量、寫文字、換顏色、貼物件），在 GenEval 2 與 CVTG-2K 上重跑。可檢驗的預測是：DSL 能拿下數量與文字增益的 70% 以上，但在 RISEBench++ 的推理題上不到 30%——這會直接量化「VLM 的視覺理解」到底值多少。

6. **用能量軌跡做免訓練的提早停止。** 目前停止與否由同一個 VLM 自評，有自我偏好。若記錄每一步的 $E(\hat x_0^{(k)})$，用「能量不再下降」或「能量與熵的聯合帶」當停止準則（接上 Likelihood FreeEnergy 的 $F=E-\lambda S$），可檢驗的預測是：能量停止與 VLM 接受的 AUROC $>0.8$，且能省下 20% 以上的輪數。

7. **把漂移寫成一個可測的界。** 遮罩外逐位元不變，所以那裡的漂移嚴格為 0；遮罩內的誤差每輪多一次 VAE 往返，約為 $\varepsilon_{\text{vae}}$ 的累積。可檢驗的實驗是：量十輪後遮罩外的 PSNR（應為 $\infty$）、遮罩內的 DINOv2 相似度衰減曲線（應接近線性），以及「遮罩重疊率」與「主觀漂移」的相關性。這會把「不漂移」從口號變成一個可比較的指標。

8. **把測試時軌跡蒸餾回單次推論。** 論文自己在討論裡提到這條路：測試時擴展留下完整的指令、程式、遮罩、評語、超參數與勝出軌跡，可以用 SFT 或 RL 蒸餾回 VLM 規劃器。可檢驗的預測是：蒸餾後的學生在單次推論下能回收 80% 的測試時增益，成本降到 1/3 以下；若回收不到 50%，說明增益主要來自「多次嘗試的運氣」而不是「可學習的策略」。

## References

[1]: https://arxiv.org/abs/2612.17346 "Code as Pixels: Language Model Programs for Better Image Diffusion — arXiv"
[2]: https://arxiv.org/html/2612.17346v1 "Code as Pixels full paper, version 1 — arXiv HTML"
[3]: https://github.com/Hongyang-Du/code_as_pixels "Code as Pixels official implementation — GitHub"
[4]: https://huggingface.co/datasets/Hongyang-Du/code-as-pixels "Code as Pixels dataset — Hugging Face"
[5]: https://hongyang-du.github.io/code_as_pixels/ "Code as Pixels project blog"
[6]: https://arxiv.org/abs/2612.16972 "Think Like Doctor Strange: Marginalizing over Imagined Futures in Latent World-Action Models — arXiv"
[7]: https://arxiv.org/abs/2612.17285 "Do Generators Think in Pixels? Locating Reasoning in Image and Video Generators — arXiv"
[8]: https://arxiv.org/abs/2612.16496 "Unlocking Compositional Visual Generation via Reinforcement Learning — arXiv"
[9]: https://arxiv.org/abs/2612.16508 "Flow Model Post-Training as Representation Distribution Matching — arXiv"
[10]: https://arxiv.org/abs/2108.01073 "SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations — arXiv"
[11]: https://arxiv.org/abs/2209.03003 "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow — arXiv"
[12]: https://arxiv.org/abs/2410.10792 "Semantic Image Inversion and Editing using Rectified Stochastic Differential Equations — arXiv"
[13]: https://arxiv.org/abs/2412.08629 "FlowEdit: Inversion-Free Text-Based Editing Using Pre-Trained Flow Models — arXiv"
[14]: https://arxiv.org/abs/2506.15742 "FLUX.1 Kontext: Flow Matching for In-Context Image Generation and Editing in Latent Space — arXiv"
[15]: https://arxiv.org/abs/2504.17761 "Step1X-Edit: A Practical Framework for General Image Editing — arXiv"
[16]: https://arxiv.org/abs/2506.18871 "OmniGen2: Towards Instruction-Aligned Multimodal Generation — arXiv"
[17]: https://arxiv.org/abs/2512.07584 "LongCat-Image Technical Report — arXiv"
[18]: https://arxiv.org/abs/2508.02324 "Qwen-Image Technical Report — arXiv"
[19]: https://arxiv.org/abs/2506.10941 "VINCIE: Unlocking In-Context Image Editing from Video — arXiv"
[20]: https://arxiv.org/abs/2609.35611 "On-Policy Self-Distillation for Multi-Turn Image Editing — arXiv"
[21]: https://arxiv.org/abs/2610.25404 "MT Forcing: Towards Stable and Consistent Multi-Turn Image Editing with Autoregressive Diffusion — arXiv"
[22]: https://arxiv.org/abs/2611.31358 "Nemotron-Labs-VisualCreation: Pixel as Code for Agentic Visual Creation — arXiv"
[23]: https://arxiv.org/abs/2605.30248 "GenClaw: Code-Driven Agentic Image Generation — arXiv"
[24]: https://arxiv.org/abs/2612.00307 "Who Drew That Pixel? Fine-Grained Visual Attribution for Image-to-Code Generation and Editing — arXiv"
[25]: https://arxiv.org/abs/2507.20536 "T2I-Copilot: A Training-Free Multi-Agent System for Enhanced Prompt Interpretation and Interactive Text-to-Image Generation — arXiv"
[26]: https://arxiv.org/abs/2610.39664 "EditAgent: Rethinking Agentic Image Editing — arXiv"
[27]: https://arxiv.org/abs/2605.07457 "EditRefiner: A Human-Aligned Agentic Framework for Image Editing Refinement — arXiv"
[28]: https://arxiv.org/abs/2610.19882 "BluePixel: Toward Native 4K Agentic Image Editing — arXiv"
[29]: https://arxiv.org/abs/2611.36311 "GenDAG: Rivaling Proprietary Image Generators with Open Models and Agentic Planning — arXiv"
[30]: https://arxiv.org/abs/2512.16853 "GenEval 2: Addressing Benchmark Drift in Text-to-Image Evaluation — arXiv"
[31]: https://arxiv.org/abs/2403.05135 "ELLA: Equip Diffusion Models with LLM for Enhanced Semantic Alignment (DPG-Bench) — arXiv"
[32]: https://arxiv.org/abs/2610.12343 "Reasoning-Informed Visual Editing (RISEBench++) — arXiv"
[33]: https://arxiv.org/abs/2603.28547 "GEditBench v2: A Human-Aligned Benchmark for General Image Editing — arXiv"
[34]: https://arxiv.org/abs/2505.20275 "ImgEdit: A Unified Image Editing Dataset and Benchmark — arXiv"
[35]: https://arxiv.org/abs/2509.13399 "EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing — arXiv"
[36]: https://arxiv.org/abs/2510.26583 "Emu3.5: Native Multimodal Models are World Learners — arXiv"
