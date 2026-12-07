# AI Daily

## 2026-12-07｜Probabilistic Transformers（ProbFormer）：不改任何權重，讓凍結的 Transformer 自己回報「哪一個 token 不確定」

> **今日一句話**：ProbFormer 把每個 token 從一個向量升格成一個高斯——中心就是原本的確定性特徵，變異數則沿著注意力、正規化與殘差逐層傳遞——於是同一條去噪軌跡上多出一張「不穩定度地圖」。用這張地圖遮罩修正，SD3 在 OAO-AttackBench 的 VQAScore 由 0.650 升到 0.665、TIFA 由 0.604 升到 0.629；用它在第 29 層對 token 抽樣，FLUX 在 GenEval 的 Vendi 由 2.817 升到 3.871、DINO 距離由 0.577 升到 0.702，而骨幹一個參數都沒動。[1] [2]

## 論文基本資料

- **題名**：*Probabilistic Transformers for Generative Models*（ProbFormer）。[1]
- **作者／單位**：Hyunsoo Lee、Jihwan Kim、Sanghyeok Chu、Jin Young Choi、Sungsu Hur、Bohyung Han；首爾大學計算機視覺實驗室（Computer Vision Laboratory, Seoul National University），通訊作者應為 Bohyung Han（bhhan@snu.ac.kr）。[1] [3]
- **正式 venue／審查狀態**：arXiv 預印本 v1，2026-12-03 提交，主分類 cs.CV。arXiv 條目沒有 journal reference，Comments 欄只放了專案網址；截至 2026-12-07，它是**尚未經同儕審查的預印本**，不能稱為任何會議的錄取論文。[1]
- **程式與專案**：專案頁已上線（Paper、arXiv、Code 三個入口都在）；GitHub 倉庫 `Hleephilip/ProbFormer_public` 的標題寫著 "Official implementation"，但查核當下頁面只有 README 骨架，看不到推論腳本或權重連結，因此論文中的數字目前無法獨立復算。[3] [4]
- **資助**：韓國 IITP 計畫 RS-2025-25442338、首爾大學 AI star Fellowship、HERMES-Net（RS-2026-25526850）。[2]

## 為何選它

12-03 到 12-04 這兩批 arXiv 裡，與你偏好軸直接重疊的候選有五篇，但每一篇都各缺一角。Scaling Laws for End-to-End LeVJEPA Pretraining（2612.06223）是**第一份系統性的 JEPA 規模定律**，掃了 5.5M 到 1.01B 參數、約 17 萬小時影片，結論是 JEPA 在測試損失上與圖像辨識、影片理解、機器人操作三類下游高度相關，而且新增算力應多分給模型而非資料；但庫裡已有 LeJEPA（2026-05）與 LeVJEPA（2026-08）的架構解析，這篇是同一模型的經驗定律，能提供的機制資訊相對少。[16] Padding Picks a Corner（2612.05489）挖出分層 ViT 的「角落注意力匯」——左上角高範數 token 由非對稱 padding 的卷積反應養成，再用學到的 query 偏置選為匯——並給兩個免訓練干預（DPR、IVR），概念上很漂亮，可是庫裡 DeepSink（2026-12-04）與 Attention Sinks（2026-10）已把 VAR／DiT 的匯講得很細。[17] JudgeJEPA（2612.04116）用多模態大模型當裁判、把語意判斷轉成群組相對偏好回灌 JEPA 潛在空間，屬於「外部裁判改寫監督」的路線。[18] Perception-VAR（2612.06785）是候選中唯一有正式 venue 的（IROS 2026），把 VAR 的 next-scale 生成搬到深度、法線與 canny 感知，並用線上多尺度 DPO 對不確定的區域加監督。[19] CanvasDrift（2612.06508）在凍結骨幹內用跨尺度自驗證做 4 步 4K 生成，與 12-02 的 NVA 同屬免訓練高解析度。[20]

ProbFormer 的差別在於它交出來的是一個**與任務無關的中間量**：token 的變異數。這個量既能做遮罩（精修），也能做取樣（多樣化），既不需要重訓、不需要外部裁判，也不需要第二個模型；而且它是候選裡唯一把「怎麼在 Transformer 的每個運算元上傳遞變異數」逐條寫出來的論文，讀者可以自己拿一張紙驗算每一行。它同時命中你的兩個關鍵字：**training-free**（不更新任何參數）與 **attention modulation**（不確定性正是透過 softmax 的 Jacobian 傳播，反過來也能量出注意力有多不穩）。

庫內沒有重複。既有的變異數主題是 VMG（用後驗變異數缺口反解引導尺度）、CEqM（能量梯度場的對稱性）、LEF-JEPA（用能量場當表徵目標）、NVA（改寫注意力的測度）；ProbFormer 動的是**表徵的不確定性本身**，並把它當成沿網路傳遞的輔助狀態。截至今日，庫內 245 篇報告中沒有 ProbFormer，也沒有「Transformer 內變異數傳播」的專文。[2]

## 背景／相關研究

不確定性估計這條線有三個傳統。第一個是貝氏近似：BayesDiff 把擴散的反向過程讀成貝氏後驗，用粒子近似出像素級不確定性，代價是需要多次取樣與後驗維護。[5] 第二個是把生成不確定性拆開：Jazbec 等人區分「資料本身多峰」與「模型不確定」，並用 pixel-wise 估計；這條線的估計通常要求額外的前向或多次重採樣。[6] 第三個是無取樣的變異數傳播：Postels 等人在 ICCV 2019 用 delta method 把變異數沿 CNN 的卷積、批歸一化與非線性逐層傳遞，這是 ProbFormer 最直接的祖先，差別在於當年做的是判別式 CNN 的 epistemic uncertainty，而這裡做的是凍結生成 Transformer 的推論期輔助訊號。[7] 另外，Franke 等人 2022 年的 probabilistic transformer 也用高斯輸出，但那是**重訓**的輸出頭，不是外掛在凍結骨幹上的狀態。[2]

免訓練精修這條線比較年輕。P&P 用相鄰步乾淨預測的差做擾動重採樣，把「兩次預測不一致」當成修正訊號；FlowMo 用 patch 級的運動變異數提升影片連貫；CFG-Zero* 改寫 flow matching 的引導起點；IR-Guidance 把文字編碼器的中間表徵塞進條件，專門處理「概念聯想偏誤」。[8] [9] [10] 這四者的共同點是都直接讀模型的輸出，而不是讀模型的中間狀態。多樣化那條線則是 Particle Guidance 的粒子排斥、SPELL 的稀疏排斥、CNO 的對比噪聲優化、DAVE 對特徵全域平均分量的衰減、Group Inference 把組選擇寫成二次整數規劃，以及 Bhat 等人用特徵自引導抑制流模型的模式坍縮。[11] [12] [13] [14] [15]

ProbFormer 的位置要從這個縫隙看。上述方法都直接改寫**軌跡**——加排斥力、換條件、換起點、改引導尺度；ProbFormer 先量一個**中介量**，再由這個量決定「改哪裡」或「在哪一層放手」。差別在可解釋性與粒度：它宣稱能指出「哪一個 token 不穩」，而不是只說「整個樣本要多樣」。代價是多了一組超參數（候選數 $K$、邊界層比例 $\beta$、遮罩比例 $\rho$、注入層 $d$、強度 $\alpha$），而且每個任務都要各自調。

## 核心貢獻

第一，論文把「token 有變異數」這件事寫成一個**不改變輸出的輔助狀態**。高斯 token 的中心永遠等於原本的確定性特徵，變異數只在旁邊走；因此把機率層拿掉之後，模型輸出逐位元不變。這個設計讓它可以外掛在任何預訓練 Transformer 上，也讓「不確定性有沒有用」變成一個可以單獨檢驗的問題，而不是跟模型品質糾纏在一起。[2]

第二，論文給出逐運算元的傳播規則：線性層、逐元素非線性、gated 乘法、LayerNorm、RMSNorm、注意力、殘差、CFG，全部用一階 delta method 加對角共變異數封閉近似，並在 CFG 這一步額外保留兩分支之間的純量共變異數。這份清單本身就是貢獻，因為它把「在 Transformer 裡怎麼傳播不確定性」從一句口號變成可實作的規格。[2]

第三，論文提供兩種用法。精修是在前 10% 的去噪步裡，用不確定性挑出最不穩的 token 做成遮罩，把重新加噪後得到的乾淨估計拉回原軌跡；多樣化是在第 $d$ 層直接對每個 token 的高斯抽樣，抽完就回到一般的確定性前向。前者有 Proposition 1 把「遮罩修正」解釋成固定噪聲水準 KL 散度的下降方向，後者則幾乎不用理論，靠實驗說話。[2]

第四，實驗橫跨三個骨幹（SD3 Medium、Wan2.2-T2V-A14B、FLUX.1-dev）、四種任務（圖像精修、影片精修、圖像多樣化、不確定性地圖分析），並做了三組消融。對一個只動推論期的方法，這種覆蓋面在免訓練文獻裡算紮實。[2]

## 技術方法

### 把 token 升格成高斯

給定第 $i$ 個 token 的確定性特徵 $\mathbf h_i\in\mathbb R^D$，ProbFormer 定義

$$
\tilde{\mathbf h}_i \sim \mathcal N\!\left(\mathbf h_i,\ \operatorname{Diag}(\mathbf u_i)\right),
\qquad \mathbf u_i\in\mathbb R_{\ge 0}^{D},
$$

也就是只保留對角變異數、假設通道之間條件獨立。這個 $\mathbf u_i$ 就是論文所稱的 token 級不確定性；它不參與前向計算，只在旁邊被更新。論文的關鍵承諾是：把 $\tilde{\mathbf h}$ 的分布拿掉、只取中心，輸出與原模型完全相同。[2]

![Fig. 2：ProbFormer 的整體流程。藍線是原本的確定性前向，紅線用 $K$ 個擾動候選在第 $b$ 層初始化變異數，橘線把變異數沿區塊往後傳；三條線互不干擾。](../../../../asset/2026-12-07-ProbFormer/probformer_fig2_pipeline.png)

### 一階傳播：delta method 的三條規則

對任意可微的區塊映射 $f$，把輸入特徵寫成 $\mathbf h^{\text{in}}+\boldsymbol\delta$，一階泰勒展開給出

$$
\mathbf h_i^{\text{out}} = f_i(\mathbf h^{\text{in}}) + \sum_{j=1}^{N}\mathbf J_{ij}\boldsymbol\delta_j + O\!\left(\sum_j\|\boldsymbol\delta_j\|_2^2\right),
\qquad \mathbf J_{ij}=\frac{\partial f_i}{\partial \mathbf h_j^{\text{in}}} .
$$

丟掉高階項、再對 token 之間做對角封閉（假設 $\boldsymbol\delta_j$ 彼此獨立），就得到論文的核心遞推

$$
\mathbf u_i^{\text{out}} \approx \sum_{j=1}^{N}\mathbf J_{ij}^{\odot 2}\,\mathbf u_j^{\text{in}},
$$

其中 $\odot 2$ 是逐元素平方。這個式子的意思很單純：**變異數只被 Jacobian 的平方縮放**，正負號完全不影響，所以不確定性只能被放大或壓縮，不會被「抵銷」。三條基本規則都由它特化而來：線性層 $\mathbf h^{\text{out}}=\mathbf W\mathbf h^{\text{in}}+\mathbf b$ 給 $\mathbf u^{\text{out}}=\mathbf W^{\odot 2}\mathbf u^{\text{in}}$；逐元素非線性給 $\mathbf u^{\text{out}}\approx \phi'(\mathbf h^{\text{in}})^{\odot 2}\odot\mathbf u^{\text{in}}$；gated 乘法 $\phi(\mathbf a)\odot\mathbf b$ 因為兩路共用同一個 token，必須多帶一個共變異數項

$$
\mathbf u_i^{\text{out}} \approx \mathbf A_i^{\odot 2}\odot\mathbf u_i^{a,\text{in}}+\mathbf B_i^{\odot 2}\odot\mathbf u_i^{b,\text{in}}+2\mathbf A_i\odot\mathbf B_i\odot\mathbf c_i ,
$$

其中 $\mathbf A_i=\phi'(\mathbf a_i)\odot\mathbf b_i$、$\mathbf B_i=\phi(\mathbf a_i)$。這一項在 SwiGLU 這類門控 MLP 上不是裝飾：門與值是同一條殘差流分出來的，兩者的波動本來就相關，忽略它會系統性低估。[2]

### 注意力：不確定性從 logit 流到 value

注意力是最值得看的一段，因為它是唯一「跨 token 混合」的運算元。對單一 head，令 $\mathbf h_i^{Q},\mathbf h_j^{K},\mathbf h_j^{V}\in\mathbb R^{d_h}$，先由線性規則得到 $\mathbf u_i^{Q},\mathbf u_j^{K},\mathbf u_j^{V}$，再算

$$
s_{ij}=\frac{(\mathbf h_i^{Q})^{\top}\mathbf h_j^{K}}{\sqrt{d_h}},\qquad
a_{ij}=\frac{\exp(s_{ij})}{\sum_{m}\exp(s_{im})}.
$$

在忽略 query–key 共變異數的前提下，logit 的變異數是

$$
u^{S}_{ij}\approx\frac{1}{d_h}\sum_{r=1}^{d_h}\left[(h^{K}_{j,r})^{2}u^{Q}_{i,r}+(h^{Q}_{i,r})^{2}u^{K}_{j,r}\right],
$$

也就是「key 的平方乘上 query 的變異數，加上 query 的平方乘上 key 的變異數」，再除以 $\sqrt{d_h}$ 的平方。接著用 softmax 的 Jacobian $\partial a_{ij}/\partial s_{im}=a_{ij}(\mathbb 1\{j=m\}-a_{im})$，並對 logit 做對角封閉，得到注意力權重的變異數

$$
u^{A}_{ij}\approx\sum_{m}\left[a_{ij}\left(\mathbb 1\{j=m\}-a_{im}\right)\right]^{2}u^{S}_{im}
= a_{ij}^{2}\left[(1-a_{ij})^{2}u^{S}_{ij}+\sum_{m\ne j}a_{im}^{2}u^{S}_{im}\right].
$$

最後一步是我自己把平方展開後的寫法，但它是原式（論文 Eq. 31）的直接化簡。這個形式說了一件很具體的事：**當某個鍵幾乎獨占注意力（$a_{ij}\to 1$）時，$u^{A}_{ij}\to 0$**。注意力匯（attention sink）在數學上必然被判定為「極度確定」，因為它對應的是一個接近 one-hot 的 softmax；不確定性只會出現在「好幾個鍵在競爭」的地方。這也解釋了為什麼 Fig. 3 的不確定性地圖貼著文字筆畫，而不是整塊招牌或背景。

輸出端再把兩個來源相加：

$$
\mathbf u^{\text{out}}_{i,r}\approx\sum_{j}\left[a_{ij}^{2}\,u^{V}_{j,r}+u^{A}_{ij}\,(h^{V}_{j,r})^{2}\right].
$$

第一項是「value 自己的變異數被注意力平均」，第二項是「權重不穩，乘上 value 的量級」。第二項讓不確定性隨注意力分布的形狀改變，而不只是隨輸入噪聲的大小改變——這是 ProbFormer 與「直接對輸入加噪、量輸出變異」這類做法的分界。

### 正規化與殘差：被丟掉的協方差

LayerNorm 是唯一會把通道**耦合**起來的運算元，因此論文對它微分整個算子，而不是逐通道處理。令 $\xi_{i,r}=(h_{i,r}^{\text{in}}-m_i)/s_i^{\text{LN}}$、輸出為 $\gamma_r\xi_{i,r}+\beta_r$，Jacobian 是

$$
J^{\text{LN}}_{i;rc}=\frac{\gamma_r}{s_i^{\text{LN}}}\left[\mathbb 1\{r=c\}-\frac{1}{D}-\frac{\xi_{i,r}\xi_{i,c}}{D}\right],
$$

對角封閉後 $\mathbf u^{\text{out}}_{i,r}\approx\sum_c (J^{\text{LN}}_{i;rc})^{2}u^{\text{in}}_{i,c}$。RMSNorm 少了置中，因此 Jacobian 換成

$$
J^{\text{RMS}}_{i;rc}=\frac{\gamma_r}{s_i^{\text{RMS}}}\left[\mathbb 1\{r=c\}-\frac{h^{\text{in}}_{i,r}h^{\text{in}}_{i,c}}{D\,(s_i^{\text{RMS}})^{2}}\right],
$$

其中 $s_i^{\text{RMS}}=\left(\frac{1}{D}\sum_c (h^{\text{in}}_{i,c})^{2}\right)^{1/2}$。這兩個式子有同一個結構：對角項保留、減掉一個秩一的「共同模式」，也就是說正規化會把「所有通道一起動」的那個方向當成可壓縮的變異。殘差則是

$$
\mathbf u^{\text{out}}_i\approx\mathbf u^{\text{in}}_i+\mathbf u^{R}_i ,
$$

其中 $\mathbf u^R_i$ 是殘差分支自己的傳播結果，兩支之間的共變異數被省略。這條式子有一個容易被忽略的推論：**殘差這一步只會把變異數相加，不會相減**（收縮只可能來自正規化與 $|\phi'|<1$ 的非線性），所以 $\mathbf u$ 的絕對值沒有意義，只有同一層內部 token 之間的相對大小有意義。論文在畫不確定性地圖時，對每張圖先獨立歸一化到 $[0,1]$ 再用 $\log(1+10s)/\log 11$ 顯示，等於承認了這一點。[2]

### CFG：唯一保留共變異數的地方

Classifier-free guidance 的輸出是 $\mathbf h^{\text{cfg}}=g\mathbf h^{c}+(1-g)\mathbf h^{u}$，兩支吃的是同一批候選，因此高度相關。論文在這裡不省略共變異數，而是保留每通道一個純量

$$
\mathbf u^{\text{cfg}}_i=g^{2}\mathbf u^{c}_i+(1-g)^{2}\mathbf u^{u}_i+2g(1-g)\mathbf c'_i ,
$$

其中 $\mathbf c'_i$ 是兩支在初始化邊界層的樣本共變異數，之後用 $\mathbf c'\approx\sum_j(\mathbf J^{c}_{ij}\odot\mathbf J^{u}_{ij})\mathbf c_j$ 往後傳。這個選擇有實質後果：$(1-g)^2$ 永遠非負，但交叉項 $2g(1-g)\mathbf c'_i$ 在 $g>1$ 時是負的——條件與無條件分支同向的波動會被引導抵銷——若不保留這一項，變異數會被高估。

### 初始化：用 $K$ 個候選當後驗樣本

變異數從哪裡來？論文的做法是：先用當前噪聲水準的乾淨估計 $\hat{\mathbf x}_0=\mathbf x_\sigma-\sigma \mathbf v_\theta(\mathbf x_\sigma,\sigma,y)$，再用**同一組**獨立噪聲重建 $K$ 個候選

$$
\mathbf x^{(k)}_\sigma=(1-\sigma)\hat{\mathbf x}_0+\sigma\boldsymbol\epsilon^{(k)},\qquad \boldsymbol\epsilon^{(k)}\sim\mathcal N(\mathbf 0,\mathbf I),
$$

把每個候選送進前 $b$ 個區塊，得到 $\{\mathbf h^{(k)}_{\sigma,i}\}_{k=1}^{K}$，再取逐通道樣本變異數

$$
\mathbf u^{\text{in}}_{\sigma,i}=\frac{1}{K-1}\sum_{k=1}^{K}\left(\mathbf h^{(k)}_{\sigma,i}-\frac{1}{K}\sum_{j=1}^{K}\mathbf h^{(j)}_{\sigma,i}\right)^{\odot 2}.
$$

這一步是整篇論文最「經驗」的地方，也是它與貝氏方法的分水嶺：候選不是從後驗抽樣，而是從**同一個**乾淨估計重新加噪；因此量到的其實是「模型在局部噪聲擾動下的敏感度」，比較接近 aleatoric／局部 Lipschitz 常數，而不是 epistemic 後驗。$K=4$ 在所有實驗裡固定，等於只有 3 個自由度的變異數估計，相對標準誤約 $\sqrt{2/(K-1)}\approx 82\%$；單一 token 的 $\mathbf u$ 因此相當吵，只有排名（而不是數值）可信。[2]

### 精修：遮罩加上一步「分數蒸餾」

有了 $\mathbf u^{\text{prop}}_{\sigma,i}$，先用逐通道標準差的平均當分數

$$
o_{\sigma,i}=\frac{1}{D}\sum_{r=1}^{D}\sqrt{u^{\text{prop}}_{\sigma,i,r}},
$$

取前 $k=\lceil \rho N\rceil$ 個 token 當遮罩，再 unpatchify 成 latent 解析度的 $\mathbf M_\sigma$。修正的寫法是

$$
\mathbf x'_\sigma=\mathbf x_\sigma+(1-\sigma)\,\mathbf M_\sigma\odot\left(\hat{\mathbf x}^{\text{ref}}_0-\hat{\mathbf x}_0\right),
$$

其中 $\hat{\mathbf x}^{\text{ref}}_0$ 是把 $\mathbf x_\sigma$ **重新**加噪成 $\tilde{\mathbf x}_\sigma$（用一組與候選無關的新噪聲）後再跑一次模型得到的乾淨估計。整段只在前 10% 的去噪步發生。

附錄 B 給了一個解釋。把 flow matching 的速度場換成噪聲預測 $\hat{\boldsymbol\epsilon}_\theta(\mathbf x_\sigma,\sigma,y)=\mathbf x_\sigma+(1-\sigma)\mathbf v_\theta$，則

$$
\hat{\mathbf x}^{\text{ref}}_0-\hat{\mathbf x}_0=-\frac{\sigma}{1-\sigma}\left(\hat{\boldsymbol\epsilon}_\theta(\tilde{\mathbf x}_\sigma,\sigma,y)-\boldsymbol\epsilon\right),
\qquad
\mathbf x'_\sigma=\mathbf x_\sigma-\sigma\,\mathbf M_\sigma\odot\left(\hat{\boldsymbol\epsilon}_\theta(\tilde{\mathbf x}_\sigma)-\boldsymbol\epsilon\right),
$$

也就是把「兩次噪聲預測的差」當成修正量——這正是分數蒸餾取樣（SDS）的形式。若假設模型的噪聲預測等於真實分數的縮放（$\hat{\boldsymbol\epsilon}_\theta=-\sigma\nabla_{\mathbf z}\log p_\sigma$），並定義固定噪聲水準的 KL 散度 $D_\sigma(\hat{\mathbf x}_0)=\mathrm{KL}\left(\mathcal N((1-\sigma)\hat{\mathbf x}_0,\sigma^2\mathbf I)\,\|\,\int \mathcal N(\mathbf z;(1-\sigma)\mathbf x_0,\sigma^2\mathbf I)p_0(\mathbf x_0|y)d\mathbf x_0\right)$，就能推出

$$
\mathbb E[\mathbf M_\sigma\odot\Delta_\sigma\mid\mathcal I]=-\frac{\sigma^{2}}{(1-\sigma)^{2}}\,\mathbf M_\sigma\odot\nabla D_\sigma(\hat{\mathbf x}_0).
$$

換句話說，遮罩修正的期望方向是 KL 散度的負梯度，而遮罩只是把這個梯度限制在「模型自認不穩」的區域。這個命題只在「理想分數」假設下成立，論文也把它寫成 supporting analysis，而不是核心定理。

### 多樣化：在第 $d$ 層對 token 抽樣

多樣化的做法幾乎不需要理論。從邊界層 $b$ 開始把 $\mathbf u$ 往後傳到第 $d$ 層，然後直接對每個 token 抽樣

$$
\tilde{\mathbf h}_{\sigma,i}\sim\mathcal N\!\left(\mathbf h_{\sigma,i},\ \alpha^{2}\operatorname{Diag}(\mathbf u^{\text{prop}}_{\sigma,i})\right),
$$

抽完的 token 取代原特徵，之後回到一般的確定性前向。FLUX.1-dev 的設定是 $K=4$、$b=5$、$d=29$、$\alpha=15$，且只在第 2 到第 4 個去噪步做。這裡有一個值得注意的細節：$\alpha=15$ 意味著注入的標準差是傳播值的 15 倍，等於說明傳播出來的 $\mathbf u$ **量級太小**、不能用來做實際擾動，只能當方向。若把 $\alpha$ 想成「溫度」，那這個方法本質上是「用不確定性排序做加權噪聲注入」，而不是「依後驗抽樣」。

![Fig. 1：三種用法的效果預覽。左邊是圖像精修（六隻狗、八角形的木星），中間是同一個提示的多樣化，右邊是影片精修（雪崩）。](../../../../asset/2026-12-07-ProbFormer/probformer_fig1_teaser.png)

## 實驗結果

### 不確定性對得上錯誤嗎

論文用 SD3 Medium 生成含文字的招牌，把模型輸出與提示逐字比對，再用紅框標出錯字，最後並排三張不確定性地圖：BayesDiff、Jazbec 等人、ProbFormer。結論是 ProbFormer 的高亮區域貼著錯字的筆畫，而兩個基線傾向把整塊文字區連同招牌邊框一起點亮。這是一個**定性**證據，Fig. 3 的三個例子方向一致，但論文沒有給出「不確定性 vs. 實際錯誤遮罩」的 AUROC 或 IoU，也沒有報三者的校準（例如期望校準誤差）。[2]

![Fig. 3：SD3 的文字錯誤與三種不確定性地圖。紅框是錯字位置；ProbFormer 的高亮貼著筆畫，基線則整塊亮。](../../../../asset/2026-12-07-ProbFormer/probformer_fig3_uncertainty_artifacts.png)

### 圖像精修

在 OAO-AttackBench 上（1024²、SD3 Medium、$\beta=0.25$、$\rho=0.4$），ProbFormer 的 VQAScore 是 0.665，基線 SD3 是 0.650、IR-Guidance 0.654、BayesDiff 0.651、Jazbec 等人 0.660；圖結構命中率 VE HR 0.780 對 0.753、V-C HR 0.721 對 0.703、VE-C HR 0.664 對 0.639，TIFA 0.629 對 0.604。五項全勝，但對最強的 Jazbec 基線只多 0.005 到 0.006。[2]

WHOOPS! 上的結果比較複雜（$\beta=0.1$、$\rho=0.2$）：CHAIR-I 由 0.195 降到 0.165、CHAIR-S 由 0.222 降到 0.181、物件召回由 0.846 升到 0.869，但 **VQAScore 是 0.793，低於基線 SD3 的 0.799 與 IR-Guidance 的 0.798**。摘要說「consistently outperforms」，在這一格並不成立；比較準確的說法是「幻覺下降、召回上升，但整體語意對齊略退」。這也提示遮罩修正的作用比較像「壓制多餘物件」，而不是「補上缺失屬性」。[2]

![Fig. 4：圖像精修的四個例子。第一列要求「兩塊相同的木塊各撐住木板一端」，第二列要求「一男兩女三狗」，第三列是「黏土做的馬丘比丘」，第四列是「晴天打雷」。](../../../../asset/2026-12-07-ProbFormer/probformer_fig4_image_refinement.jpg)

### 影片精修

Wan2.2-T2V-A14B、Dynamic-bench、40 步、81 幀、832×480（$\beta=0.25$、$\rho=0.2$）：VQAScore 0.744（基線 0.725、P&P 0.734）、ViCLIP 26.033（FlowMo 26.002）、物理常識 PC 3.633（基線 3.592、P&P 3.583）、MJ-Video 0.755（P&P 0.754）。四項都是第一，但 ViCLIP 與 MJ-Video 對最強基線的差距只有 0.03 與 0.001，落在什麼噪音範圍內無法判斷，因為全篇沒有 seed 與標準差；FlowMo 的 MJ-Video 反而掉到 0.720、低於基線，顯示這組指標對「改了影片的什麼」很敏感。[2]

### 圖像多樣化

這是最有說服力的一組。FLUX.1-dev、GenEval 提示、每個提示 8 張 512²：DINO 距離 0.702（基線 0.577、Bhat 等人 0.683、Group Inference 0.693）、Vendi 3.871（基線 2.817、Bhat 3.591）、美學 5.671（DAVE 5.658）、MUSIQ 75.811（DAVE 75.268）。四項同時第一，而且 DINO 與 Vendi 的增幅明顯大於品質指標的變動——這正是多樣化方法該有的形狀：多樣性大幅上升、品質幾乎不掉。[2]

![Fig. 6：同一個提示「a photo of a refrigerator」的六種方法對照。最下面一列（ProbFormer）在冰箱門開闔、內容物、場景配置上變化最大，細節仍完整。](../../../../asset/2026-12-07-ProbFormer/probformer_fig6_diversification.jpg)

### 消融

在 OAO-AttackBench 上，作者拆了三個變體：把初始化的變異數換成常數（Constant Init.）、只保留初始化不做傳播（Boundary）、不做解析傳播而是在候選的**輸出**上直接量變異數（Empirical Output）。VQAScore 依序是 0.659、0.662、0.657，完整版 0.665；V-C HR 是 0.713、0.696、0.699，完整版 0.721。差距都在 0.003 到 0.025 之間，沒有標準差，因此只能說「傳播有正向貢獻」，不能說哪一個環節貢獻多少。Boundary 在 V-C HR 上反而低於 Constant，這對「初始化比傳播更重要」的敘事是個反例。[2]

### 值得保留的幾點

第一，**成本沒有交代**。初始化需要 $K=4$ 個候選各跑前 $b$ 個區塊（$K\beta=4\times0.25$，約等於一整個完整前向的算力），精修每一步還要多一次完整前向，而精修發生在前 10% 的步數。這些在論文中沒有任何延遲或 FLOP 數字，對一個宣稱「免訓練、可即插即用」的方法，這是採用前必須自己量的部分。

第二，**超參數是逐任務手調的**。圖像精修 $\beta=0.25/\rho=0.4$（OAO）與 $\beta=0.1/\rho=0.2$（WHOOPS），影片 $\beta=0.25/\rho=0.2$，多樣化 $b=5/d=29/\alpha=15$。四個任務四組設定，沒有掃描曲線，也沒有「怎麼選」的準則。這使得「免訓練」在實務上仍需要一小時的人工調參。

第三，**「不確定性」沒有被校準**。$\mathbf u$ 是 delta method 的線性化變異數，殘差區塊讓它單調累加，正規化又把它壓縮，所以它的絕對值沒有機率意義；論文用排名（top-$\rho$）與逐圖歸一化繞過這件事，這是聰明的工程選擇，但也意味著不能把它當成信心分數輸出給下游。

第四，**對角封閉是主要近似來源**。注意力忽略 query–key 共變異數，LayerNorm 忽略跨通道共變異數，殘差忽略跳接與分支的共變異數；論文只在 CFG 保留了共變異數。對一個以「傳播」為賣點的方法，這些省略沒有被量化（例如與蒙特卡羅真值的 KL 或相關係數），是最大的理論缺口。

第五，**基線的公平性有限**。IR-Guidance、P&P、FlowMo 都沿用公開實作，但遮罩比例 $\rho$ 只對 ProbFormer 調過；論文也沒有「同 $\rho$ 的隨機遮罩」這個最基本的控制組，因此無法排除「任何遮罩都會有效」的可能。消融裡的 Empirical Output 是唯一接近這個角色的變體，但它仍然依賴不確定性。

第六，**方法只在 DiT 上驗證**。三個骨幹都是 Transformer 型擴散／流模型，沒有 VAR、沒有像素空間模型、沒有離散代碼模型。對想看「這個量能不能搬到其他生成範式」的讀者，這是明顯的空白。

## 個人評價與可驗證的延伸想法

我的判斷是：ProbFormer 的價值不在於那幾個百分點，而在於它把「不確定性」變成一個**可以在凍結模型裡自由通行的一等公民**。過去要在生成模型裡量不確定性，通常得付出「多次取樣」或「貝氏後驗」的代價；ProbFormer 證明只要願意接受一階線性化，就能用幾個額外前向換到一張可用的地圖，而且這張地圖與實際瑕疵有空間對應。這個想法樸素，但它是可組合的——任何需要「決定把算力放在哪裡」的推論期策略，都可以拿它當訊號。

更重要的是，它把不確定性與注意力綁在一起。由 Eq. (31) 化簡出的 $u^{A}_{ij}=a_{ij}^{2}[(1-a_{ij})^{2}u^{S}_{ij}+\sum_{m\ne j}a_{im}^{2}u^{S}_{im}]$ 告訴我們：不確定性本質上是「注意力還在做選擇」的量度，一旦某個鍵獨占，不確定性就歸零。這對你的 attention modulation 路線是一個可用的診斷量：任何改變 softmax 溫度的操作（NVA 的 $m_j$、AlignVid 的 $\gamma$、SWG 的頻譜弱化），都會沿著這條式子改變不確定性的分布，而不只是改變輸出的尖銳度。

以下是六條我認為可證偽的延伸，沒有一條是作者已驗證的結論：

1. **用能量取代候選，讓 EBT 自己生出不確定性。** 在能量式 Transformer（EBT）裡，後驗在極值附近的 Laplace 近似就是能量 Hessian 的逆，因此 $\mathbf u_i$ 可以由 $-\partial^2 E/\partial \mathbf h_i^2$ 的對角近似取得，或用 Hutchinson 估 $\operatorname{diag}(H)$。這比 ProbFormer 便宜（不需要 $K$ 個候選），而且是**由模型自己的能量景觀**定義的不確定性。可檢驗的預測是：在同一批 SD3 輸出上，能量 Hessian 對角與 ProbFormer 的 $\mathbf u$ 排名相關係數若高於 0.5，就說明兩者量的是同一個東西；此時可以直接用 $\|\nabla_{\mathbf h}E\|$ 當遮罩，把 $K$ 個候選與整條傳播鏈全省掉。若相關係數低，則表示「局部曲率」與「局部敏感度」是兩種不同的不確定性，那本身也是有價值的區分。

2. **把 JEPA predictor 的殘差當不確定性，做語意級的遮罩。** ProbFormer 的地圖貼著筆畫與紋理，這是像素級敏感度的特性；但生成錯誤往往是**物件級**的（數量不對、屬性錯綁）。做法是拿凍結的 JEPA（例如 V-JEPA 2.1）對當前 latent 做 predictor，取每個 patch 的預測殘差當 $\mathbf u$，再套用同一條遮罩修正。可檢驗的預測是：在「一男兩女三狗」這類計數提示上，JEPA 殘差遮罩的修正應比 ProbFormer 更集中於物件區域，VE-C HR 的增益應更大；若兩者在所有提示上打平，就說明不確定性的「粒度」不影響修正效果，像素級訊號已經足夠。

3. **VAR 的逐尺度不確定性。** next-scale 生成的每個尺度都是一張解析度不同的 token 圖，粗尺度（$1\times1$、$2\times2$）決定佈局，細尺度決定紋理。若 ProbFormer 的傳播搬到 VAR，$\mathbf u$ 在粗尺度應該集中在少數「佈局未定」的 token 上。可檢驗的實驗是：只在粗尺度套用遮罩修正（或只對粗尺度做高斯抽樣），比較 FID 與成本的取捨；預測是「粗尺度的 $1\%$ token 就能換到大部分的增益」，這會給出一種比全域重採樣便宜得多的 VAR 精修法。它也能與 DeepSink 的觀察對照——若注意力質量確實集中在最早的尺度，那麼不確定性也應該集中在那裡。

4. **用不確定性當 attention modulation 的閉環控制器。** 目前的溫度調整（NVA、AlignVid、SEGA）都是固定超參數；若把「每一層、每個 head 的平均 $u^{A}$」當成回饋訊號，就能在去噪過程中動態調整溫度：當 $u^A$ 太高（注意力在搖擺）就降溫，太低（過早鎖定）就升溫。可檢驗的預測是：閉環版本在「多物件組合」提示上的 VQAScore 應優於任何固定溫度，而且在不同的骨幹上可以用同一組控制器參數，不需要逐模型掃描。

5. **把 $\rho$ 從手調改成由分布自己決定。** 目前的 $\rho$ 是逐任務掃出來的；既然 $\mathbf u$ 的絕對值無意義、只有排名有意義，一個自然的免調參做法是取「$\mathbf u$ 地圖的熵對應的有效 token 數」或「超過全圖中位數 $m$ 倍的 token 比例」來決定 $\rho$。可檢驗的實驗是在四個任務上固定同一條規則，看效能是否維持在掃描最佳值的 95% 內；若是，則「免訓練」才真正變成「免調參」。

6. **嚴格的控制組與計算對照。** 這是對論文本身最重要的補充實驗：同一個 $\rho$ 的隨機遮罩、以確定性特徵範數排序的遮罩、以相鄰步 $\hat{\mathbf x}_0$ 差（P&P 的訊號）排序的遮罩，以及一個「多用一次前向但不做修正」的計算對照。若這四組中有任何一組達到 ProbFormer 的效果，就表示增益來自「遮罩」或「多算一次」，而不是來自不確定性傳播。這個實驗很便宜，而且會決定這條線值不值得繼續投入。

對這個論文庫的意義是：ProbFormer 補上了「training-free」這條線裡最缺的一塊——**訊號**。NVA 改的是注意力的度量、SWG 改的是頻譜支撐、VMG 改的是引導尺度，三者都需要先知道「哪裡該改」；ProbFormer 給的正是這個「哪裡」。它與 VMG 的關係特別值得注意：VMG 用後驗變異數缺口解出全域的引導尺度 $w$，ProbFormer 則給出逐 token 的變異數地圖——一個是全域的純量，一個是空間的場，兩者其實是同一個統計量的兩種粒度。若把 VMG 的 $w^\star$ 乘上 ProbFormer 的 $\mathbf M_\sigma$，就得到一個「空間化的引導尺度」，這是我認為最值得先試的一步。

## References

[1]: https://arxiv.org/abs/2612.05810 "Probabilistic Transformers for Generative Models — arXiv"
[2]: https://arxiv.org/html/2612.05810v1 "Probabilistic Transformers for Generative Models full paper, version 1 — arXiv HTML"
[3]: https://hleephilip.github.io/ProbFormer/ "ProbFormer official project page"
[4]: https://github.com/Hleephilip/ProbFormer_public "ProbFormer official implementation — GitHub"
[5]: https://arxiv.org/abs/2310.11142 "BayesDiff: Estimating Pixel-wise Uncertainty in Diffusion via Bayesian Inference — arXiv"
[6]: https://arxiv.org/abs/2502.20946 "Generative Uncertainty in Diffusion Models — arXiv"
[7]: https://arxiv.org/abs/1908.00598 "Sampling-free Epistemic Uncertainty Estimation Using Approximated Variance Propagation — arXiv"
[8]: https://arxiv.org/abs/2601.18577 "Self-Refining Video Sampling — arXiv"
[9]: https://arxiv.org/abs/2503.18886 "CFG-Zero*: Improved Classifier-Free Guidance for Flow Matching Models — arXiv"
[10]: https://arxiv.org/abs/2606.30262 "Intermediate Text Representation Guided Text-to-Image Generation for Enhancing One-and-Only Alignment — arXiv"
[11]: https://arxiv.org/abs/2508.15773 "Scaling Group Inference for Diverse and High-Quality Generation — arXiv"
[12]: https://arxiv.org/abs/2606.06813 "Breaking the Lock-in: Diversifying Text-to-Image Generation via Representation Modulation — arXiv"
[13]: https://arxiv.org/abs/2510.03813 "Diverse Text-to-Image Generation via Contrastive Noise Optimization — arXiv"
[14]: https://arxiv.org/abs/2410.06025 "Shielded Diffusion: Generating Novel and Diverse Images using Sparse Repellency — arXiv"
[15]: https://arxiv.org/abs/2606.27371 "Don't Settle at the Mode! Mitigating Diversity Collapse in Pretrained Flow Models via Feature Self-Guidance — arXiv"
[16]: https://arxiv.org/abs/2612.06223 "Scaling Laws for End-to-End LeVJEPA Pretraining — arXiv"
[17]: https://arxiv.org/abs/2612.05489 "Padding Picks a Corner: Understanding and Mitigating the Corner Sink in Hierarchical Vision Transformers — arXiv"
[18]: https://arxiv.org/abs/2612.04116 "JudgeJEPA: Outcome-Aware Latent World Modeling via Group-Relative Feedback — arXiv"
[19]: https://arxiv.org/abs/2612.06785 "Visual Autoregressive Modeling Through Online Multi-Scale Preference Optimization for Low-Level Image Perception — arXiv"
[20]: https://arxiv.org/abs/2612.06508 "CanvasDrift: Ultra-High-Resolution Generation with Few-Step Diffusion Models via Cross-Scale Self-Verification — arXiv"
