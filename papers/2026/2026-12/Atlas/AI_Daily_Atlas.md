# AI Daily

## 2026-12-12｜Atlas：把「重建」與「生成」接成一條光譜——一個 14B 的逐幀自迴歸擴散模型，用每 patch 一條射線的 RICE 把相機變成注意力裡的相對變換

> **今日一句話**：World Labs 的 Atlas 不把 3D 重建與世界生成當兩個任務，而是當同一條「輸入約束強度」光譜的兩端：它把世界寫成帶位姿與時間戳的影像集合，用 rectified flow 逐幀生成、用 block-causal 注意力與 KV cache 讓任意順序的 rollout 都成立，並用 RICE（每個 patch 的射線座標系）把相機幾何寫成 $q_iT_i^{-1}$、$k_jT_j^{\top}$ 的相對變換，於是同一個 14B 模型在 2 到 128 張輸入視角上把 LPIPS 從 .437 壓到 .149（Mip-NeRF 360），在 Orbia 生成基準拿 85.8（次佳 80.9），深度 AbsRel 25.5×10⁻³ 勝過 π³X 的 29.1×10⁻³。[1] [2]

![Atlas Figure 1：重建與生成是同一條光譜的兩端。左：64 張輸入的稠密重建；中：單張輸入的稀疏重建；右：純文字生成。藍色是輸入、橘色是輸出。](../../../../asset/2026-12-12-Atlas/atlas_fig1_spectrum.jpg)

## 論文基本資料

- **論文標題**：Atlas: Autoregressive View Synthesis from Reconstruction to Generation
- **作者**：Atlas Team（World Labs）。Project Leads：Keunhong Park、Justin Johnson、Ben Mildenhall；Core Contributors 20 人（Panini Bhamidipati、Jason Bunk、Minhao Chen、Zeyi Chen、Jen-Hao Cheng、Karan Desai、Mohamed El Banani、Raghav Garg、Nikunj Gupta、Winnie Lin、Baqiao Liu、Bailey Miller、Eryn Qian、Katja Schwarz、Gowthami Somepalli、Chris Wendler、Chao-Yuan Wu、Chongjie Ye、Hao Zhang、Bingbing Zhuang）；Contributors 16 人；Interns 5 人；**Scientific Leadership：Li Fei-Fei**。
- **機構**：World Labs（2026 年 12 月已宣布併入 AMD，全股票交易約 82 億美元）。
- **發表形式**：技術報告（technical report），arXiv:2612.12474v1，2026-12-08 提交；無會議／期刊，無 peer review。
- **專案頁**：<https://worldlabs.ai/blog/atlas-paper>；程式碼與權重預計 2027 年初釋出，目前僅能透過 World Labs 的 web app 與 developer API 使用。
- **模型規模**：Atlas-14B（主結果）、Atlas-5B（消融）；FLUX.2 VAE（frozen）、Qwen3-4B-FP8 文字編碼器（取第 35/36 層，2560 維）、單流 DiT、GQA（8 個 KV head）、QK-norm、muP。
- **關鍵詞**：autoregressive diffusion、rectified flow、teacher forcing、camera encoding、novel view synthesis、world model、4D reconstruction。

## 為何選它

本日先掃 arXiv cs.CV 在 12-05 至 12-10 的新投稿（約 300 篇）、Hugging Face Papers trending 的每日榜，再用 repo 既有 249 篇解析做去重，最後依「作者／機構、方法增量、實驗可信度、與你偏好軸（energy-based transformer、JEPA、VAR、training-free、attention modulation、zero-shot）的契合度」排序。

候選與取捨如下。**Code as Pixels**（2612.17346）用語言模型程式在像素空間引導凍結擴散模型，七個 benchmark 中六個開源 SOTA，training-free 的味道最濃，但它本質是「外部 agent + 解碼—重編碼」的系統工程，數學內核較薄，較難長出可證偽的機制問題。**Frame Attention**（2612.16349，Song Han、Han Cai）把影片注意力的「區域質量」與「區域內分佈」拆開，用 per-head 模板重建未路由的 key block，是很好的 attention 效率工作，但與你關心的「調變語意」距離較遠。**RePhase Forcing**（2612.15158）是 training-free 的長影片 RoPE 重相位，與昨天的 RigAttn 同屬「改位置編碼的相對幾何」家族，短時間內主題重疊。**Do Generators Think in Pixels?**（2612.17285）的診斷很漂亮（多數「像素推理」其實是文字捷徑），但它是評測論文，沒有新方法。**Mitigating Feature Suppression in JEPA**（2612.16728）命中 JEPA，但增量偏輔助任務，規模較小。

Atlas 勝出的理由有三個。第一，**作者與資源**：Ben Mildenhall（NeRF）、Keunhong Park（Nerfies）、Justin Johnson（DenseCap、Pix2PixHD 共同作者之一）與 Li Fei-Fei 的組合，加上 14B 從零預訓練的算力，讓它的失敗模式值得細看，而不是又一個 5B LoRA。第二，**概念可遷移**：把重建與生成寫成同一條「輸入約束強度」光譜，這個想法可以直接搬進 energy-based、JEPA 與 VAR 的討論——它等於給「條件熵」一個可量測的座標（covisibility）。第三，**方法有可檢驗的機制**：RICE 的 SE(3) 不變性有定理、缺相機的 null operator 有不可達性證明（$\lVert M-S\rVert_F^2\ge4$）、teacher forcing 與 diffusion forcing 有 FLOP-matched 消融，這些都是可以拿來做延伸實驗的鉤子。

它也不是既有主題的重複：RigAttn 改的是「凍結模型裡同一個 key 該被放到讀者座標系的哪裡」，Atlas 改的是「每個 patch 的射線座標系如何定義相對變換，並讓整個訓練與推論都繞著它長」；前者是推論期補丁，後者是表徵與訓練目標的重新設計。

## 背景／相關研究

新視角合成（NVS）過去大致分四條路線。第一條是**逐場景優化**：3DGS、Mip-Splatting、3DGS-MCMC、DBS、Zip-NeRF 在稠密捕捉下非常準，但輸入稀疏就崩，且每場景都要重優化。第二條是**前饋回歸**：LaCT、tttLRM、LagerNVS、ReSplat、Long-LRM、MVP 一次前向預測 splat 或影像，速度快，但在輸入稀疏處會模糊（Fig. 6 的 PSNR 陷阱：模糊圖可以拿到不低 PSNR，卻完全不像）。第三條是**擴散式生成式 NVS**：CAT3D 用 raymap 條件化的多視角擴散 [3]、SEVA（Stable Virtual Camera）用 diffusion 產生新視角 [4]、GEN3C 先 warp 點雲再生成、GenRec／RoGe／FrameCrafter 則在不同骨架上做條件生成；它們在稀疏輸入很強，但輸入一多就停止進步甚至變差（Fig. 7 的 RoGe、GenRec 在 8–32 張後反轉）。第四條是**影片世界模型**：Genie 3、WorldCrafter、SolarWM、Lyra 等以文字或動作為條件做長影片生成，視覺品質高，但相機控制弱（Table 1 的 camera control 最高僅 43.2）。

相機條件化本身也有兩派。**raymap／Plücker raymap**（CAT3D、CAT3D 後續）把每條射線寫在全球座標，輸出因此依賴任意選定的世界座標系；**相對變換**（GTA、PRoPE、ViewRoPE、CaPE）避免全局座標 [5] [6]，但一個 view 只有一個變換，只支援 pinhole。RayRoPE、MeRoPE、URoPE 試圖把相對位置推廣到不同幾何 [7]，但它們的 key 編碼依賴 query 相機，無法預先 cache，也難以用黑箱 fused attention kernel。

3D 幾何的前饋模型（VGGT-Ω、π³、DA3、MapAnything、InfiniSplat v2）[9] [10]則把「從任意視角集合回推幾何」做成一個大模型；4D 方面，CAT4D、MoSca、Shape of Motion、SpaceTimePilot、AnyView、Holo4D、Vista4D 各自處理動態場景的重建或生成。Atlas 的位置很特別：它不預測顯式幾何，而是把幾何當「另一種視角」來生成；需要顯式 3D 時，再用小資料後訓練出 Atlas-3D。

## 核心貢獻

第一，**把兩個任務寫成一個序列建模問題**。Atlas 的輸入是文字、影像、深度圖與時間戳組成的 block 序列；輸入是前綴，輸出是續寫。不同序列組合就是不同任務：稠密重建是「很多 posed views → 一個新視角」，稀疏重建是「一張圖 → 很多視角」，文字生成是「一句話 → 一串 posed views」，深度估計是「views → depth blocks」。這個設計讓同一個 14B 模型覆蓋 1 到數百張輸入，而不需要為每個任務換 head。

第二，**RICE：把相機幾何變成每個 patch 的相對變換**。它不用全局 raymap，也不用每 view 一個變換，而是給每個 patch 一個以射線為 $z$ 軸的座標系，並在注意力裡對 query 乘 $T_i^{-1}$、對 key 乘 $T_j^{\top}$。分數只依賴 $T_i^{-1}T_j$，因此對整個場景的剛體變換不變（Theorem A1），支援任意中心投影相機（pinhole、桶形／枕形畸變、魚眼），而且每個 token 的變換互相獨立，可以走 FA4 與 KV cache。

第三，**用「缺相機」的 null operator 讓 classifier-free guidance 在幾何上也有定義**。缺相機的 key 乘上 $S=\mathrm{diag}(1,1,1,-1)$；因為 $\det S=-1$，沒有任何真實相機對能產生 $S$，而且每個 group 的距離至少是 2（$\lVert M-S\rVert_F^2\ge4$），所以「沒有相機」在注意力分數上是一個有 margin 的獨立類別，不會和「兩台相機重合」混淆。

第四，**teacher forcing 取代 diffusion forcing，並用階層 rollout 撐出遠超訓練上下文的長度**。訓練時每個輸出 block 保留一份乾淨副本與一份噪聲副本，噪聲副本只看得到前面 block 的乾淨副本，與推論時的 KV cache 行為一致；推論時可以用 bit-reversal、keyframe-first 等非時間順序 rollout，先產生關鍵幀再平行補段，生成數千幀而誤差不累積。

第五，**2D 預訓練 → 3D 後訓練的轉移**。Atlas-3D 把深度當 log-depth 的新模態，一次前向回歸深度並預測 Gaussian splat；消融顯示 T2I 預訓練遠勝從零訓練，T2I+NVS 又勝過 T2I（AbsRel .136 → .0877 → .0630）。

## 技術方法

### 3.1 序列分解與 rectified flow

一個序列是 $b_1,\dots,b_{N+M}$，前 $N$ 個是輸入、後 $M$ 個是輸出，每個 block 是文字、尺度錨點或一張 view（影像／深度圖，可帶相機與時間戳）。Atlas 只假設

$$
p(\mathbf b_{N+1:N+M}\mid \mathbf b_{1:N})=\prod_{i=N+1}^{N+M}p(\mathbf b_i\mid \mathbf b_{1:i-1}),
$$

![Atlas Figure 2：任務由序列組合定義。同一組 block（文字、影像、深度、時間戳）換個排列，就是影像→視角、文字→視角、深度→視角或視角→深度；輸出一次生成一個，且只依賴它前面的 block。](../../../../asset/2026-12-12-Atlas/atlas_fig2_tasks.png)

每個條件分佈用 rectified flow 建模：對乾淨 block $x$ 與高斯噪聲 $\epsilon$，取直線路徑

$$
z_t=(1-t)\,x+t\,\epsilon,\qquad t\in[0,1],
$$

網路以 $x$-prediction 輸出乾淨影像 $\hat x=f_\theta(z_t,t,\mathbf b_{1:i-1})$，速度則由 $\hat v=(z_t-\hat x)/t$ 反推；取樣時從 $z_1$ 積分 $\hat v$ 到 $t=0$。關鍵在於**每個 block 有自己的噪聲等級**：輸入 view 與已完成的輸出都是 $t=0$ 的乾淨 block，所以「輸入」與「輸出」在架構上沒有區別，任何 view 都能當條件、也能當目標。

訓練損失是速度 MSE，但先對每個 view 的 token 取平均、再對噪聲等級正規化：

$$
\mathcal L=\frac{1}{|\mathcal F|}\sum_{i\in\mathcal F}\frac{\lVert x_i-\hat x_i\rVert_F^2}{n_i d_z\,\max(t_i,t_{\min})^2},\qquad t_{\min}=.05,
$$

其中 $\mathcal F$ 是一個 pack 裡所有帶噪聲的 view。除以 $n_i d_z$ 讓每個 view 等權（不論解析度），除以 $\max(t_i,t_{\min})^2$ 則把「$x$-prediction 誤差」換算回速度尺度，避免 $t\to0$ 時損失爆炸。時間步從 logit-normal 抽樣，並讓 shift 隨解析度成長：

$$
t_i=\sigma\!\left(\mu(n_i)+s_i\right),\quad s_i\sim\mathcal N(0,1),\qquad \mu(n)=1.1+2.1\ln\frac{n}{256},
$$

$n$ 是該 view 的 token 數（256×256 時 $\mu=1.10$，512×512 時 1.79，720×1280 時 2.42）。另有 10% 機率直接取 $t_i=1$，因為 logit-normal 幾乎不會採到純噪聲端點，而推論時每個 view 都從 $z_1$ 開始。

### 3.2 為什麼是 teacher forcing，而不是 diffusion forcing

block-causal 注意力讓每個 token 只看得到自己與之前的 block，這使得 KV cache 合法：一個 block 去噪完成後，再以 $t=0$ 跑一次，把它的 key/value 存起來給後面的 block 用。但訓練時若照 diffusion forcing 的做法 [8]「所有輸出都加噪、彼此可見」，就會出現訓練／推論不匹配——推論時噪聲 block 看到的是**乾淨**的歷史，訓練時看到的卻是**帶噪**的歷史。

Atlas 改成 double-sequence teacher forcing：序列是 caption、anchors、乾淨副本 $b_1,\dots,b_{V-1}$、噪聲副本 $\tilde b_1,\dots,\tilde b_V$，共 $2V-1$ 份 view。噪聲副本 $\tilde b_i$ 只看得到輸入、$b_{1:i-1}$ 與自己，既看不到 $b_i$，也看不到其他噪聲副本；乾淨副本 $b_i$ 則看得到輸入與 $b_{1:i}$。這讓訓練圖與推論圖在「誰是乾淨、誰是噪聲」上完全對齊。

![Atlas Figure 3：三種注意力遮罩。(a) 推論：噪聲 block 讀 KV cache 裡的乾淨 block，生成後併入 cache；(b) diffusion forcing：所有目標都加噪、彼此可見；(c) teacher forcing：每個 block 同時有乾淨與噪聲兩份，噪聲只看得到前面的乾淨副本。](../../../../asset/2026-12-12-Atlas/atlas_fig3_masks.png)

代價是 teacher forcing 的一次迭代約等於 diffusion forcing 兩次的 FLOPs（實測 1.89×），但作者在 FLOP-matched 下比較：TF 的 LPIPS 是 .311、diffusion forcing 是 .319；先做雙向預訓練再做 TF 是 .298，而純雙向上界是 .280。換句話說，**自迴歸換來的彈性（任意順序、KV cache、無限長 rollout）只付出約 .03 LPIPS 的代價**，而 teacher forcing 是三個配方裡最划算的。

![Atlas Table 5：四種自迴歸訓練配方在 Mip-NeRF 360 與 DL3DV 上、2/4/8/16 張輸入的平均值。Teacher forcing 在相同 FLOPs 下贏過 diffusion forcing，接近「雙向 → TF」的兩階段配方。](../../../../asset/2026-12-12-Atlas/atlas_table5_training.png)

### 3.3 RICE：把相機寫成每個 patch 的射線座標系

傳統 raymap 把每條射線表示在全球座標，於是注意力分數會隨「你把世界原點放在哪」而變；PRoPE 這類相對方法則對每個 view 用一個 $SE(3)$ 變換，只支援 pinhole。Atlas 的做法是把幾何的單位從「相機」降到「patch 的射線」。

對 patch $i$，定義一個齊次變換 $T_i\in SE(3)$：原點在相機中心，$z$ 軸沿著該 patch 的 viewing ray $d_i$，$x$ 軸沿 $y\times d_i$（$y$ 是影像向下的方向），$y$ 軸再由右手系補齊。於是 $T_i^{-1}T_j$ 就是「從 patch $i$ 的射線座標系看 patch $j$」的相對位姿。

RICE 只改寫 query 與 key（可選地也改寫 value）：

$$
\tilde q_i=q_iT_i^{-1},\qquad \tilde k_j=k_jT_j^{\top},
$$

因此

$$
\tilde q_i\tilde k_j^{\top}=q_i\left(T_i^{-1}T_j\right)k_j^{\top}.
$$

這裡 $q_iT_i^{-1}$ 的意思是：把 $q_i$ 的 128 個通道每 4 個一組，每組乘上同一個 $4\times4$ 的 $T_i^{-1}$（即 $I_m\otimes T_i^{-1}$，$m=5$）。由於 $\tilde q_i$ 只依賴 $i$、$\tilde k_j$ 只依賴 $j$，整個注意力仍是一個標準的 dot-product，可以用 fused kernel，也可以把 $\tilde k_j,\tilde u_j$ 預先算好放進 cache。

**定理（全局 $SE(3)$ 不變性）**：若所有射線座標系同時被同一個 $G\in SE(3)$ 作用，$T_i\mapsto GT_i$，則

$$
M'_{ij}=(GT_i)^{-1}(GT_j)=T_i^{-1}T_j=M_{ij},
$$

注意力 logit 不變；value 若也做 $u_jT_j^{\top}$ 再以 $T_i^{-\top}$ 映回，輸出同樣不變：

$$
\tilde o_i=\Bigl(\sum_j a_{ij}u_jT_j^{\top}\Bigr)T_i^{-\top}=\sum_j a_{ij}u_j\left(T_i^{-1}T_j\right)^{\top}.
$$

這個證明很樸素，但它的工程含義不小：**幾何不變性不是靠資料學出來的，而是寫進算子的**。也因為 $T_i$ 是從 pixel-to-ray 映射來的，換鏡頭只改變這個映射，同一個編碼就能覆蓋 pinhole、徑向畸變與等距魚眼。

![Atlas Figure 5：RICE 的構造。每個 patch 有自己的射線座標系 $T$，patch $i$ 與 $j$ 的注意力分數只依賴 $T_i^{-1}T_j$；把整組相機一起剛體移動，分數不變。](../../../../asset/2026-12-12-Atlas/atlas_fig5_rice.png)

### 3.4 缺相機的 null operator：一個有 margin 的「無條件」類別

Classifier-free guidance 需要一個「沒有相機」的條件，但相對編碼有個麻煩：未變換的 view 就是單位位姿，和「靜止相機」無法區分。Atlas 對缺相機的 token 只改 key（與 value）：

$$
\tilde q=q,\qquad \tilde k=kS,\qquad \tilde u=uS,\qquad S=\mathrm{diag}(1,1,1,-1).
$$

$S$ 是正交、對合、行列式 $-1$ 的反射，所以 null–null 對的分數是 $qSk^{\top}$，而「有相機 query、全部 key 都缺相機」的輸出是 $\bigl(\sum_j a_{ij}u_j\bigr)S$。重點是：對任何真實相機對

$$
M=\begin{bmatrix}R_i^{\top}R_j & R_i^{\top}(c_j-c_i)\\ \mathbf 0^{\top} & 1\end{bmatrix},
$$

都有

$$
\lVert M-S\rVert_F^2=\lVert A-I_3\rVert_F^2+\lVert p\rVert_2^2+4\ge 4,
$$

也就是每個 group 至少隔 2；因此「缺相機」不可能被任何真實幾何誤認。放置必須單邊（只放 key 或只放 query），否則 $S^{-1}S=I$ 會互相抵消；也不能用零矩陣，因為那會把 key/value 與梯度一起歸零。這個小定理其實是**條件通道的 CFG 設計範本**：任何離散「缺席」狀態，都可以用一個與真實群元素集合有正距離的算子來表示。

### 3.5 位置、時間與尺度錨點

每個注意力頭有 128 個通道：RoPE 用 28 個編碼秒級時間、40 個編碼列、40 個編碼行；RICE 用剩下的 20 個。RoPE 的每個 band 佔兩個通道，band 的波長是

$$
\ell_k=2\pi\Theta^{k/B},\qquad k=0,\dots,B-1,
$$

若半個波長能放進該軸的長度 $P$，就把它算作 active：

$$
K_{\mathrm{active}}=\min\!\left(B,\ \max\!\left(0,\left\lfloor\frac{B\ln(P/\pi)}{\ln\Theta}\right\rfloor+1\right)\right).
$$

以 $B=20,\Theta=10^4$ 為例，16 個 patch 的軸只有 4 個 active band，256 個 patch 則有 10 個；這個估計只用來決定通道怎麼分，最後由消融（Table A2）定案為 108/20。因為行列座標是從影像中心算起，不同解析度、不同長寬比共享同一個原點，這也是 Atlas 能直接換解析度而不需要 learned positional embedding 的原因。

時間用同一套 RoPE 編碼 wall-clock 秒數。把所有時間戳設為 0、只變相機位姿，就是靜態場景；讓不同 view 帶不同時間戳，就是動態場景。RICE 與時間 RoPE 因此把「空間」與「時間」拆成兩個獨立的控制軸。

尺度方面，單張影像只能決定場景到一個未知的縮放。Atlas 用**尺度錨點**：可選的 token，帶有該像素的位置、位姿與 log $z$-depth。訓練時把整個場景的相機中心與錨點深度同乘一個隨機因子 $\log_2\lambda\sim U(-3,3)$，影像不變，於是「相機移動量相對場景深度」成為唯一可學的尺度訊號。沒有錨點時，一張輸入圖的平移誤差是 1.00、尺度誤差 .788；加上錨點後降到 .247 與 .0682（DL3DV），Mip-NeRF 360 則是 .303/.193 → .115/.0663。

![Atlas Table 6：相機條件化消融（5B、4 張輸入、28 張輸出）。RICE 在旋轉誤差（6.29°）、相對平移誤差（.0125）與 LPIPS（.391）三項都最好；PRoPE 次之（9.09°/.0219/.416）。MeRoPE、RayRoPE、URoPE 的 key 依賴 query，無法有效使用 FA4。](../../../../asset/2026-12-12-Atlas/atlas_table6_camera.png)

### 3.6 Rollout 與蒸餾

Atlas 不要求生成順序等於時間順序。三種策略是：**sequential**（滑動窗，離開窗口的 view 被遺忘，誤差累積）、**bit-reversal**（先跳著生成遠處的 view，讓稀疏生成也成立）、**hierarchical**（先生成並 cache 關鍵幀，再平行補每段之間的 view）。階層式 rollout 讓 128 幀的訓練上下文撐到數千幀：在 DL3DV 上把軌跡加密到 2048 個 view，階層式的 LPIPS 是 .219，滑動窗是 .402；在四個大型 Zip-NeRF 場景上，MIND 是 5.2/3.6/4.7/7.7，對比 SEVA 的 23.4/20.6/24.2/31.1。

![Atlas Figure 4：同一組 view（A–G）的三種生成順序。Bit-reversal 先跳著生成遠處的 view；階層式先生成關鍵幀（菱形）並 cache，再平行補每段。輸入是 A。](../../../../asset/2026-12-12-Atlas/atlas_fig4_rollout.png)

最後，Atlas 用 self-gradient forcing（SGF）蒸餾成少步學生：教師與 critic 都是 causal 的，學生用 8 步、不再做 guidance，訓練時加一個對抗頭（讀 critic 第 12、16、20 層的特徵，$\lambda_{\mathrm{adv}}=.003$）來補足「教師 50 步 + guidance、學生 8 步無 guidance」的品質落差。

### 3.7 Atlas-3D：把 3D 當另一種 view

Atlas-3D 把深度寫成 pixel-space 的 log-depth，當成新模態放進同一個序列，用一個輕量 dense head 一步回歸；再從深度反投影出點雲，由 Gaussian 分支預測每像素的顏色、不透明度、尺度、旋轉與位置偏移。因為它保留了生成能力，還可以做**view densification**：先預測額外的一倍 RGB view，再從輸入與預測 view 一起預測 splat，4/8/16 張輸入的 LPIPS 從 .324/.291/.255 降到 .313/.285/.247。

![Atlas Figure 8：深度估計的預訓練消融（5B Atlas-3D，80k 步）。從零訓練 AbsRel .136，T2I 預訓練 .0877，T2I + 視角合成 .0630；δ1.15 由 .661 升到 .877，AUC@30% 由 .606 升到 .820。](../../../../asset/2026-12-12-Atlas/atlas_fig8_depth_pretrain.png)

## 實驗結果

### 4.1 重建：從 2 張到 128 張輸入

評測在 Mip-NeRF 360（9 場景）與 DL3DV-140（140 場景）上，每 8 幀取一幀當測試視角，其餘依固定順序取前 $N$ 張當輸入（輸入集合是嵌套的）。Atlas 用 14B、8 步蒸餾、baked guidance。主指標是 LPIPS（VGG），因為 PSNR 對稀疏輸入會獎勵「模糊的平均」。

| 輸入視角 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | all |
|---|---|---|---|---|---|---|---|---|
| Atlas（Mip-NeRF 360） | **.437** | **.354** | **.284** | **.232** | **.196** | **.172** | **.149** | .143 |
| GenRec（最佳擴散基線） | .469 | .426 | .427 | .441 | .451 | .471 | .499 | .399 |
| SEVA | .554 | .509 | .478 | .443 | .434 | .423 | .426 | .330 |
| RoGe | .589 | .569 | .549 | .532 | .528 | .531 | .559 | .303 |
| 3DGS-MCMC（SSO） | .703 | .679 | .615 | .418 | .296 | .230 | .182 | .148 |
| Zip-NeRF（SSO） | .693 | .661 | .620 | .546 | .405 | .262 | .218 | **.135** |
| Atlas（DL3DV-140） | **.355** | **.273** | **.217** | **.174** | **.146** | **.128** | **.114** | .127 |

兩件事值得注意。第一，Atlas 是少數**輸入變多仍然單調變好**的方法：RoGe 在 32 張後、GenRec 在 4–8 張後就反轉，因為它們的條件機制假設輸入稀疏，稠密時反而互相矛盾。第二，Atlas 在 128 張時追上甚至超越逐場景優化的 SSO，只在 Mip-NeRF 360 的「all views」輸給 Zip-NeRF（.143 對 .135）——後者可以用所有訓練視角做長時優化，而 Atlas 是一次前向的生成模型。

![Atlas Figure 7：稀疏到稠密重建的 LPIPS 曲線（Mip-NeRF 360 與 DL3DV-140，95% 信賴區間）。Atlas 在 2 到 128 張輸入都優於或持平所有方法；回歸法在稀疏端模糊，擴散法在稠密端變差。](../../../../asset/2026-12-12-Atlas/atlas_fig7_sparse_dense.png)

定性上，兩張輸入的比較最能說明差異（Fig. 6，Pine 場景）：Atlas 的 PSNR/LPIPS 是 14.6/.452，GenRec 是 12.9/.561、SEVA 13.6/.578、FrameCrafter 11.7/.630；回歸法（ReSplat 9.9/.660、LagerNVS 14.9/.612、tttLRM 9.8/.701、LaCT 11.6/.750）要嘛模糊、要嘛在沒看到的地方補出錯的結構。

![Atlas Figure 6：兩張輸入的稀疏重建。標註為 PSNR/LPIPS；回歸法在缺乏證據處模糊，早期擴散法雖然銳利但常與輸入矛盾，Atlas 則把先驗與輸入結合。](../../../../asset/2026-12-12-Atlas/atlas_fig6_two_views.jpg)

### 4.2 生成：Orbia 基準

Orbia 的每個案例給一張圖、一段文字描述與一條相機軌跡（起點在輸入視角，離開到未見區域，再回到起點），分 357 幀與 961 幀兩種長度，1280×720、16 fps，共 480 短 + 240 長案例。Atlas 用階層式 rollout，並用 MoGe-2 估出的輸入視角 metric depth 產生 16 個尺度錨點。

| 方法（條件） | 相機控制 | 視覺品質 | 輸入保持 | 內容持續 | 3D 一致 | 時間穩定 | 總分 |
|---|---|---|---|---|---|---|---|
| **Atlas（相機）** | **93.3** | 77.0 | **83.6** | **90.9** | 75.3 | **91.1** | **85.8** |
| WorldCrafter-Fast（相機） | 85.8 | 73.3 | 78.2 | 84.8 | 74.7 | 86.8 | 80.9 |
| SolarWM-H3（相機） | 80.1 | 74.7 | 69.5 | 70.3 | 72.7 | 84.1 | 76.8 |
| GEN3C（相機） | 75.5 | 67.5 | 75.5 | 68.6 | 64.2 | 78.9 | 72.4 |
| Seedance2.5（文字） | 43.2 | 77.0 | 72.8 | 67.7 | 72.5 | 80.4 | 67.4 |
| Kling3.0（文字） | 38.6 | 77.4 | 69.1 | 63.3 | 71.3 | 79.3 | 65.2 |
| Genie3（動作） | 55.3 | 74.4 | 61.0 | 54.4 | 61.3 | 83.2 | 66.7 |

Atlas 在總分上領先次佳的 WorldCrafter-Fast 4.9 分，並在相機控制（93.3 對 85.8）、輸入保持（83.6 對 78.2）、內容持續（90.9 對 84.8）與時間穩定（91.1 對 86.8）四項第一。值得注意的是**視覺品質不是第一**：文字條件的 MiniMax-H3（78.1）、HunyuanVideo1.5（77.1）、Kling3.0（77.4）都比 Atlas 高。作者自己解釋：文字影片模型多半「相機幾乎不動」，這讓視覺品質與 3D 一致都更容易；一旦要求精確的相機軌跡，它們的控制分數就掉到 40 以下。

![Atlas Table 1：Orbia 基準的相機條件化影片生成比較。Atlas 總分 85.8，領先 WorldCrafter-Fast 的 80.9；文字條件模型在相機控制上最多只有 43.2。](../../../../asset/2026-12-12-Atlas/atlas_table1_orbia.png)

### 4.3 Atlas-3D：深度與 Gaussian splat

深度在 DTU、ETH3D、KITTI、NRGBD、7-Scenes、Tanks and Temples、ScanNet 七個 benchmark 上評測，所有方法吃同樣的 512×512 幀（ETH3D 14–76 張、其餘最多 48 幀），以中位數尺度對齊後計算有效像素的 AbsRel。

| 方法 | DTU | ETH3D | KITTI | NRGBD | 7-Scenes | T&T | ScanNet | 平均 |
|---|---|---|---|---|---|---|---|---|
| VGGT-Ω 1B | 11.7 | 17.0 | 83.3 | 13.3 | 59.5 | 52.5 | 30.3 | 38.2 |
| π³ | 16.2 | 25.4 | 74.8 | 17.5 | 44.4 | 54.1 | 17.4 | 35.7 |
| Atlas-3D†（用 VGGT-Ω 位姿） | 11.4 | 14.0 | 77.3 | 10.7 | 49.0 | 48.4 | 26.1 | 33.8 |
| π³X（給位姿） | 11.1 | 18.7 | 60.2 | 13.3 | 39.3 | 45.7 | 15.7 | 29.1 |
| **Atlas-3D（給位姿）** | **8.90** | **8.60** | **56.6** | **7.73** | **38.5** | **42.9** | **14.9** | **25.5** |

給定 GT 位姿時，Atlas-3D 在七個 benchmark 全部第一，平均 AbsRel 25.5×10⁻³（π³X 29.1）；不給位姿、改用 VGGT-Ω 的位姿時是 33.8，仍優於所有不給位姿的方法（次佳 34.3，差距在噪音內）。

Gaussian splat 在 DL3DV、ETH3D、NRGBD、Mip-NeRF 360、RealEstate10K、DTU 六個資料集上平均，4/8/16 張輸入的 LPIPS/DISTS 是 .324/.115、.291/.104、.255/.0922，平均 .293/.105；次佳的 InfiniSplat v2 是 .321/.110。2× densification 再降到 .284/.0987。不過，**直接生成 view 比從 splat 渲染好得多**（.188/.0599），作者也承認顯式 3D 的價值在於快速渲染與系統整合，而不是最佳畫質。

![Atlas Table 2：多視角深度估計（AbsRel ×10⁻³，越低越好）。Atlas-3D 在給定位姿時七項全勝；† 表示位姿來自 VGGT-Ω。](../../../../asset/2026-12-12-Atlas/atlas_table2_depth.png)

### 4.4 4D：動態場景的重建與生成

4D 用四個 benchmark 分三種設定：Cam×Time（只變時間，32 個合成場景、92.8% covisibility）、NVDynScene（變相機或聯合變，12 台相機 × 12 個時刻、90.7%）、DyCheck（聯合變，手持相機、69.9%）、AnyViewBench zero-shot split（只變相機、28.2% covisibility）。

| 方法 | 類型 | 重建 LPIPS↓（Cam×Time） | 重建 LPIPS↓（NVDynScene） | 生成 MIND↓（DyCheck） | 生成 MIND↓（AnyViewBench） |
|---|---|---|---|---|---|
| MoVieS | 4D 重建 | .256 | .415 | 92.5 | 295 |
| SierpinskiCam | 4D 重建 | .298 | .552 | 41.0 | 98.5 |
| GEN3C | Warp | .292 | .580 | 34.7 | 60.5 |
| Holo4D | Warp | .292 | .507 | 26.3 | 45.1 |
| Vista4D | Warp | .290 | .551 | 25.4 | 36.8 |
| **Atlas** | 直接生成 | **.189** | **.236** | **16.2** | **36.4** |

高 covisibility 的兩個重建基準上，Atlas 這個「生成模型」竟然贏過專門的 4D 重建方法；低 covisibility 的兩個生成基準上，它又把 MIND 壓到 16.2 與 36.4（Vista4D 是 25.4 與 36.8）。這正是「光譜」論點最直接的證據：同一個模型在兩端都不需要換參數。

### 4.5 資料與取樣策略

作者還做了一個容易被忽略、但對實作很有用的消融：固定 5B 模型與資料，依序加入 (1) 預訓練時就給位姿、(2) 隨機裁切、(3) 依 covisibility 取幀、(4) 打亂幀序，稀疏重建的 LPIPS 從 .551（未給位姿、順序取幀）一路降到 .373、.369、.352、.330。也就是說，**「怎麼把影片切成訓練序列」和「模型多大」一樣重要**；這對任何想做 AR 影片生成的人都是可直接採用的配方。

## 相關研究與引用情況

Atlas 發表於 2026-12-08，截至 2026-12-12 僅四天，尚無可核實的後續引用或獨立重現；以下「相關研究」以論文參考文獻、同期鄰近工作與 World Labs 官方部落格為主，不把零引用寫成「沒有影響」。

最直接的鄰居是**生成式 NVS**：CAT3D（raymap 條件的多視角擴散）、SEVA（Stable Virtual Camera，ICCV 2025）、GEN3C（warp + 生成）、FrameCrafter、GenRec、RoGe。Atlas 與它們的差別在於「不預測中介的 3D 表徵」：它直接把 posed view 當 token，讓幾何只以注意力中的相對變換出現；這換來稠密輸入時的單調改善，也換來「不需要 per-scene 優化」的推論速度。

第二圈是**相機條件化**：Raymap、Plücker raymap、GTA、PRoPE、ViewRoPE、CaPE、RayRoPE、MeRoPE、UCPE、URoPE。RICE 的定位是「把 PRoPE 的 per-view 變換降到 per-patch，並保留相對性」；代價是每個 patch 都要一個 $T_i$，好處是能處理非 pinhole 與不同長寬比，且 key/value 可以 cache。

第三圈是**幾何前饋模型**：VGGT-Ω、π³／π³X、DA3、MapAnything、InfiniSplat v2。Atlas 不與它們競爭「從無位姿輸入回推相機」，反而需要位姿；但它證明「大規模 2D 生成預訓練」可以轉移成更準的深度與 splat，這對「幾何模型是否該從生成模型初始化」是一個正面訊號。

第四圈是**世界模型與長影片生成**：Genie 3、Cosmos3、WorldCrafter、SolarWM、Lyra2、HappyOyster，以及 World Labs 自家的 Marble。Atlas 的路線是「view-centric」，與 Marble 的「Gaussian splat 資產」互補；官方也說 Atlas 會在需要時輸出 splat，餵給遊戲引擎或 on-device renderer。產業面的事件同樣重要：World Labs 已併入 AMD（約 82 億美元全股票），Marble 與 World API 將於 2027-01-08 停止，Atlas 的程式碼與權重預計 2027 年初釋出。

第五圈是本 repo 已讀過的鄰近主題，可以放在同一張概念圖上：**Any-Order AR**（2610.39293）證明預訓練的自迴歸影像模型可以被解鎖成任意順序生成，Atlas 則是把「任意順序」寫進訓練與 KV cache 的設計；**DPC**（2612.07941）把 teacher forcing 的梯度切在乾淨上下文上，讓影片擴散模型長出 JEPA 表徵，Atlas 的 double-sequence teacher forcing 正好提供了同樣的「乾淨／噪聲」分離，是一個現成的實驗場；**DeepSink**（2612.01437）分析 next-scale 自迴歸的注意力匯，Atlas 的 keyframe KV cache 則是「跨時間尺度」的版本。

## 個人評價與意義

**這篇的價值不在某個 benchmark 數字，而在它把「條件強度」變成一個可操作的設計維度。** 過去 reconstruction 與 generation 是兩個社群、兩套評測、兩種模型；Atlas 說它們的差別只是「輸入看了多少」。這個說法在實驗上站得住：同一個模型、同一組權重，在 2 張輸入時 LPIPS .437，在 128 張時 .149，而在 28% covisibility 的 AnyViewBench 上仍能把 MIND 壓到 36.4。對做 world model 的人來說，這比再刷一個 FID 更有方向感。

**方法上最漂亮的是 RICE 的「降維」：把相機從 view 級降到 patch 級。** 這一步同時解決了三個本來互相牽制的需求——全局座標不變（定理 A1）、非 pinhole 相機（每條射線自己定義）、以及可 cache（每個 token 的變換只依賴自己）。缺相機的 $S=\mathrm{diag}(1,1,1,-1)$ 更是神來一筆：用一個行列式為 $-1$ 的反射，讓「無條件」與「有條件」在分數空間拉開至少 2 的距離，這比「把相機特徵設為零」或「用一個學出來的 null embedding」都更乾淨，因為它不佔參數、不破壞範數、梯度也照樣流。

**但這篇也有幾個需要打折的地方。** 第一，teacher forcing 不是新發明（ACDiT、BD3-LMs 都用過），「1.89× FLOPs 換 .008 LPIPS」的比較雖然誠實，但雙向上界 .280 仍明顯低於 TF 的 .311，作者用「彈性」來解釋這個差距，讀者要自己判斷值不值得。第二，RICE 的完整版（含 value 變換）在 14B 上被省略，Table 6 的比較是 5B、pinhole-only、4 輸入 / 28 輸出的設定；非 pinhole 的推廣在附錄 H2，規模較小。第三，Atlas-3D 的深度比較是「給 GT 位姿」對「給 GT 位姿」，公平，但 Atlas-3D 的輸入幀數與解析度是自己選的（512×512、最多 48 幀），與 VGGT-Ω 的原始設定不同；splat 的比較也只涵蓋「從 posed images 預測 splat」這一類方法。第四，Orbia 是 2026 年的新基準（2610.20693），分數由多個模型裁判（Q-SiT、Gemini、VQAScore）組成，沒有真人偏好研究；Atlas 在「視覺品質」輸給文字影片模型，這點作者自己承認，但沒有進一步拆解「是 VAE 的關係、還是 8 步蒸餾的關係」。第五，重現性：程式碼與權重 2027 才釋出，現在只能透過 API 黑箱使用；而且 World Labs 已被 AMD 併購、Marble 即將關閉，開源承諾是否兌現仍有變數。

**放到你的偏好軸上，這篇至少給出四條可證偽的延伸線。**

其一是 **energy-based**。Atlas 隱式地學了一個「在給定條件下的分佈」，而 covisibility 正好是這個分佈熵的代理。可以做一個很直接的實驗：在同一條軌跡上，量測模型對「輸入覆蓋率」的條件能量（例如用 EBT 的 $E_\theta(x,c)$ 或 Atlas 的 velocity norm 當代理），檢查能量是否隨 unseen share 單調上升；如果會，就表示「重建 → 生成」不只是資料分佈的插值，而是能量地形在條件方向上的展開。更進一步，可以把 covisibility 當成一個連續的條件 token（就像 scale anchor 或 timestamp），讓同一個能量模型在「強約束」與「弱約束」之間平滑移動，這比現在的「輸入幾張」是離散的。

其二是 **attention modulation**。RICE 本質上是「用一個群元素作用在注意力的子空間上」：$q\mapsto q(I_m\otimes T^{-1})$。這和 AlignVid 的純量 $\gamma$、NVA 的計數 $m_j$、RigAttn 的 RoPE 重標記是同一件事的不同群表示。可以問：能不能把「尺度、時間、鏡頭、風格」都寫成同一個 per-token 群作用，讓多個條件在同一個注意力層裡合成？$S$ 的單邊反射也值得搬去其他條件通道（缺文字、缺深度、缺動作），因為它保證了「缺席」與「真實」之間的 margin，而 margin 正是 CFG 數值穩定的來源。

其三是 **JEPA**。Atlas 的 double-sequence teacher forcing 已經把「乾淨歷史」與「噪聲目標」分開；如果照 DPC 的做法，把噪聲流的梯度切斷（只讓未來損失經由乾淨上下文回傳），就會得到一個「影片生成 + JEPA 表徵」的雙用途模型。反過來，Atlas 的 rollout 漂移也正是 JEPA 世界模型在長程規劃時的同一個病：誤差沿軌跡累積。Short-Hops 指出「不要拿潛在距離當尺」，Atlas 則用 keyframe 當錨；兩者能不能合成一個「用 keyframe 的 latent 距離當規劃成本」的控制器，是可以直接試的。

其四是 **VAR 與 training-free**。Atlas 是 next-frame，不是 next-scale，但它的階層式 rollout（先關鍵幀、再補段）其實是「時間上的多尺度」；把 VAR 的 next-scale 預測搬到「先低解析度關鍵幀、再高解析度細節」，或反過來用 DeepSink 的注意力匯分析去解釋 keyframe cache 為什麼有效，都是低成本、高資訊量的實驗。Training-free 方面，RICE 的 null operator 讓「相機 CFG」不需要重訓；同樣的單邊反射可以拿來做「缺參考圖」、「缺深度」的免訓練引導，這比再訓一個 adapter 更符合你偏好的即插即用路線。

**總評：9/10。** 扣分主要在重現性（無程式碼、無權重）、部分消融的規模偏小（5B、pinhole）、以及「視覺品質不是第一」這個沒有被完全解釋的缺口；但概念框架、RICE 的數學與實驗廣度都是一流的，而且它把「重建與生成」這條線接起來的方式，會影響接下來一整年的 world model 設計。

![Atlas Figure 10：輸入如何錨定生成。同一組輸入視角、三種文字提示；高 covisibility（左）時三個樣本幾乎相同，低 covisibility（右）時開始出現紅色氣球狗、南瓜、Atlas 招牌等差異，但仍與輸入幾何一致。](../../../../asset/2026-12-12-Atlas/atlas_fig10_covis.jpg)

## 參考資料

[1]: https://arxiv.org/abs/2612.12474 "Atlas: Autoregressive View Synthesis from Reconstruction to Generation — arXiv"
[2]: https://worldlabs.ai/blog/atlas-paper "Atlas: Autoregressive View Synthesis from Reconstruction to Generation — World Labs Blog"
[3]: https://arxiv.org/abs/2405.10314 "CAT3D: Create Anything in 3D with Multi-View Diffusion Models — arXiv"
[4]: https://arxiv.org/abs/2503.14489 "Stable Virtual Camera: Generative View Synthesis with Diffusion Models — arXiv"
[5]: https://arxiv.org/abs/2310.10375 "GTA: A Geometry-Aware Attention Mechanism for Multi-View Transformers — arXiv"
[6]: https://arxiv.org/abs/2507.10496 "Cameras as Relative Positional Encoding (PRoPE) — arXiv"
[7]: https://arxiv.org/abs/2601.15275 "RayRoPE: Projective Ray Positional Encoding for Multi-view Attention — arXiv"
[8]: https://arxiv.org/abs/2407.01392 "Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion — arXiv"
[9]: https://arxiv.org/abs/2605.15195 "VGGT-Ω — arXiv"
[10]: https://arxiv.org/abs/2507.13347 "π³: Permutation-Equivariant Visual Geometry Learning — arXiv"
[11]: https://arxiv.org/abs/2610.39293 "Unlocking Any-Order Generation in Pretrained Autoregressive Image Models — arXiv"
[12]: https://arxiv.org/abs/2612.07941 "Denoising Predictive Coding: End-to-End Generative World Models — arXiv"
[13]: https://arxiv.org/abs/2612.01437 "Anchored and Aging: A Deep Dive into What Attention Sinks Do in Next-Scale Visual Autoregression — arXiv"
[14]: https://arxiv.org/abs/2612.11606 "Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models — arXiv"
[15]: https://arxiv.org/abs/2610.20693 "Orbia: Do generated videos form a consistent 3D world? — arXiv"
[16]: https://arxiv.org/abs/2312.16256 "DL3DV-10K: A Large-Scale Scene Dataset for Deep Learning-based 3D Vision — arXiv"
[17]: https://arxiv.org/abs/2111.12077 "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields — arXiv"
[18]: https://arxiv.org/abs/2308.04079 "3D Gaussian Splatting for Real-Time Radiance Field Rendering — arXiv"
[19]: https://arxiv.org/abs/2304.06706 "Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields — arXiv"
[20]: https://radiancefields.com/world-labs-plans-to-release-atlas-code-and-weights-in-2027 "World Labs Plans to Release Atlas Code and Weights in 2027 — Radiance Fields"
