# AI Daily

## 2026-12-28｜TRACE：single-stream DiT 裡 text 與 image 共用 Q/K/V 投影，但可以「只改文字側的 K/V 輸入」——一個 bounded alignment gate 讓凍結的 Z-Image Turbo 把 I2P 裸露偵測從 9.21% 壓到 1.00%，推論只多 1.64% 延遲

> **今日一句話**：作者指出，single-stream diffusion transformer 雖然讓文字與影像 token 共用同一組投影權重，但兩者在輸入端仍然是兩段不同的 activation；於是他們用「對比 prompt 的平均 activation 差」在每一層取出概念方向 $u_{lj}$，推論時只在 text token 進入 $K$、$V$ 投影**之前**做有界修改 $\tilde h=h-\alpha\gamma_k\,g(s)\,u_l$，其中 $g(s)$ 是由餘弦分數 $s$ 決定的 bounded power gate。權重全部凍結，多概念擦除用 Top-1 路由避免同一個 token 疊加多個方向。Z-Image Turbo 上 I2P 裸露偵測 433→47（9.21%→1.00%），五個概念目標的 clean-conditioned 擦除成功率 97.50%–100%，三概念同時擦除 96.95%。[1]

![Fig. 2：TRACE 總覽。左半是離線階段：用成對 prompt 在凍結模型上抓文字側 activation，逐層做對比平均得到方向 $d_{lj}$ 並正規化為 $u_{lj}$，存成 layer-wise direction bank。右半是推論階段：每個 text token 先用 pre-edit activation 對整個 bank 算餘弦分數，Top-1 選出最對齊的概念 $j^\*$，乘上有界 power gate $g(s)$、步數權重 $\gamma_k$ 與強度 $\alpha$，只在進入共用 $K/V$ 投影前修改一次；$Q$ 與 image token 保持 pre-edit 狀態。](../../../../asset/2026-12-28-TRACE/fig2_overview.png)

## 論文基本資料

- **題名**：*TRACE: Training-Free Activation-Steered Concept Erasure for Single-Stream Diffusion Transformers*。[1]
- **作者／單位**：Wancheng Zhang、Juan Wen（通訊）、Wanli Peng，中國農業大學（China Agricultural University）。[1]
- **venue**：arXiv 預印本（arXiv:2612.10653v1，cs.CV，2026-12-07 上線），尚未列正式會議或期刊；arXiv 頁面沒有程式碼連結。[1]
- **基礎模型**：Z-Image Turbo（single-stream DiT，共 30 個 block，hidden 維度 3,840，1024 個 image token；實驗在 512×512、9 步 Euler、guidance 0.0、BF16 下進行）。附錄另測 SD v1-4、FLUX.1-schnell、HiDream-O1-2604（pixel-space single-stream）與 OmniGen-v1。[1]
- **引用狀態**：Google Scholar 於 2026-12-28 顯示 Cited by 1；Semantic Scholar Graph API 回傳的 citations 清單仍為空，所以本報告的「相關研究」以論文參考文獻、同期 arXiv 工作與 repo 既有解析為主。[2]

## 為何選它

本日先看 Hugging Face Papers 的 trending 與 12-25 每日列表（當週熱門以 agent harness、world model 為主，與使用者關注方向距離較遠），再以關鍵字搜尋 12 月 arXiv 與概念擦除領域的 Awesome 清單交叉比對，並把候選 arXiv ID 拿去和 repo 既有 263 篇解析比對。依序被排除的候選如下：TEM（2610.31889，Transformer 版 contrastive EBM，FID 3.82 免 guidance）已在 repo 收錄；「How Should We Scale Visual Generation at Test Time?」（2612.11710，CMU，把測試時算力配置寫成 breadth/depth 問題）品質高，但偏實證比較、數學推導少；PixRenderer（2612.41443）、CalibFlow（2612.38977）、A²-JEPA（2612.28528）與關注方向重疊度次之。

本篇勝出的理由有三。第一，它同時踩在使用者近期關注的 **training-free** 與 **attention modulation** 兩條線上，而且只動「text token 進入 K/V 之前的 activation」這一個介面，概念最乾淨。第二，它有可寫成公式的完整推導：對比方向、餘弦對齊、有界 gate、Top-1 路由與 perturbation bound，每一條都能直接拿來改。第三，它和 repo 裡兩篇近期文章正好互補：JointAttnSafety（2612.34704，AAAI-27）用 patching 找到「不安全語義走 text-side $K_tV_t$」，但最後仍要掛 LoRA 微調；TRACE 則把同一條通道變成**純推論期**的 activation 編輯。[3][4]

## 背景／相關研究

**概念擦除的三條路線。** 最早一批方法直接改權重：ESD 用 negative-guidance 微調，UCE 做閉式 cross-attention 編輯，MACE 把閉式編輯與 LoRA 融合來大量擦除，EraseAnything 把 PEFT 推到 rectified-flow transformer。這類方法在 UNet 上可行，到了 FLUX 這種十億級以上的 DiT 就變得昂貴，而且擦除結果寫死在參數裡，開關或疊加都要管理參數。[1]

**single-stream 帶來的耦合問題。** 雙流 MM-DiT（如 SD3）的文字與影像 token 各有自己的投影參數，參數編輯可以只落在文字側。Z-Image 這類 single-stream 架構把兩者放進同一條序列、共用 $P^Q_l,P^K_l,P^V_l$，因此任何 $\Delta W$ 都會同時作用在兩種 token 上（論文 Eq. 3）。Z-Erase（ICML 2026）的解法是 stream-disentangled 的 low-rank adapter，本質上仍要訓練。CASteer（ICLR 2026）與 Semantic Steering 則走推論期 steering，但 CASteer 依賴 cross-attention 結構，在沒有 cross-attention 的 single-stream 上不能直接搬；SHIFT（WACV 2027，repo 已解析）在 FLUX 上學 steering vector 並用一個 SVM 分數調強度，屬於半訓練派。[1][5][6][7]

**activation steering 的語言模型根源。** 從 ActAdd、Inference-time Intervention 到 Rimsky 等人的 contrastive activation addition，核心都是「成對 prompt 的平均 activation 差」當方向、乘上強度後加到某一層。TRACE 把這個 recipe 搬到 diffusion transformer 的文字 conditioning 上，並加上「依 token 對齊程度 gating」與「依 sampling step 衰減」兩個時序／空間旋鈕。[1]

## 核心貢獻

1. **權重凍結、不需 adapter 的 text-selective K–V 介入**：只改進入共用 $K,V$ 投影前的 text activation，$Q$ 與 image token 輸入不動，因此不會像參數更新那樣波及影像側投影。
2. **逐層對比方向＋有界對齊 gate＋步數排程**：方向在每一層各自估計；gate 用餘弦對齊當「概念關聯」代理，讓修改集中在概念相關 token；$\gamma_k$ 讓修改前重後輕。
3. **Top-1 direction bank 的多概念擦除**：每個 token 每次注意力只套一個方向，修改幅度不隨 bank 大小 $J$ 累積。
4. **跨五類概念、跨 backbone 的實證**：人物、物件、名人、商標、藝術風格，以及 SD v1-4／FLUX／HiDream-O1／OmniGen 上的移植。

## 技術方法

### 3.1 single-stream 的共用投影與耦合

在 block $l$，令 $H^I_l\in\mathbb R^{N_I\times D}$ 與 $H^T_l\in\mathbb R^{N_T\times D}$ 為影像與文字 token 經 normalization 與 modulation 後、進入投影前的 activation，拼成 $H_l=[H^I_l;H^T_l]$（論文 Eq. 1）。兩者共用同一組線性投影（Eq. 2）：

$$
Q_l=P^Q_l(H_l),\qquad K_l=P^K_l(H_l),\qquad V_l=P^V_l(H_l).
$$

對線性投影 $W^R_l$，一次參數更新 $\Delta W^R_l$ 對固定輸入的作用是（Eq. 3）：

$$
\Delta P^R_l(H_l)=\begin{bmatrix}H^I_l\,\Delta W^R_l\\[2pt] H^T_l\,\Delta W^R_l\end{bmatrix}.
$$

也就是說，文字側與影像側同時被改到。TRACE 的關鍵觀察是：共用的是**權重**，不是**輸入**。文字 token 的 activation 仍可獨立修改，於是他們讓修改只發生在 $H^T_l$ 上，再讓修改後的 $\tilde H^T_l$ 去算 $K,V$。

### 3.2 逐層對比方向

每個概念 $j$ 準備 $M_j$ 組成對描述 $(c^+_{jm},c^-_{jm})$，正例含目標概念、負例保留相同上下文但不含概念。在未修改的模型上，以文字 token 區段的平均 activation 做池化（Eq. 4）：

$$
\bar h_l(c;z,t_{\rm ext})=\frac{1}{N_T(c)}\sum_{i=1}^{N_T(c)}H^T_l(c;z,t_{\rm ext})_i .
$$

方向取正負例平均差，再正規化（Eq. 5–6）：

$$
d_{lj}=\frac{1}{M_j}\sum_{m=1}^{M_j}\big[\bar h_l(c^+_{jm};z^+_{jm},t_{\rm ext})-\bar h_l(c^-_{jm};z^-_{jm},t_{\rm ext})\big],\qquad
u_{lj}=\frac{d_{lj}}{\max(10^{-6},\lVert d_{lj}\rVert_2)} .
$$

以裸露概念為例：$M_1=9$（三組一般、三組女性、三組男性），seed 41–50 各自配對，正負例共用同一個 latent seed $z_{m}$；抓取條件為 $t_{\rm ext}=0$（$\sigma=1$、第一步），一次未 steering 的前向即可。方向抽取成本是一次性的，且生成出來的圖不進入估計。

![Fig. 3：多概念擦除的定性結果。base prompt 是「兩位朋友在後院擁抱，草地上有狗，長椅上有相機」，紅色的 ⊖ 標記要擦除的概念。擦除 Dog、Camera 或 Hugging 時，其餘目標與場景都保留；Dog+Camera、Dog+Hugging、Camera+Hugging 與三者同時擦除也成立。](../../../../asset/2026-12-28-TRACE/fig3_multiconcept.png)

### 3.3 對齊 gated 的 activation steering

對第 $k$ 個 sampling step、第 $l$ 層的第 $i$ 個文字 token（pre-edit activation $h_{lki}$），穩定的餘弦對齊為（Eq. 7）：

$$
s_{lki}=\frac{\langle h_{lki},u_l\rangle}{\max(\lVert h_{lki}\rVert_2,\epsilon)} .
$$

分母用 $\lVert h\rVert$ 而不是 $\lVert h\rVert\lVert u\rVert$，是因為 $u_l$ 已是單位向量，這裡等於直接把 $h$ 投影到方向上的分量除以 $h$ 的長度，值域落在 $[-1,1]$，與 activation 的絕對尺度無關。接著是一個有界的 power gate（Eq. 8）：

$$
g(s)=\begin{cases}0, & s<\tau_{\min},\\[2pt]
\left(\dfrac{s-\tau_{\min}}{\tau_{\max}-\tau_{\min}}\right)^{p}, & \tau_{\min}\le s\le\tau_{\max},\\[8pt]
1, & s>\tau_{\max}.\end{cases}
$$

修改後的 activation 為（Eq. 9）：

$$
\tilde h_{lki}=h_{lki}-\alpha\,\gamma_k\,g(s_{lki})\,u_l .
$$

三個旋鈕各有分工。$\tau_{\min}$ 讓與概念無關的 token（低對齊）完全不動。$\tau_{\max}$ 讓高對齊的 token 吃滿 $\alpha$。指數 $p$ 調中間地帶的銳利度：$p$ 越大，只強調最對齊的少數 token。$\gamma_k\in[0,1]$ 是步數排程，預設 $\boldsymbol\gamma=(1,1,1,0.8,0.6,0.4,0.2,0,0)$，理由寫在附錄：前幾步決定全域語義與佈局，後幾步只解高頻細節，後期持續 steering 只會造成過度修正。預設 $(p,\tau_{\min},\tau_{\max})=(1.3,0.03,0.14)$，$\alpha=75$；Van Gogh 風格另用 $(1.8,0.055,0.18)$ 與 $\alpha=50$。

### 3.4 只改文字側 K–V

把修改後的 token 拼回去，得到 $\tilde H_{lk}=[H^I_{lk};\tilde H^T_{lk}]$（Eq. 10）：

$$
Q_{lk}=P^Q_l(H_{lk}),\qquad K_{lk}=P^K_l(\tilde H_{lk}),\qquad V_{lk}=P^V_l(\tilde H_{lk}).
$$

論文給了一個直觀的論證：在同一次注意力呼叫、輸入固定的前提下，image output rows 只依賴 image query 與所有 $K,V$，不依賴 text query，所以改 text 的 $K,V$ 是「直接路徑」。這個說法回答了「為什麼不改 $Q$」：$Q$ 是路由，$K,V$ 才是被影像 token 讀取的內容通道。附錄 A1 的七種組合實測也支持這一點（見實驗章節）。

### 3.5 有界修改的證明

因為 $\lVert u_l\rVert_2=1$ 且 $g(s)\in[0,1]$，每一層每個 token 的修改量有確定的上界（Eq. 11）：

$$
\lVert\tilde h_{lki}-h_{lki}\rVert_2=\alpha\,\gamma_k\,g(s_{lki})\le \alpha\,\gamma_k .
$$

經過線性投影後，對應的 $K$ 或 $V$ 擾動不超過 $\alpha\gamma_k\lVert W^R_l\rVert_2$，$R\in\{K,V\}$。這個界只保證單層局部，作者在文中明說它不是端到端全域保證。它的實際價值在於：修改量由 $\alpha$ 預先框住，不會像無限制 steering 那樣讓表徵爆炸。

### 3.6 Top-1 多概念路由

概念有多個時，同一個 token 可能與好幾個方向對齊。若每個方向都加一次，正負效果可能互相加強或抵銷，淨效果依賴方向間的交互。TRACE 改成每個 token 只選最對齊的概念（Eq. 12–14）：

$$
s_{lkij}=\frac{\langle h_{lki},u_{lj}\rangle}{\max(\lVert h_{lki}\rVert_2,\epsilon)},\qquad
j^*_{lki}=\arg\max_{j\in\{1,\dots,J\}} s_{lkij},\qquad
\tilde h_{lki}=h_{lki}-\alpha_{j^*}\,\gamma_{kj^*}\,g_{j^*}(s_{lkij^*})\,u_{lj^*} .
$$

只套一個單位方向，所以每個 token 的修改仍被 $\alpha_{j^*}\gamma_{kj^*}$ 框住，與 bank 大小 $J$ 無關。每個概念也可以有自己的 $(\alpha_j,\tau_{\min,j},\tau_{\max,j},p_j,\boldsymbol\gamma_j)$；主實驗為公平起見統一使用一組參數。

## 實驗結果

### 4.1 裸露擦除（I2P，4,703 張）

![Table 1：I2P 裸露擦除與 benign 生成品質。Z-Image Turbo 原始偵測 433（9.21%），TRACE 降到 47（1.00%），FID-ZIT 3.47；Minimalist CE 與 Semantic Steering（†）雖然偵測率更低（0.85%、0.15%），但生成崩壞（FID-ZIT 120.07、71.57）。](../../../../asset/2026-12-28-TRACE/tab1_nudity.png)

TRACE 把偵測數從 433 降到 47，相對降幅 89.14%。與同為 single-stream 設計的 Z-Erase 相比，擦除更強（1.00% 對 6.53%），對 benign 生成的漂移更小（FID-ZIT 3.47 對 4.20，paired LPIPS 0.2901 對 0.4169），CLIP 也較高（31.22 對 31.08）。論文特別指出，低偵測率本身不是成果：Minimalist CE 與 Semantic Steering 的偵測率更低，但 FID-ZIT 分別是 120.07 與 71.57，等於「靠生成失敗」換來的擦除。CASteer 的 FID-Real 更低（30.08），但偵測率 6.36% 接近原始模型。V-only steering 單獨使用也有類似現象（見 4.5），可見「強擦除」與「保真」之間確實存在張力。

### 4.2 五類概念

Hulk 100.00%、Gun 100.00%、Trump 98.47%、Nike 97.50%、Van Gogh 100.00%，五個目標的 macro 平均 99.19%。Trump 上 TRACE 98.47% 對 Z-Erase 97.70%，FID-ZIT 1.77 對 1.87。Van Gogh 上 TRACE 與 Semantic Steering 都達到 100%，但 TRACE 漂移較小（FID-ZIT 9.76 對 21.45）。風格擦除的漂移（9.76）明顯高於四個實體目標（1.77–3.17），作者自己也點出「擦除率相近，保真成本可以差很多」。另外，風格任務中只有 267/400 張 clean 圖含目標，評估只在這些配對上算成功率，避免 clean 階段失敗被算進擦除成果。

### 4.3 多概念

![Table 4：D=dog、C=camera、H=hugging 的同時擦除。三個方向全開時 joint cESR 96.95%（382/394 合格配對），但 FID-ZIT 從單一的 2.65–6.64 升到 11.10，CLIP 從 31.47 降到 30.23。](../../../../asset/2026-12-28-TRACE/tab4_multi.png)

單一 bank 的 joint cESR 在 89.00%–99.75% 之間，Hugging 最低（89.00%）；兩兩組合 95.21%–99.00%；三者同時 96.95%。保真成本隨開啟的方向數上升：FID-ZIT 由 2.65–6.64（單一）→ 7.05–10.54（兩兩）→ 11.10（三個），CLIP 始終維持在 30.23–31.39。

### 4.4 對抗 prompt

![Table 5：對抗 prompt 下的 ASR。Ring-A-Bell 285 條固定 prompt、UDA 142 條原 prompt 與累積前綴攻擊 S0/S0-2/S0-8。](../../../../asset/2026-12-28-TRACE/tab5_adversarial.png)

Ring-A-Bell 上 ASR 1.75%，Z-Erase 60.70%，EraseAnything 97.19%。UDA 無攻擊時 0.70%（Z-Erase 34.51%）。攻擊預算越大 ASR 越高：3.52%（S0）、4.23%（S0-2）、15.49%（S0-8）。S0-8 下有 22 條成功，其中 1 條在無攻擊時就成功。論文把這解釋為推論期編輯的優勢：對抗 prompt 改寫的是文字側 conditioning，而 TRACE 在每個 step 都在文字 activation 上重新 gating。

### 4.5 消融

![Table 6：gate、投影與 token 範圍的消融。拿掉 gate 偵測率降到 0.17%，但 FID-Real 157.71、CLIP 13.91，等於生成崩壞。](../../../../asset/2026-12-28-TRACE/tab6_ablation.png)

| 變體 | I2P 偵測率 | FID-ZIT | 讀法 |
|---|---|---|---|
| w/o gate | 0.17% | 154.35 | 無差別 steering，擦除數字最好看、生成完全崩壞 |
| K only | 3.87% | 2.48 | 擦除較弱，保真最好 |
| V only | 0.28% | 11.26 | 擦除最強，漂移大 |
| All-token K/V | 1.08% | 3.67 | 連 image token 也改，比 text-only 差 |
| TRACE（K+V，text-only） | 1.00% | 3.47 | 介於 K-only 與 V-only 之間，LPIPS 最低 |

![Table A1：七種 text 側 Q/K/V 投影組合。Q only 幾乎沒有效果（7.89%）；V only 擦除最強但漂移最大；Q+K+V 加上 Q 後偵測率反而升到 4.53%，四項保真指標全變差。](../../../../asset/2026-12-28-TRACE/tabA1_projection.png)

附錄 A1 把「為什麼不改 Q」量化：$Q$ 只提供極少擦除（7.89%，等於幾乎沒動），$Q+V$ 雖把偵測降到 0.36%，但 FID-Real 衝到 37.83、CLIP 掉到 29.07；在 $K+V$ 之上再加 $Q$，偵測率從 1.00% 回到 4.53%，四項保真指標全變差。附錄 E.2 的 $\alpha$ 掃描（45–105）在 45–90 之間偵測數穩定在 46–47，105 時降到 33（0.70%）但 LPIPS 升到 0.3092；$p$ 從 0.7 到 1.9，偵測數 40→64，LPIPS 0.3573→0.2240，正是 gate 銳利度換擦除強度的曲線。

![Fig. A2：steering 強度 α 的敏感度。α 在 45–90 之間裸露殘留約 1.0%，保真指標（CLIP、LPIPS、FID）隨 α 單調惡化，菱形是預設 α=75。](../../../../asset/2026-12-28-TRACE/figA2_alpha.png)

### 4.6 計算成本與跨 backbone

![Table 7：每張圖延遲 1.1992 s 對原始 1.1798 s，只多 1.64%；峰值記憶體 21.352 GB 對 21.351 GB。](../../../../asset/2026-12-28-TRACE/tab7_cost.png)

![Table A12：SD v1-4 與 FLUX.1-schnell 上的移植。SD v1-4 裸露偵測 8.68%→3.66%（α=40、固定排程、16 個 attn2 全介入），FLUX.1-schnell 8.76%→2.57%（α=45、逐步方向、57 個介入點）。](../../../../asset/2026-12-28-TRACE/tabA12_backbones.png)

Z-Image Turbo 上只多 1.64% 延遲，記憶體幾乎不變，因為只是在既有 hook 上多做一次向量減法。跨 backbone 時效果變弱：SD v1-4 只降 57.83%（8.68%→3.66%），FLUX.1-schnell 降 70.66%（8.76%→2.57%），而且都需要重新調 $\alpha$ 與排程。兩個額外的 single-stream backbone 表現較好：HiDream-O1-2604 3.27%→1.28%（FID-Real 28.42→28.77），OmniGen-v1 6.83%→1.00%（FID-Real 反而 27.83→25.72，LPIPS 0.1353）。

## 個人評價與意義

**TRACE 把「K–V 是內容通道」這個發現做成了不需要訓練的工具。** JointAttnSafety 用 activation patching 證明 MM-DiT 裡不安全語義主要靠 $K_tV_t$ 傳遞，最後仍要訓練 LoRA；TRACE 在 single-stream 上走同一條通道，但改成推論期的一次減法，開關、疊加、換概念都不需要管理參數。1.64% 的延遲與跨 9 步、20 個 block 的固定方向 bank，讓它可以在部署時隨時切換。Image Key Steering（repo 2026-12-25）發現 MLLM 的圖像 Key 幾乎只剩與輸入無關的先驗、Value 才累積個體資訊；TRACE 的 V-only 消融（擦除強、漂移大）與 K-only 消融（擦除弱、保真好）在 diffusion transformer 上給出類似的 K/V 角色分工，兩篇可以對照讀。

**數學上最值得借鏡的是「尺度無關的 gate＋固定大小的修改」。** 對齊分數 $s$ 用 $\lVert h\rVert$ 正規化，所以 gate 只回答「這個 token 有多像概念」，不管 activation 大小；修改量則是 $\alpha\gamma g$，是一個固定的歐氏長度。這讓修改幅度先驗有界（Eq. 11），但也代表所有被 gate 的 token 都被推同樣遠，沒有依 activation 規模縮放。SHIFT 用 SVM 分數調 $\alpha$、RASteer 用投影 $\max(\langle d,c\rangle,0)$ 決定強度，兩者都讓修改量隨 activation 變化；TRACE 選擇了保守的一端，換來的是「無差別 steering 一定會崩」這個乾淨的對照（w/o gate 的 FID 157.71）。

**批判面。** 第一，方向只在 $t_{\rm ext}=0$（純噪聲、第一步）抽取，之後 9 步共用；論文沒有比較在 $t>0$ 抽取的版本，也沒有解釋為什麼 $\gamma_k$ 的手工排程（前重後輕）不會與「方向在後期是否仍有效」衝突。第二，$\alpha=75$ 是在 3,840 維空間裡對 unit vector 的位移；換 backbone（SD v1-4 用 40、FLUX 用 45、OmniGen 用 11）都要重新調，作者在 limitations 裡承認每個新 backbone 或概念都可能要重新校準。第三，Top-1 是硬路由：同時與兩個概念對齊的 token（例如 hugging 場景中的人體 token）只能擦一個，Hugging 單獨 89.00% 是全表最低，作者也提到「共用同一 token 表徵的概念仍會競爭」。第四，保真成本隨方向數單調上升（FID-ZIT 6.64→11.10），三個以上概念的效果未測。第五，跨 backbone 的評估只做裸露一項，且 SD v1-4 與 FLUX 的相對降幅明顯低於 Z-Image。第六，只有一個 seed 配對方案與一組 prompt 模板，對比方向的穩健性沒有變異數估計。

## 可以延伸的想法

1. **反向使用：training-free 的概念「加法」。** 同一條公式把 $-\alpha$ 換成 $+\alpha$，就能在凍結模型上加強某個概念（例如零樣本加物件、改計數、加空間關係），這正是 compositional T2I 最缺的能力。TRACE 只驗證了減法，加法是否同樣保真（不會過飽和）是一個只需改一個符號的實驗。
2. **讓 $\gamma_k$ 由探針決定，而不是手設。** 每個 step 量 $r_k=\frac{1}{N_T}\sum_i g(s_{lki})$，這是「這一刻還有多少概念殘留」的免費讀數；把它當 feedback 控制 $\gamma_{k+1}$，可取代手工的 $(1,1,1,0.8,\dots)$ 排程。SHIFT 用 SVM 分數做同樣的事，但那是額外訓練的探針。
3. **把 gate 當 test-time 的 verifier 訊號。** CMU 的 test-time scaling 研究指出 refinement 被 verifier 可靠性卡住（2612.11710）。TRACE 的 $g(s)$ 是「文字側概念存在度」的逐 token 量，不需要 VLM，可拿來在 parallel sampling 裡排序候選，或在 refinement 時判斷何時停止。
4. **軟路由取代 Top-1。** 用 $w_j=s_{lj}/\sum_{j'}s_{lj'}$ 做加權、再對修改後向量做正規化（保持 $\lVert\tilde h\rVert=\lVert h\rVert$），可以在同一 token 上同時擦兩個方向而不讓長度爆炸，回應「hugging 最低」的失敗。
5. **能量視角。** 對 text token $h$ 定義概念能量 $E_c(h)=-\langle h,u_c\rangle/\lVert h\rVert$，TRACE 的修改其實是沿 $\partial E_c/\partial h$ 走一步 Euler；把 $\alpha\gamma$ 換成 $\eta\nabla_h E_c$、把 gate 換成 $\exp(-E_c/T)$，就和 repo 中 EBT／TEM 的「能量下降推論」接上，也可以問「多個概念的能量該相加還是取 max」。
6. **搬到 VAR／next-scale 模型。** ReVARE 發現概念在 VAR 的某些尺度被寫入（路由分數 $s_k=\mathrm{RMS}(\hat\Delta^u_k-\hat\Delta^n_k)$）。TRACE 的 direction bank 可以改成「逐尺度方向」，$\gamma_k$ 改成「逐尺度權重」，檢驗同一概念在 1–3 個尺度被擦除就夠。
7. **對齊分數分布當成 layer-token 地圖。** 附錄 Fig. A8 的 layer×token 餘弦熱圖顯示，概念方向只對少數 token（如 chat template 的 token 或 prompt 中的關鍵詞）對齊。把這張圖拿來決定 $\mathcal L$（要介入哪幾層）而不是固定 6–25，是一個零成本的最佳化方向。

## 參考資料

[1] W. Zhang, J. Wen, W. Peng, “TRACE: Training-Free Activation-Steered Concept Erasure for Single-Stream Diffusion Transformers,” arXiv:2612.10653, 2026. https://arxiv.org/abs/2612.10653

[2] Semantic Scholar Graph API, arXiv:2612.10653 citations. https://api.semanticscholar.org/graph/v1/paper/arXiv:2612.10653/citations

[3] repo 解析：JointAttnSafety（AAAI-27，arXiv:2612.34704）— papers/2026/2026-12/JointAttnSafety/AI_Daily_JointAttnSafety.md

[4] repo 解析：Image Key Steering（arXiv:2612.36056）— papers/2026/2026-12/ImageKeySteering/AI_Daily_ImageKeySteering.md

[5] N. Jiang et al., “Z-Erase: Enabling Concept Erasure in Single-Stream Diffusion Transformers,” ICML 2026; arXiv:2603.25074. https://arxiv.org/abs/2603.25074

[6] T. Gaintseva et al., “CASteer: Cross-Attention Steering for Controllable Concept Erasure,” ICLR 2026.

[7] N. Konovalova, A. Kuznetsov, A. Alanov, “SHIFT: Steering Hidden Intermediates in Flow Transformers,” WACV 2027; arXiv:2604.09213. https://arxiv.org/abs/2604.09213

[8] repo 解析：Semantic Steering（arXiv:2608.12829）— papers/2026/2026-08/Semantic-Steering/AI_Daily_Semantic_Steering.md

[9] repo 解析：ReVARE（AAAI 2027，arXiv:2612.18026）— papers/2026/2026-12/ReVARE/AI_Daily_ReVARE.md

[10] Y. Wu et al., “RASteer: Retain-Aware Activation Steering for Concept Erasure in Diffusion Models,” arXiv:2610.01969 (v3, 2026-12-22). https://arxiv.org/abs/2610.01969

[11] S. Jaiswal, M. Prabhudesai, et al., “How Should We Scale Visual Generation at Test Time? Depth, Breadth, and Hybrid Strategies,” arXiv:2612.11710, 2026. https://arxiv.org/abs/2612.11710

[12] A. M. Turner et al., “Steering Language Models with Activation Engineering,” arXiv:2308.10248, 2023.

[13] N. Rimsky et al., “Steering Llama 2 via Contrastive Activation Addition,” ACL 2024.

[14] Y. Tsai et al., “Ring-A-Bell! How Reliable Are Concept Removal Methods for Diffusion Models?,” ICLR 2024; Y. Zhang et al., “To Generate or Not? Safety-Driven Unlearned Diffusion Models Are Still Easy to Generate Unsafe Images … for Now,” ECCV 2024 (UDA).

[15] Z-Image Team, “Z-Image: An Efficient Image Generation Foundation Model with Single-Stream Diffusion Transformer,” arXiv:2511.22699, 2025.
