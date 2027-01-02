# 論文索引(全庫)

共 269 篇解析,按月份倒序;同一論文多次研讀會出現多列。
重建方式:`python3 tools_build_index.py`。

## 2027-01

| 論文 | arXiv | 解析 |
|---|---|---|
| ｜ENCORE：少步擴散不是「軌跡算錯」，而是「整批樣本少了高頻能量、質心偏掉」——把 sampler 每步丟掉的去噪輸出差值當方向，用頻帶增益 $\gamma_b=\sqr... | [2612.47778](https://arxiv.org/abs/2612.47778) | [ENCORE](papers/2027/2027-01/ENCORE/AI_Daily_ENCORE.md) |
| ｜RiffAttention：自迴歸影片擴散裡多數 head 的注意力「停在相對位置」，只有約 24% 會沿著 30 秒 rollout 漂向 sink chunk——用長 ... | [2612.46189](https://arxiv.org/abs/2612.46189) | [RiffAttention](papers/2027/2027-01/RiffAttention/AI_Daily_RiffAttention.md) |

## 2026-12

| 論文 | arXiv | 解析 |
|---|---|---|
| ｜360°-JEPA: Latent Prediction Is All You Need：把相機旋轉在球面上的「保面積雙射」變成不需要深度、不需要遮擋推理的自監督預測目標—... | [2612.22573](https://arxiv.org/abs/2612.22573) | [360JEPA](papers/2026/2026-12/360JEPA/AI_Daily_360JEPA.md) |
| ｜Atlas：把「重建」與「生成」接成一條光譜——一個 14B 的逐幀自迴歸擴散模型，用每 patch 一條射線的 RICE 把相機變成注意力裡的相對變換 | [2612.12474](https://arxiv.org/abs/2612.12474) | [Atlas](papers/2026/2026-12/Atlas/AI_Daily_Atlas.md) |
| ｜Give Me a Brake!（CEqM）：把「能量梯度」與「步長」拆成兩個量，讓顯式能量模型終於追上隱式版本 | [2611.36846](https://arxiv.org/abs/2611.36846) | [CEqM](papers/2026/2026-12/CEqM/AI_Daily_CEqM.md) |
| ｜CoTAG（Code-space Training for Autoregressive Generation）：視覺自迴歸生成器不必「先渲染再評分」——把像素 rewar... | [2612.20154](https://arxiv.org/abs/2612.20154) | [CoTAG](papers/2026/2026-12/CoTAG/AI_Daily_CoTAG.md) |
| ｜Code as Pixels（CaP）：不改一個權重，把「精確控制」從潛在空間搬到像素空間——coding agent 在去噪中途寫 Python 改像素，凍結的 flow... | [2612.17346](https://arxiv.org/abs/2612.17346) | [CodeAsPixels](papers/2026/2026-12/CodeAsPixels/AI_Daily_CodeAsPixels.md) |
| ｜Dino Forcing Flow Models（DF）：不要替 DINO 再開一條 ODE——預測它，再用預測反過來條件化自己 | [2610.11751](https://arxiv.org/abs/2610.11751) | [DF](papers/2026/2026-12/DF/AI_Daily_DF.md) |
| ｜Denoising Predictive Coding（DPC）：把 teacher forcing 的梯度切一刀，讓影片生成模型變成可端到端訓練的隨機 JEPA | [2612.07941](https://arxiv.org/abs/2612.07941) | [DPC](papers/2026/2026-12/DPC/AI_Daily_DPC.md) |
| ｜Anchored and Aging（DeepSink）：next-scale 自回歸的注意力匯不是排水口，而是模型回讀自己過去的通道 | [2612.01437](https://arxiv.org/abs/2612.01437) | [DeepSink](papers/2026/2026-12/DeepSink/AI_Daily_DeepSink.md) |
| ｜EAAR（Entropy-Adaptive Acceptance Relaxation）：投機解碼放寬驗證時，別只問「機率夠高嗎」——先問「這個 token 在 targe... | [2612.09566](https://arxiv.org/abs/2612.09566) | [EAAR](papers/2026/2026-12/EAAR/AI_Daily_EAAR.md) |
| ｜FreeID（Calibrating Attention for Identity Preservation in IT2I Models）：統一注意力的模型「知道該看哪」... | [2612.43222](https://arxiv.org/abs/2612.43222) | [FreeID](papers/2026/2026-12/FreeID/AI_Daily_FreeID.md) |
| ｜GRAPE：免反轉 flow 編輯亂改原圖，錯在「兩支速度在不同狀態下評估」與「步長跟著噪聲排程而非編輯進度」——把兩個條件放到同一個 $s_i$ 上算 $u^{\rm G... | [2612.46980](https://arxiv.org/abs/2612.46980) | [GRAPE](papers/2026/2026-12/GRAPE/AI_Daily_GRAPE.md) |
| ｜HyperIsing：把 Ising 耦合交給 hypernetwork——離散代碼上的能量模型，與「排序損失就夠了」的可辨識性 | [2611.37755](https://arxiv.org/abs/2611.37755) | [HyperIsing](papers/2026/2026-12/HyperIsing/AI_Daily_HyperIsing.md) |
| ｜Image Key Steering：多模態 LLM 的文字→圖像注意力裡，Key 幾乎只剩「與輸入無關的先驗」，Value 卻一路累積個體資訊——把深層圖像 Key 的殘... | [2612.36056](https://arxiv.org/abs/2612.36056) | [ImageKeySteering](papers/2026/2026-12/ImageKeySteering/AI_Daily_ImageKeySteering.md) |
| ｜The Jacobian Energy Deficit in Generative Modeling：把「生成有多難」寫成一個數——noise→image 映射的伸縮能量 ... | [2612.27729](https://arxiv.org/abs/2612.27729) | [JE-Deficit](papers/2026/2026-12/JE-Deficit/AI_Daily_JE_Deficit.md) |
| ｜Where Safety Lives in Joint Attention：在 MM-DiT 的 joint attention 裡，不安全語義搭的是 K–V「內容專車」，... | [2612.34704](https://arxiv.org/abs/2612.34704) | [JointAttnSafety](papers/2026/2026-12/JointAttnSafety/AI_Daily_JointAttnSafety.md) |
| ｜LR-JEPA：把推理的每一步當成 action，用句子嵌入訓練一個 action-conditioned JEPA，再用 TD 學的能量頭在潛在空間「想像後果」——FSA... | [2612.35332](https://arxiv.org/abs/2612.35332) | [LR-JEPA](papers/2026/2026-12/LR-JEPA/AI_Daily_LR_JEPA.md) |
| ｜Likelihood Is Not Sample Quality：把「能量低＝樣本好」拆成「能量＋熵」，於是一個擬合出來的自由能 $F=E-\lambda S_{\rm l... | [2612.07252](https://arxiv.org/abs/2612.07252) | [Likelihood-FreeEnergy](papers/2026/2026-12/Likelihood-FreeEnergy/AI_Daily_Likelihood_FreeEnergy.md) |
| ｜Native View Attention（NVA）：把「每個影像區域只算一次」變成免訓練的線性注意力算子 | [2611.41443](https://arxiv.org/abs/2611.41443) | [NVA](papers/2026/2026-12/NVA/AI_Daily_NVA.md) |
| ｜PixelPrism：像素空間裡的「粗分支＋細節分支」——凍結的 512 像素擴散模型在低解析度決定語義，只有一個 250M 的輕量 prism 分支在 4×4 元素上加高... | [2612.27478](https://arxiv.org/abs/2612.27478) | [PixelPrism](papers/2026/2026-12/PixelPrism/AI_Daily_PixelPrism.md) |
| ｜Probabilistic Transformers（ProbFormer）：不改任何權重，讓凍結的 Transformer 自己回報「哪一個 token 不確定」 | [2612.05810](https://arxiv.org/abs/2612.05810) | [ProbFormer](papers/2026/2026-12/ProbFormer/AI_Daily_ProbFormer.md) |
| ｜ReVARE（Scale-Routed Residual VARE）：把「這個尺度新增了什麼」寫成殘差，只在概念進入的那幾個尺度上擦除 | [2612.18026](https://arxiv.org/abs/2612.18026) | [ReVARE](papers/2026/2026-12/ReVARE/AI_Daily_ReVARE.md) |
| ｜Rig Attention（RigAttn）：把相機標定寫進 RoPE 位置，讓凍結影片 Transformer 零訓練同步多鏡頭 | [2612.14551](https://arxiv.org/abs/2612.14551) | [RigAttn](papers/2026/2026-12/RigAttn/AI_Daily_RigAttn.md) |
| ｜SP-AR：把「全域 token 因果生成＋三級區域 token 平行預測」寫進同一個 1D 序列——ImageNet 256² 上 gFID 1.21，只需 19 個循序... | [2612.30465](https://arxiv.org/abs/2612.30465) | [SPAR](papers/2026/2026-12/SPAR/AI_Daily_SPAR.md) |
| ｜Short Hops, Long Plans：JEPA 世界模型的長程失敗有兩種，而解藥是「別讓潛在距離當尺」 | [2612.11606](https://arxiv.org/abs/2612.11606) | [Short-Hops](papers/2026/2026-12/Short-Hops/AI_Daily_Short_Hops.md) |
| ｜Sphere Encoders for One-Step Text-to-Image Generation（S3）：一步生成不必是蒸餾出來的——讓模型在球面上「把自己的四步... | [2612.06311](https://arxiv.org/abs/2612.06311) | [SphereEncoders](papers/2026/2026-12/SphereEncoders/AI_Daily_SphereEncoders.md) |
| ｜TACO-Zero：把多指令影片編輯變成逐區域注意力路由 | [2611.35430](https://arxiv.org/abs/2611.35430) | [TACO-Zero](papers/2026/2026-12/TACO-Zero/AI_Daily_TACO-Zero.md) |
| ｜TRACE：single-stream DiT 裡 text 與 image 共用 Q/K/V 投影，但可以「只改文字側的 K/V 輸入」——一個 bounded alig... | [2612.10653](https://arxiv.org/abs/2612.10653) | [TRACE](papers/2026/2026-12/TRACE/AI_Daily_TRACE.md) |
| ｜WorldFlow（States Before Pixels）：先把「世界狀態」在 V-JEPA 2.1 的原生表徵空間用球面 flow matching 生成出來，再在 ... | [2612.35523](https://arxiv.org/abs/2612.35523) | [WorldFlow](papers/2026/2026-12/WorldFlow/AI_Daily_WorldFlow.md) |

## 2026-11

| 論文 | arXiv | 解析 |
|---|---|---|
| ｜RL Post-Training in Diffusion Transformers Is Activation Steering | [2611.26627](https://arxiv.org/abs/2611.26627) | [ActivSteer](papers/2026/2026-11/ActivSteer/AI_Daily_ActivSteer.md) |
| Unlocking Any-Order Generation in Pretrained Autoregressive Image Models | [2610.39293](https://arxiv.org/abs/2610.39293) | [Any-Order-AR](papers/2026/2026-11/Any-Order-AR/AI_Daily_AnyOrder_AR.md) |
| ｜Expanding the Quality–Coverage Frontier with Competitive Flow Matching（CFM） | [2611.07055](https://arxiv.org/abs/2611.07055) | [CFM](papers/2026/2026-11/CFM/AI_Daily_CFM.md) |
| ｜Counterfactual World Models: JEPAs That Reason About "What If" | [2611.24778](https://arxiv.org/abs/2611.24778) | [CWM](papers/2026/2026-11/CWM/AI_Daily_CWM.md) |
| ｜Energy-Based Reasoners: Your Recurrent Reasoner Should Be an Energy-Based Model（EBR） | [2611.08977](https://arxiv.org/abs/2611.08977) | [EBR](papers/2026/2026-11/EBR/AI_Daily_EBR.md) |
| ｜Self-Supervised Collapse Prevention with Score-Based Entropy Maximization（EBReg） | [2611.11379](https://arxiv.org/abs/2611.11379) | [EBReg](papers/2026/2026-11/EBReg/AI_Daily_EBReg.md) |
| Focused Forcing: Content-Aware Per-Frame KV Selection for Efficient Autoregressive Vide... | [2605.18346](https://arxiv.org/abs/2605.18346) | [Focused-Forcing](papers/2026/2026-11/Focused-Forcing/AI_Daily_Focused_Forcing.md) |
| Frequency-Aware Flow Matching for High-Quality Image Generation | [2604.15521](https://arxiv.org/abs/2604.15521) | [FreqFlow](papers/2026/2026-11/FreqFlow/AI_Daily_FreqFlow.md) |
| ｜G-STAR: Group-Scaled Token Capacity for Deeply Compressed Autoregressive Generation | [2611.13004](https://arxiv.org/abs/2611.13004) | [G-STAR](papers/2026/2026-11/G-STAR/AI_Daily_G-STAR.md) |
| 論文基本資料 | [2611.30964](https://arxiv.org/abs/2611.30964) | [Graph2Scene](papers/2026/2026-11/Graph2Scene/AI_Daily_Graph2Scene.md) |
| Jeveration: System One Models Now Generate | [2611.24738](https://arxiv.org/abs/2611.24738) | [Jeveration](papers/2026/2026-11/Jeveration/AI_Daily_Jeveration.md) |
| ｜LEF-JEPA: Denoising-Trained Latent Energy Fields for Spatial Representation Learning | [2611.08989](https://arxiv.org/abs/2611.08989) | [LEF-JEPA](papers/2026/2026-11/LEF-JEPA/AI_Daily_LEF-JEPA.md) |
| ｜La-JEPA: Compact Robot Policies with Latent World Modeling | [2611.08156](https://arxiv.org/abs/2611.08156) | [La-JEPA](papers/2026/2026-11/La-JEPA/AI_Daily_La-JEPA.md) |
| ｜Scale as a Modality: Multi-Scale Pixel-Space Diffusion Transformers（MS-pDiT） | [2611.08802](https://arxiv.org/abs/2611.08802) | [MS-pDiT](papers/2026/2026-11/MS-pDiT/AI_Daily_MS-pDiT.md) |
| ｜Proving and Improving the Platonic Representation Hypothesis with JEPAs（PRH-JEPA） | [2610.39302](https://arxiv.org/abs/2610.39302) | [PRH-JEPA](papers/2026/2026-11/PRH-JEPA/AI_Daily_PRH_JEPA.md) |
| Training-Free Predictive Spatio-Temporal Token Pruning for Few-Step Autoregressive Vide... | [2611.07551](https://arxiv.org/abs/2611.07551) | [PreSTP](papers/2026/2026-11/PreSTP/AI_Daily_PreSTP.md) |
| 論文基本資料 | [2611.32736](https://arxiv.org/abs/2611.32736) | [Qwen-Image-HD](papers/2026/2026-11/Qwen-Image-HD/AI_Daily_Qwen_Image_HD.md) |
| What Remains in Sight? Autoregressive Video Decoding as Representation-Guided Context R... | [2611.04164](https://arxiv.org/abs/2611.04164) | [ReCR](papers/2026/2026-11/ReCR/AI_Daily_ReCR.md) |
| Residual Guidance for Real-Time Interactive Video Generation | [2611.32820](https://arxiv.org/abs/2611.32820) | [Residual-Guidance](papers/2026/2026-11/Residual-Guidance/AI_Daily_Residual_Guidance.md) |
| Generation as Reverse Encoding（RevFlow） | [2611.34782](https://arxiv.org/abs/2611.34782) | [RevFlow](papers/2026/2026-11/RevFlow/AI_Daily_RevFlow.md) |
| Guiding Visual Autoregressive Models through Spectrum Weakening（SWG） | [2511.22991](https://arxiv.org/abs/2511.22991) | [SWG](papers/2026/2026-11/SWG/AI_Daily_SWG.md) |
| 精選論文 | [2611.06838](https://arxiv.org/abs/2611.06838) | [Saccades-AR](papers/2026/2026-11/Saccades-AR/AI_Daily_Saccades_AR.md) |
| TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning | [2510.00739](https://arxiv.org/abs/2510.00739) | [TD-JEPA](papers/2026/2026-11/TD-JEPA/AI_Daily_TD_JEPA.md) |
| UMM-JEPA: Generative Pretraining via Masked Next-Scale Representation Prediction for Un... | [2611.18668](https://arxiv.org/abs/2611.18668) | [UMM-JEPA](papers/2026/2026-11/UMM-JEPA/AI_Daily_UMM_JEPA.md) |
| V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning | [2603.14482](https://arxiv.org/abs/2603.14482) | [V-JEPA-2.1](papers/2026/2026-11/V-JEPA-2.1/AI_Daily_V-JEPA_2_1.md) |
| Guidance as Variance Matching | [2611.34801](https://arxiv.org/abs/2611.34801) | [VMG](papers/2026/2026-11/VMG/AI_Daily_VMG.md) |
| ｜What kills v-prediction? A Patch-wise PCA Perspective on Pixel-Space Flow Matching（RiT） | [2611.12852](https://arxiv.org/abs/2611.12852) | [VPred-PCA](papers/2026/2026-11/VPred-PCA/AI_Daily_VPred_PCA.md) |
| 今日選讀：把快取誤差變成可回看的生成軌跡 | [2611.01846](https://arxiv.org/abs/2611.01846) | [Z-Cache](papers/2026/2026-11/Z-Cache/AI_Daily_Z_Cache.md) |
| 論文資料 | [2611.28402](https://arxiv.org/abs/2611.28402) | [plan-big-paint-small](papers/2026/2026-11/plan-big-paint-small/AI_Daily_Plan_Big_Paint_Small.md) |

## 2026-10

| 論文 | arXiv | 解析 |
|---|---|---|
| AReA：讓 Diffusion Transformer 的注意力視野隨去噪由全局收縮至局部 | [2610.17227](https://arxiv.org/abs/2610.17227) | [AReA](papers/2026/2026-10/AReA/AI_Daily_AReA.md) |
| ｜Attention-Scoped Guidance：把雙 CFG 的全域權重改成空間化，讓免訓練圖像編輯更少誤傷背景 | [2609.37492](https://arxiv.org/abs/2609.37492) | [ASG](papers/2026/2026-10/ASG/AI_Daily_ASG.md) |
| ATLAS: Attention-Guided Test-Time Latent Selection for Compositional Visual Autoregress... | [2610.25390](https://arxiv.org/abs/2610.25390) | [ATLAS](papers/2026/2026-10/ATLAS/AI_Daily_ATLAS.md) |
| ｜Exploring Attention Sinks in Text-to-Image Transformers：圖像生成 Transformer 的注意力匯，究竟是語義錨點... | [2610.13337](https://arxiv.org/abs/2610.13337) | [AttentionSinks](papers/2026/2026-10/AttentionSinks/AI_Daily_AttentionSinks.md) |
| ｜Custom Forcing：把主體身份寫進自回歸影片的 Persistent KV Cache | [2610.02914](https://arxiv.org/abs/2610.02914) | [CustomForcing](papers/2026/2026-10/CustomForcing/AI_Daily_CustomForcing.md) |
| Which Tokens to Merge? Diffusion Dynamics for Efficient Image Generation | [2610.22370](https://arxiv.org/abs/2610.22370) | [DaTMe](papers/2026/2026-10/DaTMe/AI_Daily_DaTMe.md) |
| DetNO——以行列式最大化做「整批多樣性」最佳化 | [2610.22267](https://arxiv.org/abs/2610.22267) | [DetNO](papers/2026/2026-10/DetNO/AI_Daily_DetNO.md) |
| Efficient and Training-Free Single-Image Diffusion Models | [2606.04299](https://arxiv.org/abs/2606.04299) | [Efficient-SID](papers/2026/2026-10/Efficient-SID/AI_Daily_Efficient_SID.md) |
| 今日唯一深讀 | [2610.28483](https://arxiv.org/abs/2610.28483) | [G-JEPA](papers/2026/2026-10/G-JEPA/AI_Daily_G_JEPA.md) |
| ｜Images Talk Back：抑制圖像生成 Transformer 的 Image-to-Text Feedback | [2610.13941](https://arxiv.org/abs/2610.13941) | [Images-Talk-Back](papers/2026/2026-10/Images-Talk-Back/AI_Daily_SFG.md) |
| ｜JEPA-TTT：讓 Latent World Model 在部署期間持續適應 Dynamics Shift | [2610.00722](https://arxiv.org/abs/2610.00722) | [JEPA-TTT](papers/2026/2026-10/JEPA-TTT/AI_Daily_JEPA_TTT.md) |
| ｜LaLa-World：用自然語言統一異質動作與視覺轉換的 JEPA 式世界模型 | [2610.27851](https://arxiv.org/abs/2610.27851) | [LaLa-World](papers/2026/2026-10/LaLa-World/AI_Daily_LaLa_World.md) |
| 今日候選與選擇 | [2610.26837](https://arxiv.org/abs/2610.26837) | [LocaLeJEPA](papers/2026/2026-10/LocaLeJEPA/AI_Daily_LocaLeJEPA.md) |
| MOSS-Image——讓開放式 Diffusion Transformer 讀懂長文本與版面 | [2610.23374](https://arxiv.org/abs/2610.23374) | [MOSS-Image](papers/2026/2026-10/MOSS-Image/AI_Daily_MOSS-Image.md) |
| ｜NAMVIS：把 Visual Autoregression 推進到幾何條件的多視角生成 | [2610.04722](https://arxiv.org/abs/2610.04722) | [NAMVIS](papers/2026/2026-10/NAMVIS/AI_Daily_NAMVIS.md) |
| Embedding Prediction Helps Image Generation | [2610.02203](https://arxiv.org/abs/2610.02203) | [NEPA-DiT](papers/2026/2026-10/NEPA-DiT/AI_Daily_NEPA_DiT.md) |
| Visual Autoregressive Generation with Next Token Imagination | [2610.36793](https://arxiv.org/abs/2610.36793) | [NTI](papers/2026/2026-10/NTI/AI_Daily_NTI.md) |
| One-to-More: High-Fidelity Training-Free Anomaly Generation with Attention Control | [2603.18093](https://arxiv.org/abs/2603.18093) | [O2MAG](papers/2026/2026-10/O2MAG/AI_Daily_O2MAG.md) |
| PixelUMM：把理解與生成放進同一條 raw-pixel backbone | [2609.38597](https://arxiv.org/abs/2609.38597) | [PixelUMM](papers/2026/2026-10/PixelUMM/AI_Daily_PixelUMM.md) |
| PoSTCache——讓 Diffusion Cache 從「預測」變成「可回頭修正」 | [2610.25664](https://arxiv.org/abs/2610.25664) | [PoSTCache](papers/2026/2026-10/PoSTCache/AI_Daily_PoSTCache.md) |
| Prism：以音視覺內容自適應稀疏注意力支援原生 2K 聯合影片—音訊生成 | [2610.05416](https://arxiv.org/abs/2610.05416) | [Prism](papers/2026/2026-10/Prism/AI_Daily_Prism.md) |
| ｜QuadTok：讓空間複雜度決定 Visual AR 的 token budget | [2610.10497](https://arxiv.org/abs/2610.10497) | [QuadTok](papers/2026/2026-10/QuadTok/AI_Daily_QuadTok.md) |
| Scaffold Then Internalize: Representation Injection for Diffusion Transformers | [2609.35292](https://arxiv.org/abs/2609.35292) | [REPI](papers/2026/2026-10/REPI/AI_Daily_REPI.md) |
| Read It Back: Pretrained MLLMs Are Zero-Shot Reward Models for Text-to-Image Generation | [2607.11886](https://arxiv.org/abs/2607.11886) | [Read-It-Back](papers/2026/2026-10/Read-It-Back/AI_Daily_Read_It_Back.md) |
| ｜SGF+：把自回歸影片生成的兩種角色拆成兩組梯度 | [2610.10429](https://arxiv.org/abs/2610.10429) | [SGF-Plus](papers/2026/2026-10/SGF-Plus/AI_Daily_SGF_Plus.md) |
| SJD-SV: Speculative Jacobi Decoding with Semantics Verification for Autoregressive Imag... | [2609.13245](https://arxiv.org/abs/2609.13245) | [SJD-SV](papers/2026/2026-10/SJD-SV/AI_Daily_SJD_SV.md) |
| SpecKCast——用頻譜 Kalman 預測替擴散模型分配計算 | [2610.26837](https://arxiv.org/abs/2610.26837) | [SpecKCast](papers/2026/2026-10/SpecKCast/AI_Daily_SpecKCast.md) |
| Speculative Forcing for Efficient Autoregressive Video Generation | [2610.22347](https://arxiv.org/abs/2610.22347) | [Speculative-Forcing](papers/2026/2026-10/Speculative-Forcing/AI_Daily_Speculative_Forcing.md) |
| Scaling Transformer Energy-based Models For High Quality Image Synthesis | [2610.31889](https://arxiv.org/abs/2610.31889) | [TEM](papers/2026/2026-10/TEM/AI_Daily_TEM.md) |
| 今日精選：TempoControl | [2510.02226](https://arxiv.org/abs/2510.02226) | [TempoControl](papers/2026/2026-10/TempoControl/AI_Daily_TempoControl.md) |
| ｜WA-JEPA：把 V-JEPA 改造成能預測未來、理解動作的 World-Action Model | [2608.20974](https://arxiv.org/abs/2608.20974) | [WA-JEPA](papers/2026/2026-10/WA-JEPA/AI_Daily_WA_JEPA.md) |

## 2026-09

| 論文 | arXiv | 解析 |
|---|---|---|
| ｜I Act Therefore I Am：動作條件何時足以讓 JEPA 學到因果機制？ | [2609.31161](https://arxiv.org/abs/2609.31161) | [A-JEPA](papers/2026/2026-09/A-JEPA/AI_Daily_A-JEPA.md) |
| AD-WM：讓 JEPA 世界模型真正分辨「不同動作會造成什麼」 | [2609.30264](https://arxiv.org/abs/2609.30264) | [AD-WM](papers/2026/2026-09/AD-WM/AI_Daily_AD-WM.md) |
| AcFlow：把文字條件變成可積分的 activation flow，讓 frozen DiT 具有連續、可泛化的控制軸 | [2609.10723](https://arxiv.org/abs/2609.10723) | [AcFlow](papers/2026/2026-09/AcFlow/AI_Daily_AcFlow.md) |
| AlignMorph：用顯式語義傳輸解決 Diffusion Image Morphing 的重影問題 | [2609.24330](https://arxiv.org/abs/2609.24330) | [AlignMorph](papers/2026/2026-09/AlignMorph/AI_Daily_AlignMorph.md) |
| Causal-JEPA：用物件級 latent masking 迫使世界模型學會互動 | [2602.11389](https://arxiv.org/abs/2602.11389) | [Causal-JEPA](papers/2026/2026-09/Causal-JEPA/AI_Daily_Causal_JEPA.md) |
| ChebBooster: Training-Free DiT Inference via Chebyshev-Inspired Extrapolation | [2608.23429](https://arxiv.org/abs/2608.23429) | [ChebBooster](papers/2026/2026-09/ChebBooster/AI_Daily_ChebBooster.md) |
| ｜DIAL：讓 DiT 內生注意力成為可控的多主體影片生成介面 | [2609.11507](https://arxiv.org/abs/2609.11507) | [DIAL](papers/2026/2026-09/DIAL/AI_Daily_DIAL.md) |
| Diagonal Attention：利用視覺 token 的對角稀疏加速 Visual Autoregressive Generation | [2609.19702](https://arxiv.org/abs/2609.19702) | [DiagonalAttention](papers/2026/2026-09/DiagonalAttention/AI_Daily_DiagonalAttention.md) |
| 今日精選：Edit-VAR — Taming Visual Autoregressive Model for Precise Video Editing | [2609.21268](https://arxiv.org/abs/2609.21268) | [Edit-VAR](papers/2026/2026-09/Edit-VAR/AI_Daily_Edit_VAR.md) |
| Training-Free Refinement of Flow Matching with Divergence-based Sampling | [2604.04646](https://arxiv.org/abs/2604.04646) | [FDS](papers/2026/2026-09/FDS/AI_Daily_FDS.md) |
| FlowInOne：把多模態生成改寫成視覺提示到圖像的單一 Flow | [2604.06757](https://arxiv.org/abs/2604.06757) | [FlowInOne](papers/2026/2026-09/FlowInOne/AI_Daily_FlowInOne.md) |
| Frame Guidance：不用重新訓練，讓少數關鍵影格控制整段影片 | [2506.07177](https://arxiv.org/abs/2506.07177) | [Frame-Guidance](papers/2026/2026-09/Frame-Guidance/AI_Daily_Frame_Guidance.md) |
| ：GEAR——讓 AR hidden state 承擔語義，重新分工離散 tokenizer 與生成器 | [2606.32039](https://arxiv.org/abs/2606.32039) | [GEAR](papers/2026/2026-09/GEAR/AI_Daily_GEAR.md) |
| ：Into the Rabbit Hull——DINO 的概念，為什麼可能不是一條線？ | [2510.08638](https://arxiv.org/abs/2510.08638) | [Into-the-Rabbit-Hull](papers/2026/2026-09/Into-the-Rabbit-Hull/AI_Daily_Into_the_Rabbit_Hull.md) |
| Logit Refiner：修正 Visual Autoregressive Model 的同尺度獨立採樣 | [2609.11804](https://arxiv.org/abs/2609.11804) | [Logit-Refiner](papers/2026/2026-09/Logit-Refiner/AI_Daily_Logit_Refiner.md) |
| MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation | [2609.01252](https://arxiv.org/abs/2609.01252) | [MeRoPE](papers/2026/2026-09/MeRoPE/AI_Daily_MeRoPE.md) |
| OAVC：把「在哪裡改」與「如何改」拆開的免訓練 Flow Editing | [2609.06288](https://arxiv.org/abs/2609.06288) | [OAVC](papers/2026/2026-09/OAVC/AI_Daily_OAVC.md) |
| Parallel Decoding Distillation：不要把多步生成壓成一個黑盒，而是一次預測多個平均速度 | [2607.26004](https://arxiv.org/abs/2607.26004) | [Parallel-Decoding-Distillation](papers/2026/2026-09/Parallel-Decoding-Distillation/AI_Daily_PDD.md) |
| Toward Physically Grounded JEPA World Models for Goal-Conditioned Robotic Planning | [2609.03565](https://arxiv.org/abs/2609.03565) | [PhysicallyGroundedJEPA](papers/2026/2026-09/PhysicallyGroundedJEPA/AI_Daily_PhysicallyGroundedJEPA.md) |
| PredErase——以 I-JEPA 預測先驗與 Flow-Matching Latent Guidance 實現免訓練物體及其陰影移除 | [2609.00956](https://arxiv.org/abs/2609.00956) | [PredErase](papers/2026/2026-09/PredErase/AI_Daily_PredErase.md) |
| QuantWM——KV Cache 壓縮其實是 Attention-Energy Fidelity 問題 | [2609.26425](https://arxiv.org/abs/2609.26425) | [QuantWM](papers/2026/2026-09/QuantWM/AI_Daily_QuantWM.md) |
| ReaDiT Guidance: Control for Image and Video Generation using Diffusion Transformer Fea... | [2609.04649](https://arxiv.org/abs/2609.04649) | [ReaDiT](papers/2026/2026-09/ReaDiT/AI_Daily_ReaDiT.md) |
| RefineEdit：讓 Generative Refinement Network 在生成過程中自己找出可編輯區域 | [2609.20633](https://arxiv.org/abs/2609.20633) | [RefineEdit](papers/2026/2026-09/RefineEdit/AI_Daily_RefineEdit.md) |
| RelightFormer：以生成式 Transformer 直接完成多視角物件重新打光 | [2609.07414](https://arxiv.org/abs/2609.07414) | [RelightFormer](papers/2026/2026-09/RelightFormer/AI_Daily_RelightFormer.md) |
| Unified Visual Safety Regulator：在 MM-DiT 內部限制有害資訊流 | [2606.06875](https://arxiv.org/abs/2606.06875) | [UVR](papers/2026/2026-09/UVR/AI_Daily_UVR.md) |
| 論文基本資訊 | [2609.23169](https://arxiv.org/abs/2609.23169) | [UltraTex](papers/2026/2026-09/UltraTex/AI_Daily_UltraTex.md) |
| VISTA: Test-Time Compositional Alignment for Visual Autoregressive Generation | [2608.22521](https://arxiv.org/abs/2608.22521) | [VISTA](papers/2026/2026-09/VISTA/AI_Daily_VISTA.md) |
| VL-JEPA：以語義嵌入預測取代 token 生成，讓 Vision-Language 模型具備選擇性解碼能力 | [2512.10942](https://arxiv.org/abs/2512.10942) | [VL-JEPA](papers/2026/2026-09/VL-JEPA/AI_Daily_VL_JEPA.md) |
| VibeToken：把解析度與 AR token budget 解耦的動態解析度視覺自回歸 | [2604.24885](https://arxiv.org/abs/2604.24885) | [VibeToken](papers/2026/2026-09/VibeToken/AI_Daily_VibeToken.md) |
| WISER：把零樣本圖像檢索改寫成「搜尋、驗證、反思」閉環 | [2602.23029](https://arxiv.org/abs/2602.23029) | [WISER](papers/2026/2026-09/WISER/AI_Daily_WISER.md) |

## 2026-08

| 論文 | arXiv | 解析 |
|---|---|---|
| Unveiling the Secret of AdaLN-Zero in Diffusion Transformer | [2608.09438](https://arxiv.org/abs/2608.09438) | [AdaLN-Zero](papers/2026/2026-08/AdaLN-Zero/AI_Daily_AdaLN_Zero.md) |
| Attribute Token Arithmetic：在 VAR 的文字條件空間裡做可解耦、可連續的屬性控制 | [2608.28082](https://arxiv.org/abs/2608.28082) | [Attribute-Token-Arithmetic](papers/2026/2026-08/Attribute-Token-Arithmetic/AI_Daily_ATA.md) |
| Chimera - Designing and Chinchilla-Scaling Hybrid Visual Diffusion Transformers | [2607.28611](https://arxiv.org/abs/2607.28611) | [Chimera](papers/2026/2026-08/Chimera/AI_Daily_Chimera.md) |
| On-Policy Self-Distillation in Diffusion Models | [2608.24646](https://arxiv.org/abs/2608.24646) | [DiffusionOPSD](papers/2026/2026-08/DiffusionOPSD/AI_Daily_DiffusionOPSD.md) |
| [Energy-Guided Flow Matching: 動態頻譜端點重塑像素級圖像生成軌跡](https://arxiv.org/abs/2608.05811) | [2608.05811](https://arxiv.org/abs/2608.05811) | [EG-FM](papers/2026/2026-08/EG-FM/AI_Daily_EG-FM.md) |
| ：EditMod——不要重建整張圖，而是在 VAR source state 上建模「編輯差分」 | [2608.09057](https://arxiv.org/abs/2608.09057) | [EditMod](papers/2026/2026-08/EditMod/AI_Daily_EditMod.md) |
| Explorative Modeling: Unlocking a Third Pretraining Axis and End-to-End Generation | [2607.27372](https://arxiv.org/abs/2607.27372) | [ExploratveModeling](papers/2026/2026-08/ExploratveModeling/AI_Daily_Explorative_Modeling.md) |
| FreqForcing: Autoregressive Long Video Generation via Spectral Self-Anchoring | [2607.27110](https://arxiv.org/abs/2607.27110) | [FreqForcing](papers/2026/2026-08/FreqForcing/AI_Daily_FreqForcing.md) |
| 今日精選：GATO-Vid——以解析式、免梯度推理控制影片中的物件位置 | [2608.13037](https://arxiv.org/abs/2608.13037) | [GATO-Vid](papers/2026/2026-08/GATO-Vid/AI_Daily_GATO-Vid.md) |
| HRDiT: Training-Free High-Resolution Image Generation with Off-the-Shelf Diffusion Tran... | [2608.07003](https://arxiv.org/abs/2608.07003) | [HRDiT](papers/2026/2026-08/HRDiT/AI_Daily_HRDiT.md) |
| Hydra-0：Action Flow for Generalist World Modeling and Control | [2608.18077](https://arxiv.org/abs/2608.18077) | [Hydra-0](papers/2026/2026-08/Hydra-0/AI_Daily_Hydra-0.md) |
| JoyAI-Video-Edit：以自迴歸擴散實現即時、開放式串流影片編輯 | [2608.03974](https://arxiv.org/abs/2608.03974) | [JoyAI-Video-Edit](papers/2026/2026-08/JoyAI-Video-Edit/AI_Daily_JoyAI_Video_Edit.md) |
| 今日精選：LeVJEPA——把 JEPA 的「反崩潰理論」搬進影片，並讓因果注意力成為編碼器本身的屬性 | [2608.27395](https://arxiv.org/abs/2608.27395) | [LeVJEPA](papers/2026/2026-08/LeVJEPA/AI_Daily_LeVJEPA.md) |
| 今日精選：LpWM——讓 JEPA 的世界模型學會「稀疏地表示動力學」 | [2608.22764](https://arxiv.org/abs/2608.22764) | [LpWM](papers/2026/2026-08/LpWM/AI_Daily_LpWM.md) |
| 今日結論 | [2608.20932](https://arxiv.org/abs/2608.20932) | [OccluRank](papers/2026/2026-08/OccluRank/AI_Daily_OccluRank.md) |
| 今日精選：Orthogonal JEPA | [2608.20065](https://arxiv.org/abs/2608.20065) | [Orthogonal-JEPA](papers/2026/2026-08/Orthogonal-JEPA/AI_Daily_Orthogonal_JEPA.md) |
| 論文基本資訊 | [2608.03991](https://arxiv.org/abs/2608.03991) | [PTC](papers/2026/2026-08/PTC/AI_Daily_PTC.md) |
| Rectify Then Diffuse: Disentangling Concepts Before Denoising Trajectory Unfolds | [2608.03135](https://arxiv.org/abs/2608.03135) | [RTD](papers/2026/2026-08/RTD/AI_Daily_RTD.md) |
| RTD 研究筆記 | [2608.03135](https://arxiv.org/abs/2608.03135) | [RTD](papers/2026/2026-08/RTD/research_notes.md) |
| 今日精選：Scaling Representation Diversity | [2608.12748](https://arxiv.org/abs/2608.12748) | [Representation-Diversity](papers/2026/2026-08/Representation-Diversity/AI_Daily_Representation_Diversity.md) |
| MLLM-Guided Semantic Correction for Text-to-Video Generation：讓擴散模型在生成途中自我檢查 | [2608.16513](https://arxiv.org/abs/2608.16513) | [SASMA](papers/2026/2026-08/SASMA/AI_Daily_SASMA.md) |
| 今日閱讀 | [2608.01990](https://arxiv.org/abs/2608.01990) | [SPARE](papers/2026/2026-08/SPARE/AI_Daily_SPARE.md) |
| Scalable Energy-Based Models via Adversarial Training: Unifying Discrimination and Gene... | [2510.13872](https://arxiv.org/abs/2510.13872) | [Scalable-EBM](papers/2026/2026-08/Scalable-EBM/AI_Daily_Scalable_EBM.md) |
| ：Semantic Steering——在 MM-DiT 內部以單一語義向量實現 Training-Free Concept Erasure | [2608.12829](https://arxiv.org/abs/2608.12829) | [Semantic-Steering](papers/2026/2026-08/Semantic-Steering/AI_Daily_Semantic_Steering.md) |
| Signed Rectified Flow - Negativity-Controlled Generation | [2607.18516](https://arxiv.org/abs/2607.18516) | [SignedRF](papers/2026/2026-08/SignedRF/AI_Daily_SignedRF.md) |
| ：SparsePR——把「可執行稀疏性」拆成 Support Partition 與 Residual Reconstruction | [2608.18484](https://arxiv.org/abs/2608.18484) | [SparsePR](papers/2026/2026-08/SparsePR/AI_Daily_SparsePR.md) |
| SynVAR——以空間—語義協同調制，讓 Visual Autoregressive 生成不再累積早期錯誤 | [2608.07948](https://arxiv.org/abs/2608.07948) | [SynVAR](papers/2026/2026-08/SynVAR/AI_Daily_SynVAR.md) |
| 今日精選 | [2608.26902](https://arxiv.org/abs/2608.26902) | [TetherMem](papers/2026/2026-08/TetherMem/AI_Daily_TetherMem.md) |
| UDT - Reconciling U-Nets and Diffusion Transformers with Data-Adaptive Token Reduction | [2608.01298](https://arxiv.org/abs/2608.01298) | [UDT](papers/2026/2026-08/UDT/AI_Daily_UDT.md) |
| UniJEPA: A Unified Joint-Embedding Predictive Architecture for Task-Agnostic Visual Wor... | [2608.07409](https://arxiv.org/abs/2608.07409) | [UniJEPA](papers/2026/2026-08/UniJEPA/AI_Daily_UniJEPA.md) |
| V-RAE：以凍結視覺表徵重思影片生成的潛在空間 | [2608.13556](https://arxiv.org/abs/2608.13556) | [V-RAE](papers/2026/2026-08/V-RAE/AI_Daily_V-RAE.md) |
| WithEveryone：把「每個人」變成可尋址的身份—佈局計畫，讓群像生成擴展到十人 | [2608.20336](https://arxiv.org/abs/2608.20336) | [WithEveryone](papers/2026/2026-08/WithEveryone/AI_Daily_WithEveryone.md) |
| ：Self-Corrected Image Generation with Explainable Latent Rewards | [2603.24965](https://arxiv.org/abs/2603.24965) | [xLARD](papers/2026/2026-08/xLARD/AI_Daily_xLARD.md) |

## 2026-07

| 論文 | arXiv | 解析 |
|---|---|---|
| Energy-Based Transformers are Scalable Learners and Thinkers | [2507.02092](https://arxiv.org/abs/2507.02092) | [2026-07-25-Energy-Based-Transformers](papers/2026/2026-07/2026-07-25-Energy-Based-Transformers.md) |
| Awakening Diffusion Transformers: Eliciting Stronger Generation and Understanding via M... | [2607.02968](https://arxiv.org/abs/2607.02968) | [2026-07-26-Awakening-Diffusion-Transformers](papers/2026/2026-07/2026-07-26-Awakening-Diffusion-Transformers.md) |
| dRAE: Representation Autoencoder with Hyper-Spherical Codes | [2607.22148](https://arxiv.org/abs/2607.22148) | [2026-07-27-dRAE](papers/2026/2026-07/2026-07-27-dRAE.md) |
| UniGen-AR: Unifying Visual Generation with Auto-Regressive Modeling | [2607.24157](https://arxiv.org/abs/2607.24157) | [2026-07-30-UniGen-AR](papers/2026/2026-07/2026-07-30-UniGen-AR.md) |
| SANA-Video 2.0: Hybrid Linear Attention with Attention Residuals for Efficient Video Ge... | [2607.21553](https://arxiv.org/abs/2607.21553) | [2026-07-31-SANA-Video-2.0](papers/2026/2026-07/2026-07-31-SANA-Video-2.0.md) |
| Appearance Pointers — Multimodal Region Control of Diffusion Transformers | [2607.19344](https://arxiv.org/abs/2607.19344) | [AppearancePointers](papers/2026/2026-07/AppearancePointers/AI_Daily_AppearancePointers.md) |
| Mage-Flow — 高效原生解析度圖像生成與編輯的緊湊基礎模型 | [2607.19064](https://arxiv.org/abs/2607.19064) | [Mage-Flow](papers/2026/2026-07/Mage-Flow/AI_Daily_Mage_Flow.md) |
| MrFlow — 訓練無關多解析度流匹配，實現 10 倍擴散模型加速 | [2607.01642](https://arxiv.org/abs/2607.01642) | [MrFlow](papers/2026/2026-07/MrFlow/AI_Daily_MrFlow.md) |
| SparVAR: 利用稀疏性實現視覺自迴歸模型的訓練無關加速 | [2602.04361](https://arxiv.org/abs/2602.04361) | [SparVAR](papers/2026/2026-07/SparVAR/AI_Daily_SparVAR.md) |
| SpheRoPE: Zero-Shot Optimization-Free 360° Panorama Generation with Spherical RoPE | [2606.32033](https://arxiv.org/abs/2606.32033) | [SpheRoPE](papers/2026/2026-07/SpheRoPE/SpheRoPE.md) |
| Text Template Tokens Are Implicit Semantic Registers in Diffusion Transformers | [2607.19139](https://arxiv.org/abs/2607.19139) | [TextTemplateTokens](papers/2026/2026-07/TextTemplateTokens/AI_Daily_TextTemplateTokens.md) |
| Twins — 學習預測具備 Focal Loss 的統一表示 (ICML 2026) | [2607.22531](https://arxiv.org/abs/2607.22531) | [Twins](papers/2026/2026-07/Twins/AI_Daily_Twins.md) |
| Twins 論文研究筆記 | [2607.22531](https://arxiv.org/abs/2607.22531) | [Twins](papers/2026/2026-07/Twins/research_notes.md) |
| VPG - 視覺自迴歸模型的前綴引導方法 | [2605.30317](https://arxiv.org/abs/2605.30317) | [VPG](papers/2026/2026-07/VPG/AI_Daily_VPG.md) |

## 2026-06

| 論文 | arXiv | 解析 |
|---|---|---|
| Channel-wise Vector Quantization (CVQ) 深度解析 | [2605.26089](https://arxiv.org/abs/2605.26089) | [2026-06-03-CVQ](papers/2026/2026-06/2026-06-03-CVQ.md) |
| Markovian Scale Prediction: 視覺自迴歸生成的馬可夫新紀元 | [2511.23334](https://arxiv.org/abs/2511.23334) | [2026-06-04-Markov-VAR](papers/2026/2026-06/2026-06-04-Markov-VAR.md) |
| 💡 Guiding a Diffusion Transformer with the Internal Dynamics of Itself (CVPR 2026 Highl... | [2512.24176](https://arxiv.org/abs/2512.24176) | [2026-06-05-Internal-Guidance](papers/2026/2026-06/2026-06-05-Internal-Guidance.md) |
| DDT - Decoupled Diffusion Transformer | [2504.05741](https://arxiv.org/abs/2504.05741) | [2026-06-07-DDT-Decoupled-Diffusion-Transformer](papers/2026/2026-06/2026-06-07-DDT-Decoupled-Diffusion-Transformer.md) |
| SeaCache: Spectral-Evolution-Aware Cache for Accelerating Diffusion Models | [2602.18993](https://arxiv.org/abs/2602.18993) | [2026-06-08-SeaCache](papers/2026/2026-06/2026-06-08-SeaCache.md) |
| Breaking the Lock-in: Diversifying Text-to-Image Generation via Representation Modulation | [2606.06813](https://arxiv.org/abs/2606.06813) | [2026-06-09-DAVE](papers/2026/2026-06/2026-06-09-DAVE.md) |
| HACK++: Towards More Effective Head-Aware Key-Value Compression for Efficient Visual Au... | [2606.08302](https://arxiv.org/abs/2606.08302) | [2026-06-10-HACK-plus-plus](papers/2026/2026-06/2026-06-10-HACK-plus-plus.md) |
| ：IDEAL - 深度對齊打造新一代離散表示自編碼器 | [2606.11096](https://arxiv.org/abs/2606.11096) | [IDEAL](papers/2026/2026-06/IDEAL/AI_Daily_IDEAL.md) |
| IDEAL 論文研究筆記 | — | [IDEAL](papers/2026/2026-06/IDEAL/research_notes.md) |
| OmniGen-AR 統一自迴歸多模態生成框架 | [2606.09156](https://arxiv.org/abs/2606.09156) | [OmniGen-AR](papers/2026/2026-06/OmniGen-AR/OmniGen-AR.md) |
| SSG - 無需訓練，用Token交換引導解放擴散模型潛力 | [2604.08048](https://arxiv.org/abs/2604.08048) | [SSG_Diffusion](papers/2026/2026-06/SSG_Diffusion/AI_Daily_SSG.md) |

## 2026-05

| 論文 | arXiv | 解析 |
|---|---|---|
| AlignVid: Taming Visual Dominance via Training-Free Attention Modulation in Text-guided... | [2512.01334](https://arxiv.org/abs/2512.01334) | [AlignVid](papers/2026/2026-05/AlignVid/AI_Daily_AlignVid.md) |
| Energy-Based Transformers are Scalable Learners and Thinkers | [2507.02092](https://arxiv.org/abs/2507.02092) | [EBT](papers/2026/2026-05/EBT/AI_Daily_EBT.md) |
| 先備知識：能量模型 (Energy-Based Models, EBMs) 核心概念與原理 | — | [EBT](papers/2026/2026-05/EBT/Energy_Based_Models_Prerequisite.md) |
| GRAM: Generative Recursive Reasoning | [2605.19376](https://arxiv.org/abs/2605.19376) | [GRAM](papers/2026/2026-05/GRAM/AI_Daily_GRAM.md) |
| Beyond Generative Priors: Minority Sampling with JEPA-Guided Diffusion | [2605.24631](https://arxiv.org/abs/2605.24631) | [JEPA-Guided-Diffusion](papers/2026/2026-05/JEPA-Guided-Diffusion/AI_Daily_JEPA_Guided_Diffusion.md) |
| When Does LeJEPA Learn a World Model? | [2605.26379](https://arxiv.org/abs/2605.26379) | [LeJEPA](papers/2026/2026-05/LeJEPA/AI_Daily_LeJEPA.md) |
| 今日閱讀：RiT: Vanilla Diffusion Transformers Suffice in Representation Space | [2605.21981](https://arxiv.org/abs/2605.21981) | [RiT](papers/2026/2026-05/RiT/AI_Daily_RiT.md) |
| Spectral-Energy Guided Attention (SEGA) | [2605.22668](https://arxiv.org/abs/2605.22668) | [SEGA](papers/2026/2026-05/SEGA/AI_Daily_SEGA.md) |
| SRC-Flow - Compact Semantic Representations Enable Normalizing Flows for Image Generation | [2605.18267](https://arxiv.org/abs/2605.18267) | [SRC-Flow](papers/2026/2026-05/SRC-Flow/AI_Daily_SRC-Flow.md) |
| Text-Conditional JEPA for Learning Semantically Rich Visual Representations | [2605.03245](https://arxiv.org/abs/2605.03245) | [TC-JEPA](papers/2026/2026-05/TC-JEPA/AI_Daily_TC-JEPA.md) |
| VAGS: Velocity Adaptive Guidance Scale for Image Editing and Generation | [2605.15661](https://arxiv.org/abs/2605.15661) | [VAGS](papers/2026/2026-05/VAGS/AI_Daily_VAGS.md) |
| 核心貢獻與創新點 | [2605.01220](https://arxiv.org/abs/2605.01220) | [VIAR](papers/2026/2026-05/VIAR/AI_Daily_VIAR.md) |
| VPG — 2026-05-28：Visual Prefix Guidance 視覺前綴引導，免訓練對抗自回歸曝光偏差，解鎖超強 compositional 生成 (NUS ... | [2605.30317](https://arxiv.org/abs/2605.30317) | [VPG](papers/2026/2026-05/VPG/AI_Daily_VPG.md) |

## 2026-04

| 論文 | arXiv | 解析 |
|---|---|---|
| Attention Frequency Modulation (AFM) | [2603.28114](https://arxiv.org/abs/2603.28114) | [AFM](papers/2026/2026-04/AFM/AI_Daily_AFM.md) |
| FIA-Edit (Frequency-Interactive Attention for Efficient and High-Fidelity Inversion-Fre... | [2412.08629](https://arxiv.org/abs/2412.08629) | [FIA-Edit](papers/2026/2026-04/FIA-Edit/AI_Daily_FIA-Edit.md) |
| HAM - A Training-Free Style Transfer Approach via Heterogeneous Attention Modulation fo... | [2603.24043](https://arxiv.org/abs/2603.24043) | [HAM](papers/2026/2026-04/HAM/AI_Daily_HAM.md) |
| MAST - Mask-Guided Attention Mass Allocation for Training-Free Multi-Style Transfer | [2604.12281](https://arxiv.org/abs/2604.12281) | [MAST](papers/2026/2026-04/MAST/AI_Daily_MAST.md) |
| SHIFT: Steering Hidden Intermediates in Flow Transformers | [2604.09213](https://arxiv.org/abs/2604.09213) | [SHIFT](papers/2026/2026-04/SHIFT/AI_Daily_SHIFT.md) |

## 2026-03

| 論文 | arXiv | 解析 |
|---|---|---|
| 論文研讀報告 | [2603.09657](https://arxiv.org/abs/2603.09657) | [2026-03-12-KV-Lock-and-RAISE](papers/2026/2026-03/2026-03-12-KV-Lock-and-RAISE.md) |
| A Training-Free Style-aligned Image Generation with Scale-wise Autoregressive Model | [2504.06144](https://arxiv.org/abs/2504.06144) | [2026-03-13-Scale-wise-Autoregressive-Style-Aligned](papers/2026/2026-03/2026-03-13-Scale-wise-Autoregressive-Style-Aligned.md) |
| 論文基本資訊 | [2603.19157](https://arxiv.org/abs/2603.19157) | [ADAPT](papers/2026/2026-03/ADAPT/AI_Daily_ADAPT.md) |
| Anchor Token Matching (ATM) - 突破自迴歸模型的免訓練圖像編輯瓶頸 | [2504.10434](https://arxiv.org/abs/2504.10434) | [ATM-ISLock](papers/2026/2026-03/ATM-ISLock/AI_Daily_ATM-ISLock.md) |
| ：AlignVAR - 實現全域一致性的視覺自回歸圖像超解析度 | [2501.18993](https://arxiv.org/abs/2501.18993) | [AlignVAR](papers/2026/2026-03/AlignVAR/AI_Daily_AlignVAR.md) |
| 論文標題：Guiding Diffusion Models with Semantically Degraded Conditions (CDG) | [2603.10780](https://arxiv.org/abs/2603.10780) | [CDG](papers/2026/2026-03/CDG/AI_Daily_CDG.md) |
| 今日閱讀 | [2507.13984](https://arxiv.org/abs/2507.13984) | [CSD-VAR](papers/2026/2026-03/CSD-VAR/AI_Daily_CSD-VAR.md) |
| Delta-K: Boosting Multi-Instance Generation via Cross-Attention Augmentation | [2603.10210](https://arxiv.org/abs/2603.10210) | [Delta-K](papers/2026/2026-03/Delta-K/AI_Daily_Delta-K.md) |
| 雙維度協同控制應用場景案例分析 | [2602.09268](https://arxiv.org/abs/2602.09268) | [Dual_Dimensional_Control_Scenarios](papers/2026/2026-03/Dual_Dimensional_Control_Scenarios/AI_Daily_Dual_Dimensional_Control_Scenarios.md) |
| Just-in-Time (JiT) - 免訓練的 Diffusion Transformers 空間加速框架 | [2603.10744](https://arxiv.org/abs/2603.10744) | [JiT](papers/2026/2026-03/JiT/AI_Daily_JiT.md) |
| Layer-wise Instance Binding for Regional and Occlusion Control in Text-to-Image Diffusi... | [2603.05769](https://arxiv.org/abs/2603.05769) | [LayerBind](papers/2026/2026-03/LayerBind/AI_Daily_LayerBind.md) |
| MVAR: 用馬可夫假設重塑視覺自回歸，以線性複雜度實現高效圖像生成 | [2505.12742](https://arxiv.org/abs/2505.12742) | [MVAR](papers/2026/2026-03/MVAR/AI_Daily_MVAR.md) |
| Modulation Guidance 與 Training-Free Attention Modulation 系列論文深度比較 | — | [Modulation_Guidance_Comparison](papers/2026/2026-03/Modulation_Guidance_Comparison/AI_Daily_Modulation_Guidance_Comparison.md) |
| PixelRush - 20秒產出4K高解析度圖像的單步擴散模型 | [2602.12769](https://arxiv.org/abs/2602.12769) | [PixelRush](papers/2026/2026-03/PixelRush/AI_Daily_PixelRush.md) |
| Rethinking Global Text Conditioning in Diffusion Transformers | [2602.09268](https://arxiv.org/abs/2602.09268) | [Rethinking_Global_Text_Conditioning](papers/2026/2026-03/Rethinking_Global_Text_Conditioning/AI_Daily_Rethinking_Global_Text_Conditioning.md) |
| SCALAR - 解鎖VAR模型的可控生成，注入尺度感知新思路 | [2507.19946](https://arxiv.org/abs/2507.19946) | [SCALAR](papers/2026/2026-03/SCALAR/AI_Daily_SCALAR.md) |
| Self-Supervised Flow Matching for Scalable Multi-Modal Synthesis | [2603.06507](https://arxiv.org/abs/2603.06507) | [SelfFlow](papers/2026/2026-03/SelfFlow/AI_Daily_SelfFlow.md) |
| StepVAR: 無需訓練，用結構與紋理引導VAR模型剪枝，實現高效推理 | [2603.01757](https://arxiv.org/abs/2603.01757) | [StepVAR](papers/2026/2026-03/StepVAR/AI_Daily_StepVAR.md) |
| StyleGallery - Training-free and Semantic-aware Personalized Style Transfer | [2603.10354](https://arxiv.org/abs/2603.10354) | [StyleGallery](papers/2026/2026-03/StyleGallery/AI_Daily_StyleGallery.md) |
| TAUE: Training-free Noise Transplant and Cultivation Diffusion Model | [2511.02580](https://arxiv.org/abs/2511.02580) | [TAUE](papers/2026/2026-03/TAUE/AI_Daily_TAUE.md) |
| The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Ste... | [2603.17998](https://arxiv.org/abs/2603.17998) | [TextEmbeddingSteering](papers/2026/2026-03/TextEmbeddingSteering/AI_Daily_TextEmbeddingSteering.md) |
| 核心貢獻與創新點 | [2509.23919](https://arxiv.org/abs/2509.23919) | [TokenPainter](papers/2026/2026-03/TokenPainter/AI_Daily_TokenPainter.md) |

## 2026-02

| 論文 | arXiv | 解析 |
|---|---|---|
| ARPG - 解鎖隨機並行解碼的自回歸圖像生成新境界 | [2404.02905](https://arxiv.org/abs/2404.02905) | [ARPG](papers/2026/2026-02/ARPG/AI_Daily_ARPG.md) |
| Autoregressive Image Generation with Masked Bit Modeling (BAR) 論文深度解析 | [2602.09024](https://arxiv.org/abs/2602.09024) | [BAR](papers/2026/2026-02/BAR/AI_Daily_BAR.md) |
| BitDance - 用二元 Token 擴展自回歸生成模型的新篇章 | [2602.14041](https://arxiv.org/abs/2602.14041) | [BitDance](papers/2026/2026-02/BitDance/AI_Daily_BitDance.md) |
| ：雙通道注意力引導，實現無需訓練的圖像編輯 | [2602.18022](https://arxiv.org/abs/2602.18022) | [DCAG](papers/2026/2026-02/DCAG/AI_Daily_DCAG.md) |
| DIAMOND - 無需訓練，用直接推論修正 Flow Matching 模型中的生成瑕疵 | [2602.00883](https://arxiv.org/abs/2602.00883) | [DIAMOND](papers/2026/2026-02/DIAMOND/AI_Daily_DIAMOND.md) |
| EchoGen - 當視覺自回歸模型遇上主體驅動生成，實現高效零樣本合成 | [2509.26127](https://arxiv.org/abs/2509.26127) | [EchoGen](papers/2026/2026-02/EchoGen/AI_Daily_EchoGen.md) |
| FusionEdit - 無需訓練，實現語義融合與注意力調製的圖像編輯新境界 | [2602.08725](https://arxiv.org/abs/2602.08725) | [FusionEdit](papers/2026/2026-02/FusionEdit/AI_Daily_FusionEdit.md) |
| HSI-VAR - 當視覺自回歸遇上高光譜，開啟影像修復新篇章 | [2602.00749](https://arxiv.org/abs/2602.00749) | [HSI-VAR](papers/2026/2026-02/HSI-VAR/AI_Daily_HSI-VAR.md) |
| LapFlow - 當拉普拉斯金字塔遇上流匹配，實現高效多尺度圖像生成 | [2602.19461](https://arxiv.org/abs/2602.19461) | [LapFlow](papers/2026/2026-02/LapFlow/AI_Daily_LapFlow.md) |
| Light Forcing - 無需訓練，用稀疏注意力為自回歸影片擴散模型按下加速鍵 | [2602.04789](https://arxiv.org/abs/2602.04789) | [Light_Forcing](papers/2026/2026-02/Light_Forcing/AI_Daily_Light_Forcing.md) |
| Look-Ahead and Look-Back Flows - 無需訓練的軌跡平滑化圖像生成 | [2602.09449](https://arxiv.org/abs/2602.09449) | [Look_Ahead_Look_Back_Flows](papers/2026/2026-02/Look_Ahead_Look_Back_Flows/AI_Daily_Look_Ahead_Look_Back_Flows.md) |
| NOVA - 無需訓練，用熵引導VAR模型實現自適應加速 | [2602.01345](https://arxiv.org/abs/2602.01345) | [NOVA](papers/2026/2026-02/NOVA/AI_Daily_NOVA.md) |
| PTQ4ARVG - 無需訓練，為自回歸視覺生成模型量身打造的量化框架 | [2601.21238](https://arxiv.org/abs/2601.21238) | [PTQ4ARVG](papers/2026/2026-02/PTQ4ARVG/AI_Daily_PTQ4ARVG.md) |
| RFC - 運用輸出入關係加速DiT，實現更準確的特徵快取 | [2407.19858](https://arxiv.org/abs/2407.19858) | [RFC](papers/2026/2026-02/RFC/AI_Daily_RFC.md) |
| DiT條件嵌入中的隱藏語義瓶頸 (ICLR 2026) | [2602.21596](https://arxiv.org/abs/2602.21596) | [Semantic_Bottleneck](papers/2026/2026-02/Semantic_Bottleneck/AI_Daily_Semantic_Bottleneck.md) |
| SparVAR - 無需訓練，探索視覺自回歸模型中的稀疏性以實現高效加速 | [2602.04361](https://arxiv.org/abs/2602.04361) | [SparVAR](papers/2026/2026-02/SparVAR/AI_Daily_SparVAR.md) |
| VAREdit - 指令引導圖像編輯的VAR新標竿 | [2508.15772](https://arxiv.org/abs/2508.15772) | [VAREdit](papers/2026/2026-02/VAREdit/AI_Daily_VAREdit.md) |

## 2026-01

| 論文 | arXiv | 解析 |
|---|---|---|
| AR-Omni - 邁向純自回歸的「Any-to-Any」多模態生成 | [2601.17761](https://arxiv.org/abs/2601.17761) | [AR-Omni](papers/2026/2026-01/AR-Omni/AI_Daily_AR-Omni.md) |
| Alterbute - 編輯物體內在屬性的新篇章 | [2601.10714](https://arxiv.org/abs/2601.10714) | [Alterbute](papers/2026/2026-01/Alterbute/AI_Daily_Alterbute.md) |
| Decentralized Autoregressive Generation - 當自回歸遇上流匹配與去中心化 | [2601.03184](https://arxiv.org/abs/2601.03184) | [Decentralized_AR](papers/2026/2026-01/Decentralized_AR/AI_Daily_Decentralized_AR.md) |
| DreamVAR - 當VAR遇上強化學習，實現高保真主體驅動圖像生成 | [2308.06721](https://arxiv.org/abs/2308.06721) | [DreamVAR](papers/2026/2026-01/DreamVAR/AI_Daily_DreamVAR.md) |
| FAM Diffusion - 頻率與注意力調製實現高效高解析度圖像生成 | [2403.17377](https://arxiv.org/abs/2403.17377) | [FAM_Diffusion](papers/2026/2026-01/FAM_Diffusion/AI_Daily_FAM_Diffusion.md) |
| FlexVAR - 擺脫殘差預測，實現靈活高效的視覺自回歸生成 | [2502.20313](https://arxiv.org/abs/2502.20313) | [FlexVAR](papers/2026/2026-01/FlexVAR/AI_Daily_FlexVAR.md) |
| LooseRoPE - 內容感知注意力操控，實現無縫語義融合 | [2601.05127](https://arxiv.org/abs/2601.05127) | [LooseRoPE](papers/2026/2026-01/LooseRoPE/AI_Daily_LooseRoPE.md) |
| MMD Guidance - 無需訓練，實現擴散模型的分佈自適應 | [2601.08379](https://arxiv.org/abs/2601.08379) | [MMD-Guidance](papers/2026/2026-01/MMD-Guidance/AI_Daily_MMD-Guidance.md) |
| Mirai - 讓自回歸視覺生成擁有「預見未來」的能力 | [2601.14671](https://arxiv.org/abs/2601.14671) | [Mirai](papers/2026/2026-01/Mirai/AI_Daily_Mirai.md) |
| PackCache - 無需訓練，加速統一自回歸影片生成的新方法 | [2601.04359](https://arxiv.org/abs/2601.04359) | [PackCache](papers/2026/2026-01/PackCache/AI_Daily_PackCache.md) |
| RAE - 當擴散模型遇上自回歸，Yann LeCun帶隊挑戰VAE霸權 | [2601.16208](https://arxiv.org/abs/2601.16208) | [RAE](papers/2026/2026-01/RAE/AI_Daily_RAE.md) |
| ResTok - 讓視覺自回歸模型「重拾視覺」，實現高效高保真生成 | [2601.03955](https://arxiv.org/abs/2601.03955) | [ResTok](papers/2026/2026-01/ResTok/AI_Daily_ResTok.md) |
| SSG - 無需訓練，用尺度空間引導解放 VAR 模型潛力 | [2602.05534](https://arxiv.org/abs/2602.05534) | [SSG](papers/2026/2026-01/SSG/AI_Daily_SSG.md) |
| Sissi - 無需訓練，透過語義-風格整合實現零樣本風格引導的圖像生成 | [2601.06605](https://arxiv.org/abs/2601.06605) | [Sissi](papers/2026/2026-01/Sissi/AI_Daily_Sissi.md) |
| SoftCFG - 無需訓練，用不確定性引導穩定視覺自回歸模型 | [2410.09347](https://arxiv.org/abs/2410.09347) | [SoftCFG](papers/2026/2026-01/SoftCFG/AI_Daily_SoftCFG.md) |
| TP-Blend - 融合雙提示注意力配對，實現擴散模型中精確的物體風格融合 | [2601.08011](https://arxiv.org/abs/2601.08011) | [TP-Blend](papers/2026/2026-01/TP-Blend/AI_Daily_TP-Blend.md) |
| ToProVAR - 基於注意力熵的視覺自回歸模型高效優化新框架 | [2404.02905](https://arxiv.org/abs/2404.02905) | [ToProVAR](papers/2026/2026-01/ToProVAR/AI_Daily_ToProVAR.md) |
| 揭秘MMDiT Blocks：無需訓練即可分析與增強文本條件擴散模型 | [2601.02211](https://arxiv.org/abs/2601.02211) | [Unraveling_MMDiT](papers/2026/2026-01/Unraveling_MMDiT/AI_Daily_Unraveling_MMDiT.md) |
| 解旋 RoPE：為 DiT 中的共享注意力機制引入頻率控制 | [2602.05013](https://arxiv.org/abs/2602.05013) | [Untwisting_RoPE](papers/2026/2026-01/Untwisting_RoPE/AI_Daily_Untwisting_RoPE.md) |
| VAR-LIDE - 視覺自回歸與VLM結合，開創零參考圖像修復新紀元 | [2511.18591](https://arxiv.org/abs/2511.18591) | [VAR-LIDE](papers/2026/2026-01/VAR-LIDE/AI_Daily_VAR-LIDE.md) |
| VAR-Scaling - 探索視覺自回歸模型的推理時縮放新策略 | [2601.07293](https://arxiv.org/abs/2601.07293) | [VAR-Scaling](papers/2026/2026-01/VAR-Scaling/AI_Daily_VAR-Scaling.md) |
| VAR RL Done Right - 解決視覺自回歸生成中的異步策略衝突 | [2601.02256](https://arxiv.org/abs/2601.02256) | [VAR_RL_Done_Right](papers/2026/2026-01/VAR_RL_Done_Right/AI_Daily_VAR_RL_Done_Right.md) |
| VideoAR - 結合Next-Frame與Next-Scale預測的自回歸影片生成新篇章 | [2601.05966](https://arxiv.org/abs/2601.05966) | [VideoAR](papers/2026/2026-01/VideoAR/AI_Daily_VideoAR.md) |
| iFSQ - 一行代碼統一AR與Diffusion，實現高效圖像生成 | [2601.17124](https://arxiv.org/abs/2601.17124) | [iFSQ](papers/2026/2026-01/iFSQ/AI_Daily_iFSQ.md) |

## 2025-03

| 論文 | arXiv | 解析 |
|---|---|---|
| AREdit - 無需訓練的VAR圖像編輯新篇章 | [2503.23897](https://arxiv.org/abs/2503.23897) | [AREdit](papers/2025/2025-03/AREdit/AI_Daily_AREdit.md) |

## 2025-01

| 論文 | arXiv | 解析 |
|---|---|---|
| DiverseVAR - 解放視覺自回歸模型的多樣性潛能 | [2511.17074](https://arxiv.org/abs/2511.17074) | [DiverseVAR](papers/2025/2025-01/DiverseVAR/AI_Daily_DiverseVAR.md) |
| EditAR - 統一條件圖像生成的自回歸新篇章 | [2406.06525](https://arxiv.org/abs/2406.06525) | [EditAR](papers/2025/2025-01/EditAR/AI_Daily_EditAR.md) |
| JanusFlow - 融合自回歸與 Rectified Flow 的統一多模態新典範 | [2209.03003](https://arxiv.org/abs/2209.03003) | [JanusFlow](papers/2025/2025-01/JanusFlow/AI_Daily_JanusFlow.md) |
| Multimodal Autoregressive Pre-training of Large Vision Encoders | [2303.15343](https://arxiv.org/abs/2303.15343) | [Multimodal_AR_Vision_Encoders](papers/2025/2025-01/Multimodal_AR_Vision_Encoders/AI_Daily_Multimodal_AR_Vision_Encoders.md) |
| RadAR - 從序列到空間，重排序自回歸實現高效視覺生成 | [2512.24639](https://arxiv.org/abs/2512.24639) | [RadAR](papers/2025/2025-01/RadAR/AI_Daily_RadAR.md) |
| Visual Autoregressive Modelling for Monocular Depth Estimation | [2512.22653](https://arxiv.org/abs/2512.22653) | [VAR_Depth_Estimation](papers/2025/2025-01/VAR_Depth_Estimation/AI_Daily_VAR_Depth_Estimation.md) |

## 2024-12

| 論文 | arXiv | 解析 |
|---|---|---|
| FlowAR - 當尺度自回歸遇上流匹配，圖像生成的新篇章 | [2412.15205](https://arxiv.org/abs/2412.15205) | [FlowAR](papers/2024/2024-12/FlowAR/AI_Daily_FlowAR.md) |

## 2024-11

| 論文 | arXiv | 解析 |
|---|---|---|
| 論文基本信息 | [2512.15657](https://arxiv.org/abs/2512.15657) | [SoFlow](papers/2024/2024-11/SoFlow/AI_Daily_SoFlow.md) |

## 2023-01

| 論文 | arXiv | 解析 |
|---|---|---|
| ZestGuide - 零樣本空間佈局條件下的文本到圖像擴散模型 | [2306.13754](https://arxiv.org/abs/2306.13754) | [ZestGuide](papers/2023/2023-01/ZestGuide/AI_Daily_ZestGuide.md) |
