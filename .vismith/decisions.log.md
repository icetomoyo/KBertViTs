# 设计决策记录

| 日期 | 决策 | 理由 | 替代方案 |
|---|---|---|---|
| 2026-12-21 | 初始化 contract（product-type marketing-site / palette swiss-mono (极净瑞士白) / surface clean-layered / typography swiss-precision） | Vismith init；与 KodaX-AI 兄弟项目 KVoice 对齐浅色工程规格书家族基线 | 从零建立 |
| 2026-12-21 | 方向抽签指派 #3《瑞士精密声学白皮书（Swiss Acoustic Spec Sheet）》 | key=7c649f9037ac3347；命中 hm-theme-material、hm-signature-variety、hm-screen-budget、slop-signs-copy-hero、craft-floor-visual；换名测试通过（133.81 MiB INT8+FP16/F0-FP32 权重标尺 + 10-Step OT-CFM → 24kHz HiFTNet 波形轨 + 单源 JS G2P 零 Python 运行时换产品即失效） | builds.json（模型首选 #1 录音棚母带母盘；候选含 #2 纯黑电光声学引擎 cobalt-noir、#4 暖石声学工艺手册 warm-studio、#5 暖炭母带暗室 warm-charcoal、#6 焦橘开发者声学工坊 tangerine-craft） |
| 2026-12-21 | 用户最终确认双主题方案：浅色 #3 瑞士精密声学白皮书（swiss-mono）+ 深色 #5 暖炭母带暗室（warm-charcoal，#12110F / #1B1917 / #E09B58），并在基准图中加入同机 MOSS-TTS-Nano-INT8 对比 | 用户审阅 11 张三平台渲染设计图并实听 A/B 样本后拍板；暖炭铜兼具母带室声学温度并与 KVoice 电伏黄形成清晰产品线区分 | 深色 A（cobalt-noir 纯黑电光蓝） |
