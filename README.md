<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-45-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8888+-orange?style=for-the-badge&logo=academia)](data/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/AtharvaDomale/Daily-HuggingFace-AI-Papers?style=social)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/stargazers)

**Automatically updated every day at 00:00 UTC** ⏰

[📊 View Data](data/) | [🔍 Latest Papers](data/latest.json) | [📅 Archives](#-historical-archives) | [⭐ Star This Repo](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers)

</div>

---

## 🎯 Why This Repo?

- ✅ **Saves 30+ minutes** of daily paper hunting
- ✅ **Organized archives** - daily, weekly, and monthly snapshots
- ✅ **Direct links** to arXiv, PDFs, and GitHub repositories
- ✅ **Machine-readable JSON** format for easy integration
- ✅ **Zero maintenance** - fully automated via GitHub Actions
- ✅ **Historical data** - track AI research trends over time

---

## 🚀 Who Is This For?

<table>
<tr>
<td align="center">🔬<br/><b>Researchers</b><br/>Stay current with latest developments</td>
<td align="center">💼<br/><b>ML Engineers</b><br/>Discover SOTA techniques</td>
<td align="center">📚<br/><b>Students</b><br/>Learn from cutting-edge research</td>
</tr>
<tr>
<td align="center">🏢<br/><b>Companies</b><br/>Track AI trends & competition</td>
<td align="center">📰<br/><b>Content Creators</b><br/>Find topics for blogs & videos</td>
<td align="center">🤖<br/><b>AI Enthusiasts</b><br/>Explore the latest in AI</td>
</tr>
</table>

---

## ⚡ Quick Start

### 1️⃣ Get Today's Papers (cURL)

```bash
curl https://raw.githubusercontent.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/main/data/latest.json
```

### 2️⃣ Python Integration

```python
import requests
import pandas as pd

# Load latest papers
url = "https://raw.githubusercontent.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/main/data/latest.json"
papers = requests.get(url).json()

# Convert to DataFrame for analysis
df = pd.DataFrame(papers)
print(f"📚 Today's papers: {len(df)}")

# Filter by stars
trending = df[df['stars'].astype(int) > 10]
print(f"🔥 Trending papers: {len(trending)}")
```

### 3️⃣ JavaScript/Node.js

```javascript
const fetch = require('node-fetch');

async function getTodaysPapers() {
  const response = await fetch(
    'https://raw.githubusercontent.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/main/data/latest.json'
  );
  const papers = await response.json();
  
  console.log(`📚 Found ${papers.length} papers today!`);
  papers.forEach(paper => {
    console.log(`\n📄 ${paper.title}`);
    console.log(`⭐ ${paper.stars} stars`);
    console.log(`🔗 ${paper.details.arxiv_page_url}`);
  });
}

getTodaysPapers();
```

---

## 📈 Statistics

<table>
<tr>
<td align="center"><b>📄 Today</b><br/><font size="5">45</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">111</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">495</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8888+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 09, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09708) • [📄 arXiv](https://arxiv.org/abs/2612.09708) • [📥 PDF](https://arxiv.org/pdf/2612.09708)

**💻 Code:** [⭐ Code](https://github.com/zgcagi/ZGCM-1.5) • [⭐ Code](https://github.com/huggingface)

> In the era of big benchmarks, new leaderboards drop constantly and often saturate within three months. Every benchmark reflects researchers' vision of the frontier and AGI—so if a model maxes out every benchmark, is that AGI? To study the gains an...

</details>

<details>
<summary><b>2. Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model</b> ⭐ 757</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12517) • [📄 arXiv](https://arxiv.org/abs/2612.12517) • [📥 PDF](https://arxiv.org/pdf/2612.12517)

**💻 Code:** [⭐ Code](https://github.com/adventists-ai/sophon-realtime) • [⭐ Code](https://github.com/huggingface)

> Sophon-Realtime v2 starts talking about half a second after you stop, while a private reasoning stream (the "executive producer") keeps working and the spoken stream (the "anchor") reads whatever reasoning has arrived. The key piece is a commitmen...

</details>

<details>
<summary><b>3. RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research</b> ⭐ 217</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12838) • [📄 arXiv](https://arxiv.org/abs/2612.12838) • [📥 PDF](https://arxiv.org/pdf/2612.12838)

**💻 Code:** [⭐ Code](https://github.com/aiming-lab/RSI-Exam) • [⭐ Code](https://github.com/huggingface)

> Benchmark on recursively self-improving through executable research!

</details>

<details>
<summary><b>4. Code Any Shape: Feedforward 3D Program Generation from a Single Image</b> ⭐ 28</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11712) • [📄 arXiv](https://arxiv.org/abs/2612.11712) • [📥 PDF](https://arxiv.org/pdf/2612.11712)

**💻 Code:** [⭐ Code](https://github.com/dyfcalid/code-any-shape) • [⭐ Code](https://github.com/huggingface)

> Code Any Shape: one image in, an editable 3D program out. A 4B vision-language model that writes GeoFunc programs (executed in Blender) in a single forward pass.

</details>

<details>
<summary><b>5. MetroMesh: City Mesh Generation from Sparse Aerial Views via Geometry-Anchored Masked Voxel Completion</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13005) • [📄 arXiv](https://arxiv.org/abs/2612.13005) • [📥 PDF](https://arxiv.org/pdf/2612.13005)

**💻 Code:** [⭐ Code](https://github.com/naver-ai/metro-mesh) • [⭐ Code](https://github.com/huggingface)

> 🏙️ A few aerial images in, an entire 3D city out! We introduce MetroMesh , a generative approach to city-scale mesh reconstruction from sparse aerial views, without per-scene optimization. MetroMesh brings learned 3D generative priors to city-scal...

</details>

<details>
<summary><b>6. ECOS: Exploration-Calibrated On-Policy Self-Distillation</b> ⭐ 25</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09310) • [📄 arXiv](https://arxiv.org/abs/2612.09310) • [📥 PDF](https://arxiv.org/pdf/2612.09310)

**💻 Code:** [⭐ Code](https://github.com/AMAP-ML/ECOS) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! We are the authors of ECOS: Exploration-Calibrated On-Policy Self-Distillation (accepted to AAAI 2027 ). TL;DR Reward extrapolation (ExOPSD) strengthens on-policy self-distillation by amplifying teacher-student log-probability gaps, b...

</details>

<details>
<summary><b>7. EdenLive: Real-Time Generative Rendering from Any Visual Reference</b> ⭐ 491</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11880) • [📄 arXiv](https://arxiv.org/abs/2612.11880) • [📥 PDF](https://arxiv.org/pdf/2612.11880)

**💻 Code:** [⭐ Code](https://github.com/VAST-AI-Research/EdenLive) • [⭐ Code](https://github.com/huggingface)

> EdenLive is a real-time generative video renderer for interactive applications in the Project Eden series (project-eden). EdenLive continuously renders enhanced and stylized video from reference videos of different geometric granularities that ran...

</details>

<details>
<summary><b>8. Quantization Everywhere with Rotated Fourier Surrogate</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00568) • [📄 arXiv](https://arxiv.org/abs/2612.00568) • [📥 PDF](https://arxiv.org/pdf/2612.00568)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Quantization is essential for efficient neural network deployment, whereas its optimization overwhelmingly relies on the Straight-Through Estimator (STE). However, STE discards the structure of the quantization operator by replacing its derivative...

</details>

<details>
<summary><b>9. WearAct: Streaming, High-Quality and Interactive Video Virtual Try-On</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13700) • [📄 arXiv](https://arxiv.org/abs/2612.13700) • [📥 PDF](https://arxiv.org/pdf/2612.13700)

**💻 Code:** [⭐ Code](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct) • [⭐ Code](https://github.com/huggingface)

> WearAct is a real-time causal streaming video virtual try-on model built on Wan2.2-5B, supporting prompt-free physical garment interactions (lifting hoods, opening coats, pocketing hands) with minute-long stability: ⚡ Real-Time Streaming (35.2 FPS...

</details>

<details>
<summary><b>10. DexWAM: Learning General Dexterous World Action Model from Egocentric Human Data</b> ⭐ 6</summary>

<br/>

**👥 Authors:** Jiangfeng Liu, Jingrui Pang, Rongxu Cui, Zuyan, zzzrw

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09718) • [📄 arXiv](https://arxiv.org/abs/2612.09718) • [📥 PDF](https://arxiv.org/pdf/2612.09718)

**💻 Code:** [⭐ Code](https://github.com/zhaorw02/DexWAM) • [⭐ Code](https://github.com/huggingface)

> Learning generalist dexterous policies requires large and diverse manipulation data, yet collecting real-robot demonstrations at scale remains expensive and difficult. In contrast, egocentric human demonstrations offer a scalable source of supervi...

</details>

<details>
<summary><b>11. RiboLoop: A parameter-efficient and interpretable RNA foundation Model</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12434) • [📄 arXiv](https://arxiv.org/abs/2612.12434) • [📥 PDF](https://arxiv.org/pdf/2612.12434)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/mbzuai-pai/RiboLoop)

> RiboLoop is a family of RNA foundation models that are parameter-efficient and interpretable. The key idea is looping: the same Transformer layers are applied again and again, which adds depth without adding parameters and lets us trace the model ...

</details>

<details>
<summary><b>12. PointSplatV2: Query-Based Feed-Forward 4D Gaussian Reconstruction</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11717) • [📄 arXiv](https://arxiv.org/abs/2612.11717) • [📥 PDF](https://arxiv.org/pdf/2612.11717)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/aigc3d/PointSplatV2)

> We present PointSplatV2, a query-based feed-forward framework for compact and stable 4D reconstruction from multi-view videos. It aggregates observations across views and time into shared spatiotemporal queries, directly decoding a continuous 4D G...

</details>

<details>
<summary><b>13. OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13675) • [📄 arXiv](https://arxiv.org/abs/2612.13675) • [📥 PDF](https://arxiv.org/pdf/2612.13675)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/zyy182/OSCP)

> As agents built on foundation models take on complex interactive tasks, getting more supervision out of a limited number of environment interactions has become important for reinforcement learning (RL) of such agents. Auxiliary environment-predict...

</details>

<details>
<summary><b>14. ReViSE: From Expert Intervention to Corrective Visual Supervision for Iterative Policy Improvement</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01887) • [📄 arXiv](https://arxiv.org/abs/2612.01887) • [📥 PDF](https://arxiv.org/pdf/2612.01887)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ursulalujun/ReViSE)

> Hi everyone! 👋 We’re excited to share ReViSE (Reflective Visual Supervision for Embodied Policies) , an iterative self-improvement framework that helps VLA policies learn from their own failures . ReViSE replaces explicit expert intervention with ...

</details>

<details>
<summary><b>15. FireAnt: Frugal Inference and Resource-Efficient Agent for On-device Phone Control</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06285) • [📄 arXiv](https://arxiv.org/abs/2612.06285) • [📥 PDF](https://arxiv.org/pdf/2612.06285)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> FireAnt  (Frugal Inference and Resource-Efficient Agent for On-device Phone Control) is an API-first framework for agentic phone control: the agent plans and acts over structured APIs, trained in lightweight mocked environments and deployed on-dev...

</details>

<details>
<summary><b>16. LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Heshuai Li, Rouru Ruan, Junhao Tan, whyu, Zzbright233

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07734) • [📄 arXiv](https://arxiv.org/abs/2612.07734) • [📥 PDF](https://arxiv.org/pdf/2612.07734)

**💻 Code:** [⭐ Code](https://github.com/aitu-tech/LiteVA) • [⭐ Code](https://github.com/huggingface)

> https://github.com/aitu-tech/LiteVA

</details>

<details>
<summary><b>17. DreamLite2: Efficient On-Device Image Generation and Editing with Hybrid Diffusion Transformer</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12225) • [📄 arXiv](https://arxiv.org/abs/2612.12225) • [📥 PDF](https://arxiv.org/pdf/2612.12225)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> DreamLite2 is a compact Diffusion Transformer (DiT) that unifies text-to-image generation with instruction-guided single- and multi-image editing on mobile devices. It features a 0.39B-parameter hybrid DiT backbone that combines linear and full at...

</details>

<details>
<summary><b>18. What Memory Do World Models Need?</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13504) • [📄 arXiv](https://arxiv.org/abs/2612.13504) • [📥 PDF](https://arxiv.org/pdf/2612.13504)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Aswhalefall/AptMem)

> Hi everyone, author here! Our paper studies what memory autoregressive video world models need to preserve scenes on revisits. Learned compression provides compact long-range context but can lose visual detail, while selecting original KV entries ...

</details>

<details>
<summary><b>19. Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11322) • [📄 arXiv](https://arxiv.org/abs/2612.11322) • [📥 PDF](https://arxiv.org/pdf/2612.11322)

**💻 Code:** [⭐ Code](https://github.com/Jmh0527/Not-All-Teachers-Are-Reachable) • [⭐ Code](https://github.com/huggingface)

> The training objective of OPD is fixed. Whichever KL estimator, token pruning or reward shaping is used, OPD optimizes the student to approach the teacher’s distribution as closely as possible on the student’s own prefixes. In practice, what diffe...

</details>

<details>
<summary><b>20. Armil: Verifiable Recursive Self-Improvement of AI Infrastructure</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11567) • [📄 arXiv](https://arxiv.org/abs/2612.11567) • [📥 PDF](https://arxiv.org/pdf/2612.11567)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/INTOSYN/aritheia)

> Armil: Verifiable Recursive Self-Improvement of AI Infrastructure Armil (璇玑, Xuanji ) takes its name from an ancient Chinese astronomical instrument, a symbol of precise measurement and continual refinement. In the video, DeepSeek V4.1 Flash auton...

</details>

<details>
<summary><b>21. AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent</b> ⭐ 49</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13684) • [📄 arXiv](https://arxiv.org/abs/2612.13684) • [📥 PDF](https://arxiv.org/pdf/2612.13684)

**💻 Code:** [⭐ Code](https://github.com/AmphionTeam/AmphionLive) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! We're excited to share AmphionLive , a full-stack open-source full-duplex voice interaction agent releasing models, dataset, and an in-session voice agent harness . What's open-sourced today: Models ( AmphionLive-1.0 — 1.7B, 4B, 9B): ...

</details>

<details>
<summary><b>22. StreamAPD: Self-Improving Offline Video LLMs for Online Interaction via Agentic Policy Distillation</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11333) • [📄 arXiv](https://arxiv.org/abs/2612.11333) • [📥 PDF](https://arxiv.org/pdf/2612.11333)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Alexios-hub/StreamAPD)

> StreamAPD adapts offline video LLMs for streaming interaction, improving both answer accuracy and response timing.

</details>

<details>
<summary><b>23. MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment</b> ⭐ 20</summary>

<br/>

**👥 Authors:** Songhua Liu, Zihao He, Yunfeng Wu, aaaaxiaoxu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09934) • [📄 arXiv](https://arxiv.org/abs/2612.09934) • [📥 PDF](https://arxiv.org/pdf/2612.09934)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/WillWu111/MiniMax-H3-on-Ascend-NPUs)

> We propose Ascend-H3, a full-stack acceleration framework for MiniMax-H3 on NPU, involving sparse kernel designs, generation pipelines, parallelism strategies, \textit{etc}. First, Video Sparse Attention (VSA) accelerates attention on GPU through ...

</details>

<details>
<summary><b>24. FORGE-Bench: Factory-Oriented Reasoning and Generation Evaluation for Industrial Video Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13637) • [📄 arXiv](https://arxiv.org/abs/2612.13637) • [📥 PDF](https://arxiv.org/pdf/2612.13637)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/VisionXLab/FORGE-Bench)

> Recent advances in text-image-to-video (TI2V) generation have transformed unrealistic outputs into visually convincing videos. Existing benchmarks primarily assess visual quality, temporal consistency, and physical plausibility. However, industria...

</details>

<details>
<summary><b>25. JanusWorld: Your World Generator is Also a World Memorizer</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Xunzhi Xiang, Xu Guo, Xinghui Li, Hanzhuo Huang, Zhengxuan Wei

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13205) • [📄 arXiv](https://arxiv.org/abs/2612.13205) • [📥 PDF](https://arxiv.org/pdf/2612.13205)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> JanusWorld presents a video world model that uses the world generator itself as a memory system, enabling efficient retention and retrieval of scene information during camera exploration and revisits. By sharing the pretrained video diffusion tran...

</details>

<details>
<summary><b>26. Be Precise: Enriching Pretrained Generators with Structured Attribute Control</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.08204) • [📄 arXiv](https://arxiv.org/abs/2612.08204) • [📥 PDF](https://arxiv.org/pdf/2612.08204)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Text-conditioned generators are remarkably flexible and widely adopted, but they struggle to precisely control domain-specific attributes, such as numerical and categorical values. Simply expressing these attributes as text leaves the model to imp...

</details>

<details>
<summary><b>27. Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11172) • [📄 arXiv](https://arxiv.org/abs/2612.11172) • [📥 PDF](https://arxiv.org/pdf/2612.11172)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/HenDav/qfd) • [⭐ Code](https://github.com/HenDav/value-steer)

> Hi all, author here. QFD raises a model's success rate on a criterion (safety, contextual faithfulness, reasoning) while controlling how often it changes responses that would have succeeded anyway. At each decoding step, it removes the candidate t...

</details>

<details>
<summary><b>28. Improving Hybrid Attention for Efficient Autoregressive Video Generation</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Jingwen Wu, Yuanlei Wang, Disen Lan, Liuzhou Zhang, Harold328

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13428) • [📄 arXiv](https://arxiv.org/abs/2612.13428) • [📥 PDF](https://arxiv.org/pdf/2612.13428)

**💻 Code:** [⭐ Code](https://github.com/2en1th2/video-hybrid-attention) • [⭐ Code](https://github.com/huggingface)

> Improving Hybrid Attention for Efficient Autoregressive Video Generation

</details>

<details>
<summary><b>29. Fantastic Tokens and Where to Edit Them: Fast, Faithful Editing with Sparse Edit Maps</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11698) • [📄 arXiv](https://arxiv.org/abs/2612.11698) • [📥 PDF](https://arxiv.org/pdf/2612.11698)

**💻 Code:** [⭐ Code](https://github.com/chih-hao-lin/revelio) • [⭐ Code](https://github.com/huggingface)

> Image and video editors regenerate every token, even for a small local edit, so unedited content drifts and every edit costs a whole new image. Revelio edits only the tokens that should change: a map predictor marks those tokens in a single forwar...

</details>

<details>
<summary><b>30. Off-Policy Hindsight Distillation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.08251) • [📄 arXiv](https://arxiv.org/abs/2612.08251) • [📥 PDF](https://arxiv.org/pdf/2612.08251)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>31. HarnessTax: How Much Does the Harness Matter for Coding Agents?</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05657) • [📄 arXiv](https://arxiv.org/abs/2612.05657) • [📥 PDF](https://arxiv.org/pdf/2612.05657)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/HarnessTax/harnesstax)

> Have you ever wondered how much the harness matters? In this work we show that cost can vary by up to 5x when using different harnesses ! Check out our full paper here!

</details>

<details>
<summary><b>32. GauBlend: Dynamic Gaussian Blending Bases via One-Step Diffusion for One-Shot Animatable Head Avatars</b> ⭐ 4</summary>

<br/>

**👥 Authors:** Dan Xu, Boyao Zhou, Andrew Hung, Shaelyn-s

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38753) • [📄 arXiv](https://arxiv.org/abs/2611.38753) • [📥 PDF](https://arxiv.org/pdf/2611.38753)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ShaelynZ/gaublend)

> TL;DR : From a single source image, GauBlend generates a canonical Gaussian avatar with a dynamic appearance blending basis via one-step diffusion. The basis can be efficient blended with driving expressions, enabling natural animation at 114 FPS.

</details>

<details>
<summary><b>33. Fuxi: Conflict-Aware Tri-Level Coordination for Unified Multimodal Understanding and Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09674) • [📄 arXiv](https://arxiv.org/abs/2612.09674) • [📥 PDF](https://arxiv.org/pdf/2612.09674)

**💻 Code:** [⭐ Code](https://github.com/facebookresearch/fuxi) • [⭐ Code](https://github.com/huggingface)

> Unified multimodal models aim to understand, generate, and edit visual content within a single network, so that the same visual knowledge can support perception, reasoning, and synthesis. In practice, however, understanding and generation place di...

</details>

<details>
<summary><b>34. First-to-Repeat Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.08857) • [📄 arXiv](https://arxiv.org/abs/2612.08857) • [📥 PDF](https://arxiv.org/pdf/2612.08857)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Bar-A-94/F2R)

> 🎉 New paper accepted to EACL 2027 (main)! Majority voting pays for N rollouts on every question, even when the model answers the same thing every time. F2R draws rollouts one at a time and stops as soon as any answer repeats. No threshold, no conf...

</details>

<details>
<summary><b>35. AutoResearch Arena: An Evidence-Linked Benchmark for Auto-research Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10395) • [📄 arXiv](https://arxiv.org/abs/2612.10395) • [📥 PDF](https://arxiv.org/pdf/2612.10395)

**💻 Code:** [⭐ Code](https://github.com/agentos-openlab/researchclaweval-arena) • [⭐ Code](https://github.com/huggingface)

> AutoResearch Arena benchmarks end-to-end computational research using shared task specifications and adapters that preserve each agent framework’s native workflow.

</details>

<details>
<summary><b>36. Learning at and Beyond the Competence Boundary for On-Policy Post-Training</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06757) • [📄 arXiv](https://arxiv.org/abs/2612.06757) • [📥 PDF](https://arxiv.org/pdf/2612.06757)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ElaineZhao92/CASE)

> 🚀 How can LLMs learn not only at, but also beyond their current competence boundary? Inspired by recent advances in on-policy post-training, auto research, and self-learning, we started from a simple intuition about human learning: meaningful prog...

</details>

<details>
<summary><b>37. Compressing Lean Proofs into Faithful and Concise Human Mathematical Language: A Case Study on the Riemann Hypothesis</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13303) • [📄 arXiv](https://arxiv.org/abs/2612.13303) • [📥 PDF](https://arxiv.org/pdf/2612.13303)

**💻 Code:** [⭐ Code](https://github.com/JosephZZ/Lean-Proofs-To-Math) • [⭐ Code](https://github.com/huggingface)

> The Riemann Hypothesis has been proved - by AI and Lean coding - no human can directly understand. More and more math theorems are to be solved this way. It became an increasingly urgent issue to enable humans to understand how AI solves such prob...

</details>

<details>
<summary><b>38. Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Haozhe Chi, Sai Wang, Chenglei Shen, Jinmin Li, Song Jin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11792) • [📄 arXiv](https://arxiv.org/abs/2612.11792) • [📥 PDF](https://arxiv.org/pdf/2612.11792)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jinsong8/RVGR)

> Visually grounded reasoning writes the coordinates of the image regions it refers to into the reasoning chain, with the expectation that reasoning tied to explicit regions is more accurate. Existing evidence for this expectation is confounded: mos...

</details>

<details>
<summary><b>39. AmodalMate: Amodal 3D Completion for Assembly via Mating-Guided Interface Repair</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Lu Sheng, Chaoyan Hu, Xiaofan Wang, Hongxing Fan, Hertz1314

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10420) • [📄 arXiv](https://arxiv.org/abs/2612.10420) • [📥 PDF](https://arxiv.org/pdf/2612.10420)

**💻 Code:** [⭐ Code](https://github.com/huanngzhe/AmodalMate) • [⭐ Code](https://github.com/huggingface)

> A reconstructed part can look right and still fail to fit. What if the surface that matters most is hidden in the input image? We built AmodalMate to tackle this problem. Given a single image of a partially occluded part and the 3D geometry of its...

</details>

<details>
<summary><b>40. ReDexT: Training Diversity Improves Residual Policy Generalization for Dexterous Retargeting</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Jiadong Hong, Muzhi Zhu, Liyang Li, Yangjinhui Xu, Jin-Chuan Shi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02194) • [📄 arXiv](https://arxiv.org/abs/2612.02194) • [📥 PDF](https://arxiv.org/pdf/2612.02194)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/aim-uofa/ReDexT)

> ReDexT learns a shared residual policy that adjusts inverse-kinematics commands using the reference motion and robot state. Control augmentation and broader motion coverage improve zero-shot retargeting. The same policy can be adapted to one traje...

</details>

<details>
<summary><b>41. Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10316) • [📄 arXiv](https://arxiv.org/abs/2612.10316) • [📥 PDF](https://arxiv.org/pdf/2612.10316)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/snooow1029/cloak)

> We study whether acoustic jailbreaks optimized against undefended large audio-language models remain effective once test-time defenses are applied. Across three models and four defenses, Cloak improves the mean defended attack success rate by 11.4...

</details>

<details>
<summary><b>42. Objects Have Consequences: Effect-Aware Image Layered Decomposition for Object Removal and Insertion</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05042) • [📄 arXiv](https://arxiv.org/abs/2612.05042) • [📥 PDF](https://arxiv.org/pdf/2612.05042)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Unified model for layered image decomposition for object removal and insertion.

</details>

<details>
<summary><b>43. GroundTeX: From Tagged PDF Compilation to Faithful Training Data for Document Parsing</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Janis Keuper, piushorn

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07483) • [📄 arXiv](https://arxiv.org/abs/2612.07483) • [📥 PDF](https://arxiv.org/pdf/2612.07483)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/phorn1/groundtex)

> Hi, author here. Document parsing models are trained on huge amounts of arXiv papers, yet they still drop content, scramble reading order, and garble formulas and tables. We show that many of these errors are already in the training annotations th...

</details>

<details>
<summary><b>44. UpBeat: Learning to Move Without Looking Ahead for Streaming Co-Speech Motion Generation</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Md Mofijul Islam, Amin Ahsan Ali, Pranjal Kumar Nandi, Md Mubtasim Ahasan, amanchadha

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12298) • [📄 arXiv](https://arxiv.org/abs/2612.12298) • [📥 PDF](https://arxiv.org/pdf/2612.12298)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> UpBeat makes streaming co-speech motion generation genuinely zero-look-ahead by auditing hidden future-information leaks and distilling anticipation from an offline teacher into a causal student. ➡️ 𝐊𝐞𝐲 𝐇𝐢𝐠𝐡𝐥𝐢𝐠𝐡𝐭𝐬 𝐨𝐟 𝐔𝐩𝐁𝐞𝐚𝐭: 🧪 End-to-end look-ahea...

</details>

<details>
<summary><b>45. SindhiLLM: Continued Pretraining, Supervised Fine-Tuning, and Vocabulary Compatibility in Adapting TinyLlama to Sindhi</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11651) • [📄 arXiv](https://arxiv.org/abs/2612.11651) • [📥 PDF](https://arxiv.org/pdf/2612.11651)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We present SindhiLLM, an adaptation of TinyLlama-1.1B for Sindhi through continued pretraining and supervised fine-tuning. This work explores the impact of Sindhi-specific vocabulary reconstruction, domain adaptation, and instruction tuning across...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 45 |
| 📅 Today | [`2026-12-09.json`](data/daily/2026-12-09.json) | 45 |
| 📆 This Week | [`2026-W49.json`](data/weekly/2026-W49.json) | 111 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 495 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-09 | 45 | [View JSON](data/daily/2026-12-09.json) |
| 📄 2026-12-08 | 45 | [View JSON](data/daily/2026-12-08.json) |
| 📄 2026-12-07 | 21 | [View JSON](data/daily/2026-12-07.json) |
| 📄 2026-12-06 | 78 | [View JSON](data/daily/2026-12-06.json) |
| 📄 2026-12-05 | 78 | [View JSON](data/daily/2026-12-05.json) |
| 📄 2026-12-04 | 64 | [View JSON](data/daily/2026-12-04.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W49 | 111 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 495 | [View JSON](data/monthly/2026-12.json) |
| 🗓️ 2026-11 | 665 | [View JSON](data/monthly/2026-11.json) |
| 🗓️ 2026-10 | 1120 | [View JSON](data/monthly/2026-10.json) |
| 🗓️ 2026-09 | 480 | [View JSON](data/monthly/2026-09.json) |
| 🗓️ 2026-08 | 747 | [View JSON](data/monthly/2026-08.json) |
| 🗓️ 2026-07 | 366 | [View JSON](data/monthly/2026-07.json) |

---

## ✨ Features

- 🔄 **Automated Daily Updates** - Runs every day at midnight UTC
- 📊 **Comprehensive Data** - Abstracts, authors, links, and metadata
- 🗄️ **Historical Archives** - Daily, weekly, and monthly snapshots
- 🔗 **Direct Links** - arXiv, PDF, GitHub repos, and HuggingFace pages
- 📈 **Trending Papers** - Star counts and popularity metrics
- 💾 **JSON Format** - Easy to parse and integrate into your projects
- 🎨 **Clean Interface** - Beautiful, organized README

---

## 🚀 Usage

### View Papers

- **Latest Papers**: Check this README (updated daily)
- **JSON Data**: Download from [`data/latest.json`](data/latest.json)
- **Historical Data**: Browse the [`data/`](data/) directory

### Integrate Into Your Project

```python
import requests

# Get latest papers
response = requests.get('https://raw.githubusercontent.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/main/data/latest.json')
papers = response.json()

for paper in papers:
    print(f"Title: {paper['title']}")
    print(f"arXiv: {paper['details']['arxiv_page_url']}")
    print(f"PDF: {paper['details']['pdf_url']}")
```

### Use as RSS Alternative

Monitor this repo for daily AI paper updates:
- ⭐ Star this repository
- 👀 Watch for notifications
- 🔔 Enable "All Activity" for daily updates

---

## 📊 Data Structure

```
data/
├── daily/              # Individual day snapshots
│   ├── 2024-12-04.json
│   ├── 2024-12-05.json
│   └── ...
├── weekly/             # Cumulative weekly papers
│   ├── 2024-W48.json
│   └── ...
├── monthly/            # Cumulative monthly papers
│   ├── 2024-12.json
│   └── ...
└── latest.json         # Most recent scrape
```

### JSON Schema

```json
{
  "title": "Paper Title",
  "paper_url": "https://huggingface.co/papers/...",
  "authors": ["Author 1", "Author 2"],
  "stars": "42",
  "scraped_date": "2024-12-04",
  "details": {
    "abstract": "Paper abstract...",
    "arxiv_page_url": "https://arxiv.org/abs/...",
    "pdf_url": "https://arxiv.org/pdf/...",
    "github_links": ["https://github.com/..."],
    "metadata": {}
  }
}
```

---

## 🛠️ How It Works

This repository uses:

- **[Crawl4AI](https://github.com/unclecode/crawl4ai)** - Modern web scraping framework
- **[BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/)** - HTML parsing
- **[GitHub Actions](https://github.com/features/actions)** - Automated daily runs
- **Python 3.11+** - Data processing and generation

### Workflow

1. 🕐 GitHub Actions triggers at 00:00 UTC daily
2. 🔍 Scrapes HuggingFace Papers page
3. 📥 Downloads detailed info for each paper
4. 💾 Saves to daily/weekly/monthly archives
5. 📝 Generates this beautiful README
6. ✅ Commits and pushes updates

---

## 🤝 Contributing

Found a bug or have a feature request? 

- 🐛 [Report Issues](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/issues)
- 💡 [Submit Ideas](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/discussions)
- 🔧 [Pull Requests Welcome](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/pulls)

---

## 📜 License

MIT License - feel free to use this data for your own projects!

See [LICENSE](LICENSE) for more details.

---

## 🌟 Star History

If you find this useful, please consider giving it a star! ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=AtharvaDomale/Daily-HuggingFace-AI-Papers&type=Date)](https://star-history.com/#AtharvaDomale/Daily-HuggingFace-AI-Papers&Date)

---

## 📬 Contact & Support

- 💬 [GitHub Discussions](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/discussions)
- 🐛 [Issue Tracker](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/issues)
- ⭐ Don't forget to star this repo!

---

<div align="center">

**Made with ❤️ for the AI Community**

[⬆ Back to Top](#-daily-huggingface-ai-papers)

</div>
