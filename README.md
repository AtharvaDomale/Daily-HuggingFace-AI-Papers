<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-29-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9191+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">29</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">110</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">798</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9191+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 16, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. 360°-JEPA: Latent Prediction Is All You Need</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Haishan Liu, Bin Yu, Shijie Lian, yichaodu, Sofilyzia

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22573) • [📄 arXiv](https://arxiv.org/abs/2612.22573) • [📥 PDF](https://arxiv.org/pdf/2612.22573)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! First author of 360°-JEPA here—happy to share a quick TL;DR and answer any questions! Planar foundation models (like DINOv3, SAM 3.1, or V-JEPA 2.1) degrade severely on 360° panoramas whenever camera tilt stretches equatorial objects ...

</details>

<details>
<summary><b>2. Just-in-Time Worlds: An Agentic World Model That Grows Where You Go</b> ⭐ 27</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22951) • [📄 arXiv](https://arxiv.org/abs/2612.22951) • [📥 PDF](https://arxiv.org/pdf/2612.22951)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/TencentARC/JiT-World)

> 💻 Code: https://github.com/TencentARC/JiT-World 🤗 Model: https://huggingface.co/TencentARC/JiT-World 🌐 Project: https://volcverse.github.io/JiT-World/

</details>

<details>
<summary><b>3. AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11004) • [📄 arXiv](https://arxiv.org/abs/2612.11004) • [📥 PDF](https://arxiv.org/pdf/2612.11004)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SeerRay-Lab/AV-DuplexBench)

> AV-DuplexBench provides a unified full-duplex audio-visual benchmark evaluating whether assistants should change or preserve behavior across speaking/silent states and audio/visual cues, while revealing gaps in current real-time systems.

</details>

<details>
<summary><b>4. InnovatorVL-v2: A Multimodal Large Language Model for Scientific Discovery and Industry</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21257) • [📄 arXiv](https://arxiv.org/abs/2612.21257) • [📥 PDF](https://arxiv.org/pdf/2612.21257)

**💻 Code:** [⭐ Code](https://github.com/turturturturtur/InnovatorVL-v2-eval-harness) • [⭐ Code](https://github.com/huggingface)

> Introducing InnovatorVL-v2 , a dense 9B multimodal LLM built on Qwen3.5-9B-Base for general and scientific understanding! Key Highlights: Systematic Data Curation & Synthesis: Recursive self-improvement for continued pre-training, failure-guided e...

</details>

<details>
<summary><b>5. Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13532) • [📄 arXiv](https://arxiv.org/abs/2612.13532) • [📥 PDF](https://arxiv.org/pdf/2612.13532)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/bl9cksheep/touch-in-the-loop-code)

> 🤖 How can robots learn from diverse contact experiences and close the tactile feedback loop? We introduce Touch in the Loop , a hierarchical visuo-tactile world action modeling framework for contact-rich manipulation, built upon diverse contact ex...

</details>

<details>
<summary><b>6. Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation</b> ⭐ 34</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24800) • [📄 arXiv](https://arxiv.org/abs/2612.24800) • [📥 PDF](https://arxiv.org/pdf/2612.24800)

**💻 Code:** [⭐ Code](https://github.com/InternLM/Sage-Evolve) • [⭐ Code](https://github.com/huggingface)

> Sage Evolve automates post-training with research agents. As model progress plateaus, black-box evaluation evolves to uncover new capability gaps. We’ve released Sage-Evolve-35B (35B total, 3B active), with strong gains in long-context reasoning a...

</details>

<details>
<summary><b>7. Finding scientific opportunities for artificial intelligence</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Qi Li, Jiayuan Ding, Haolang Lu, Jiahao Zhao, Zhongxiang Sun

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.23625) • [📄 arXiv](https://arxiv.org/abs/2612.23625) • [📥 PDF](https://arxiv.org/pdf/2612.23625)

**💻 Code:** [⭐ Code](https://github.com/Jeryi-Sun/ai-science-navigator) • [⭐ Code](https://github.com/huggingface)

> What should an AI scientist work on next? 🤔 Hi everyone! 👋 We built AI Science Navigator to bridge the gap between emerging AI capabilities and open scientific questions. We analyzed 24,349 scientific question records across 24 fields. One finding...

</details>

<details>
<summary><b>8. Hierarchical Policy Learning for Dexterous Manipulation: Status and Future</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24999) • [📄 arXiv](https://arxiv.org/abs/2612.24999) • [📥 PDF](https://arxiv.org/pdf/2612.24999)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>9. Edge-Expert VLA: Efficient Multi-View Integration for Vision-Language-Action Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15996) • [📄 arXiv](https://arxiv.org/abs/2612.15996) • [📥 PDF](https://arxiv.org/pdf/2612.15996)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce Edge-Expert VLA (EE-VLA), an efficient and scalable framework for multi-view robotic manipulation. By integrating lightweight camera-specific visual experts that bypass the large VLM, EE-VLA achieves comparable or improved performance...

</details>

<details>
<summary><b>10. TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Weibo Gu, Peixian Chen, Wei Huang, Wei Liu, Kaichen Zhang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24502) • [📄 arXiv](https://arxiv.org/abs/2612.24502) • [📥 PDF](https://arxiv.org/pdf/2612.24502)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/kcz358/TileStream)

> Offline video understanding and streaming interaction require broad temporal coverage, but dense frame tokenization makes long videos costly to process. Codec-based methods exploit video predictability to reduce tokens, yet patch selection omits s...

</details>

<details>
<summary><b>11. Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Xi Lin, Xiaotian Song, Rui Zhang, Tiantian Zhang, pgg3

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20844) • [📄 arXiv](https://arxiv.org/abs/2612.20844) • [📥 PDF](https://arxiv.org/pdf/2612.20844)

**💻 Code:** [⭐ Code](https://github.com/pgg3/delta-softmax) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! Author here — excited to share Delta-Softmax Attention and Qwen3.5-9B-DeltaSoftmax ( Apache-2.0 ). Delta-Softmax makes full attention key-selectively erasable via a thresholded spherical-cap kernel ( B = 16 pages + Survival-Time RoPE ...

</details>

<details>
<summary><b>12. Anneal: Hand Pose, Camera Trajectory, and Action Language from a Single World Model for Egocentric Video</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24835) • [📄 arXiv](https://arxiv.org/abs/2612.24835) • [📥 PDF](https://arxiv.org/pdf/2612.24835)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Introducing Anneal , a unified egocentric video annotator built by adapting a single frozen Cosmos 3 Mixture-of-Transformers (MoT) world model to jointly predict bimanual 3D hand poses, metric head-camera trajectories, and frame-aligned per-hand a...

</details>

<details>
<summary><b>13. Connecting the Dots: Turning Video Collections into Illustrated Learning Reports</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21700) • [📄 arXiv](https://arxiv.org/abs/2612.21700) • [📥 PDF](https://arxiv.org/pdf/2612.21700)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/chrisx599/EVA)

> No abstract available.

</details>

<details>
<summary><b>14. From States to Transitions: Revisiting Representation Alignment in World-Action Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ziyang Ye, Yuxin Cheng, Jingxin Wang, Yuanhao Wang, Zhihao Xie

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24271) • [📄 arXiv](https://arxiv.org/abs/2612.24271) • [📥 PDF](https://arxiv.org/pdf/2612.24271)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> siuuuuuuu

</details>

<details>
<summary><b>15. AstroWM: Recursive World Modeling for Astronomical Transient Forecasting</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24370) • [📄 arXiv](https://arxiv.org/abs/2612.24370) • [📥 PDF](https://arxiv.org/pdf/2612.24370)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Astronomical World Modeling is coming! We just pressed fast-forward on the universe.

</details>

<details>
<summary><b>16. Unlimited SVG Works: Trace On - Projection of Visual Worlds into SVG-Anything</b> ⭐ 5.4k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24780) • [📄 arXiv](https://arxiv.org/abs/2612.24780) • [📥 PDF](https://arxiv.org/pdf/2612.24780)

**💻 Code:** [⭐ Code](https://github.com/baidu/Unlimited-SVG) • [⭐ Code](https://github.com/huggingface)

> We introduce Unlimited SVG, a 3B Mixture-of-Experts (MoE) model with 0.5B active parameters that projects complex visual worlds into structured SVG representations. To achieve this, our approach delivers two core capabilities: fine-grained visual ...

</details>

<details>
<summary><b>17. AGX Cave: A Physics-Based Learning Framework for Autonomous Heavy Machinery and Mobile Robots</b> ⭐ 8</summary>

<br/>

**👥 Authors:** Anna Johansson, Daniel Lindmark, Erik Wallin, Karam Daaboul, Wibban

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15111) • [📄 arXiv](https://arxiv.org/abs/2612.15111) • [📥 PDF](https://arxiv.org/pdf/2612.15111)

**💻 Code:** [⭐ Code](https://github.com/Algoryx/agxcave) • [⭐ Code](https://github.com/huggingface)

> AGX Cave is an open-source framework for robot learning with a focus on complex machines and their interactions with deformable terrain. The paper covers applications in excavation, humanoid locomotion, forestry, space robotics, and industrial man...

</details>

<details>
<summary><b>18. Poisson-Kernel Attention Initialization for Sparse MoE Pretraining</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12933) • [📄 arXiv](https://arxiv.org/abs/2612.12933) • [📥 PDF](https://arxiv.org/pdf/2612.12933)

**💻 Code:** [⭐ Code](https://github.com/marin-community/marin/issues/8818#issuecomment-5547222362) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jiangLLM/Poisson-Init)

> How can a busy expert starve? In sparse MoE pretraining, experts in the first few layers can get plenty of tokens and still stop learning. This early-layer expert starvation can hide behind balanced routing and falling loss. Our team observed this...

</details>

<details>
<summary><b>19. More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Benying Tan, Mengze Hong, Yiming Li, Nanjun Zhou, Enhao Huang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24280) • [📄 arXiv](https://arxiv.org/abs/2612.24280) • [📥 PDF](https://arxiv.org/pdf/2612.24280)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/EonHao/AgentEcho)

> This paper highlights a failure mode in multi-agent systems: repeated shared facts can drown out information held by only one agent. The proposed back-channel helps agents share missing facts rather than echo what is already known.

</details>

<details>
<summary><b>20. CertMem: Towards Reliable Long-Term Memory for LLM Agents via Certain Answers</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Di Jiang, Mengze Hong, Yiming Li, Kaichun Hu, Enhao Huang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24625) • [📄 arXiv](https://arxiv.org/abs/2612.24625) • [📥 PDF](https://arxiv.org/pdf/2612.24625)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> CertMem takes an interesting approach to reliable long-term memory for LLM agents. Rather than forcing a single answer when facts conflict, it returns an answer only when supported across preferred repairs and otherwise explains the uncertainty.

</details>

<details>
<summary><b>21. Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Hao Wu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24932) • [📄 arXiv](https://arxiv.org/abs/2612.24932) • [📥 PDF](https://arxiv.org/pdf/2612.24932)

**💻 Code:** [⭐ Code](https://github.com/af-74413592/looped-delta-ngram) • [⭐ Code](https://github.com/huggingface)

> Third paper in our N-gram memory series, after Delta N-gram (arXiv:2610.31125). A frozen LLM writes facts into a sparse N-gram table with forward passes only and reads them back by reciting: each generated token becomes the next 1–3-gram address.

</details>

<details>
<summary><b>22. I-WAM: Data-Efficient In-Context Learning from Human Videos with Supervised Interaction Tokens</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Pingrui Zhang, Xiaofang Wu, Chenxu Zhang, Haojian Huang, wenqqqq

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21000) • [📄 arXiv](https://arxiv.org/abs/2612.21000) • [📥 PDF](https://arxiv.org/pdf/2612.21000)

**💻 Code:** [⭐ Code](https://github.com/primorLee/I-WAM) • [⭐ Code](https://github.com/huggingface)

> We introduce I-WAM , a world action model for in-context robot imitation from a single human RGB video using explicitly supervised interaction tokens ( region , state , and relation ) with fixed weights at test time. Trained on ~4.4K paired human–...

</details>

<details>
<summary><b>23. UniBody: One Decoder Is Enough for Label-Free Acceleration of SAM 3D Body</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24195) • [📄 arXiv](https://arxiv.org/abs/2612.24195) • [📥 PDF](https://arxiv.org/pdf/2612.24195)

**💻 Code:** [⭐ Code](https://github.com/DaraVaram/UniBody) • [⭐ Code](https://github.com/huggingface)

> UniBody replaces SAM 3D Body's two decoders with one: it reads the body crop and two small hand crops together, about a third of the vision tokens. Distilled from Fast SAM 3D Body on unlabeled images, it stays within a small, fixed margin of its t...

</details>

<details>
<summary><b>24. CutTex: Sharp Heat Kernel Textures via Learnable Cuts and Heights</b> ⭐ 25</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07945) • [📄 arXiv](https://arxiv.org/abs/2612.07945) • [📥 PDF](https://arxiv.org/pdf/2612.07945)

**💻 Code:** [⭐ Code](https://github.com/lhyfst/CutTex) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>25. Fish Audio Automatic Turn Detection Technical Report</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21921) • [📄 arXiv](https://arxiv.org/abs/2612.21921) • [📥 PDF](https://arxiv.org/pdf/2612.21921)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Natural spoken interaction with a voice agent requires knowing when to speak, wait, and yield the floor based on semantics, prosody, and conversational context. To enable this, we introduce Fish Audio Automatic Turn Detection (ATD), an open-weight...

</details>

<details>
<summary><b>26. Visual Reasoning in Foundation Models: A Unified Decision-Theoretic Framework, Empirical Analysis, and Research Roadmap</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20089) • [📄 arXiv](https://arxiv.org/abs/2612.20089) • [📥 PDF](https://arxiv.org/pdf/2612.20089)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/isLinXu/awesome-visual-reasoning)

> When a model misreads a plot, should it inspect the legend at higher resolution or spend more time reasoning about the curves? The answer depends on which evidence the model has retained and how it uses that evidence. We survey visual reasoning as...

</details>

<details>
<summary><b>27. No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Miaolei Zhang, Quzhe Huang, Yanru Li, Yixuan Qiu, TingSun

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18018) • [📄 arXiv](https://arxiv.org/abs/2612.18018) • [📥 PDF](https://arxiv.org/pdf/2612.18018)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> TL;DR: Prefill is non-streaming decode, and decode is streaming prefill. InferGen compiles any unmodified PyTorch forward() into stateful incremental inference in 3.8-26.2s with zero lines of model code, lowering directly into vLLM, SGLang, Transf...

</details>

<details>
<summary><b>28. EgoShift: Bounding the Action-Only Shortcut in Egocentric Spatial Updating for Vision-Language Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20218) • [📄 arXiv](https://arxiv.org/abs/2612.20218) • [📥 PDF](https://arxiv.org/pdf/2612.20218)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/UTSA-VIRLab/EgoShift)

> EgoShift (WACV 2027) tests whether vision-language models use the image when they track an object after the camera turns. The questions state the turn, and the turn alone rules out some answers. We compute the highest score this action-only shortc...

</details>

<details>
<summary><b>29. Rethinking Semantic Segmentation Strategies for Earth Observation Foundation Models</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24482) • [📄 arXiv](https://arxiv.org/abs/2612.24482) • [📥 PDF](https://arxiv.org/pdf/2612.24482)

**💻 Code:** [⭐ Code](https://github.com/wolfilip/FMRefineSeg) • [⭐ Code](https://github.com/huggingface)

> Check out our latest paper on EO semantic segmentation

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 29 |
| 📅 Today | [`2026-12-16.json`](data/daily/2026-12-16.json) | 29 |
| 📆 This Week | [`2026-W50.json`](data/weekly/2026-W50.json) | 110 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 798 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-16 | 29 | [View JSON](data/daily/2026-12-16.json) |
| 📄 2026-12-15 | 46 | [View JSON](data/daily/2026-12-15.json) |
| 📄 2026-12-14 | 35 | [View JSON](data/daily/2026-12-14.json) |
| 📄 2026-12-13 | 50 | [View JSON](data/daily/2026-12-13.json) |
| 📄 2026-12-12 | 50 | [View JSON](data/daily/2026-12-12.json) |
| 📄 2026-12-11 | 45 | [View JSON](data/daily/2026-12-11.json) |
| 📄 2026-12-10 | 48 | [View JSON](data/daily/2026-12-10.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W50 | 110 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 798 | [View JSON](data/monthly/2026-12.json) |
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
