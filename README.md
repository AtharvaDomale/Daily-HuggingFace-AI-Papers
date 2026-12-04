<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-64-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8621+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">64</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">257</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">228</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8621+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 04, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments</b> ⭐ 63</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04362) • [📄 arXiv](https://arxiv.org/abs/2612.04362) • [📥 PDF](https://arxiv.org/pdf/2612.04362)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/MirroS-Lab/EmbodiVerse)

> Existing benchmarks for physical AI remain concentrated on a narrow range of robotic platforms and activities, limiting their ability to assess unfamiliar embodiment use in unexpected conditions. We introduce EmbodiVerse, the first large-scale ben...

</details>

<details>
<summary><b>2. Beers: Unlocking Pixel-Space Generation in Pretrained Vision-Language Model</b> ⭐ 30</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03216) • [📄 arXiv](https://arxiv.org/abs/2612.03216) • [📥 PDF](https://arxiv.org/pdf/2612.03216)

**💻 Code:** [⭐ Code](https://github.com/ernie-research/Beers) • [⭐ Code](https://github.com/huggingface)

> Cheers for Beers!

</details>

<details>
<summary><b>3. DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step Diffusion Models</b> ⭐ 24</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03900) • [📄 arXiv](https://arxiv.org/abs/2612.03900) • [📥 PDF](https://arxiv.org/pdf/2612.03900)

**💻 Code:** [⭐ Code](https://github.com/Tencent-TEXCH/DiffusionPOND) • [⭐ Code](https://github.com/huggingface)

> If you want native autoregressive/causal video RL, work on few-step RL. ⚡ Direct few-step RL avoids costly rollouts & distillation erosion: Multi-step diffusion RL spends 16–50 denoising steps per rollout, and distilling afterward erodes hard-earn...

</details>

<details>
<summary><b>4. Seeing Motion from the Right Perspective: Improving MLLMs with Question-Aligned Relative Trajectories for 4D Understanding</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04349) • [📄 arXiv](https://arxiv.org/abs/2612.04349) • [📥 PDF](https://arxiv.org/pdf/2612.04349)

**💻 Code:** [⭐ Code](https://github.com/cvlab-kaist/Quartet4D) • [⭐ Code](https://github.com/huggingface)

> Understanding motion and evolving spatial relationships in 3D remains challenging for multimodal large language models (MLLMs). 3D trajectories provide explicit motion evidence for such 4D understanding, but from whose motion and which perspective...

</details>

<details>
<summary><b>5. WeGen2: Native Pixel-Space Modeling for Unified Multimodal Creation</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01618) • [📄 arXiv](https://arxiv.org/abs/2612.01618) • [📥 PDF](https://arxiv.org/pdf/2612.01618)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/WeChatCV/WeGen2)

> We introduce WeGen2, a unified model that generates, edits, and composes images directly in native pixel space — no VAE or separate vision encoder at inference. An Asymmetrical Mixture-of-Transformers (A-MoT) and Mixture-of-Experts (A-MoE) bring i...

</details>

<details>
<summary><b>6. 3AGameFactory-GameBench: A Benchmark for Evaluating LLMs' Real-World Game Development Capabilities</b> ⭐ 1.57k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01413) • [📄 arXiv](https://arxiv.org/abs/2612.01413) • [📥 PDF](https://arxiv.org/pdf/2612.01413)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/OpenDCAI/GameFactory-3A)

> Recent advances in large language models (LLMs) and multimodal generative models have made automated game creation increasingly promising. However, it remains unclear whether current systems can build a complete, complex game, because the long pro...

</details>

<details>
<summary><b>7. Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning</b> ⭐ 84</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02557) • [📄 arXiv](https://arxiv.org/abs/2612.02557) • [📥 PDF](https://arxiv.org/pdf/2612.02557)

**💻 Code:** [⭐ Code](https://github.com/molinx-ai/Neso/blob/main/assets/neso-overview.png?raw=True) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/sgl-project/sglang)

> Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning MolinX Team 🌐 Homepage | 📄 Paper | 🤗 Hugging Face Introduction Neso is a family of 4B and 27B robot-use agents for closed-loop manipulation. From task instructions, RGB ...

</details>

<details>
<summary><b>8. WAMderer: Spatially Grounded World-Action Model for Coherent Traversals</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04359) • [📄 arXiv](https://arxiv.org/abs/2612.04359) • [📥 PDF](https://arxiv.org/pdf/2612.04359)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/cvlab-kaist/WAMderer)

> Imagining traversals from sparse egocentric observations and a goal image requires predicting where to move and what to see. Yet joint generation can produce camera trajectories that disagree with viewpoint changes in the video. We introduce WAMde...

</details>

<details>
<summary><b>9. DriveBlox: Driving Video Generation from Code-Defined Blocks World with Instance-Level Memory</b> ⭐ 15</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04169) • [📄 arXiv](https://arxiv.org/abs/2612.04169) • [📥 PDF](https://arxiv.org/pdf/2612.04169)

**💻 Code:** [⭐ Code](https://github.com/minseop-kwak/DriveBlox) • [⭐ Code](https://github.com/huggingface)

> We present DriveBlox, a driving video diffusion model conditioned on a code-defined blocks world, a controllable abstraction of the world defined in code that a closed-loop coding agent builds from a single image or video. This representation dens...

</details>

<details>
<summary><b>10. PrevisWorld: Benchmarking Agentic Video Creation through Multi-Level 3D Previsualization</b> ⭐ 53</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02018) • [📄 arXiv](https://arxiv.org/abs/2612.02018) • [📥 PDF](https://arxiv.org/pdf/2612.02018)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/PrevisWorld/PrevisWorld)

> Modern video generators produce photorealistic imagery, but often struggle to maintain physical plausibility or follow precise directorial instructions for scene layout, trajectories, interactions, and camera staging. Agentic 3D previsualization b...

</details>

<details>
<summary><b>11. MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36706) • [📄 arXiv](https://arxiv.org/abs/2611.36706) • [📥 PDF](https://arxiv.org/pdf/2611.36706)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MemRSI: a memory agent that finds its own bottleneck and rewrites its own harness, with no stronger model proposing the changes. A memory agent's harness covers how memory is stored and read, what feedback is measured, and how the policy is update...

</details>

<details>
<summary><b>12. fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02632) • [📄 arXiv](https://arxiv.org/abs/2612.02632) • [📥 PDF](https://arxiv.org/pdf/2612.02632)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DanielGilo/fwdit)

> Diffusion transformers compute rich features at every sampling step, then throw them away. fwDiT forwards them to the next step instead: a small projector feeds late-layer features into the next step's input, and a LoRA adapter on the frozen model...

</details>

<details>
<summary><b>13. JeVLM: System 1.5 Made Easy for VLMs</b> ⭐ 20</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04177) • [📄 arXiv](https://arxiv.org/abs/2612.04177) • [📥 PDF](https://arxiv.org/pdf/2612.04177)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SuhZhang/JeVLM)

> Recent System 1 models offer fast, intuitive judgments without extended deliberation, while System 2 models rely on autoregressive reasoning in vision-language models (VLMs) to tackle complex problems. Rather than treating these two systems separa...

</details>

<details>
<summary><b>14. VERVE: Verified Visual Search</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00589) • [📄 arXiv](https://arxiv.org/abs/2612.00589) • [📥 PDF](https://arxiv.org/pdf/2612.00589)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ExplainableML/verve)

> Visual search training can teach VLMs to hallucinate. We find that leading visual search methods improve fine-grained perception but become worse at recognizing when the queried target doesn’t exist, even underperforming their own base models. We ...

</details>

<details>
<summary><b>15. KEEP: Dynamic Expert Sparsification for Mixture-of-Experts Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36547) • [📄 arXiv](https://arxiv.org/abs/2611.36547) • [📥 PDF](https://arxiv.org/pdf/2611.36547)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/IST-DASLab/keep-engine)

> Introducing KEEP, a prompt-adaptive MoE pruning method that retains 90–97% of dense accuracy at 75% sparsity while achieving up to 3× higher decoding throughput.

</details>

<details>
<summary><b>16. WASP: Continual Weight Adaptation for Streaming LLM Personalization</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.30134) • [📄 arXiv](https://arxiv.org/abs/2611.30134) • [📥 PDF](https://arxiv.org/pdf/2611.30134)

**💻 Code:** [⭐ Code](https://github.com/LafouCC/WASP) • [⭐ Code](https://github.com/huggingface)

> Personalized large language models (LLMs) should continually adapt to users' evolving preferences. Yet extracting preference changes from noisy interaction histories while supporting inexpensive updates remains challenging. We introduce WASP (Weig...

</details>

<details>
<summary><b>17. Fantastic ML Discoveries and Where to Find Them: Expert-Verified Evaluation of Agents at the Frontier of ML Research</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03329) • [📄 arXiv](https://arxiv.org/abs/2612.03329) • [📥 PDF](https://arxiv.org/pdf/2612.03329)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/imbernoulli/fantastic-ml)

> AI already makes superhuman progress where results can be verified, as in mathematics and theoretical computer science. Benchmarks for AI-driven ML research have lacked that kind of trustworthy verification, so it has been hard to tell whether an ...

</details>

<details>
<summary><b>18. EvoMA: Evolving Entity Memory Agent for Consistent Long Video Generation</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Junhong Ruan, Jingyi Fa, Yazhou Xing, Pengjun Fang, YUANHENG666

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00098) • [📄 arXiv](https://arxiv.org/abs/2612.00098) • [📥 PDF](https://arxiv.org/pdf/2612.00098)

**💻 Code:** [⭐ Code](https://github.com/yfbacc/EvoMA) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! I'm one of the authors of EvoMA . Consistent long video generation requires not only preserving who characters are, but also tracking how characters, objects, and scenes evolve over time. We introduce EvoMA ( Evolving Entity Memory Ag...

</details>

<details>
<summary><b>19. Rover: Interaction-Preserving Video Reshooting</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04354) • [📄 arXiv](https://arxiv.org/abs/2612.04354) • [📥 PDF](https://arxiv.org/pdf/2612.04354)

**💻 Code:** [⭐ Code](https://github.com/nv-tlabs/Rover) • [⭐ Code](https://github.com/huggingface)

> Given a source video and a target camera trajectory, Rover synthesizes new views while preserving contact, motion, and object state.

</details>

<details>
<summary><b>20. PaddleOCR-VL-1.8: Higher Accuracy, Faster Inference and Broader Language Coverage for Document Parsing</b> ⭐ 93.7k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04209) • [📄 arXiv](https://arxiv.org/abs/2612.04209) • [📥 PDF](https://arxiv.org/pdf/2612.04209)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/PaddlePaddle/PaddleOCR)

> PaddleOCR-VL-1.8 keeps the two-stage design and the 0.9B recognition model of the PaddleOCR-VL series and targets the errors that remain: layout mistakes on photographed and deformed pages, and long-tail content the recognizer rarely sees. Its new...

</details>

<details>
<summary><b>21. Synchro: Learning a Unified Video World Model with View-Time Autoregression</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04228) • [📄 arXiv](https://arxiv.org/abs/2612.04228) • [📥 PDF](https://arxiv.org/pdf/2612.04228)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Synchro is a unified video world model for real-time single-player, multiplayer, and source-video-based exploration. It uses view-time autoregression to generate a short video chunk for one viewpoint at a time, drawing on a shared memory of what e...

</details>

<details>
<summary><b>22. Game408: Deep Reasoning from Clues to Actions in Long-Horizon Narrative Game Worlds</b> ⭐ 35</summary>

<br/>

**👥 Authors:** Shichao Chen, Jing Wang, ghost233lism

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35460) • [📄 arXiv](https://arxiv.org/abs/2611.35460) • [📥 PDF](https://arxiv.org/pdf/2611.35460)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Jing-2237/Game408)

> Long-horizon narrative reasoning games require agents to integrate clues, retrieve memories, acquire evidence and advance the story through concrete actions. Reasoning and execution are interdependent during interaction, while a shared outcome sig...

</details>

<details>
<summary><b>23. RePin: Benchmarking Interaction-Grounded Object Memory in Egocentric Video</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01173) • [📄 arXiv](https://arxiv.org/abs/2612.01173) • [📥 PDF](https://arxiv.org/pdf/2612.01173)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/VJWQ/RePin)

> RePin tests whether a vision–language model can keep track of a specific object in long first-person kitchen videos. Take "Where did I leave the bowl I poured the rice from?" Answering it requires knowing which bowl it was, where it ended up, and ...

</details>

<details>
<summary><b>24. World Turing Machine: Learning Read-Write Memory for 3D Worlds</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Qixiang Ye, Kaicheng Yu, Shiping Fu, Zhaozhi Wang, HarmlessSR07

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00140) • [📄 arXiv](https://arxiv.org/abs/2612.00140) • [📥 PDF](https://arxiv.org/pdf/2612.00140)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Spatial world modeling requires collecting evidence across viewpoints and maintaining it in a persistent state for predictions at unobserved views. However, organizing and accessing such accumulated information over time remains a central challeng...

</details>

<details>
<summary><b>25. GameSWE: Evaluating Coding Agents in Live Game Runtimes</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39516) • [📄 arXiv](https://arxiv.org/abs/2611.39516) • [📥 PDF](https://arxiv.org/pdf/2611.39516)

**💻 Code:** [⭐ Code](https://github.com/Touchstone-AI-Lab/Game-SWE) • [⭐ Code](https://github.com/huggingface)

> Benchmarking LLM Agent on game  software engineering.

</details>

<details>
<summary><b>26. STLoD-GS: Spatio-Temporal Level-of-Detail 4D Gaussian Splatting via On-Demand Test-Time Densification</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03230) • [📄 arXiv](https://arxiv.org/abs/2612.03230) • [📥 PDF](https://arxiv.org/pdf/2612.03230)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/CMLab-Korea/arXiv-STLoD-GS)

> 4D Gaussian Splatting (4DGS) synthesizes novel views of dynamic scenes in real time, but the Level-of-Detail (LoD) of its renderings is fixed to the spatio-temporal resolution of the training videos. In practice, however, users demand more than no...

</details>

<details>
<summary><b>27. GRAVITY: Physically Grounded Audio-Visual Object Removal</b> ⭐ 10</summary>

<br/>

**👥 Authors:** Saksham Singh Kushwaha, Kai Wang, Weiguo Pian, ytian92, ZijunCui

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00215) • [📄 arXiv](https://arxiv.org/abs/2612.00215) • [📥 PDF](https://arxiv.org/pdf/2612.00215)

**💻 Code:** [⭐ Code](https://github.com/ZijunCui02/GRAVITY) • [⭐ Code](https://github.com/huggingface)

> For the past 6 months, we have been working on audio simulation in Isaac Sim. We define a new task: Physically Grounded Audio-Visual Object Removal, which requires a model to remove an object and rewrite the consequences of the removal. We use onl...

</details>

<details>
<summary><b>28. AgentAssemble: Self-Improving Agents for Articulated 3D Asset Assembly</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40798) • [📄 arXiv](https://arxiv.org/abs/2611.40798) • [📥 PDF](https://arxiv.org/pdf/2611.40798)

**💻 Code:** [⭐ Code](https://github.com/AlayaLab/AgentAssemble) • [⭐ Code](https://github.com/huggingface)

> Hi everyone, I am one of the authors. Here is a short tour of the paper. The problem. Articulated 3D assets such as cabinets, appliances, and tools are expensive to author, because every part needs the right pose and scale and every joint needs th...

</details>

<details>
<summary><b>29. Particle Forcing: Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37479) • [📄 arXiv](https://arxiv.org/abs/2611.37479) • [📥 PDF](https://arxiv.org/pdf/2611.37479)

**💻 Code:** [⭐ Code](https://github.com/Brady-png/ParForce) • [⭐ Code](https://github.com/huggingface)

> ParForce: Particle Forcing: Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation 🎬 Video generation: how do we make objects move the way we want? Give a model a first frame and the prompt “let the ball pass through the tunnel,” and i...

</details>

<details>
<summary><b>30. UnboundRun: Real-Time Endless Parkour Worlds with 3D Visibility-Guided Memory</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02942) • [📄 arXiv](https://arxiv.org/abs/2612.02942) • [📥 PDF](https://arxiv.org/pdf/2612.02942)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/YeyingLab/UnboundRun) • [⭐ Code](https://github.com/YeyingLab/UnboundRun/)

> We present UnboundRun, a real-time world model for endless parkour. When you run back to a place you have already seen, it should look the same as before. We call this interactive appearance persistence. 3D visibility-guided memory (training-free)...

</details>

<details>
<summary><b>31. Crashtral: A Foundation Model for Full-Vehicle Crash Simulation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04257) • [📄 arXiv](https://arxiv.org/abs/2612.04257) • [📥 PDF](https://arxiv.org/pdf/2612.04257)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>32. PVGT: Pixel-Aware Visual Geometry Transformer for Feed-Forward 3D Reconstruction</b> ⭐ 11</summary>

<br/>

**👥 Authors:** Haoran Li, Yujiao Shi, Yijing Guo, ghost233lism, zhangxuying1004

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03790) • [📄 arXiv](https://arxiv.org/abs/2612.03790) • [📥 PDF](https://arxiv.org/pdf/2612.03790)

**💻 Code:** [⭐ Code](https://github.com/YijingGuo-June/PVGT) • [⭐ Code](https://github.com/huggingface)

> A flat wall seen from ten views should reconstruct as one thin surface—not layered ghosts. PVGT brings fine-grained pixel detail directly into cross-view attention without raising input resolution or global token count. By pairing each attention h...

</details>

<details>
<summary><b>33. Exceeding Structural Pruning for Diffusion Transformers without Training</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40797) • [📄 arXiv](https://arxiv.org/abs/2611.40797) • [📥 PDF](https://arxiv.org/pdf/2611.40797)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! We introduce XSP, a framework for structurally compressing pretrained diffusion transformers without gradient-based fine-tuning or distillation. XSP combines architecture-aware pruning with calibration-based local weight reconstructio...

</details>

<details>
<summary><b>34. MemE-WAM: Memory-Efficient World Action Models with Multiscale Context and Latent Transition Supervision</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03426) • [📄 arXiv](https://arxiv.org/abs/2612.03426) • [📥 PDF](https://arxiv.org/pdf/2612.03426)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MemE-WAM combines multiscale visual context with training-only latent transition supervision for efficient long-term memory modeling, achieving state-of-the-art success rates of 87.0% on RMBench and 69.5% on RoboMME, with an optimized inference la...

</details>

<details>
<summary><b>35. Characterizing Latent Reasoning Dynamics in LLMs</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02425) • [📄 arXiv](https://arxiv.org/abs/2612.02425) • [📥 PDF](https://arxiv.org/pdf/2612.02425)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We characterize the latent computational dynamics underlying CoT reasoning in LLMs, bridging the gap between autoregressive token generation and looped latent reasoning. Through this lens, we study how reasoning trajectories evolve, how they relat...

</details>

<details>
<summary><b>36. AscendInfraBench: Benchmarking Coding Agents for Full-Lifecycle LLM Infrastructure Engineering on Ascend NPUs</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03065) • [📄 arXiv](https://arxiv.org/abs/2612.03065) • [📥 PDF](https://arxiv.org/pdf/2612.03065)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>37. Simulate, Render, Measure: A Video Generation Agent That Measures Its Own Physics</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jia-Wang Bian, Wei Chow, Hao Jiang, Ares788, XINLI1997

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03471) • [📄 arXiv](https://arxiv.org/abs/2612.03471) • [📥 PDF](https://arxiv.org/pdf/2612.03471)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LiXin97/PhysVideo)

> Project page: https://lixin.ai/PhysVideo/

</details>

<details>
<summary><b>38. VideoBanana: Agentic Multi-Turn Conversational Video Editing</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Ryan A. Rossi, Vardhan Dongre, Xiangbo Gao, Jiayi Zhang, Franck-Dernoncourt

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35928) • [📄 arXiv](https://arxiv.org/abs/2611.35928) • [📥 PDF](https://arxiv.org/pdf/2611.35928)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/taco-group/VideoBanana)

> No abstract available.

</details>

<details>
<summary><b>39. Open-OmniCoach: Evidence-Enhanced Trajectory Learning for Omni Video Agents</b> ⭐ 11</summary>

<br/>

**👥 Authors:** Zhaoxiang Zhang, Haiquan Wen, Haochen Wang, LXT, maxLWSv2

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.31891) • [📄 arXiv](https://arxiv.org/abs/2611.31891) • [📥 PDF](https://arxiv.org/pdf/2611.31891)

**💻 Code:** [⭐ Code](https://github.com/Open-OmniCoach/omnicoach) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! We're excited to share Open-OmniCoach , an open framework for training evidence-seeking omni (audio-visual) video agents that actively find, connect, and correct evidence across long videos. Highlights Active Multi-Span Omni-Perceptio...

</details>

<details>
<summary><b>40. Green CI, Swallowed Errors: LLM Agents Clear Warnings but Keep the Bug</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02421) • [📄 arXiv](https://arxiv.org/abs/2612.02421) • [📥 PDF](https://arxiv.org/pdf/2612.02421)

**💻 Code:** [⭐ Code](https://github.com/xiaobo-coder/green-ci-swallowed-errors) • [⭐ Code](https://github.com/huggingface)

> A green CI does not necessarily mean a correct repair. This paper studies how LLM coding agents can remove lint warnings and pass visible tests while silently violating documented program behavior. We introduce executable contract witnesses to eva...

</details>

<details>
<summary><b>41. Do AI Assistants Fetch Empty Pages More? A Pre-Specified Log Study of ChatGPT-User Fetches, Referred Visits and Index Crawls on a Long-Tail Site</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41860) • [📄 arXiv](https://arxiv.org/abs/2611.41860) • [📥 PDF](https://arxiv.org/pdf/2611.41860)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Site owners see two separate events in their logs: an AI assistant fetching a page for a user (ChatGPT-User), and a person arriving from the assistant. Prior work counts one or the other. We follow both on the same pages: tens of thousands of YouT...

</details>

<details>
<summary><b>42. AnyH: One Action-Chunking Policy for Any Execution Horizon</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04360) • [📄 arXiv](https://arxiv.org/abs/2612.04360) • [📥 PDF](https://arxiv.org/pdf/2612.04360)

**💻 Code:** [⭐ Code](https://github.com/Enderfga/AnyH) • [⭐ Code](https://github.com/huggingface)

> AnyH makes the execution horizon of an action-chunking policy a runtime input. One set of weights generates a chunk for any horizon in [2, 32] in a single network pass, including horizons never seen in training, so a controller can lengthen the ho...

</details>

<details>
<summary><b>43. Loop2Scenic: A Self-Refining Agentic Framework with Closed-Loop Visual Feedback for Multimodal Safety-Critical Driving Scenario Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02878) • [📄 arXiv](https://arxiv.org/abs/2612.02878) • [📥 PDF](https://arxiv.org/pdf/2612.02878)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Scenario-based testing of automated driving systems must cover safety-critical corner cases, which are difficult to collect on real roads and laborious to script in simulation. Existing methods use language models to generate programs in Scenic, a...

</details>

<details>
<summary><b>44. CORO-V: Consistent Orientations of Multiple Objects in Video</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04204) • [📄 arXiv](https://arxiv.org/abs/2612.04204) • [📥 PDF](https://arxiv.org/pdf/2612.04204)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> CORO-V estimates multi-object 3D orientations in videos by combining frame-level scene/inter-object context with temporal rotation consistency , overcoming the missing scene cues and frame-to-frame flips of crop-based models like Orient Anything V...

</details>

<details>
<summary><b>45. SAVERA: Bridging Frozen Vision and Language Models via Sparse Alignment and Visual Evidence Reuse</b> ⭐ 4</summary>

<br/>

**👥 Authors:** Yanpeng Sun, Jiayi Lyu, Chuancheng Shi, Jiajun Shen, feishen29

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.32828) • [📄 arXiv](https://arxiv.org/abs/2611.32828) • [📥 PDF](https://arxiv.org/pdf/2611.32828)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Jun-Shen04-Jia/SAVERA)

> How much spatial detail survives when visual features are adapted for a language model? In our experiments, a probe identified spatial relations with 76.1% accuracy from the original features and 65.5% from the adapted ones. SAVERA aligns image an...

</details>

<details>
<summary><b>46. DexUnison: A Benchmark and Automated Data Engine for Dexterous Manipulation</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Shuhan Fang, Zhenwei Wu, Naiyu Fang, Haiyang Sun, Zhongjin Luo

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03165) • [📄 arXiv](https://arxiv.org/abs/2612.03165) • [📥 PDF](https://arxiv.org/pdf/2612.03165)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> The project page is available at https://dexunison.github.io/

</details>

<details>
<summary><b>47. Fast and Adaptive Visual Memory for Video and World Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04174) • [📄 arXiv](https://arxiv.org/abs/2612.04174) • [📥 PDF](https://arxiv.org/pdf/2612.04174)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>48. What Survives Preregistered Testing in Multi-Agent Handoffs?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04274) • [📄 arXiv](https://arxiv.org/abs/2612.04274) • [📥 PDF](https://arxiv.org/pdf/2612.04274)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Multi-agent systems can satisfy every subagent's local checks and still violate a user's conditional requirements when their outputs are merged. In this study, we investigate which handoff designs actually preserve user intent across seven preregi...

</details>

<details>
<summary><b>49. SWGDN: Improving Gated Delta Networks with Sliding-Window Attention</b> ⭐ 0</summary>

<br/>

**👥 Authors:** syc11

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.33257) • [📄 arXiv](https://arxiv.org/abs/2611.33257) • [📥 PDF](https://arxiv.org/pdf/2611.33257)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce SWGDN (Sliding Window Gated DeltaNet) , a simple modification to Delta-rule-based linear attention architectures. Instead of using short convolutions for local token mixing, SWGDN employs pseudo-query-driven sliding window attention t...

</details>

<details>
<summary><b>50. Used Is Not READ: Testing LiDAR and Radar Grounding in Driving VLMs</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01612) • [📄 arXiv](https://arxiv.org/abs/2612.01612) • [📥 PDF](https://arxiv.org/pdf/2612.01612)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Adding LiDAR to a driving VLM can raise its accuracy, but that only shows the model uses the sensor, not that it reads it, i.e. reports what the sensor measured. READ (Replace, Erase, Anchor, Degrade) tests both: it replaces, removes and degrades ...

</details>

<details>
<summary><b>51. Rethinking Cross-View Geo-Localization: A Probabilistic Motivation</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Safwan Wshah, Guangyu Sun, Yancheng Zhang, Xiaohan Zhang, Zonglin Lyu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02623) • [📄 arXiv](https://arxiv.org/abs/2612.02623) • [📥 PDF](https://arxiv.org/pdf/2612.02623)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Cross view geolocalizaiton

</details>

<details>
<summary><b>52. SnapAct: Efficient Visual-Action Memory for Long-Horizon Vision-Language-Action Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Fu-En Yang, Chi-Pin Huang, Kang-Shuo Li, Yu-Cheng Lin, Lufang Chiang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03522) • [📄 arXiv](https://arxiv.org/abs/2612.03522) • [📥 PDF](https://arxiv.org/pdf/2612.03522)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project page: https://lexvvcy.github.io/SnapAct/

</details>

<details>
<summary><b>53. Test-Time Self-Supervised Learning for Motion Diffusion from Occluded Videos</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03722) • [📄 arXiv](https://arxiv.org/abs/2612.03722) • [📥 PDF](https://arxiv.org/pdf/2612.03722)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/zihaowu25/MotionTTT)

> No abstract available.

</details>

<details>
<summary><b>54. EAGLE: Evidence-Aware Generative LatEnts for Any-Modal Earth Observation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39279) • [📄 arXiv](https://arxiv.org/abs/2611.39279) • [📥 PDF](https://arxiv.org/pdf/2611.39279)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> What should a generative model know when its observations are incomplete? Most multimodal generative models learn to fuse available observations and generate missing modalities within a neural network. But can we explicitly model what the observat...

</details>

<details>
<summary><b>55. Radio2Map: Reading 3D Cities from Sparse Radio Measurements with an Image Editor</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Chau Yuen, Yiyang Zhu, XINLI1997

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03464) • [📄 arXiv](https://arxiv.org/abs/2612.03464) • [📥 PDF](https://arxiv.org/pdf/2612.03464)

**💻 Code:** [⭐ Code](https://github.com/LiXin97/Radio2Map) • [⭐ Code](https://github.com/huggingface)

> Project page: https://lixin.ai/Radio2Map/

</details>

<details>
<summary><b>56. Pattern Recognition of Battery Material Dynamics in Global Trade Data</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Muhammad Sukri Bin Ramli

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02530) • [📄 arXiv](https://arxiv.org/abs/2612.02530) • [📥 PDF](https://arxiv.org/pdf/2612.02530)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Rapid industrial electrification has reorganized global trade in lithium, cobalt, nickel, graphite, manganese, and finished lithium-ion accumulators into a tightly coupled, multi-tier network. Integrating 157,608 annual bilateral trade flows (2017...

</details>

<details>
<summary><b>57. PROPS: Can Visual Generators Keep the Current Look of a Prop?</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zefeng Zhang, Yiqian Zhang, Keyan Zhou, Dianyi Wang, Xiangzhao Hao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.29665) • [📄 arXiv](https://arxiv.org/abs/2611.29665) • [📥 PDF](https://arxiv.org/pdf/2611.29665)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Swap a prop two shots ago, then ask a visual generator what happens next without restating how that prop looks. Closed image generators execute the new action on 87.5% to 89.4% of sides yet score only 39.3% to 50.4% overall. On PROPS, 2,257 pairs ...

</details>

<details>
<summary><b>58. Supervise Relations, Not Answers: Relational State Identification for Spatial World Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41228) • [📄 arXiv](https://arxiv.org/abs/2611.41228) • [📥 PDF](https://arxiv.org/pdf/2611.41228)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Spatial answers do not uniquely determine the world they describe: two visual histories can agree on when a sink and a plant appeared together but not on which way the observer turned. Trained on one answer at a time, a model can therefore merge h...

</details>

<details>
<summary><b>59. Seen, Forgotten, Regained: Label-Free Temporal Structure Recovery in MLLMs</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03034) • [📄 arXiv](https://arxiv.org/abs/2612.03034) • [📥 PDF](https://arxiv.org/pdf/2612.03034)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MLLMs see how a video unfolds in their vision encoder, then partly forget it inside the language model. ReGAIN restores it, using only the model's own vision encoder and no labels. https://xthomasbu.github.io/ReGAIN/

</details>

<details>
<summary><b>60. Critical Sequence Length: A Note on How Document Structure Bounds Gradient-Noise Reduction</b> ⭐ 0</summary>

<br/>

**👥 Authors:** sunnyguha

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03183) • [📄 arXiv](https://arxiv.org/abs/2612.03183) • [📥 PDF](https://arxiv.org/pdf/2612.03183)

**💻 Code:** [⭐ Code](https://github.com/sol0invictus/nanoScaling) • [⭐ Code](https://github.com/huggingface)

> An empirical note on how gradient noise in LLM pre-training depends on batch size versus sequence length. The usual rule treats every token as an independent gradient sample: double the sequence length, halve the batch, and the noise per step stay...

</details>

<details>
<summary><b>61. Werracle v2.0: Constant-Storage EVM Procedural Oracles, Multi-Chain OEV Surveillance, and Formally Verified Liquidation Models</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2609.30719) • [📄 arXiv](https://arxiv.org/abs/2609.30719) • [📥 PDF](https://arxiv.org/pdf/2609.30719)

**💻 Code:** [⭐ Code](https://github.com/pCwOrM/werracle) • [⭐ Code](https://github.com/huggingface)

> Version 2.0 update is now live (arXiv:2609.30719v2): Phase-2 WerracleTripodZMod9.sol cuts pure view forward gas by 92.49% to 16,993 ± 8 gas (38.5k–55.6k full warm tx), paired with a live read-only 12-chain Aave v3 & 1,344-market Morpho Blue OEV ob...

</details>

<details>
<summary><b>62. Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context</b> ⭐ 50</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41874) • [📄 arXiv](https://arxiv.org/abs/2611.41874) • [📥 PDF](https://arxiv.org/pdf/2611.41874)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/llmsforall/millie-runtime)

> Millie 2 runs a 177B language model on an iPhone 18 Pro at 14 tok/s with a short prompt and 10 tok/s at 1M context from a saved KV cache. Expert streaming and residency-biased attention cut storage reads, and recovery training helps Millie 2 stay ...

</details>

<details>
<summary><b>63. GovernRAG: Governance of Retrieval and Response Generation</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Tasneem AS, Maddy824

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02208) • [📄 arXiv](https://arxiv.org/abs/2612.02208) • [📥 PDF](https://arxiv.org/pdf/2612.02208)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> GovernRAG explores how RAG systems can preserve the scope of human deployment approval as source documents and indexes change. It combines an immutable, approval-bound knowledge snapshot with a grounding contract that can abstain. In our small pil...

</details>

<details>
<summary><b>64. Born Attention is Linear: Exact Sub-Quadratic Attention and Constant-State Inference from Quantum Measurement</b> ⭐ 5</summary>

<br/>

**👥 Authors:** crasmarum

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02459) • [📄 arXiv](https://arxiv.org/abs/2612.02459) • [📥 PDF](https://arxiv.org/pdf/2612.02459)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/crasmarum/CNet)

> Attention weights taken as quantum-measurement probabilities |<Q,K>|² over complex queries and keys form an exact finite kernel (rank-one density matrices), so causal attention becomes an exact O(T d²) recurrence with constant-state decoding at an...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 64 |
| 📅 Today | [`2026-12-04.json`](data/daily/2026-12-04.json) | 64 |
| 📆 This Week | [`2026-W48.json`](data/weekly/2026-W48.json) | 257 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 228 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-04 | 64 | [View JSON](data/daily/2026-12-04.json) |
| 📄 2026-12-02 | 85 | [View JSON](data/daily/2026-12-02.json) |
| 📄 2026-12-01 | 79 | [View JSON](data/daily/2026-12-01.json) |
| 📄 2026-11-30 | 29 | [View JSON](data/daily/2026-11-30.json) |
| 📄 2026-11-29 | 22 | [View JSON](data/daily/2026-11-29.json) |
| 📄 2026-11-28 | 22 | [View JSON](data/daily/2026-11-28.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W48 | 257 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |
| 📅 2026-W45 | 107 | [View JSON](data/weekly/2026-W45.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 228 | [View JSON](data/monthly/2026-12.json) |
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
