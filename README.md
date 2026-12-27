<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-42-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9474+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">42</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">146</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">1081</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9474+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 27, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. RSIBench: Can AI Agents Improve Their Own Harnesses?</b> ⭐ 47</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41450) • [📄 arXiv](https://arxiv.org/abs/2612.41450) • [📥 PDF](https://arxiv.org/pdf/2612.41450)

**💻 Code:** [⭐ Code](https://github.com/AgentExams/RSIBench) • [⭐ Code](https://github.com/huggingface)

> RSIBench evaluates whether AI agents can recursively improve their own harnesses from execution trajectories and whether those gains generalize to unseen, held-out tasks. Benchmark: 100 container-isolated tasks (50 train / 50 held-out) across 4 do...

</details>

<details>
<summary><b>2. 3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements</b> ⭐ 30</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41291) • [📄 arXiv](https://arxiv.org/abs/2612.41291) • [📥 PDF](https://arxiv.org/pdf/2612.41291)

**💻 Code:** [⭐ Code](https://github.com/suyoumo/3DGameAgentBench) • [⭐ Code](https://github.com/huggingface)

> Welcome to play our games in arena : https://suyoumo.github.io/3DGameAgentBench_Guess_Arena_latest_publish/#/

</details>

<details>
<summary><b>3. ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zhuo Cai, Xichong Zhang, Zinuo Li, Xixuan Hao, ooff123

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32186) • [📄 arXiv](https://arxiv.org/abs/2612.32186) • [📥 PDF](https://arxiv.org/pdf/2612.32186)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 Excited to share our paper ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLMs . Modern hybrid LLMs (interleaving linear recurrence like Mamba-2, Gated DeltaNet, or KDA with full softmax attention) compress r...

</details>

<details>
<summary><b>4. Omni-Agent: Harnessing Agents for Any Modality</b> ⭐ 16</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35524) • [📄 arXiv](https://arxiv.org/abs/2612.35524) • [📥 PDF](https://arxiv.org/pdf/2612.35524)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Omni-Verses/Omni-Agent)

> Omni-Agent is an open-source agent harness that lets any LLM perceive, understand and reason over arbitrary modalities, without training. 🎬 Watch the film (3:36, with sound): People and instruments produce far more than text, images, audio and vid...

</details>

<details>
<summary><b>5. Organizational AGI: From Autonomous Agents to Self-Evolving Organizations</b> ⭐ 63</summary>

<br/>

**👥 Authors:** Xiang Liu, Kun Liu, Youjin Wang, Cheng Yang, HY-Wan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.31967) • [📄 arXiv](https://arxiv.org/abs/2612.31967) • [📥 PDF](https://arxiv.org/pdf/2612.31967)

**💻 Code:** [⭐ Code](https://github.com/NoetixAI/awesome-org-agi) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 Co-author here sharing Organizational AGI: From Autonomous Agents to Self-Evolving Organizations . Static multi-agent pipelines break over long horizons: session context drifts, unchecked workspace edits cascade, and swapping even o...

</details>

<details>
<summary><b>6. Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate</b> ⭐ 41</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39353) • [📄 arXiv](https://arxiv.org/abs/2612.39353) • [📥 PDF](https://arxiv.org/pdf/2612.39353)

**💻 Code:** [⭐ Code](https://github.com/biuboomc/Multivac-RSI) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 Author team here — happy to share a quick TL;DR of Multivac-RSI ! Named after the self-evolving computer in Isaac Asimov's The Last Question (1956), Multivac-RSI starts from a simple gap: recursive self-improvement (RSI) is a genera...

</details>

<details>
<summary><b>7. WorldVerse: Any Views To Compose, One World To Traverse</b> ⭐ 31</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39578) • [📄 arXiv](https://arxiv.org/abs/2612.39578) • [📥 PDF](https://arxiv.org/pdf/2612.39578)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/YuxueYang1204/WorldVerse)

> Hi everyone! 👋 I'm Yuxue, co-first author of WorldVerse. Excited to share our work with the community! WorldVerse is a generative world model that lets you freely compose arbitrary viewpoints, continuous camera trajectories, and multiple explorati...

</details>

<details>
<summary><b>8. RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41368) • [📄 arXiv](https://arxiv.org/abs/2612.41368) • [📥 PDF](https://arxiv.org/pdf/2612.41368)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 We’re excited to share our latest paper from KlingAI Research . 📄 RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents 🌐 Project Page TL;DR One static agent harness cannot serve every workflow well—long-horizon tasks...

</details>

<details>
<summary><b>9. PixRenderer: VAE-Free Streaming Generative Reference Rendering</b> ⭐ 124</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41443) • [📄 arXiv](https://arxiv.org/abs/2612.41443) • [📥 PDF](https://arxiv.org/pdf/2612.41443)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Enderfga/PixRenderer)

> Any structure in. Pixels out. PixRenderer turns any structure video from a game engine or an agent into finished video while the structure is still arriving: grey boxes, semantic maps, depth, drawings, point clouds, skeletons, body meshes. 🪶 No VA...

</details>

<details>
<summary><b>10. LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence</b> ⭐ 1.33k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38897) • [📄 arXiv](https://arxiv.org/abs/2612.38897) • [📥 PDF](https://arxiv.org/pdf/2612.38897)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5)

> Hey everyone! 👋 We're excited to introduce LLaVA-OneVision-2.5 (OV2.5) , a family of 4B and 9B multimodal models that unify offline and streaming video understanding with shared weights, supporting full-frame-rate video streaming at up to 30 FPS ....

</details>

<details>
<summary><b>11. MoRA-World: A World Robots Can Practice In</b> ⭐ 21</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40964) • [📄 arXiv](https://arxiv.org/abs/2612.40964) • [📥 PDF](https://arxiv.org/pdf/2612.40964)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/morphi-ai/MoRA-World)

> How much practice can a robot get from a single demonstration? We built MoRA-World , a hybrid simulator that combines 3D guidance with video generation. Our One → Many → Photorealistic (OMP) pipeline uses a coding agent to turn one demonstration i...

</details>

<details>
<summary><b>12. Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?</b> ⭐ 18</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41441) • [📄 arXiv](https://arxiv.org/abs/2612.41441) • [📥 PDF](https://arxiv.org/pdf/2612.41441)

**💻 Code:** [⭐ Code](https://github.com/VVeiCao/RetakeBench) • [⭐ Code](https://github.com/huggingface)

> Video models can now re-shoot a real video from a new camera angle, but common metrics like CLIP and VBench often reward retakes that miss the camera path or break the subject. RetakeBench rebuilds each real video in 4D and renders it from the new...

</details>

<details>
<summary><b>13. WAM Beats VLA on Most Tasks in a Controlled Comparison</b> ⭐ 20</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41454) • [📄 arXiv](https://arxiv.org/abs/2612.41454) • [📥 PDF](https://arxiv.org/pdf/2612.41454)

**💻 Code:** [⭐ Code](https://github.com/iPPLab/WAM-vs-VLA) • [⭐ Code](https://github.com/huggingface)

> Why do World Action Models outperform Vision-Language-Action models? We compare W-WAM and Q-VLA under controlled conditions, matching their action expert architecture, training data, and training schedules. Across 114 simulated tasks, W-WAM wins 6...

</details>

<details>
<summary><b>14. The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache</b> ⭐ 29</summary>

<br/>

**👥 Authors:** lucianbicsi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40502) • [📄 arXiv](https://arxiv.org/abs/2612.40502) • [📥 PDF](https://arxiv.org/pdf/2612.40502)

**💻 Code:** [⭐ Code](https://github.com/hashgrid-labs/kvbits) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>15. Nesterov Policy Optimization</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41057) • [📄 arXiv](https://arxiv.org/abs/2612.41057) • [📥 PDF](https://arxiv.org/pdf/2612.41057)

**💻 Code:** [⭐ Code](https://github.com/callsys/NPO) • [⭐ Code](https://github.com/huggingface)

> How can an LLM learn from stale rollouts without losing ground on general text? Nesterov Policy Optimization (NPO) uses a moving reference policy to keep updates stable as training progresses. With asynchronous FP4 rollouts on Qwen3.6-35B-A3B, NPO...

</details>

<details>
<summary><b>16. Adaptive Gradient Descent Breaks the Silver Rate</b> ⭐ 1</summary>

<br/>

**👥 Authors:** sizzziy

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38130) • [📄 arXiv](https://arxiv.org/abs/2612.38130) • [📥 PDF](https://arxiv.org/pdf/2612.38130)

**💻 Code:** [⭐ Code](https://github.com/sizzziy/adaptive-gd-break-silver) • [⭐ Code](https://github.com/huggingface)

> In this paper, we show that gradient descent with adaptive stepsizes achieves a strictly faster convergence rate than gradient descent with any deterministic stepsize schedule fixed in advance. In particular, we improve upon the silver exponent of...

</details>

<details>
<summary><b>17. Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning</b> ⭐ 189</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41432) • [📄 arXiv](https://arxiv.org/abs/2612.41432) • [📥 PDF](https://arxiv.org/pdf/2612.41432)

**💻 Code:** [⭐ Code](https://github.com/mbzuai-oryx/LoopedWSP) • [⭐ Code](https://github.com/huggingface)

> We ask an LLM to write one step of an algorithm into the weights of a transformer block, and a looped transformer repeats the block as many times as the input needs. On Maze-Hard, a written transformer with 20K weights solves 100% of the test maze...

</details>

<details>
<summary><b>18. CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows</b> ⭐ 13</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41332) • [📄 arXiv](https://arxiv.org/abs/2612.41332) • [📥 PDF](https://arxiv.org/pdf/2612.41332)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/wangyuchi369/CADFlow_Bench)

> Multimodal large language models are increasingly deployed as agents for professional work, making it essential to evaluate whether advances in their capabilities translate into reliable completion of workflows traditionally carried out by human e...

</details>

<details>
<summary><b>19. State in Plain Words: How Language Reshapes Work Across LLM Agent Handoffs</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40097) • [📄 arXiv](https://arxiv.org/abs/2612.40097) • [📥 PDF](https://arxiv.org/pdf/2612.40097#page=15)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/anthropics/claude-code/issues/81955)

> Hi everyone! First author here 👋 LLM agents use natural language to make plans, summarize progress, exchange ideas, reflect on experience, and build on each other’s work. We are interested in how the properties of natural language itself shape the...

</details>

<details>
<summary><b>20. Human-Venus: A Vision-Language Model for Human-Centric Image and Video Understanding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32047) • [📄 arXiv](https://arxiv.org/abs/2612.32047) • [📥 PDF](https://arxiv.org/pdf/2612.32047)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ant-research/Human-Venus)

> Hi everyone! 👋 Excited to share Human-Venus and Individua with the community! VLMs can often describe what is happening but struggle to track who is doing what across frames, viewpoints, and camera cuts. We’re open-sourcing: Human-Venus — A 27B VL...

</details>

<details>
<summary><b>21. Spatial Coding First Exam: Evaluating Native Spatial Coding of VLMs in Metric Space</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39846) • [📄 arXiv](https://arxiv.org/abs/2612.39846) • [📥 PDF](https://arxiv.org/pdf/2612.39846)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project page: https://ganwanshui.github.io/Spatial-Coding-First-Exam/

</details>

<details>
<summary><b>22. From Parts to Sim: Bottom-Up Autoregressive Generation of Sim-Ready 3D Assets</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39800) • [📄 arXiv](https://arxiv.org/abs/2612.39800) • [📥 PDF](https://arxiv.org/pdf/2612.39800)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project page: https://yinoqifu00.github.io/parts-to-sim/

</details>

<details>
<summary><b>23. BambooSR: Super-Resolving Dark Matter Detection with Physics-Aware Implicit Neural Representation</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Xun Chen, Chencheng Han, Youhui Yun, Lin Gu, SeanDF

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.31909) • [📄 arXiv](https://arxiv.org/abs/2612.31909) • [📥 PDF](https://arxiv.org/pdf/2612.31909)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SeanDF333/BambooSR)

> Can we improve the resolution of a particle detector without installing a single additional sensor? Excited to share BambooSR, our ICLR 2027 paper on bringing physics-aware implicit neural representations to dark matter detection! BambooSR reconst...

</details>

<details>
<summary><b>24. SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.37326) • [📄 arXiv](https://arxiv.org/abs/2612.37326) • [📥 PDF](https://arxiv.org/pdf/2612.37326)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Effective monitoring of increasingly capable language models requires affordable methods that generalize across settings and access evidence beyond outputs. Existing monitoring methods, such as specialist probes, LLM-as-a-judge approaches and acti...

</details>

<details>
<summary><b>25. What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Lixin Liu, Hong Wang, Jiarui Yu, Zhezheng Hao, Yongkang Yang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40749) • [📄 arXiv](https://arxiv.org/abs/2612.40749) • [📥 PDF](https://arxiv.org/pdf/2612.40749)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> An analysis and a strong method for OPSD

</details>

<details>
<summary><b>26. SingVL: Strengthening and Unifying Specialist Capabilities in Vision-Language Models</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.33738) • [📄 arXiv](https://arxiv.org/abs/2612.33738) • [📥 PDF](https://arxiv.org/pdf/2612.33738)

**💻 Code:** [⭐ Code](https://github.com/inclusionAI/SingVL) • [⭐ Code](https://github.com/huggingface)

> Homepage: https://www.inclusion-ai.org/SingVL/ Code: https://github.com/inclusionAI/SingVL

</details>

<details>
<summary><b>27. CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging</b> ⭐ 38</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38977) • [📄 arXiv](https://arxiv.org/abs/2612.38977) • [📥 PDF](https://arxiv.org/pdf/2612.38977)

**💻 Code:** [⭐ Code](https://github.com/inclusionAI/Uni-merge) • [⭐ Code](https://github.com/huggingface)

> Homepage: https://www.inclusion-ai.org/Uni-merge/ Code: https://github.com/inclusionAI/Uni-merge Model: https://huggingface.co/collections/inclusionAI/uni-merge

</details>

<details>
<summary><b>28. DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39741) • [📄 arXiv](https://arxiv.org/abs/2612.39741) • [📥 PDF](https://arxiv.org/pdf/2612.39741)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/bjzhb666/DESA)

> [ICLR2027] An effective merging method for RLVR experts.

</details>

<details>
<summary><b>29. Beyond a Single Agent: Information-Flow Control Against Prompt Infection in Multi-Agent LLM Systems</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Sandra Geisler, Soo-Yon Kim, Johannes Lohmöller, Tolga Erdönmez, mx-mx

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.37946) • [📄 arXiv](https://arxiv.org/abs/2612.37946) • [📥 PDF](https://arxiv.org/pdf/2612.37946)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MASIF extends information-flow control (FIDES-style) from single agents to multi-agent LLM systems. Massette is a multi-agent prompt-infection benchmark built on AgentDojo. Accepted at IEEE SaTML 2027.

</details>

<details>
<summary><b>30. SpaceNeXt: Spatial Understanding Is All About Language-Geometry Consistency</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.30876) • [📄 arXiv](https://arxiv.org/abs/2612.30876) • [📥 PDF](https://arxiv.org/pdf/2612.30876)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/HVision-NKU/SpaceNeXt)

> Why estimate spatial answers when we can compute them? We introduce SpaceNeXt , a framework that turns spatial understanding into two steps: identify the referenced objects across video frames, then compute spatial answers in a shared 3D space. Th...

</details>

<details>
<summary><b>31. DreamTamer: From Lucky Samples to Reliable Futures in Action Conditioned World Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39173) • [📄 arXiv](https://arxiv.org/abs/2612.39173) • [📥 PDF](https://arxiv.org/pdf/2612.39173)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Action-conditioned world models (ACWMs) are increasingly used as simulators for robot policy learning, planning, and evaluation. However, we observe that pretrained ACWMs are surprisingly fragile: under the exact same observations and robot action...

</details>

<details>
<summary><b>32. Do LLM Reviewers Favor LLM-Rewritten Papers? Evidence from Neutral and Acceptance-Maximizing Rewrites</b> ⭐ 1</summary>

<br/>

**👥 Authors:** yj12869741

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41229) • [📄 arXiv](https://arxiv.org/abs/2612.41229) • [📥 PDF](https://arxiv.org/pdf/2612.41229)

**💻 Code:** [⭐ Code](https://github.com/12869741/AIRBench) • [⭐ Code](https://github.com/huggingface)

> What an AI reviewer rewards can shape what authors optimize.

</details>

<details>
<summary><b>33. Big Agent is Watching You: An Empirical Study of Things That Should Probably Not Work</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ziyan Liu, Tianfu Wang, Qianzhen Chen, Xilin Xia, zzzzzzzzzzhao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39025) • [📄 arXiv](https://arxiv.org/abs/2612.39025) • [📥 PDF](https://arxiv.org/pdf/2612.39025)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Big Agent is Watching You

</details>

<details>
<summary><b>34. WEDex: Can Frontier Models Control Two Dexterous Hands in the Real World?</b> ⭐ 12</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40532) • [📄 arXiv](https://arxiv.org/abs/2612.40532) • [📥 PDF](https://arxiv.org/pdf/2612.40532)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/worldEngineDev/WEDex-Harness)

> Real-world benchmark in which seven frontier models control a bimanual robot with two five-fingered hands through one shared agent harness: 33 tasks, 4,305 human-judged trials. The best model succeeds in 45.2% of its trials. Trial videos and the l...

</details>

<details>
<summary><b>35. Language Models as Observers of Their Own Bias</b> ⭐ 0</summary>

<br/>

**👥 Authors:** emilioferrara

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.34280) • [📄 arXiv](https://arxiv.org/abs/2612.34280) • [📥 PDF](https://arxiv.org/pdf/2612.34280)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a language model tell you in advance when it will go along with a stereotype? We ask Qwen3.6-27B, Gemma-4-31B and Mistral Small 3.2 to forecast their own answers, then compare each forecast with those of outside observers. The self-report adds...

</details>

<details>
<summary><b>36. From Policies to Systems: Characterizing and Optimizing Embodied AI Execution with EmbodiedPerf</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40954) • [📄 arXiv](https://arxiv.org/abs/2612.40954) • [📥 PDF](https://arxiv.org/pdf/2612.40954)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/wan-research-group/EmbodiedPerf)

> We’re excited to share EmbodiedPerf , an open-source benchmark suite for measuring, understanding, and optimizing the execution efficiency of embodied AI systems. Embodied AI couples computation with physical actions and latency-sensitive feedback...

</details>

<details>
<summary><b>37. Knowledge Distillation as Conditional Generation</b> ⭐ 9</summary>

<br/>

**👥 Authors:** Bei Yu, Pengguang Chen, Qingshan Xu, Beier Zhu, Jiequan Cui

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2507.14503) • [📄 arXiv](https://arxiv.org/abs/2507.14503) • [📥 PDF](https://arxiv.org/pdf/2507.14503)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation)

> Hi everyone! 👋 Our paper Knowledge Distillation as Conditional Generation (CondKD) is accepted at ICLR 2027 . 💡 Can we learn better representations through conditional generation? Conventional knowledge distillation typically relies on matching te...

</details>

<details>
<summary><b>38. Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices</b> ⭐ 0</summary>

<br/>

**👥 Authors:** emilioferrara

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.34295) • [📄 arXiv](https://arxiv.org/abs/2612.34295) • [📥 PDF](https://arxiv.org/pdf/2612.34295)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a language model tell when a cue has changed its answer, and does reasoning help? We test Qwen3-8B, Qwen3.6-27B and Gemma-4-31B over 11,520 trials with four kinds of cue: oversight notices, user opinions, wrong answer keys and casual writing. ...

</details>

<details>
<summary><b>39. World2Code: Rethinking the Role of Video Diffusion in Code World Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Wenguan Wang, Bingshan Hu, Yanming Yang, Yangguang Zhang, Xuechen Wang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41084) • [📄 arXiv](https://arxiv.org/abs/2612.41084) • [📥 PDF](https://arxiv.org/pdf/2612.41084)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project Page: https://kevinwang363.github.io/World2Code/

</details>

<details>
<summary><b>40. MetaEDA-Bench: Can AI Agents Build the Tools That Design Chips?</b> ⭐ 14</summary>

<br/>

**👥 Authors:** Bingzhe Wu, Shenglu Hua, Chenhao Xue, Zhihang Yuan, Yi Ren

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35130) • [📄 arXiv](https://arxiv.org/abs/2612.35130) • [📥 PDF](https://arxiv.org/pdf/2612.35130)

**💻 Code:** [⭐ Code](https://github.com/hahnyuan/MetaEDA-Bench) • [⭐ Code](https://github.com/huggingface)

> MetaEDA-Bench tests whether AI agents can write their own chip design tools. It covers 105 tasks across 15 circuits, from RTL design to routed layouts.

</details>

<details>
<summary><b>41. R^2: Geometric Regressors Are Effective Point Cloud Registration Learners</b> ⭐ 11</summary>

<br/>

**👥 Authors:** Zhiqiang Tian, Hao Hu, Runzhao Yao, Xiangtai Yang, Dh293

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.37025) • [📄 arXiv](https://arxiv.org/abs/2612.37025) • [📥 PDF](https://arxiv.org/pdf/2612.37025)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DengH293/R2)

> How do you train a registration model on a point that appears in only one of two scans? With R², we use the relative pose to give every sampled point a target in a shared 3D frame, even outside the overlap. At inference, we find mutual nearest nei...

</details>

<details>
<summary><b>42. PhysBarrier-WM: Division-Free Polytope Control Barriers, Stateless Antithetic Dithering, and Structure-Preserving Online World Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Lngel Kyo

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41052) • [📄 arXiv](https://arxiv.org/abs/2612.41052) • [📥 PDF](https://arxiv.org/pdf/2612.41052)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Author here. PhysBarrier-WM targets three coupled failure modes in GPU-parallel contact-rich control: deterministic 4-bit quantization staircases exploited by planners, warp divergence/divisions in QP safety shields, and fixed-model barrier lockup...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 42 |
| 📅 Today | [`2026-12-27.json`](data/daily/2026-12-27.json) | 42 |
| 📆 This Week | [`2026-W51.json`](data/weekly/2026-W51.json) | 146 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 1081 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-27 | 42 | [View JSON](data/daily/2026-12-27.json) |
| 📄 2026-12-26 | 42 | [View JSON](data/daily/2026-12-26.json) |
| 📄 2026-12-25 | 15 | [View JSON](data/daily/2026-12-25.json) |
| 📄 2026-12-24 | 14 | [View JSON](data/daily/2026-12-24.json) |
| 📄 2026-12-23 | 17 | [View JSON](data/daily/2026-12-23.json) |
| 📄 2026-12-22 | 10 | [View JSON](data/daily/2026-12-22.json) |
| 📄 2026-12-21 | 6 | [View JSON](data/daily/2026-12-21.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W51 | 146 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 1081 | [View JSON](data/monthly/2026-12.json) |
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
