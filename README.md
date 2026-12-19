<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-58-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9270+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">58</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">189</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">877</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9270+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 19, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.23279) • [📄 arXiv](https://arxiv.org/abs/2612.23279) • [📥 PDF](https://arxiv.org/pdf/2612.23279)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/lab260ai/AASIST4)

> I’m a co-author of AASIST4. We’re releasing a new state-of-the-art speech deepfake detector (4.05% pooled EER across 15 public benchmarks), three new datasets (LRLspoof for low-resource languages, EchoOfDysarthria for dysarthric speech, and RuASD ...

</details>

<details>
<summary><b>2. ARC-AGI-3D: Benchmarking Task Execution from Abstract Goals in Simulated 3D Environments</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28817) • [📄 arXiv](https://arxiv.org/abs/2612.28817) • [📥 PDF](https://arxiv.org/pdf/2612.28817)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Tulirous/ARC-AGI-3D)

> We introduce ARC-AGI-3D, a physics-based benchmark that challenges agents to turn abstract goals into actions through visual exploration, reasoning, and interaction. Across 12 simulated 3D environments, 48 tasks, and 96 instruction variants, the b...

</details>

<details>
<summary><b>3. ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices</b> ⭐ 20</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29160) • [📄 arXiv](https://arxiv.org/abs/2612.29160) • [📥 PDF](https://arxiv.org/pdf/2612.29160)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DAGroup-PKU/ESPA)

> ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices

</details>

<details>
<summary><b>4. WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence</b> ⭐ 175</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29238) • [📄 arXiv](https://arxiv.org/abs/2612.29238) • [📥 PDF](https://arxiv.org/pdf/2612.29238)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/OpenEnvision/WorldAtlas)

> We introduce WorldAtlas, a large-scale evaluation arena for video generation foundation models and world models, providing a unified framework to assess visual quality, spatiotemporal consistency, physical plausibility, controllability, and long-t...

</details>

<details>
<summary><b>5. Recurva: Explicit Recursive Self-Improvement via Nested Loops</b> ⭐ 32</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29132) • [📄 arXiv](https://arxiv.org/abs/2612.29132) • [📥 PDF](https://arxiv.org/pdf/2612.29132)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LARK-AI-Lab/Recurva)

> Repo Link: https://github.com/LARK-AI-Lab/Recurva ArXiv Link: https://arxiv.org/abs/2612.29132 Document Link: https://recurva.readthedocs.io/en/latest/

</details>

<details>
<summary><b>6. COOK-E: Beyond Solo Tasks, Towards Human-Robot Collaboration in Long-Horizon Kitchen Tasks</b> ⭐ 17</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27404) • [📄 arXiv](https://arxiv.org/abs/2612.27404) • [📥 PDF](https://arxiv.org/pdf/2612.27404)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/worv-ai/COOK-E)

> Reliable human-robot collaboration (HRC) requires the joint evaluation of four robot capabilities: manipulation, planning, communication, and latency. In COOK-E, a robot works with an adaptive simulated human partner in a shared kitchen workspace....

</details>

<details>
<summary><b>7. Agentic Behavioral Perception with SubtleLens: Evolving Harnesses for Nonverbal Shifts in Dyadic Interaction</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29005) • [📄 arXiv](https://arxiv.org/abs/2612.29005) • [📥 PDF](https://arxiv.org/pdf/2612.29005)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/CoderChen01/agentic-behavioral-perception)

> We introduce Agentic Behavioral Perception to actively investigate fleeting nonverbal shifts in dyadic dialogue, contributing our DyadKit query engine, the SubtleLens testbed it powers, and a harness-evolution baseline to probe fixed base models a...

</details>

<details>
<summary><b>8. PEAR-Go: Learning to Use Robots Efficiently</b> ⭐ 50</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29072) • [📄 arXiv](https://arxiv.org/abs/2612.29072) • [📥 PDF](https://arxiv.org/pdf/2612.29072)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/czg1225/PEAR-Go)

> PEAR-Go is an efficient post-training framework for native Robot-Use Agents that achieves superior performance while reducing both RL and inference costs by 80%. We provide a strong and affordable baseline for RUA post-training. Our Paper, Code, M...

</details>

<details>
<summary><b>9. AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?</b> ⭐ 32</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29408) • [📄 arXiv](https://arxiv.org/abs/2612.29408) • [📥 PDF](https://arxiv.org/pdf/2612.29408)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/mbzuai-oryx/autocv-bench)

> Can a frontier model build a vision system that outperforms the model itself? While frontier models struggle with precision-demanding vision tasks, they may possess the visual reasoning and computer vision knowledge needed to develop specialized s...

</details>

<details>
<summary><b>10. FEAL: The First Exam for Agentic Laboratories</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.25628) • [📄 arXiv](https://arxiv.org/abs/2612.25628) • [📥 PDF](https://arxiv.org/pdf/2612.25628)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> FEAL: The First Exam for Agentic Laboratories

</details>

<details>
<summary><b>11. RoboForcing: Streaming Action-Conditioned World Models across Embodiments</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28590) • [📄 arXiv](https://arxiv.org/abs/2612.28590) • [📥 PDF](https://arxiv.org/pdf/2612.28590)

**💻 Code:** [⭐ Code](https://github.com/UNIA0735/roboforcing-code) • [⭐ Code](https://github.com/huggingface)

> RoboForcing: Streaming Action-Conditioned World Models across Embodiments

</details>

<details>
<summary><b>12. SceneCompiler: Build Less, See Better for Token-Efficient Spatial Reasoning over Videos</b> ⭐ 17</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.26210) • [📄 arXiv](https://arxiv.org/abs/2612.26210) • [📥 PDF](https://arxiv.org/pdf/2612.26210)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Visionary-Laboratory/SceneCompiler)

> SceneCompiler — Build Less, See Better. Instead of spending massive amounts of tokens on video inputs, let the model build a compact, task-relevant 3D scene and actively select informative viewpoints for spatial reasoning. With GPT-6 Astra, SceneC...

</details>

<details>
<summary><b>13. StereoGraft: Training-Free Text-To-Stereo Video Generation Via Stereo Branching</b> ⭐ 16</summary>

<br/>

**👥 Authors:** Dani Lischinski, Noam Issachar, Matanl, IsraelBenDavid

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29130) • [📄 arXiv](https://arxiv.org/abs/2612.29130) • [📥 PDF](https://arxiv.org/pdf/2612.29130)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/IsraelBenDavid/StereoGraft)

> Training Free Stereo Video Generation

</details>

<details>
<summary><b>14. Can Text-LLMs Directly Read and Write Audio? A Cross-Domain Auditory Check-up for Frontier Models</b> ⭐ 23</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22854) • [📄 arXiv](https://arxiv.org/abs/2612.22854) • [📥 PDF](https://arxiv.org/pdf/2612.22854)

**💻 Code:** [⭐ Code](https://github.com/MM-Speech/AudioGram) • [⭐ Code](https://github.com/huggingface)

> Frontier large language models (LLMs) possess rich acoustic knowledge, yet can they truly read and write sound? We introduce AudioGram, a benchmark with 618 cases across 12 tasks in speech, general audio, and music. Through a unified text-only int...

</details>

<details>
<summary><b>15. DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising</b> ⭐ 12</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29037) • [📄 arXiv](https://arxiv.org/abs/2612.29037) • [📥 PDF](https://arxiv.org/pdf/2612.29037)

**💻 Code:** [⭐ Code](https://github.com/iPPLab/DirectAct) • [⭐ Code](https://github.com/huggingface)

> DirectAct predicts an entire robot action chunk in one expert call. Across 50 RoboTwin tasks, it achieves 91.03% success versus 91.26% for ten-step FlowMatching. Across RoboTwin, LIBERO and real-world Franka trials, DirectAct speeds up the action ...

</details>

<details>
<summary><b>16. ActAlign: Action-Aware Representation Alignment for Generalizable Vision-Language-Action Models</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21677) • [📄 arXiv](https://arxiv.org/abs/2612.21677) • [📥 PDF](https://arxiv.org/pdf/2612.21677)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Lydia-yang/ActAlign)

> ActAlign makes a VLA's VLM action-aware: its tokens are trained to reconstruct the actions through the action decoder shared with the diffusion action head. Training only, no extra data. LIBERO-Plus 74.1 → 78.4, RoboTwin 2.0 (Random) 87.4 → 91.6. ...

</details>

<details>
<summary><b>17. Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring</b> ⭐ 16</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.25928) • [📄 arXiv](https://arxiv.org/abs/2612.25928) • [📥 PDF](https://arxiv.org/pdf/2612.25928)

**💻 Code:** [⭐ Code](https://github.com/SpeedAI-Lab/Codar-Bio-Bench) • [⭐ Code](https://github.com/huggingface)

> 🚀 Introducing Codar-Bio-Bench: Can AI agents back up their scientific claims? A convincing research report is not necessarily a validated scientific finding. As AI agents move from answering questions to conducting autonomous research, we need to ...

</details>

<details>
<summary><b>18. EMCoP: Efficient Multi-Task Cooperative Perception</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29142) • [📄 arXiv](https://arxiv.org/abs/2612.29142) • [📥 PDF](https://arxiv.org/pdf/2612.29142)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/UCR-Vision-and-Learning-Group/EMCoP)

> Vehicles can see what’s hidden from one another, but different perception tasks often share overlapping information. EMCoP learns how much each vehicle should send across tasks and which updates it can skip. On V2X-Sim, it preserves 92.44% of the ...

</details>

<details>
<summary><b>19. UE-Edit: Engine-Rendered High-Consistency Pairs for Instruction-Based Video Editing</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21694) • [📄 arXiv](https://arxiv.org/abs/2612.21694) • [📥 PDF](https://arxiv.org/pdf/2612.21694)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>20. Pelican-Sim 2.0: A Unified World Model Simulator for Open-World Embodied Interaction</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28983) • [📄 arXiv](https://arxiv.org/abs/2612.28983) • [📥 PDF](https://arxiv.org/pdf/2612.28983)

**💻 Code:** [⭐ Code](https://github.com/Open-X-Humanoid/Pelican-Sim2.0) • [⭐ Code](https://github.com/huggingface)

> Pelican-Sim 2.0 is a unified world model simulator that combines composable visual actions, progressive cross-domain training, and agentic memory to enable precise, consistent, and long-horizon simulation of open-world embodied interactions.

</details>

<details>
<summary><b>21. ARISE: Rehearsing Robot Actions with a Self-Evolving Stage-Structured Skill Tree</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24235) • [📄 arXiv](https://arxiv.org/abs/2612.24235) • [📥 PDF](https://arxiv.org/pdf/2612.24235)

**💻 Code:** [⭐ Code](https://github.com/Wrioste/ARISE) • [⭐ Code](https://github.com/huggingface)

> ARISE brings physical reasoning to robot manipulation. A vision-language model rehearses and refines proposed actions before execution, guided by a self-evolving skill tree that accumulates and shares physical knowledge across tasks, policies, and...

</details>

<details>
<summary><b>22. In-Context Learning as a Rehearsal of Recovery for Depth Pruning</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29360) • [📄 arXiv](https://arxiv.org/abs/2612.29360) • [📥 PDF](https://arxiv.org/pdf/2612.29360)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/naver-ai/ICL4DepthPruning)

> A trained model is often bigger and slower than we can afford, and removing whole layers is the simplest way to shrink it. But which layers can an LLM lose? You only find out after repairing the pruned model, and there are far too many choices to ...

</details>

<details>
<summary><b>23. REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27713) • [📄 arXiv](https://arxiv.org/abs/2612.27713) • [📥 PDF](https://arxiv.org/pdf/2612.27713)

**💻 Code:** [⭐ Code](https://github.com/NVIDIA-NeMo/labs-molt) • [⭐ Code](https://github.com/huggingface)

> REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

</details>

<details>
<summary><b>24. OctoPhys: Orthogonal Disentanglement of Concurrent Events for Physically Plausible Video Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29445) • [📄 arXiv](https://arxiv.org/abs/2612.29445) • [📥 PDF](https://arxiv.org/pdf/2612.29445)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Recent video generation models produce visually compelling videos, yet they often struggle to depict physically plausible dynamics. This challenge becomes more pronounced when multiple physical events unfold simultaneously: models may entangle dis...

</details>

<details>
<summary><b>25. Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Wooseok Gwak, Hyunsu Ye, Sangjin Choi, Seungjae Lim, Sukmin Cho

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28028) • [📄 arXiv](https://arxiv.org/abs/2612.28028) • [📥 PDF](https://arxiv.org/pdf/2612.28028)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We propose Weir for efficiently serving load-adaptive test-time search.

</details>

<details>
<summary><b>26. Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis</b> ⭐ 55</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28290) • [📄 arXiv](https://arxiv.org/abs/2612.28290) • [📥 PDF](https://arxiv.org/pdf/2612.28290)

**💻 Code:** [⭐ Code](https://github.com/cirrus-agents/cirrus-search) • [⭐ Code](https://github.com/huggingface)

> 🚀 Introducing Cirrus-Search: A frontier-competitive search agent with just 3B active parameters! Today, we're sharing Cirrus-Search and a 26-page technical report detailing our end-to-end post-training recipe. ☁️ One of our goals with this work wa...

</details>

<details>
<summary><b>27. Generative Verification of Evolving Code States for Early Feedback and RL Rewards</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Jiashuai Liu, Jiahao Wang, Taolin Zhang, Sudanl, MichaelErchi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29253) • [📄 arXiv](https://arxiv.org/abs/2612.29253) • [📥 PDF](https://arxiv.org/pdf/2612.29253)

**💻 Code:** [⭐ Code](https://github.com/mazihan880/CodeVerifier) • [⭐ Code](https://github.com/huggingface)

> CodeVerifier

</details>

<details>
<summary><b>28. DashWorld: Benchmarking Visual World Modeling on Dashboards</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17885) • [📄 arXiv](https://arxiv.org/abs/2612.17885) • [📥 PDF](https://arxiv.org/pdf/2612.17885)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DabiriAghdam/DashWorld)

> First author here! DashWorld tests whether multimodal models can predict how a screen will change before they act, using 188 real dashboards in 12 languages. Vision-language models pick the right future screenshot up to 98.6% of the time, but thei...

</details>

<details>
<summary><b>29. Benchmarking Embodied Fluid Intelligence</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29393) • [📄 arXiv](https://arxiv.org/abs/2612.29393) • [📥 PDF](https://arxiv.org/pdf/2612.29393)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/apple-aiml-research/ml-flint)

> Accepted to ICLR 2027

</details>

<details>
<summary><b>30. Ageval: Composable and Durable Framework for Evaluating Long-Running Agents</b> ⭐ 86</summary>

<br/>

**👥 Authors:** Kaitao Song, Xinyin Ma, Luhao Zhu, Yuchen Yan, JunhaoZhuo

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28044) • [📄 arXiv](https://arxiv.org/abs/2612.28044) • [📥 PDF](https://arxiv.org/pdf/2612.28044)

**💻 Code:** [⭐ Code](https://github.com/ZJU-REAL/ageval) • [⭐ Code](https://github.com/huggingface)

> 🦉 Introducing ageval — a composable and durable framework for evaluating long-running agents. What happens when an agent crashes two hours into an evaluation? With ageval, you can: Compose — swap models, harnesses, and environments without rewriti...

</details>

<details>
<summary><b>31. What to Trust, What to Learn: A Grounded Learning Curriculum for Self-Evolving Large Multimodal Models</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29446) • [📄 arXiv](https://arxiv.org/abs/2612.29446) • [📥 PDF](https://arxiv.org/pdf/2612.29446)

**💻 Code:** [⭐ Code](https://github.com/mbzuai-oryx/Grounded-Self-Evolving-Curriculum) • [⭐ Code](https://github.com/huggingface)

> We show that self-evolving multimodal models can't fully trust their own signals: majority votes reinforce confident mistakes, and uncertainty rewards favor invalid questions. Our grounded learning curriculum takes what to trust from a frozen dete...

</details>

<details>
<summary><b>32. Rethinking Exploration in Online RL with Diffusion-Based Robot Policies</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17766) • [📄 arXiv](https://arxiv.org/abs/2612.17766) • [📥 PDF](https://arxiv.org/pdf/2612.17766)

**💻 Code:** [⭐ Code](https://github.com/zeeshank95/PACE-GRPO) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>33. Correlation Is Not Agreement: Rethinking World Models as Robot Policy Evaluators</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.26425) • [📄 arXiv](https://arxiv.org/abs/2612.26425) • [📥 PDF](https://arxiv.org/pdf/2612.26425)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a world model rank robot policies perfectly and still get nearly half the trials wrong? TwinTrial pairs imagined rollouts with 419 real robot trials. In open-loop replay, Ego-100k ranked all three policies correctly, yet its verdicts disagreed...

</details>

<details>
<summary><b>34. A^2-JEPA: From Continuation to Consequences, Learning Action Dynamics in JEPA World Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jingheng Ma, Boyao Yang, Mingxi Huang, Yijun Shen, lj24

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28528) • [📄 arXiv](https://arxiv.org/abs/2612.28528) • [📥 PDF](https://arxiv.org/pdf/2612.28528)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> JEPA world models trained only on expert demonstrations learn continuation rather than consequences: the expert's action is almost fully determined by the state, so the model never sees what other actions would do. A²-JEPA perturbs the expert's co...

</details>

<details>
<summary><b>35. Joint Discrete Diffusion</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Ole Winther, Andreas Bjerregaard

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29437) • [📄 arXiv](https://arxiv.org/abs/2612.29437) • [📥 PDF](https://arxiv.org/pdf/2612.29437)

**💻 Code:** [⭐ Code](https://github.com/yhsure/joint-discrete-diffusion/tree/main/lean) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/yhsure/joint-discrete-diffusion)

> Hi everyone -- first author here! Our paper is accepted at ICLR 2027 . Joint discrete diffusion (JoDD) adds a ≈100k-parameter linear-chain conditional random field (CRF) head to diffusion backbones to sample missing tokens jointly, with exact full...

</details>

<details>
<summary><b>36. Suppressed, Not Removed: Clean Mentions of a Trigger Raise the Poisoning Threshold but Leave the Backdoor Hidden</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29300) • [📄 arXiv](https://arxiv.org/abs/2612.29300) • [📥 PDF](https://arxiv.org/pdf/2612.29300)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Author here. Souly et al. showed that about 250 poisoned documents backdoor an LLM regardless of corpus size, but in their setup the trigger never appears in clean text. We ask what happens when it does. Pretraining models from 70M to 1B parameter...

</details>

<details>
<summary><b>37. PixelPrism: Efficient High-Res Pixel Diffusion with High-Fidelity Preview</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27478) • [📄 arXiv](https://arxiv.org/abs/2612.27478) • [📥 PDF](https://arxiv.org/pdf/2612.27478)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Hansxsourse/PixelPrism)

> PixelPrism: Efficient High-Res Pixel Diffusion with High-Fidelity Preview

</details>

<details>
<summary><b>38. A Fusion of Minds: Multi-Teacher On-Policy Distillation across Dynamic Depth</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28238) • [📄 arXiv](https://arxiv.org/abs/2612.28238) • [📥 PDF](https://arxiv.org/pdf/2612.28238)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ModalityDance/Depth-MOPD)

> In this work, we introduce Depth-MOPD , a method for combining math, coding, and instruction-following specialists into a single model. We found that matching teachers only at the output leaves substantial gaps in how the student forms predictions...

</details>

<details>
<summary><b>39. WoodCrafter: Functional Design of Wooden Assemblies through Joinery and Physical Reasoning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09051) • [📄 arXiv](https://arxiv.org/abs/2612.09051) • [📥 PDF](https://arxiv.org/pdf/2612.09051)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Webpage-- https://yilinliu77.github.io/WoodCrafter/

</details>

<details>
<summary><b>40. DangerWorld for Safer Policy: Learning Safety-critical World Models for Safer Autonomous Driving Policies</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29367) • [📄 arXiv](https://arxiv.org/abs/2612.29367) • [📥 PDF](https://arxiv.org/pdf/2612.29367)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> World models offer a scalable way to generate autonomous driving scenarios for policy training and evaluation. However, current world models are predominantly trained on safe driving clips and are therefore biased towards generating nominally safe...

</details>

<details>
<summary><b>41. FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Hongzhi Yin, Changyi Ma, Haitao Li, Xiangmeng Wang, chrisCCC

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28814) • [📄 arXiv](https://arxiv.org/abs/2612.28814) • [📥 PDF](https://arxiv.org/pdf/2612.28814)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ShawnChenn/FaithProfileBench)

> 🚀 Can an LLM-generated user profile improve recommendations while misrepresenting the user? Surprisingly, yes! Better recommendation performance does not necessarily mean more faithful user profiles. We introduce FaithProfile-Bench (KDD 2027), a b...

</details>

<details>
<summary><b>42. ULoC: A Sparse Foundation Model for the Unified Ladder of Causation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27545) • [📄 arXiv](https://arxiv.org/abs/2612.27545) • [📥 PDF](https://arxiv.org/pdf/2612.27545)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Author here — ULoC is a single 48.8M-parameter sparse PFN that unifies causal graph discovery, observational prediction, interventions  (ATE/CATE/ATT/dose-response + data fusion), and unit-level counterfactuals for tabular data. Open weights (Apac...

</details>

<details>
<summary><b>43. Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29327) • [📄 arXiv](https://arxiv.org/abs/2612.29327) • [📥 PDF](https://arxiv.org/pdf/2612.29327)

**💻 Code:** [⭐ Code](https://github.com/sambalshikhar/WelllLogBench) • [⭐ Code](https://github.com/huggingface)

> WellLogBench (accepted at ICLR 2027) is an open AI stack for well-log interpretation, built with petrophysicists. Well logs drive how oil and gas are found, reserves are sized and fields are produced, but a single raw log runs to 2M+ tokens of noi...

</details>

<details>
<summary><b>44. Geometric Decomposition of Reasoning Logic in Latent Spaces</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28819) • [📄 arXiv](https://arxiv.org/abs/2612.28819) • [📥 PDF](https://arxiv.org/pdf/2612.28819)

**💻 Code:** [⭐ Code](https://github.com/Newiz430/Geometric-Decomposition) • [⭐ Code](https://github.com/huggingface)

> Latent chain-of-thought (CoT) reasoning methods train LLMs to reason with continuous latent states, reducing language CoT tokens to a small fixed budget. However, many latent reasoning methods rely solely on outcome-rewarding objectives which main...

</details>

<details>
<summary><b>45. Understudy: Training-Free IP Protection for Text-to-Image Generation by Reference-Based Early Audit and Escalating Repair</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27258) • [📄 arXiv](https://arxiv.org/abs/2612.27258) • [📥 PDF](https://arxiv.org/pdf/2612.27258)

**💻 Code:** [⭐ Code](https://github.com/SonyResearch/Understudy) • [⭐ Code](https://github.com/huggingface)

> Understudy is a training-free method that prevents text-to-image models from generating a protected IP (e.g., a copyrighted character), given only a few reference images of it. It audits each generation at an early denoising step and repairs only ...

</details>

<details>
<summary><b>46. Remembering Is Not Being Right: Long-Horizon Agents Hold State but Do Not Check It</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11030) • [📄 arXiv](https://arxiv.org/abs/2612.11030) • [📥 PDF](https://arxiv.org/pdf/2612.11030)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/R0k1e/vendor-onboarding)

> Long-horizon agents carry state (what was received, decided and promised) across context compaction and files they write. We ask whether that state stays correct. Vendor Onboarding is a controllable testbed: every step is easy on its own, the amou...

</details>

<details>
<summary><b>47. Did Your Agent Tell You? Evaluating Deviation Disclosure in LLM Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21511) • [📄 arXiv](https://arxiv.org/abs/2612.21511) • [📥 PDF](https://arxiv.org/pdf/2612.21511)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Blog: https://ayyyq.github.io/did-your-agent-tell-you Dataset: https://huggingface.co/datasets/ayyyq/FIDA-Bench

</details>

<details>
<summary><b>48. LoopHR: Efficient High-Resolution Image Generation via Detail-Aware Loop Allocation</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Anyi Rao, Yue Ma, Yi He, Yinhan Zhang, d4wnnn

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09152) • [📄 arXiv](https://arxiv.org/abs/2612.09152) • [📥 PDF](https://arxiv.org/pdf/2612.09152)

**💻 Code:** [⭐ Code](https://github.com/YeyingLab/LoopHR) • [⭐ Code](https://github.com/huggingface)

> 🚀 Introducing LoopHR: Efficient High-Resolution Image Generation via Detail-Aware Loop Allocation . Looped transformers offer a unique opportunity to dynamically adapt computational depth to spatial complexity. LoopHR leverages this flexibility to...

</details>

<details>
<summary><b>49. Φ-WAM: A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Xiuze Xia, He Guan, Yuxi Wang, Jingyi Zhang, shuaiyangX

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06836) • [📄 arXiv](https://arxiv.org/abs/2612.06836) • [📥 PDF](https://arxiv.org/pdf/2612.06836)

**💻 Code:** [⭐ Code](https://github.com/xieshuaiyang02/Phi-WAM) • [⭐ Code](https://github.com/huggingface)

> 🚀 Introducing Φ-WAM — Predict What Matters. Trust What Is Reliable. Hi everyone! 👋 I'm one of the authors of Φ-WAM. We're excited to share our latest work on World Action Models (WAMs) for robotic manipulation. Our code is now open-source! 🧠 What ...

</details>

<details>
<summary><b>50. Surround: Camera-Controllable 360° Video Generation from Sparse Views via Persistent 3D Conditioning</b> ⭐ 83</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22924) • [📄 arXiv](https://arxiv.org/abs/2612.22924) • [📥 PDF](https://arxiv.org/pdf/2612.22924)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/facebookresearch/surround)

> Surround: Camera-Controllable 360° Video Generation from Sparse Views via Persistent 3D Conditioning TL;DR From one or more perspective images, Surround generates camera-controllable 360° video of the scene, by fine-tuning a video diffusion model ...

</details>

<details>
<summary><b>51. PhyState: From RGB to Physics-Grounded 4D Latent World Models</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28870) • [📄 arXiv](https://arxiv.org/abs/2612.28870) • [📥 PDF](https://arxiv.org/pdf/2612.28870)

**💻 Code:** [⭐ Code](https://github.com/yuqunw/PhyState) • [⭐ Code](https://github.com/huggingface)

> PhyState is a world model that forecasts the physics-grounded 4D future from RGB. Instead of pixels, it predicts where things will be in 3D, how fast they move, and when they collide. We compared five pretrained encoders (DINOv3, V-JEPA 2.1, VGGT-...

</details>

<details>
<summary><b>52. BSM Atlas: Forces and Matter Beyond the Standard Model</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Chenhao Tan, James Evans, bastoscostadavi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27739) • [📄 arXiv](https://arxiv.org/abs/2612.27739) • [📥 PDF](https://arxiv.org/pdf/2612.27739)

**💻 Code:** [⭐ Code](https://github.com/bastoscostadavi/bsm-atlas) • [⭐ Code](https://github.com/huggingface)

> Which extensions of the Standard Model have physicists already studied? We used AI agents to read the particle physics literature and grouped papers by the forces and matter they consider. The BSM Atlas links 11,688 theories to 31,307 papers. Two ...

</details>

<details>
<summary><b>53. DECIDE Benchmark: Decision Evaluation in Calls</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28106) • [📄 arXiv](https://arxiv.org/abs/2612.28106) • [📥 PDF](https://arxiv.org/pdf/2612.28106)

**💻 Code:** [⭐ Code](https://github.com/tazolabs/DECIDE) • [⭐ Code](https://github.com/huggingface)

> In this paper we introduce DECIDE, a benchmark for evaluating audio decision models on grounded tasks with real-world complexity. We used 570 production AI-human call recordings to create 4867 questions covering tasks like business intent, intent ...

</details>

<details>
<summary><b>54. AMoMo: The Future as a Query for World Motion Models</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29449) • [📄 arXiv](https://arxiv.org/abs/2612.29449) • [📥 PDF](https://arxiv.org/pdf/2612.29449)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Inception3D/aMoMo)

> Forecasting contact and metric 3D motion from one RGB image and an instruction in 0.35 s.

</details>

<details>
<summary><b>55. Rotation-Aware UAV Thermal Geo-localization with Uncertainty-Guided Heading Search</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.23820) • [📄 arXiv](https://arxiv.org/abs/2612.23820) • [📥 PDF](https://arxiv.org/pdf/2612.23820)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> RotSTHN, a rotation-aware deep homography estimator, and RotTTA, an uncertainty-guided heading search, match UAV thermal images to satellite maps under any heading error. An uncertainty gate and a χ² innovation test reject unreliable matches, and ...

</details>

<details>
<summary><b>56. SCILINEAGE, a Structural Framework for Survey Timing Audit, White Space Prediction, and Living Domain Genealogies</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Hoyant-Su

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24627) • [📄 arXiv](https://arxiv.org/abs/2612.24627) • [📥 PDF](https://arxiv.org/pdf/2612.24627)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Hoyant-Su/SciLineage)

> Most automated survey tools assume you already know what topic to survey and generate a one-off static outline. SciLineage tackles the two steps before and after that: spotting emerging AI subfields months before citations catch up (using citation...

</details>

<details>
<summary><b>57. Dataset as Policy: Generalizing Dexterity through Agentic Composition</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14378) • [📄 arXiv](https://arxiv.org/abs/2612.14378) • [📥 PDF](https://arxiv.org/pdf/2612.14378)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a robot learn to scoop salt, stir it into water, and wipe the spoon when no one has demonstrated the whole task? We built Dataset as Policy (DaP) at Sharpa Robotics and NTU’s MARS Lab. A coding agent reuses finger motions from 300 hours of tel...

</details>

<details>
<summary><b>58. Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.23707) • [📄 arXiv](https://arxiv.org/abs/2612.23707) • [📥 PDF](https://arxiv.org/pdf/2612.23707)

**💻 Code:** [⭐ Code](https://github.com/facebookresearch/parry) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! Happy to share our paper PARRY. Modern LLMs usually refuse harmful requests asked directly, yet they still break easily when an attacker adapts over multiple turns. Static multi-turn safety datasets quickly go off-policy as the model ...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 58 |
| 📅 Today | [`2026-12-19.json`](data/daily/2026-12-19.json) | 58 |
| 📆 This Week | [`2026-W50.json`](data/weekly/2026-W50.json) | 189 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 877 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-19 | 58 | [View JSON](data/daily/2026-12-19.json) |
| 📄 2026-12-18 | 9 | [View JSON](data/daily/2026-12-18.json) |
| 📄 2026-12-17 | 12 | [View JSON](data/daily/2026-12-17.json) |
| 📄 2026-12-16 | 29 | [View JSON](data/daily/2026-12-16.json) |
| 📄 2026-12-15 | 46 | [View JSON](data/daily/2026-12-15.json) |
| 📄 2026-12-14 | 35 | [View JSON](data/daily/2026-12-14.json) |
| 📄 2026-12-13 | 50 | [View JSON](data/daily/2026-12-13.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W50 | 189 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 877 | [View JSON](data/monthly/2026-12.json) |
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
