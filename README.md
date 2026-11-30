<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-29-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8393+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📅 This Week</b><br/><font size="5">29</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">665</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8393+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** November 30, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. EponaX: Recipes for Training and Deploying World-Action Models in the Real World</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35081) • [📄 arXiv](https://arxiv.org/abs/2611.35081) • [📥 PDF](https://arxiv.org/pdf/2611.35081)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/GarlicBa/EponaX)

> Can a driving model learn to anticipate how a scene will change and still plan fast enough to run on a car? That question motivated EponaX, our world-action model for autonomous driving. During training, it learns to predict how the scene will loo...

</details>

<details>
<summary><b>2. BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.24578) • [📄 arXiv](https://arxiv.org/abs/2611.24578) • [📥 PDF](https://arxiv.org/pdf/2611.24578)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/beita6969/BaseRSI)

> Author here. A few links for the paper: Project page with a 93-second film: https://beita6969.github.io/BaseRSI/ Code: https://github.com/beita6969/BaseRSI Edited checkpoint: https://huggingface.co/beita6969/BaseRSI-27B Evaluation sets: https://hu...

</details>

<details>
<summary><b>3. LongWM-Bench: Benchmarking Persistent and Navigable Worlds over Long-Horizon Interaction</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36088) • [📄 arXiv](https://arxiv.org/abs/2611.36088) • [📥 PDF](https://arxiv.org/pdf/2611.36088)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NJU-LINK/LongWM-Bench)

> Short-term visual quality and action following offer limited evidence of whether an interactive world model remains reliable during extended use. We introduce LongWM-Bench, a benchmark of 300 tasks with target rollout durations of 60-180 seconds. ...

</details>

<details>
<summary><b>4. LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37375) • [📄 arXiv](https://arxiv.org/abs/2611.37375) • [📥 PDF](https://arxiv.org/pdf/2611.37375)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LightDecision/lightdecision-1)

> A visual agent acts on what it sees, and needs to observe at each step to make fast and scene-grounded decisions. However, existing System-1 decision models risk disrupting visual-semantic representations through reused vocabulary tokens, struggle...

</details>

<details>
<summary><b>5. MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve?</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.32172) • [📄 arXiv](https://arxiv.org/abs/2611.32172) • [📥 PDF](https://arxiv.org/pdf/2611.32172)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/MediaStorm-Tech/MediaStormBench/tree/main/CameraLogBench) • [⭐ Code](https://github.com/MediaStorm-Tech/MediaStormBench)

> Project Homepage & Leaderboard: https://tech.ysjf.com/mediastormbench/ Paper (arXiv): https://arxiv.org/abs/2611.32172 Open-Source Code (GitHub): https://github.com/MediaStorm-Tech/MediaStormBench/tree/main/CameraLogBench Dataset (Hugging Face): h...

</details>

<details>
<summary><b>6. Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning</b> ⭐ 6</summary>

<br/>

**👥 Authors:** Shuzhe Wu, Qipeng Gu, Haiyang Wang, Qixing Zhou, Jiacheng Zhang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34703) • [📄 arXiv](https://arxiv.org/abs/2611.34703) • [📥 PDF](https://arxiv.org/pdf/2611.34703)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LiberCoders/Maco-RL)

> Maco-RL uses mixed-task reinforcement learning to train a shared 27B policy across four task types: code repair, terminal operations, office tasks, and feature development. It combines asynchronous rollouts, mixed-task policy updates, and Tri-Buff...

</details>

<details>
<summary><b>7. SuperNav-1.5: Structured Spatial Memory For Agentic Navigation Systems</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.29912) • [📄 arXiv](https://arxiv.org/abs/2611.29912) • [📥 PDF](https://arxiv.org/pdf/2611.29912)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/zju3dv/SuperNav/blob/main/SuperNav_v1_5/README.md)

> SuperNav-1.5 gives navigation agents a structured spatial memory: an area-segmented occupancy map with agent-maintained memory nodes. It connects scene recall to executable routes, helping the agent explore efficiently, reach successive goals, and...

</details>

<details>
<summary><b>8. LEAP: Lean as Policy for Verifiable Robot Control</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36564) • [📄 arXiv](https://arxiv.org/abs/2611.36564) • [📥 PDF](https://arxiv.org/pdf/2611.36564)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/WeichenFan/LEAP)

> A manipulation task such as picking up a mug admits many valid actions: the mug can be grasped by its handle or its rim and lifted along countless paths. Yet vision-language-action models, Code-as-Policies and human teleoperation each generate a s...

</details>

<details>
<summary><b>9. WISER-RL: A Wake-Sleep Learning Mechanism for Robot Reinforcement Learning from One Demonstration</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34043) • [📄 arXiv](https://arxiv.org/abs/2611.34043) • [📥 PDF](https://arxiv.org/pdf/2611.34043)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Introducing WISER-RL , a wake–sleep learning framework that starts with one human demonstration per task . The robot practices with selective GPT assistance, learns from those attempts, and then refines its policy through autonomous practice. Proj...

</details>

<details>
<summary><b>10. MemoRenderer: Code-Driven Generative World Rendering with Geometry-Aligned Memory</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yang-Tian Sun, Yuzhen Wang, Zehuan Huang, Li Yin, Ming Lin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37359) • [📄 arXiv](https://arxiv.org/abs/2611.37359) • [📥 PDF](https://arxiv.org/pdf/2611.37359)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MemoRenderer is a streaming world renderer that uses geometry to retrieve visual details from its rendering history, helping preserve appearance when the camera revisits a scene or an object moves. The project page includes revisit demos and CodeM...

</details>

<details>
<summary><b>11. Agent Learning from Single-Feedback Deployment Experience</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Qiwei Chen, Xiaoye Qu, Wenjie Wang, Yizhuo Li, Rong-Xi Tan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35765) • [📄 arXiv](https://arxiv.org/abs/2611.35765) • [📥 PDF](https://arxiv.org/pdf/2611.35765)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/trxcc/SRE)

> Author here! Happy to share our work on Agent Learning from Single-Feedback Deployment Experience . When small, self-hosted LLM agents are deployed as everyday assistants, tasks arrive sequentially and users typically evaluate only one delivered a...

</details>

<details>
<summary><b>12. RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.32016) • [📄 arXiv](https://arxiv.org/abs/2611.32016) • [📥 PDF](https://arxiv.org/pdf/2611.32016)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/aim-uofa/RoboHarness-RL)

> We introduce RoboHarness-RL, showing that a compact open-weight VLM (Qwen3.5-9B) can learn long-horizon robotic manipulation purely through perception, planning, and control tool calls—without a VLA or world action model. Built on LiteHarness (con...

</details>

<details>
<summary><b>13. MeshAxiom: An Agent-Native 3D Foundation Stack for Programmable Worlds</b> ⭐ 41</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36484) • [📄 arXiv](https://arxiv.org/abs/2611.36484) • [📥 PDF](https://arxiv.org/pdf/2611.36484)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/AlayaLab/MeshAxiom)

> No abstract available.

</details>

<details>
<summary><b>14. MaLiang: Painting Playable Game Worlds from Numbers</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Yeying Jin, Shushan Xu, Zhiyang Deng

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35782) • [📄 arXiv](https://arxiv.org/abs/2611.35782) • [📥 PDF](https://arxiv.org/pdf/2611.35782)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/YeyingLab/MaLiang)

> MaLiang conditions a video diffusion transformer directly on a per-pixel integer map representing the scene, characters, body parts, and attack effects — a "Numerical Canvas" that game rules can edit and the model renders into video. Its Native Nu...

</details>

<details>
<summary><b>15. Endogenous and Exogenous Memory for World Action Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35690) • [📄 arXiv](https://arxiv.org/abs/2611.35690) • [📥 PDF](https://arxiv.org/pdf/2611.35690)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/PAWTeam-EAI/em-wam)

> EM-WAM gives a robot two ways to remember. It keeps informative observations from earlier in a task and records local changes when the scene differs from what the model predicted. The robot can then act on a brief cue even after it disappears. We ...

</details>

<details>
<summary><b>16. Same Seed, Different Picture? Deciding Early at Low Resolution for Seed-Faithful Few-Step Flow Sampling</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Yingli Tian, Yuqi Li, Weilun Feng, duanhuiran

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.30728) • [📄 arXiv](https://arxiv.org/abs/2611.30728) • [📥 PDF](https://arxiv.org/pdf/2611.30728)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/duanhuiran/Decide-then-Render)

> Same seed, different picture? With 2 to 4 steps, text-to-image flow models no longer draw the picture that their standard 50-step sampler draws from the same seed (the reference). Subjects, attributes and layout change, not just fine detail. We tr...

</details>

<details>
<summary><b>17. VideoCoS: When Do Executable World States Help Video Reasoning and Generation?</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35375) • [📄 arXiv](https://arxiv.org/abs/2611.35375) • [📥 PDF](https://arxiv.org/pdf/2611.35375)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Yui010206/VideoCoS-code)

> videocos

</details>

<details>
<summary><b>18. Measuring Answer-Gate Selection in Multimodal Self-Training: Held-Out Accuracy on Generated Counting Tasks</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35051) • [📄 arXiv](https://arxiv.org/abs/2611.35051) • [📥 PDF](https://arxiv.org/pdf/2611.35051)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/MENGZHEGENG/vision-agent-interventional-audit)

> In multimodal self-training, a filter (gate) that admits higher-precision answers doesn't automatically yield better downstream model updates—because selection changes which examples enter training. In this paper, we decouple candidate-level gate ...

</details>

<details>
<summary><b>19. μ-Bench: Benchmarking Multi-User Task Completion in Shared Interaction Voice Agents</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34920) • [📄 arXiv](https://arxiv.org/abs/2611.34920) • [📥 PDF](https://arxiv.org/pdf/2611.34920)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/lqh1106/mu-bench)

> Hi everyone! 👋 We are excited to share μ-Bench , a closed-loop, full-duplex benchmark for evaluating multi-user task completion in shared-space voice agents. 🔗 Project Page & Interactive Demo | GitHub | HF Dataset | arXiv Benchmark at a glance: 80...

</details>

<details>
<summary><b>20. Steering Automated Scientific Discovery via Audited Epistemic Exploration</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.25214) • [📄 arXiv](https://arxiv.org/abs/2611.25214) • [📥 PDF](https://arxiv.org/pdf/2611.25214)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/tianyi-lab/EpiCompass)

> We introduce EpiCompass, a plug-and-play framework that explicitly models scientific agents’ evolving epistemic state through a tree linking hypotheses, evidence, beliefs, and revisions, using this structure to guide exploration, resolve conflicti...

</details>

<details>
<summary><b>21. RawMoment: Recovering the Sharp Moment via Generative RAW-to-RGB Deblurring</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35700) • [📄 arXiv](https://arxiv.org/abs/2611.35700) • [📥 PDF](https://arxiv.org/pdf/2611.35700)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/script-Yang/rawmoment)

> TLDR: Method. RawMoment adapts Qwen-Image-2.1 to recover a sharp RGB image from a single motion-blurred RAW input by aligning RAW features with the model’s RGB latent space and conditioning generation on sensor settings. Dataset. We introduce the ...

</details>

<details>
<summary><b>22. TACO-Zero: Zero-Shot Multi-Reference Compositional Video Editing</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Munchurl Kim, Jihyong Oh, Soo Ye Kim, Samuel Teodoro

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35430) • [📄 arXiv](https://arxiv.org/abs/2611.35430) • [📥 PDF](https://arxiv.org/pdf/2611.35430)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Ask a video editor for several edits at once, some with reference images, and it drops or entangles them. TACO-Zero (Token Assignment for COmpositional video editing) composes multi-instruction, multi-reference edits zero-shot on a frozen single-i...

</details>

<details>
<summary><b>23. LeanWAM: Learning Latent World Action Models from Frozen Video Models</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.31740) • [📄 arXiv](https://arxiv.org/abs/2611.31740) • [📥 PDF](https://arxiv.org/pdf/2611.31740)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/shaolonl-16/LeanWAM-code)

> We introduce LeanWAM, a robot policy that learns to predict compact representations of the future from a frozen video model. At inference, it generates an action chunk in 25.1 ms on an A100 without running the video model.

</details>

<details>
<summary><b>24. Bathys: Advancing Deep Search Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.32660) • [📄 arXiv](https://arxiv.org/abs/2611.32660) • [📥 PDF](https://arxiv.org/pdf/2611.32660)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We release Bathys 9B and 27B, open deep search agents trained with verifiable multi-hop data and an SFT → KTO → CM-GSPO pipeline that ends with online RL under context compression. Bathys 9B reaches 66.51 on BrowseComp and 27B reaches 80.49. Model...

</details>

<details>
<summary><b>25. FiatLux: Video Relighting with Lightgrams and Reciprocal Illumination Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35735) • [📄 arXiv](https://arxiv.org/abs/2611.35735) • [📥 PDF](https://arxiv.org/pdf/2611.35735)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> FiatLux is an interactive video relighting framework that introduces Lightgram, a pixel-aligned illumination representation bridging real-time lighting previews and generative control, while unifying versatile lighting editing and extraction tasks...

</details>

<details>
<summary><b>26. StereoHand: Geometry-Aware Hand Motion Reconstruction from Egocentric Stereo Videos</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36203) • [📄 arXiv](https://arxiv.org/abs/2611.36203) • [📥 PDF](https://arxiv.org/pdf/2611.36203)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/stereohand/StereoHand)

> Recovering metric world-space hand motion from egocentric video provides essential geometric demonstrations for embodied learning. Monocular approaches achieve plausible 2D alignment but incur centimeter-scale errors in absolute 3D position, where...

</details>

<details>
<summary><b>27. You CAN Teach an Old Model New Tricks: Domain Adaptation via Complementary Subspace Expansion</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35672) • [📄 arXiv](https://arxiv.org/abs/2611.35672) • [📥 PDF](https://arxiv.org/pdf/2611.35672)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Adapting a deployed embedding model to a new domain usually hurts its general performance and breaks compatibility with the existing index. CoSE (Complementary Subspace Expansion) keeps the frozen encoder's output untouched and appends a complemen...

</details>

<details>
<summary><b>28. Data Center Constructions in the United States: When and How does Local Resistance Succeed?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35260) • [📄 arXiv](https://arxiv.org/abs/2611.35260) • [📥 PDF](https://arxiv.org/pdf/2611.35260)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Recent paper on Data Center politics in the U.S. that may be of interest.

</details>

<details>
<summary><b>29. DecisionReplay: A Corpus and Offline Simulator for Ensembling Decision Models</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34627) • [📄 arXiv](https://arxiv.org/abs/2611.34627) • [📥 PDF](https://arxiv.org/pdf/2611.34627)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Seffi-Robust-AI-Lab/DecisionReplay)

> DecisionReplay, a public dataset and simulator for testing model ensembles, routers, and cascades across 17 decision models and 35 benchmarks without new API calls. ​The best router we tested matched the accuracy of the strongest single model per ...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 29 |
| 📅 Today | [`2026-11-30.json`](data/daily/2026-11-30.json) | 29 |
| 📆 This Week | [`2026-W48.json`](data/weekly/2026-W48.json) | 29 |
| 🗓️ This Month | [`2026-11.json`](data/monthly/2026-11.json) | 665 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-11-30 | 29 | [View JSON](data/daily/2026-11-30.json) |
| 📄 2026-11-29 | 22 | [View JSON](data/daily/2026-11-29.json) |
| 📄 2026-11-28 | 22 | [View JSON](data/daily/2026-11-28.json) |
| 📄 2026-11-27 | 13 | [View JSON](data/daily/2026-11-27.json) |
| 📄 2026-11-26 | 30 | [View JSON](data/daily/2026-11-26.json) |
| 📄 2026-11-25 | 34 | [View JSON](data/daily/2026-11-25.json) |
| 📄 2026-11-24 | 40 | [View JSON](data/daily/2026-11-24.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W48 | 29 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |
| 📅 2026-W45 | 107 | [View JSON](data/weekly/2026-W45.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-11 | 665 | [View JSON](data/monthly/2026-11.json) |
| 🗓️ 2026-10 | 1120 | [View JSON](data/monthly/2026-10.json) |
| 🗓️ 2026-09 | 480 | [View JSON](data/monthly/2026-09.json) |
| 🗓️ 2026-08 | 747 | [View JSON](data/monthly/2026-08.json) |
| 🗓️ 2026-07 | 366 | [View JSON](data/monthly/2026-07.json) |
| 🗓️ 2026-06 | 612 | [View JSON](data/monthly/2026-06.json) |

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
