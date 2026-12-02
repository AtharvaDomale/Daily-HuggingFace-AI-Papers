<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-85-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8557+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">85</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">193</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">164</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8557+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 02, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. Freehand: The Bitter Lesson Comes to Agent Harnesses</b> ⭐ 79</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02442) • [📄 arXiv](https://arxiv.org/abs/2612.02442) • [📥 PDF](https://arxiv.org/pdf/2612.02442)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/microsoft/FreeHand)

> Freehand: give the model a shell, its own memory, and a meter, and let it decide the rest. Mainstream agent harnesses make many decisions before the model has seen the task. Long system prompts set the strategy, dozens of preset tools and fixed ti...

</details>

<details>
<summary><b>2. Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond</b> ⭐ 85</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02428) • [📄 arXiv](https://arxiv.org/abs/2612.02428) • [📥 PDF](https://arxiv.org/pdf/2612.02428)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/GenRender-Hub/Awesome-Generative-Renderers)

> Hi HF community! 👋 Excited to share our new survey, Video Models as Generative Renderers . We explore an emerging paradigm where video models act as renderers of externally specified worlds, bridging video generation, interactive world models, com...

</details>

<details>
<summary><b>3. EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41901) • [📄 arXiv](https://arxiv.org/abs/2611.41901) • [📥 PDF](https://arxiv.org/pdf/2611.41901)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/microsoft/EnvOpt)

> EnvOpt enhances a frontier agent to be a better data agent for agent post-training. It turns training feedback into executable environments, tasks, and verifiers, then tracks how each round of RL training affects the next round of data generation....

</details>

<details>
<summary><b>4. EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback</b> ⭐ 15</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02431) • [📄 arXiv](https://arxiv.org/abs/2612.02431) • [📥 PDF](https://arxiv.org/pdf/2612.02431)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/microsoft/EvalOpt)

> EvalOpt: turn human preferences into better evaluators, not just better prompts. For open-ended outputs like slides, webpages, images, 3D assets, translations, and research critiques, humans can usually tell which of two outputs is better. Turning...

</details>

<details>
<summary><b>5. Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation</b> ⭐ 97</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02084) • [📄 arXiv](https://arxiv.org/abs/2612.02084) • [📥 PDF](https://arxiv.org/pdf/2612.02084)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/InternLM/Sage-Interaction)

> Sage-Interaction reaches 80.73 Interaction Quality at 1.29s Turn-Taking Latency on the supplied comparison. Voice results show strong interruption and resumption behavior. Sage-Interaction has the highest F1 on Daily Delegation and the second-high...

</details>

<details>
<summary><b>6. Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02356) • [📄 arXiv](https://arxiv.org/abs/2612.02356) • [📥 PDF](https://arxiv.org/pdf/2612.02356)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/uni-medical/Sage-Med-Harness)

> Hi everyone! 👋 We are the Sage-Med Team, excited to share our paper: Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem . TL;DR: Sage-Med-Harness is an open framework that builds task-specific medical agents on demand ...

</details>

<details>
<summary><b>7. VideoRSI: Verifiable Self-Improvement for Code-to-Video Generation</b> ⭐ 170</summary>

<br/>

**👥 Authors:** Tianrun Chen, Yi Tan, Cheng Chen, wenkeyu, guojinse0931

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38151) • [📄 arXiv](https://arxiv.org/abs/2611.38151) • [📥 PDF](https://arxiv.org/pdf/2611.38151)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Steller-Chen/VideoRSI-code)

> VideoRSI is a video director that writes 3D scene programs, checks them in 4D, and learns only from the scenes that pass. The open Qwen3.8-27B director approaches GPT-6.1. Every shot of our short film "Manual Override" is a scene program it wrote:...

</details>

<details>
<summary><b>8. CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jingqi Tian, Xin Zhou, Siyu Ren, Yawen Shao, Junyuan Xiao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02452) • [📄 arXiv](https://arxiv.org/abs/2612.02452) • [📥 PDF](https://arxiv.org/pdf/2612.02452)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a world model find its way back to the same room after four camera loops? Watch the sofa, shelves, and red chairs as WorldPlay and CohereWorld follow the same 381-frame camera trajectory. The inset shows the starting view. CohereWorld uses rei...

</details>

<details>
<summary><b>9. LIFE-VLR: Revisiting Formation, Evolution, and Readout in Visual Latent Reasoning</b> ⭐ 12</summary>

<br/>

**👥 Authors:** Yuhang Han, Xuanming Shang, Zequn Yang, Yan Shu, Hangui Lin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39353) • [📄 arXiv](https://arxiv.org/abs/2611.39353) • [📥 PDF](https://arxiv.org/pdf/2611.39353)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Sammy20207109/LIFE-VLR)

> No abstract available.

</details>

<details>
<summary><b>10. LeanWAM: Lean Imagination for Efficient World Action Model Training</b> ⭐ 23</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02077) • [📄 arXiv](https://arxiv.org/abs/2612.02077) • [📥 PDF](https://arxiv.org/pdf/2612.02077)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Lexie-YU/LeanWAM/issues/3) • [⭐ Code](https://github.com/Lexie-YU/LeanWAM)

> LeanWAM is a new training-efficient method for World Action Models (WAMs), supporting three WAM paradigms. 🚀 code: https://github.com/Lexie-YU/LeanWAM 🌟 project page: https://lexie-yu.github.io/LeanWAM_project_page/ 💻 models: https://huggingface.c...

</details>

<details>
<summary><b>11. MemJev: Training Jev for Hierarchical Action Policy with Recurrent Visual Memory</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35688) • [📄 arXiv](https://arxiv.org/abs/2611.35688) • [📥 PDF](https://arxiv.org/pdf/2611.35688)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jhq1234/MemJev)

> TL;DR: MemJev is a high-level memory system for robot policies, built on a vision-language variant of Jev, a decision-making model. It keeps the growing visual history in a fixed-size recurrent state and selects each subgoal and target object in a...

</details>

<details>
<summary><b>12. DominoPlanner: Making Physical Dynamics Programmable in Video Generation</b> ⭐ 12</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02403) • [📄 arXiv](https://arxiv.org/abs/2612.02403) • [📥 PDF](https://arxiv.org/pdf/2612.02403)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/inFaaa/DominoPlanner)

> We trained DominoPlanner to decide when to write physics simulation code, what to compute, and how to condition a video generator (via text captions for simple values or reference videos for complex multi-object dynamics, such as falling dominoes)...

</details>

<details>
<summary><b>13. Zero-Data On-Policy Self-Evolution of Large Language Models</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00577) • [📄 arXiv](https://arxiv.org/abs/2612.00577) • [📥 PDF](https://arxiv.org/pdf/2612.00577)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/GasolSun36/OPSE)

> On-policy self-distillation (OPSD) pairs training problems with privileged information to supervise a model's own rollouts. The learning value of each pair depends on the current model, making effective pairs difficult to curate. We introduce On-P...

</details>

<details>
<summary><b>14. DOMINO: A Cause-and-Effect-Aware Graph-based Agent and Real-World Benchmark for Physically Plausible Multi-Turn Image Editing</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Taekyung Kim, Jeahun Sung, ozbro, ohgnues

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39488) • [📄 arXiv](https://arxiv.org/abs/2611.39488) • [📥 PDF](https://arxiv.org/pdf/2611.39488)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/CMLab-Korea/arXiv-DOMINO)

> Please visit our project page

</details>

<details>
<summary><b>15. DiffRAC: Repetitive Action Counting with Video Diffusion Motion Priors</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Lionel Z. Wang, Cheng Chen, Jingqi Tian, Guangmo Yi, nsy156

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41907) • [📄 arXiv](https://arxiv.org/abs/2611.41907) • [📥 PDF](https://arxiv.org/pdf/2611.41907)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a video generator become a repetition counter? DiffRAC uses a LoRA-adapted Wan video diffusion transformer to extract motion information from real videos. Cross-frame query–key affinities reveal recurring motion phases. A period-aware readout ...

</details>

<details>
<summary><b>16. DuoEdit: A Unified Local Video Editing Model Learning Only Two Primitive Operators</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35509) • [📄 arXiv](https://arxiv.org/abs/2611.35509) • [📥 PDF](https://arxiv.org/pdf/2611.35509)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jiayi-wu-umd/DuoEdit)

> TL;DR DuoEdit is a unified local video editing model that learns only two primitive operators, removal and insertion, from simple paired videos. The two operators are controlled by independent conditions that can be activated together, so replacem...

</details>

<details>
<summary><b>17. LegoReview: Scaling Code Review Data with Verification from Pull Request Histories</b> ⭐ 13</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00862) • [📄 arXiv](https://arxiv.org/abs/2612.00862) • [📥 PDF](https://arxiv.org/pdf/2612.00862)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LegoX/LegoReview) • [⭐ Code](https://github.com/LegoX/LegoReview/issues/1)

> Hi everyone! We are the authors of LegoReview . Reliable code review closes the loop on software development, enabling stronger coding agents and higher-quality patches. To scale verified review data, we turn GitHub PR discussions, follow-up commi...

</details>

<details>
<summary><b>18. Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01153) • [📄 arXiv](https://arxiv.org/abs/2612.01153) • [📥 PDF](https://arxiv.org/pdf/2612.01153)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Fir-lat/VIMC)

> Hi everyone! We are excited to share our new work Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors . Existing In-Context RL (ICRL) methods either rely on costly domain-specific trajectory pretraining or expensive...

</details>

<details>
<summary><b>19. VaRL: Value-assisted Reinforcement Learning for Diffusion Post-Training</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40610) • [📄 arXiv](https://arxiv.org/abs/2611.40610) • [📥 PDF](https://arxiv.org/pdf/2611.40610)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Leverage the RL and Distillation

</details>

<details>
<summary><b>20. InsightPro: Condensed Domain Knowledge as a First Step toward Autonomous Research</b> ⭐ 67</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40962) • [📄 arXiv](https://arxiv.org/abs/2611.40962) • [📥 PDF](https://arxiv.org/pdf/2611.40962)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Einsia/InsightPro)

> A single subfield like knowledge distillation has 1,063 papers in our library, about 16M tokens. A 1M-token context holds roughly 61 of them, so AI Scientist agents usually choose what to research from a few dozen papers retrieved on the fly. Insi...

</details>

<details>
<summary><b>21. RoboEscape: Generating Verifiable Escape Rooms for Long-Horizon Robot-Use Agents</b> ⭐ 27</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02012) • [📄 arXiv](https://arxiv.org/abs/2612.02012) • [📥 PDF](https://arxiv.org/pdf/2612.02012)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/FudanCVL/RoboEscape)

> Hi everyone, author here. Happy to share RoboEscape. Can a foundation model drive a robot out of an escape room? RoboEscape generates multi-room escape rooms for robot-use agents. Every level is composed from 30 physical mechanisms, proven solvabl...

</details>

<details>
<summary><b>22. ProxyVerse-15K: Scaling Editable 3D Proxies for Real Video through Harness Distillation</b> ⭐ 29</summary>

<br/>

**👥 Authors:** Mingxi Xu, Seunghun Lee, Xiaoxu Zheng, Guanli Hou, Kehong Gong

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36315) • [📄 arXiv](https://arxiv.org/abs/2611.36315) • [📥 PDF](https://arxiv.org/pdf/2611.36315)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Garfield-kh/ProxyVerse-15K)

> 15K real videos paired with frame-aligned, editable 3D proxies. Code, data and weights are all released.

</details>

<details>
<summary><b>23. WorldOlympiad 2.0: Evaluating Embodied World Models with a Self-Evolving Agent Harness and Continuous Action Evaluation</b> ⭐ 67</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41757) • [📄 arXiv](https://arxiv.org/abs/2611.41757) • [📥 PDF](https://arxiv.org/pdf/2611.41757)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/alibaba-damo-academy/WorldOlympiad)

> WorldOlympiad 2.0 pairs a self-evolving evaluation harness with Continuous Action Evaluation (CAE), recovering continuous action trajectories directly from native-rate RGB rollouts without action heads or frame-rate alignment to evaluate embodied ...

</details>

<details>
<summary><b>24. Steering What VLMs Should See Beyond the Limits of Prompting</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39630) • [📄 arXiv](https://arxiv.org/abs/2611.39630) • [📥 PDF](https://arxiv.org/pdf/2611.39630)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/paulgavrikov/cuelimits)

> Hello from the authors 👋 Can you just ask a vision-language model to change what it looks at? In our new paper, "Steering What VLMs Should See Beyond the Limits of Prompting", we test whether prompting can steer the visual biases of VLMs, and what...

</details>

<details>
<summary><b>25. Diff4Diff: Differential Activation Quantization for Diffusion Transformers</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36272) • [📄 arXiv](https://arxiv.org/abs/2611.36272) • [📥 PDF](https://arxiv.org/pdf/2611.36272)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/huawei-csl/MACaQ)

> 💡 Diff4Diff is a simple trick that can be combined with any quantizer (e.g. SVDQuant, Q-DiT, MACaQ) to improve diffusion model quantization with classifier-free guidance. Which quantizers would you like to see it paired with? 👀

</details>

<details>
<summary><b>26. Mem-TTT: Plug-in Memory for Pretrained VLAs via Recall-Supervised Test-Time Training</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35793) • [📄 arXiv](https://arxiv.org/abs/2611.35793) • [📥 PDF](https://arxiv.org/pdf/2611.35793)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! We are excited to share our new work Mem-TTT: Plug-in Memory for Pretrained VLAs via Recall-Supervised Test-Time Training (Sharpa Robotics, Shanghai Jiao Tong University, et al.). Standard end-to-end Test-Time Training (TTT) in embodi...

</details>

<details>
<summary><b>27. SCENARIO: Physically Controllable Video Generation with Physical Scene Guidance</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39719) • [📄 arXiv](https://arxiv.org/abs/2611.39719) • [📥 PDF](https://arxiv.org/pdf/2611.39719)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Hammour-steak/SCENARIO) • [⭐ Code](https://github.com/Hammour-steak/SCENARIO-Data)

> SCENARIO turns physical parameters into precise control over generated videos. Most controllable video generators only constrain where objects move, and physical parameters alone are not enough: the same ball hitting a wall, rolling down a ramp or...

</details>

<details>
<summary><b>28. Agent2Figure: Evidence-Grounded Scientific Figure Generation via Geometry Compilation to Editable Vectors</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02439) • [📄 arXiv](https://arxiv.org/abs/2612.02439) • [📥 PDF](https://arxiv.org/pdf/2612.02439)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Enderfga/Agent2Figure)

> Agent2Figure (AAAI 2027) draws the method figure of a paper as an editable vector graphic. A language model declares what the figure contains and which sentences of the paper each element comes from; a deterministic compiler then solves every coor...

</details>

<details>
<summary><b>29. LiveCraft: Benchmarking Long-Horizon Visual Agents in Real-Time Open Worlds</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Tongkai Yang, Mingyu Su, Erle Zhu, Deyao Hong, Chengxing Xie

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40397) • [📄 arXiv](https://arxiv.org/abs/2611.40397) • [📥 PDF](https://arxiv.org/pdf/2611.40397)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/livecraft-benchmark/livecraft)

> No abstract available.

</details>

<details>
<summary><b>30. RoMA: VLM as Universal Robot Policy via Environment Scaling</b> ⭐ 14</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41797) • [📄 arXiv](https://arxiv.org/abs/2611.41797) • [📥 PDF](https://arxiv.org/pdf/2611.41797)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/vlm-as-policy/RoMA)

> RoMA builds both the training environments and the policy from VLMs. Agentic world model: a VLM coding agent synthesizes 5,000 simulation environments, each with an automatically verified success check. Growing the pool from 100 to 5,000 environme...

</details>

<details>
<summary><b>31. Self-Context: Graph-Based Context Self-Management for Long-Horizon Agents</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Chengsong Huang, Zhishang Xiang, Chengyi Yang, Ziheng Wang, emiliorx

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01681) • [📄 arXiv](https://arxiv.org/abs/2612.01681) • [📥 PDF](https://arxiv.org/pdf/2612.01681)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/XMUDeepLIT/Self-Context) • [⭐ Code](https://github.com/XMUDeepLIT/Self-Context/blob/main/README_zh.md)

> 👋 Hi everyone! Sharing the official bilingual ( English / 简体中文 ) resources and 15s benchmark performance showcase for Self-Context : 🌐 Interactive Project Page : self-context.github.io · 简体中文直达 🎬 15s Performance Video (HD MP4) : English MP4 · 简体中文...

</details>

<details>
<summary><b>32. PoolBot: A Humanoid Robot for Playing Complete Racks of Pool</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01696) • [📄 arXiv](https://arxiv.org/abs/2612.01696) • [📥 PDF](https://arxiv.org/pdf/2612.01696)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Alice-in-oven/PoolBot)

> 🚀 We’re excited to introduce PoolBot , a humanoid robot system capable of playing complete racks of pool! 🎱 By combining an execution-aware shot planner with hierarchical reinforcement learning for goal-conditioned walking and precision striking, ...

</details>

<details>
<summary><b>33. MLLM-as-an-Annotator: Online Video Annotation for On-Policy Self Distillation</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40814) • [📄 arXiv](https://arxiv.org/abs/2611.40814) • [📥 PDF](https://arxiv.org/pdf/2611.40814)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/kaist-cvml/MLLM_as_an_Annotator)

> On-policy self-distillation (OPSD) post-trains a model with token-level supervision from the model itself. However, the model serves as the teacher only when given privileged information from human-annotations. These annotations are costly for vid...

</details>

<details>
<summary><b>34. Agentic Group Evolution For Frontier Scientific Discovery</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00750) • [📄 arXiv](https://arxiv.org/abs/2612.00750) • [📥 PDF](https://arxiv.org/pdf/2612.00750)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/xingsixue123/Group-Evolution)

> Most self-evolving systems rely on a scalar evaluator, but frontier open problem often has no reliable score for partial progress. Motivated by the real-world pipeline, we propose Group Evolution, which replaces scalar evaluation with peer review,...

</details>

<details>
<summary><b>35. EZCAM: Data, Benchmark, and Policy for Embodied Photography</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40699) • [📄 arXiv](https://arxiv.org/abs/2611.40699) • [📥 PDF](https://arxiv.org/pdf/2611.40699)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SHAILAB-IPEC/EZCAM)

> Hi everyone! 👋 We are the authors of EZCAM: Data, Benchmark, and Policy for Embodied Photography . We aim to shift AI photography from passive 2D post-processing to active 3D 6-DoF viewpoint search using only ego-centric RGB views (no maps, no pre...

</details>

<details>
<summary><b>36. SniffQA: Smelling and Reasoning about Hidden Sources in Odor Mixtures</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02438) • [📄 arXiv](https://arxiv.org/abs/2612.02438) • [📥 PDF](https://arxiv.org/pdf/2612.02438)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/EmPACTLab/SniffQA)

> Smell often reveals what sight misses, like fruit sealed in a lunch box. SniffQA is, to our knowledge, the first benchmark for vision–olfaction–language question answering: 30K questions across 16 tasks on 4,596 images, each paired with real e-nos...

</details>

<details>
<summary><b>37. GROW: A Diagnostic Egocentric VideoQA Benchmark for Orchard Decision Reasoning</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00853) • [📄 arXiv](https://arxiv.org/abs/2612.00853) • [📥 PDF](https://arxiv.org/pdf/2612.00853)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/dahlian00/GROW)

> Agricultural decision making requires workers to combine fine-grained visual observations with specialized cultivation knowledge. Understanding the reasoning behind such decisions is essential for developing intelligent agricultural systems, yet r...

</details>

<details>
<summary><b>38. Endogenous Forgetting in RL Post-Training</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35529) • [📄 arXiv](https://arxiv.org/abs/2611.35529) • [📥 PDF](https://arxiv.org/pdf/2611.35529)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> In on-policy RL, the evolving policy shapes which prompts provide a learning signal and which responses are reinforced. This creates an endogenous curriculum. Does this curriculum help or hinder learning? We find that it can cause models to forget...

</details>

<details>
<summary><b>39. Policy-Constrained Causal Repair for Tool-Using Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00565) • [📄 arXiv](https://arxiv.org/abs/2612.00565) • [📥 PDF](https://arxiv.org/pdf/2612.00565)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce Policy-Constrained Causal Repair, a guardrail that evaluates multi-step recovery plans rather than isolated calls. It discards any plan that can violate policy on any branch, uses randomized logs to bound all candidate risks simultane...

</details>

<details>
<summary><b>40. SCoPE: Leveraging Search and Confirmatory Patterns in Eye-Gaze Improves Gaze-Guided Medical Image Analysis</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00189) • [📄 arXiv](https://arxiv.org/abs/2612.00189) • [📥 PDF](https://arxiv.org/pdf/2612.00189)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> SCoPE predicts where radiologists look on a chest X-ray for each finding in the report. The idea is that reading an image has two phases: first you search the image, then you go back to confirm specific findings. We model these separately and use ...

</details>

<details>
<summary><b>41. LoopVGGT: Training-Free Looped Vision Geometry Transformers</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38227) • [📄 arXiv](https://arxiv.org/abs/2611.38227) • [📥 PDF](https://arxiv.org/pdf/2611.38227)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Visionary-Laboratory/LoopVGGT)

> Hi everyone! I'm Yifei Liu, one of the co-first authors of LoopVGGT: Training-Free Looped Vision Geometry Transformers (Shanghai AI Laboratory & Shanghai Jiao Tong University). Can a pretrained feed-forward 3D foundation model improve its geometry...

</details>

<details>
<summary><b>42. ReWorldBench: Evaluating Code-Based Reconstruction and Editing of Realistic 3D Scenes</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Xinge Peng, Zhen Fang, Congyue Zhou, mickyhimself, jenny-mmb

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36206) • [📄 arXiv](https://arxiv.org/abs/2611.36206) • [📥 PDF](https://arxiv.org/pdf/2611.36206)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We built 200 Blender tasks to test how well coding agents can reconstruct 3D scenes from reference images, arrange a given set of objects, and edit existing scenes from instructions. Across eight coding agents, we found that frontier models can re...

</details>

<details>
<summary><b>43. RadContour: Can Frozen Multimodal LLMs Segment 3D Medical Images?</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36109) • [📄 arXiv](https://arxiv.org/abs/2611.36109) • [📥 PDF](https://arxiv.org/pdf/2611.36109)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ajhamdi/radcontour)

> TL;DR: RadContour turns a frozen multimodal LLM into a text-prompted 3D segmenter for CT, MRI and PET. No training and no segmentation network: the MLLM traces outlines on a few slices, as a radiologist would, and geometry assembles them into a 3D...

</details>

<details>
<summary><b>44. Stable3R: Streaming 3D Reconstruction with Stable Geometric References</b> ⭐ 16</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41722) • [📄 arXiv](https://arxiv.org/abs/2611.41722) • [📥 PDF](https://arxiv.org/pdf/2611.41722)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/venite-xjc/Stable3R)

> Stable3R identifies a key issue in streaming 3D reconstruction: early-frame estimates are prone to bias due to limited observations, yet serve as references for all subsequent frames. To stabilize these references, we combine lookahead attention w...

</details>

<details>
<summary><b>45. MySAM: Inverting Any Object Identity into the Prompt Space of SAM3</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01964) • [📄 arXiv](https://arxiv.org/abs/2612.01964) • [📥 PDF](https://arxiv.org/pdf/2612.01964)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/TilemahosAravanis/MySAM)

> MySAM: one photo, your object, in SAM3's prompt space. Give MySAM a single masked photo of Pablo the dog. It inverts his identity into a few prompt tokens of a frozen SAM3, and then: finds Pablo in new images, and ignores his look-alikes; its toke...

</details>

<details>
<summary><b>46. OnQue: Spatial Memory with Query-adaptive Agentic Graphs for Streaming 3D Visual Grounding</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jongwon Choi, Hojoon Jung, Jaeyoon Lee, ozbro, Uumo

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01380) • [📄 arXiv](https://arxiv.org/abs/2612.01380) • [📥 PDF](https://arxiv.org/pdf/2612.01380)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🚀 Introducing OnQue , a training-free agentic memory framework for streaming 3D visual grounding! Remember the scene, construct semantics on demand. OnQue separates persistent spatial memory from query-specific agentic graphs, achieving higher gro...

</details>

<details>
<summary><b>47. Can VLMs Reason When to Stop for Human Safety?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00917) • [📄 arXiv](https://arxiv.org/abs/2612.00917) • [📥 PDF](https://arxiv.org/pdf/2612.00917)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Since Vision-Language Models (VLMs) are the core of the perceptual and reasoning capabilities in Vision-Language-Action models, which are deployed in environments shared with humans, evaluating VLMs' safety reasoning from video is critical for pre...

</details>

<details>
<summary><b>48. Rattan: Growing Meshes with Structured Discrete Flows</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36991) • [📄 arXiv](https://arxiv.org/abs/2611.36991) • [📥 PDF](https://arxiv.org/pdf/2611.36991)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>49. Tracking over a Thousand Objects with Frozen SAM</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01656) • [📄 arXiv](https://arxiv.org/abs/2612.01656) • [📥 PDF](https://arxiv.org/pdf/2612.01656)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/FudanCVL/SAM1K)

> We propose SAM1K to track over a 1K objects.

</details>

<details>
<summary><b>50. WorldCompiler: Learn What the View Shows, Execute How the World Changes</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41237) • [📄 arXiv](https://arxiv.org/abs/2611.41237) • [📥 PDF](https://arxiv.org/pdf/2611.41237)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Streaming video models answer questions while a scene unfolds, and many answers depend on what is no longer in view, such as a plant seen before the camera turned away. Answering therefore requires a world state that every observation updates, yet...

</details>

<details>
<summary><b>51. Manina-4B-HD-1.0: Single-Pass Mobile GUI Grounding at a 1,280-Token Visual Budget</b> ⭐ 5.81k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00985) • [📄 arXiv](https://arxiv.org/abs/2612.00985) • [📥 PDF](https://arxiv.org/pdf/2612.00985)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/onehumanbeing/esp32-iphone-agent)

> Manina-4B-HD-1.0 is a 4B GUI grounding model built on Qwen3.5-4B. It predicts the click target in a single forward pass with at most 1,280 visual tokens per screen, with no zoom-in cropping and no test-time ensembles. Results on ScreenSpot-v2: • M...

</details>

<details>
<summary><b>52. Fast 4-bit KV-Cache Decoding on Hopper GPUs Without FP4 Hardware</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.30027) • [📄 arXiv](https://arxiv.org/abs/2611.30027) • [📥 PDF](https://arxiv.org/pdf/2611.30027)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/thomaszhang2661/kv4-hopper)

> Author here. If you run vLLM on H100 / H200, three things from the paper you can check today (vLLM 0.33, H200, Llama-3.1-8B unless noted): --kv-cache-dtype nvfp4 decodes slower than FP8 on Hopper : 1.4–2.3× slower per step at batch 8 and above. Ho...

</details>

<details>
<summary><b>53. DramaFlow: A State-Driven Multi-Agent Pipeline for Industrial Short-Drama Video Production</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00084) • [📄 arXiv](https://arxiv.org/abs/2612.00084) • [📥 PDF](https://arxiv.org/pdf/2612.00084)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! Excited to share DramaFlow , our state-driven multi-agent pipeline for industrial short-drama video production. Existing prompt-to-clip video workflows leave the production state —who wears what, who stands where, and how the camera r...

</details>

<details>
<summary><b>54. OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02432) • [📄 arXiv](https://arxiv.org/abs/2612.02432) • [📥 PDF](https://arxiv.org/pdf/2612.02432)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/UCSC-VLAA/OpenEmbed)

> Hi everyone! I'm the first author of OpenEmbed . We're releasing OpenEmbed , a family of 0.8B–9B multimodal embedding models achieving frontier performance with 100% open post-training: data, code, training recipes, and weights . Ready to use with...

</details>

<details>
<summary><b>55. EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Saroj Pradhan, Tanya Sah, Dolly Sah, harshuljain13, TanmaySah

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01881) • [📄 arXiv](https://arxiv.org/abs/2612.01881) • [📥 PDF](https://arxiv.org/pdf/2612.01881)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/EnterpriseSim/enterprisesim)

> We built EnterpriseSim, an open-source PostgreSQL 16 gym and 83-task benchmark across 6 connected departments to test AI agents under real network timeouts, 4 live background bots, and direct SQL grading (zero LLM judges). Across 3,619 episodes: G...

</details>

<details>
<summary><b>56. A Simple Yet Effective Agent for Open-World Aerial Object Search</b> ⭐ 12</summary>

<br/>

**👥 Authors:** Qiang Huang, Fan Liu, Zhenyang Li, Liangxing Yang, Jitai Hao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34115) • [📄 arXiv](https://arxiv.org/abs/2611.34115) • [📥 PDF](https://arxiv.org/pdf/2611.34115)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/beilu-zhuma/SimpleUAV)

> Open-world aerial object search methods often rely on persistent spatial maps, learned world models, or task-specific policy training. To examine how far a minimal, training-free design can go, we introduce SimpleUAV, an agent built around a froze...

</details>

<details>
<summary><b>57. One Offset, Many Models: A Weight-Space Audit of Decision Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39674) • [📄 arXiv](https://arxiv.org/abs/2611.39674) • [📥 PDF](https://arxiv.org/pdf/2611.39674)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/knoveleng/one-offset)

> Replace a released decision model's weight update, at every changed matrix, by its mean effect: a constant offset that cannot read the prompt. Across 31 releases from 26 groups, this constant alone reaches a plateau of about +5 to +11 points, the ...

</details>

<details>
<summary><b>58. Self-Improving Long-Horizon Reasoning by Learning Summaries from Local Continuations</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.31621) • [📄 arXiv](https://arxiv.org/abs/2611.31621) • [📥 PDF](https://arxiv.org/pdf/2611.31621)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/KenCao2007/DeltaKL)

> Hi there, in this paper, we study the problem of context compaction using text summaries. The novelty of our work lies in that we develop a training signal that is not outcome-based and does not require external teachers, but comes completely from...

</details>

<details>
<summary><b>59. Contact-WAM: Unifying Geometry and Touch in World Action Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Mahimana Bhatt, Haoming Li, Christopher Hazard, Fan Zhang, Arman Akbari

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01086) • [📄 arXiv](https://arxiv.org/abs/2612.01086) • [📥 PDF](https://arxiv.org/pdf/2612.01086)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Contact-WAM is a 10.5B-parameter world action model that predicts future RGB, 3D pointmaps, DINO features and touch together with actions, so one model reasons about both geometry and contact. One checkpoint for all tasks: 90.3% on UniVTAC and 77....

</details>

<details>
<summary><b>60. cosmicjellyfish: Fisher-matrix and Monte Carlo forecasts for cosmological surveys in Python and JAX</b> ⭐ 13</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38546) • [📄 arXiv](https://arxiv.org/abs/2611.38546) • [📥 PDF](https://arxiv.org/pdf/2611.38546)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/santiagocasas/cosmicjellyfish)

> Forecasting cosmological experiments with Fisher matrices and Monte Carlo methods in Python and JAX! With FAIR philosophy!

</details>

<details>
<summary><b>61. Context Clash: Prevalence and Limits of Lightweight Detectors for Cross-Tool Coding-Agent Instruction Conflicts</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Aditi Patodiya

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00485) • [📄 arXiv](https://arxiv.org/abs/2612.00485) • [📥 PDF](https://arxiv.org/pdf/2612.00485)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> In a probability sample of 128 repositories, an external annotator and I independently reviewed every eligible pair of instruction files written for different coding tools, and roughly one in five eligible repositories had a conflict, most often a...

</details>

<details>
<summary><b>62. DriveRender: Geometry-Grounded Autoregressive Generative Rendering for Driving Scenes</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40556) • [📄 arXiv](https://arxiv.org/abs/2611.40556) • [📥 PDF](https://arxiv.org/pdf/2611.40556)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>63. MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Matteo Paltenghi, Dylan R. Ashley, Zechun Liu, Ernie Chang, Changsheng Zhao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39870) • [📄 arXiv](https://arxiv.org/abs/2611.39870) • [📥 PDF](https://arxiv.org/pdf/2611.39870)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🚀 We're excited to introduce MobileLLM-R2, a compact language model that brings agentic intelligence to mobile devices. ❓ What if interacting with your phone no longer meant navigating through apps, menus, and buttons, but simply expressing what y...

</details>

<details>
<summary><b>64. Who Is in the Image? Benchmarking Any Identity Anonymization in Multimodal Large Language Models</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Massimiliano Mancini, Elisa Ricci, Rahaf Aljundi, Matteo Farina, Simone Caldarella

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01883) • [📄 arXiv](https://arxiv.org/abs/2612.01883) • [📥 PDF](https://arxiv.org/pdf/2612.01883)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SimoneCaldarella/who-is-in-the-image)

> Can multimodal LLMs understand what is in an image without revealing who is in it? 🔒 In our new WACV 2027 paper, we introduce TUTUS, a benchmark for identity anonymization in MLLMs. We show that seemingly effective solutions, such as face blurring...

</details>

<details>
<summary><b>65. ICAD: Search-based Algorithm for CAD Reconstruction</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Soslan Kabisov, Nikolay Petrov, Nikolay Mayorov, Albert Garifullin, zhemchuzhnikov

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37246) • [📄 arXiv](https://arxiv.org/abs/2611.37246) • [📥 PDF](https://arxiv.org/pdf/2611.37246)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce ICAD, a method that turns 3D meshes into editable CAD models on a regular desktop CPU, without training or a GPU. It achieves over 99% reconstruction IoU on DeepCAD and Fusion360, and over 97% on more complex mechanical-part benchmark...

</details>

<details>
<summary><b>66. RoadState: A Domain-Prior-Enhanced Vision-Language System for Industrial-Grade Lane-Level Map Updating</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.10746) • [📄 arXiv](https://arxiv.org/abs/2611.10746) • [📥 PDF](https://arxiv.org/pdf/2611.10746)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/eadst/IAAI-2027-RoadState-VLM)

> Hi everyone! Sharing RoadState , our domain-prior-enhanced vision-language system deployed in Baidu Maps for industrial-grade lane-level map updating across 360+ cities. Updating lane-level maps from crowdsourced dashcam sequences is challenging d...

</details>

<details>
<summary><b>67. Diffusion Large Language Models as Judges: Accuracy, Latency and Biases</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36705) • [📄 arXiv](https://arxiv.org/abs/2611.36705) • [📥 PDF](https://arxiv.org/pdf/2611.36705)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/epfl-mints/dllms-as-judges)

> We test three diffusion LLM judges (Mercury-2, LLaDA-2.1-flash, DiffusionGemma) against three capability-matched autoregressive judges (Claude-Haiku-4.5, Nemotron-3-Super, Gemma-4-26B-A4B) on the nine bias tests of the CALM benchmark and on agreem...

</details>

<details>
<summary><b>68. TerminalWorld Multimodal: Agentic Terminal Use Is Visual</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00173) • [📄 arXiv](https://arxiv.org/abs/2612.00173) • [📥 PDF](https://arxiv.org/pdf/2612.00173)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/terminalworld/TerminalWorld-Multimodal)

> Terminals are usually treated as text streams, yet modern Terminal User Interface (TUI) software renders dense 2D layouts, inline Sixel 3D graphics, and live animations across CAD, scientific analysis, pixel design, and real-time control. We intro...

</details>

<details>
<summary><b>69. Steering Policies with Emergent Registers</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01958) • [📄 arXiv](https://arxiv.org/abs/2612.01958) • [📥 PDF](https://arxiv.org/pdf/2612.01958)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Vision-language-action (VLA) policies acquire rich manipulation skills, yet deployment may require using these skills in ways not seen during training, such as manipulating new objects, correcting an ongoing reach, or avoiding a designated region....

</details>

<details>
<summary><b>70. CoRest: Multi-View Image Restoration with Geometric Guidance</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ming-Hsuan Yang, Lee Hsin-Ying, LIAGM

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02445) • [📄 arXiv](https://arxiv.org/abs/2612.02445) • [📥 PDF](https://arxiv.org/pdf/2612.02445)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>71. Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost</b> ⭐ 0</summary>

<br/>

**👥 Authors:** jagruber

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35121) • [📄 arXiv](https://arxiv.org/abs/2611.35121) • [📥 PDF](https://arxiv.org/pdf/2611.35121)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Decision models answer typed questions with calibrated probabilities instead of generated text, which makes them a natural fit for reranking. We compare 22 decision-model setups from 12 vendors with nine dedicated rerankers on 35 test sets (TREC D...

</details>

<details>
<summary><b>72. HandsOffBench: Can Agents Autonomously Complete Everyday Projects from Start to Finish?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01122) • [📄 arXiv](https://arxiv.org/abs/2612.01122) • [📥 PDF](https://arxiv.org/pdf/2612.01122)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce HandsOffBench, a benchmark of 32 everyday projects in a simulated world with 70 web apps and 194 stateful services. It tests whether agents can finish whole projects end to end without human help.  Questions and discussion are welcome!

</details>

<details>
<summary><b>73. Spectral World Renderer: Unified 3D Hyperspectral Unmixing</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2610.19520) • [📄 arXiv](https://arxiv.org/abs/2610.19520) • [📥 PDF](https://arxiv.org/pdf/2610.19520)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ming053l/Spectral-World-Renderer)

> SWR unifies 3D spectral reconstruction and hyperspectral unmixing in one ray-Gaussian representation, without material-label supervision. We also release SWR-Bench: eight multi-view 64-band hyperspectral worlds built from measured reflectance, wit...

</details>

<details>
<summary><b>74. PerturbGS: Fast and Scalable Gaussian Splatting via Camera Perturbations</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Junho Kim, Weeyoung Kwon, Seokhyun Youn, ozbro

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39362) • [📄 arXiv](https://arxiv.org/abs/2611.39362) • [📥 PDF](https://arxiv.org/pdf/2611.39362)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/CMLab-Korea/PerturbGS)

> Our PerturbGS is a view-count-agnostic framework for fast and scalable 3D Gaussian Splatting reconstruction from unposed dense and sparse views. Its key insight is to use camera perturbations to expose geometric ambiguity before and during 3DGS tr...

</details>

<details>
<summary><b>75. GroupRef: Benchmarking and Improving Identity-Faithful Video Generation with Multi-Person References</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41197) • [📄 arXiv](https://arxiv.org/abs/2611.41197) • [📥 PDF](https://arxiv.org/pdf/2611.41197)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/GroupRef/GroupRef)

> Project page: https://groupref.github.io

</details>

<details>
<summary><b>76. World As a Program: Programmable Spatial Reasoning for Multimodal LLMs</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40532) • [📄 arXiv](https://arxiv.org/abs/2611.40532) • [📥 PDF](https://arxiv.org/pdf/2611.40532)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> WRAP introduces a novel paradigm for interacting with the 3D world through code. By binding objects in videos to programmable 3D variables, it enables MLLMs to explicitly reason about and manipulate real-world objects through self-generated progra...

</details>

<details>
<summary><b>77. SpecGUI: Co-Designing Phase-Specialised Speculative Decoding and Visual Token Pruning for Efficient GUI Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36290) • [📄 arXiv](https://arxiv.org/abs/2611.36290) • [📥 PDF](https://arxiv.org/pdf/2611.36290)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> This paper presents SpecGUI, an efficient framework that co-designs phase-specialised speculative decoding and visual token pruning for accelerating GUI Agent inference.

</details>

<details>
<summary><b>78. Mighty Models, Terrible Teammates</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Florian A. Hölzl, gkaissis

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01514) • [📄 arXiv](https://arxiv.org/abs/2612.01514) • [📥 PDF](https://arxiv.org/pdf/2612.01514)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/gkaissis/mighty-models-terrible-teammates)

> Authors here. The interactive web report with verbatim transcripts and downloadable figure data is at https://gkaissis.github.io/mighty-models-terrible-teammates/ and the lossless Parquet dataset (reproducing every headline result offline without ...

</details>

<details>
<summary><b>79. Exact Embedding Verification on an Edge NPU: Measurements and Deployment Constraints</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37400) • [📄 arXiv](https://arxiv.org/abs/2611.37400) • [📥 PDF](https://arxiv.org/pdf/2611.37400)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/securagenai/edge-embedding-cpu-benchmarks)

> We ask whether a neural processing unit makes exact embedding verification practical for offline RAG on edge devices. This follows Signed but Steerable (arXiv:2611.06498), which showed that a signature does not bind shipped vectors to their text a...

</details>

<details>
<summary><b>80. Stereo Geometry Transformer</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01501) • [📄 arXiv](https://arxiv.org/abs/2612.01501) • [📥 PDF](https://arxiv.org/pdf/2612.01501)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/TomTomTommi/SGT)

> We’re introducing Stereo Geometry Transformer (SGT), a model for full-resolution stereo matching with strong zero-shot generalization. SGT scales standard vision transformers for disparity initialization and refinement, with a simplified mixture-o...

</details>

<details>
<summary><b>81. Quantum Negativity Is Monogamous</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Liuke Lyu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40361) • [📄 arXiv](https://arxiv.org/abs/2611.40361) • [📥 PDF](https://arxiv.org/pdf/2611.40361)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Quantum Negativity Is Monogamous

</details>

<details>
<summary><b>82. Instinct-Reranker: From Ranking to Decisions in Retrieval</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ning Hu, Zexian Zhang, Siqiao Xue

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00868) • [📄 arXiv](https://arxiv.org/abs/2612.00868) • [📥 PDF](https://arxiv.org/pdf/2612.00868)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Retrieval systems and agents use reranker scores not only to order candidates but as decisions: which documents to keep, and whether any is relevant. Current models trade one use for the other: rerankers order well but decide poorly at one thresho...

</details>

<details>
<summary><b>83. RoboBuilder: Agentic Robot Co-Design with Real-world Video Feedback in the Loop</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Faez Ahmed, tensorteen, diananam, ghadinehme

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.23855) • [📄 arXiv](https://arxiv.org/abs/2611.23855) • [📥 PDF](https://arxiv.org/pdf/2611.23855)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ghadinehme/RoboBuilder)

> Can AI agents design robots that work in the real world? 4 frontier coding agents (Opus 5.5, Sonnet 5.5, GPT-6 Astra, GPT-6.1 Sol) designed 12,774 robots across 16,427 simulations, and we hand-built 135 of them. The first 15 all failed in the real...

</details>

<details>
<summary><b>84. VeriScope: Measuring Verification-Ready Verilog Artifacts</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01356) • [📄 arXiv](https://arxiv.org/abs/2612.01356) • [📥 PDF](https://arxiv.org/pdf/2612.01356)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/zwpride/VeriScope)

> VeriScope (NeurIPS 2026 Evaluations & Datasets Track) is an open 568-problem Verilog/RTL benchmark and evaluation suite spanning combinational gates to L4–L5 system-level designs. It pairs functional simulation with RTL- and artifact-level review ...

</details>

<details>
<summary><b>85. Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Eric A. Vance, liyu2195

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02380) • [📄 arXiv](https://arxiv.org/abs/2612.02380) • [📥 PDF](https://arxiv.org/pdf/2612.02380)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/liyu2195/taught-alike-graded-alike)

> When 12 frontier models agreed against an MMLU answer key, all 63 cases that experts or published sources could settle had an incorrect key. In a separate experiment, we trained 144 reward models and found that each judge passed more of its errors...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 85 |
| 📅 Today | [`2026-12-02.json`](data/daily/2026-12-02.json) | 85 |
| 📆 This Week | [`2026-W48.json`](data/weekly/2026-W48.json) | 193 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 164 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-02 | 85 | [View JSON](data/daily/2026-12-02.json) |
| 📄 2026-12-01 | 79 | [View JSON](data/daily/2026-12-01.json) |
| 📄 2026-11-30 | 29 | [View JSON](data/daily/2026-11-30.json) |
| 📄 2026-11-29 | 22 | [View JSON](data/daily/2026-11-29.json) |
| 📄 2026-11-28 | 22 | [View JSON](data/daily/2026-11-28.json) |
| 📄 2026-11-27 | 13 | [View JSON](data/daily/2026-11-27.json) |
| 📄 2026-11-26 | 30 | [View JSON](data/daily/2026-11-26.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W48 | 193 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |
| 📅 2026-W45 | 107 | [View JSON](data/weekly/2026-W45.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 164 | [View JSON](data/monthly/2026-12.json) |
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
