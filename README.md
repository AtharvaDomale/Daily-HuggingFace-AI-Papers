<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-21-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8798+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">21</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">21</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">405</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8798+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 07, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. CodeV: Taming Video Generation via Agentic Coding</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07890) • [📄 arXiv](https://arxiv.org/abs/2612.07890) • [📥 PDF](https://arxiv.org/pdf/2612.07890)

**💻 Code:** [⭐ Code](https://github.com/robingg1/CodeV) • [⭐ Code](https://github.com/huggingface)

> CodeV: Taming Video Generation via Agentic Coding

</details>

<details>
<summary><b>2. MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07395) • [📄 arXiv](https://arxiv.org/abs/2612.07395) • [📥 PDF](https://arxiv.org/pdf/2612.07395)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Sparse attention bounds the number of tokens each query attends to, yet reducing theoretical FLOPs does not automatically translate into end-to-end speedups. On modern GPUs, realized efficiency is governed by matrix-unit arithmetic intensity, spec...

</details>

<details>
<summary><b>3. Inverse VFX: Recovering Executable Effect Trees from Text and Video</b> ⭐ 1.63k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03822) • [📄 arXiv](https://arxiv.org/abs/2612.03822) • [📥 PDF](https://arxiv.org/pdf/2612.03822)

**💻 Code:** [⭐ Code](https://github.com/OpenDCAI/GameFactory-3A) • [⭐ Code](https://github.com/huggingface)

> This work focuses on real-time visual effects (VFX) generation, offering a systematic overview and a formal definition of the task. We introduce the executable effect tree as a unified representation, casting effect generation as the inverse probl...

</details>

<details>
<summary><b>4. PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07628) • [📄 arXiv](https://arxiv.org/abs/2612.07628) • [📥 PDF](https://arxiv.org/pdf/2612.07628)

**💻 Code:** [⭐ Code](https://github.com/SNU-VGILab/pokeworld) • [⭐ Code](https://github.com/huggingface)

> PokéWorld is a video world model that lets you play Pokémon Emerald from the start to the first badge, with no game engine or emulator behind it. Our three-stage training recipe keeps its game logic consistent over hours of play: partner recall ri...

</details>

<details>
<summary><b>5. Toward Social World Models: Emergent Stories and Playable Cinematic Worlds</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35062) • [📄 arXiv](https://arxiv.org/abs/2611.35062) • [📥 PDF](https://arxiv.org/pdf/2611.35062)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! We’re excited to share Zoooo-WM, our exploration of social world models for emergent stories and playable cinematic worlds. We envision social world models that sustain persistent, evolving virtual societies, where autonomous characte...

</details>

<details>
<summary><b>6. EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Wei Xing, Lei Zhao, Xiaoda Yang, Shuolin Xu, Guangyuan Li

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05000) • [📄 arXiv](https://arxiv.org/abs/2612.05000) • [📥 PDF](https://arxiv.org/pdf/2612.05000)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🚀 Excited to share EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars! Can a streaming avatar switch between multiple objects and accurately recall previously presented ones, without changing its identity or bac...

</details>

<details>
<summary><b>7. Robots Should Not Start Over</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Ken Li, Yong Wang, Shaohan Yu, Yanhong Zeng, Zeyu Lou

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05284) • [📄 arXiv](https://arxiv.org/abs/2612.05284) • [📥 PDF](https://arxiv.org/pdf/2612.05284)

**💻 Code:** [⭐ Code](https://github.com/robbyant-research/Agentic-SnowBall) • [⭐ Code](https://github.com/huggingface)

> How can a past attempt guide a robot’s next move? In our demo, the arm holding a block can’t find a feasible path to the stack. SnowBall draws on an earlier handoff. The first arm sets the block down where the other arm can reach it, and the secon...

</details>

<details>
<summary><b>8. GC-Motion: Streaming Text-to-Motion with Granularity-Aware Conditioning and Contact-Guided Decoding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38624) • [📄 arXiv](https://arxiv.org/abs/2611.38624) • [📥 PDF](https://arxiv.org/pdf/2611.38624)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Streaming text-to-motion generates continuous motion from instructions that arrive one at a time, without access to future prompts. Training such a model should assign each piece of text to the motion it describes, yet many motion datasets caption...

</details>

<details>
<summary><b>9. InterMo: Streaming Interactive Co-Speech Motion Generation via Speech-Motion Interleaving</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38824) • [📄 arXiv](https://arxiv.org/abs/2611.38824) • [📥 PDF](https://arxiv.org/pdf/2611.38824)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Interactive co-speech motion generation requires responding to both participants' speech and the preceding exchange while maintaining coherent motion as speech arrives. However, conditioning on separately encoded speech limits joint speech-motion ...

</details>

<details>
<summary><b>10. NatureSwarm: Nature-Inspired Coordination for Large-Scale LLM Multi-Agent Systems</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06455) • [📄 arXiv](https://arxiv.org/abs/2612.06455) • [📥 PDF](https://arxiv.org/pdf/2612.06455)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NatureSwarm/NatureSwarm)

> NatureSwarm is a nature/bio inspired multiagent orchestration method that help scaling up thousands of LLM agents coordination

</details>

<details>
<summary><b>11. The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05783) • [📄 arXiv](https://arxiv.org/abs/2612.05783) • [📥 PDF](https://arxiv.org/pdf/2612.05783)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/baojudezeze/DaRo)

> Diffusion post-training typically relies on teacher scores or intermediate predictions, which are inaccessible for black-box generators and constrain the student to the teacher's distribution. Direct fine-tuning supervises forward-noised data, lea...

</details>

<details>
<summary><b>12. ExecHMR: Transition-Aware Recovery of Robot-Executable Human Motion with Bidirectional Alignment</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38651) • [📄 arXiv](https://arxiv.org/abs/2611.38651) • [📥 PDF](https://arxiv.org/pdf/2611.38651)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Human motion recovery (HMR) from monocular video enables humanoid robot imitation, yet existing methods prioritize pose accuracy without explicitly modeling the transition dynamics required for reliable robot execution. Recent post-hoc fine-tuning...

</details>

<details>
<summary><b>13. ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03336) • [📄 arXiv](https://arxiv.org/abs/2612.03336) • [📥 PDF](https://arxiv.org/pdf/2612.03336)

**💻 Code:** [⭐ Code](https://github.com/LegoX/ProgramGen) • [⭐ Code](https://github.com/huggingface)

> ProgramGen turns real repositories into training environments for long-horizon agent training: in forward mode the agent implements a repository from a specification and the repository's tests grade it; in reverse mode it reimplements a working pr...

</details>

<details>
<summary><b>14. MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07271) • [📄 arXiv](https://arxiv.org/abs/2612.07271) • [📥 PDF](https://arxiv.org/pdf/2612.07271)

**💻 Code:** [⭐ Code](https://github.com/Tongyi-MAI/MobileWorld-Safety) • [⭐ Code](https://github.com/huggingface)

> 🚀 Your mobile-use agent can control your phone help you with diffrerent tasks — but completing a task ≠ doing it safely. Meet MobileWorld-Safety (Alibaba MAI-UI Team, Alibaba Group Security & Fudan University): an interactive safety benchmark buil...

</details>

<details>
<summary><b>15. CoRe: Jointly Learning Contextual Representations for Understanding and Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.31397) • [📄 arXiv](https://arxiv.org/abs/2611.31397) • [📥 PDF](https://arxiv.org/pdf/2611.31397)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Introducing CoRe, our work at Apple exploring what happens when understanding and generation jointly shape ONE contextual representation per modality from scratch (no pretrained LLM, text encoder, or VAE). Understanding organizes the representatio...

</details>

<details>
<summary><b>16. WebVibe: Multimodal Interactive Website Generation via Reverse Synthesis and Visual Self-Distillation</b> ⭐ 4</summary>

<br/>

**👥 Authors:** Linquan Wu, Kanghui Tian, Yilin Long, Sheng Xia, Tianxiang Jiang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34292) • [📄 arXiv](https://arxiv.org/abs/2611.34292) • [📥 PDF](https://arxiv.org/pdf/2611.34292)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Tencent/WebVibe)

> ✨ Highlights Reverse synthesis ( Y → X ) with browser replay. Instead of fixing specifications before code execution, WebVibe compiles planned routes and stateful widgets into executable contracts, verifies non-trivial DOM and visual state changes...

</details>

<details>
<summary><b>17. VideoPkg: Bringing Code-as-Action to Small Video Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06392) • [📄 arXiv](https://arxiv.org/abs/2612.06392) • [📥 PDF](https://arxiv.org/pdf/2612.06392)

**💻 Code:** [⭐ Code](https://github.com/HKU-MMLab/VideoPkg) • [⭐ Code](https://github.com/huggingface)

> Abstract Code-as-Action enables video agents to gather evidence and perform computations through executable Python code. Small vision-language models offer faster inference and enable deployment on memory-constrained devices. However, small models...

</details>

<details>
<summary><b>18. Xiaomi-Robotics-U1: Controllable Multi-View Generation and Editing for Embodied Intelligence</b> ⭐ 28</summary>

<br/>

**👥 Authors:** Jiaxi Song, Jingen Qu, Jun Guo, Jiahang Cao, Xinghang Li

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01730) • [📄 arXiv](https://arxiv.org/abs/2612.01730) • [📥 PDF](https://arxiv.org/pdf/2612.01730)

**💻 Code:** [⭐ Code](https://github.com/XiaomiRobotics/Xiaomi-Robotics-U1) • [⭐ Code](https://github.com/huggingface)

> Xiaomi-Robotics-U1 is the first embodied multi-view editing model that unifies transfer, replace, add, remove, and spatial editing. U1 could improve data efficiency, generalization, and instruction following by editing the collected trajectories. ...

</details>

<details>
<summary><b>19. ProxyCam: Extreme-View Video Reshooting with Proxy Representation</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Tien-Tsin Wong, Cunjian Chen, sgko1

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00794) • [📄 arXiv](https://arxiv.org/abs/2612.00794) • [📥 PDF](https://arxiv.org/pdf/2612.00794)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SeonggwanKo/ProxyCam)

> No abstract available.

</details>

<details>
<summary><b>20. ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04464) • [📄 arXiv](https://arxiv.org/abs/2612.04464) • [📥 PDF](https://arxiv.org/pdf/2612.04464)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SecondAct-AI/ORGWorld)

> ORGWorld puts an AI agent to work for a full day inside a realistic company to measure Organizational Intelligence: can it get things done like a coworker?

</details>

<details>
<summary><b>21. Bench-DoReMi: Can LLMs Repair Domain Models with Missing Information?</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Xiuying Chen, Chenxi Wang, Jinghui Zhang, Shangxuan Chen, LangGao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04093) • [📄 arXiv](https://arxiv.org/abs/2612.04093) • [📥 PDF](https://arxiv.org/pdf/2612.04093)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/HeartyHaven/Bench-DoReMi)

> Can LLMs repair a faulty domain model by editing its weights directly, with no retraining? We introduce Bench-DoReMi : 65 faulty models across 7 domains and 3 modalities, with tool access and information disclosure varied systematically. Key findi...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 21 |
| 📅 Today | [`2026-12-07.json`](data/daily/2026-12-07.json) | 21 |
| 📆 This Week | [`2026-W49.json`](data/weekly/2026-W49.json) | 21 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 405 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-07 | 21 | [View JSON](data/daily/2026-12-07.json) |
| 📄 2026-12-06 | 78 | [View JSON](data/daily/2026-12-06.json) |
| 📄 2026-12-05 | 78 | [View JSON](data/daily/2026-12-05.json) |
| 📄 2026-12-04 | 64 | [View JSON](data/daily/2026-12-04.json) |
| 📄 2026-12-02 | 85 | [View JSON](data/daily/2026-12-02.json) |
| 📄 2026-12-01 | 79 | [View JSON](data/daily/2026-12-01.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W49 | 21 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 405 | [View JSON](data/monthly/2026-12.json) |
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
