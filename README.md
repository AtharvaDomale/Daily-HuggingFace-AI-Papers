<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-17-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9361+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">17</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">33</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">968</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9361+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 23, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction</b> ⭐ 701</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35593) • [📄 arXiv](https://arxiv.org/abs/2612.35593) • [📥 PDF](https://arxiv.org/pdf/2612.35593)

**💻 Code:** [⭐ Code](https://github.com/MiG-NJU/MiniSkydive/tree/main/skydive-arena) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/MiG-NJU/MiniSkydive)

> MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction Code: https://github.com/MiG-NJU/MiniSkydive arXiv: https://arxiv.org/pdf/2612.35593 Sky-Arena: https://github.com/MiG-NJU/MiniSkydive/tree/main/skydi...

</details>

<details>
<summary><b>2. Do as SIMON Says: Agentic Self-Improving Motion Synthesis for Humanoid Robots</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35514) • [📄 arXiv](https://arxiv.org/abs/2612.35514) • [📥 PDF](https://arxiv.org/pdf/2612.35514)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Do as SIMON Says: Agentic Self-Improving Motion Synthesis for Humanoid Robots Project page: https://simon-agentic-humanoid.github.io/ Blog: https://runpeidong.web.illinois.edu/blog/simon/index.html

</details>

<details>
<summary><b>3. Looping Can Improve LLM Self-Assessment</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Keping Bi, Jiafeng Guo, Sunhao Dai, Minghao Tang, Shiyu Ni

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.36998) • [📄 arXiv](https://arxiv.org/abs/2612.36998) • [📥 PDF](https://arxiv.org/pdf/2612.36998)

**💻 Code:** [⭐ Code](https://github.com/ShiyuNee/LoopConf) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>4. Understanding the "Recursive" in Recursive Self-Improvement: Lessons from Automated Kernel Optimization</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.33075) • [📄 arXiv](https://arxiv.org/abs/2612.33075) • [📥 PDF](https://arxiv.org/pdf/2612.33075)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a coding agent improve the way it improves code? RSI-Kernel explores recursive self-improvement through automated kernel optimization. An agent learns 16 search rules from three kernels, uses them to guide new experiments, and rewrites those v...

</details>

<details>
<summary><b>5. States Before Pixels: Large-scale Text-to-Video Generation in Representation Space</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35523) • [📄 arXiv](https://arxiv.org/abs/2612.35523) • [📥 PDF](https://arxiv.org/pdf/2612.35523)

**💻 Code:** [⭐ Code](https://github.com/KlingAIResearch/WorldFlow) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! Sharing our recent work : States Before Pixels: Large-scale Text-to-Video Generation in Representation Space (ICLR 2027). We ask whether large-scale, open-domain text-to-video generation can be done directly in the native representati...

</details>

<details>
<summary><b>6. Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.36522) • [📄 arXiv](https://arxiv.org/abs/2612.36522) • [📥 PDF](https://arxiv.org/pdf/2612.36522)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/aim-uofa/MOPD-Bench)

> Hi everyone! 👋 Co-author here — excited to share our new paper, Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation ! In LLM post-training, multi-teacher on-policy distillation (MOPD) is widely adopted in indus...

</details>

<details>
<summary><b>7. When the Model Holds the Scalpel: Breaking and Locking LLM Alignment in Weight Space</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yuanda Xu, Baiyang Dai

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35476) • [📄 arXiv](https://arxiv.org/abs/2612.35476) • [📥 PDF](https://arxiv.org/pdf/2612.35476)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> WSP Safety

</details>

<details>
<summary><b>8. PostTrainBench-Pro: How Well Can AI Agents Post-Train Domain-Level Capabilities under Controlled Compute?</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yongchao Chen, Yuanning Feng, Ruixuan Jia, Zhengxiang Cheng

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.33171) • [📄 arXiv](https://arxiv.org/abs/2612.33171) • [📥 PDF](https://arxiv.org/pdf/2612.33171)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jiaruixuan/PostTrainBench-Pro)

> While the original PostTrainBench pioneered autonomous LLM post-training by AI agents, real-world post-training faces three practical evaluation gaps: single-benchmark optimization fails to capture true domain capability, wall-clock budgets confla...

</details>

<details>
<summary><b>9. RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Min-Soo Kim, Seonho An

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.34253) • [📄 arXiv](https://arxiv.org/abs/2612.34253) • [📥 PDF](https://arxiv.org/pdf/2612.34253)

**💻 Code:** [⭐ Code](https://github.com/asmath472/RepeatMem) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! I'm one of the authors of RepeatMem . The Problem In long-horizon agent memory, scope-complete queries (like aggregations or knowledge updates) are surprisingly brittle: missing even a single relevant session can flip the final answer...

</details>

<details>
<summary><b>10. Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Hong Xu, Elias Stengel-Eskin, Liaoyaqi Wang, Yeyao Tao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16076) • [📄 arXiv](https://arxiv.org/abs/2612.16076) • [📥 PDF](https://arxiv.org/pdf/2612.16076)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards

</details>

<details>
<summary><b>11. ProxyEditor: Learning Task-Agnostic Video Editing via Edit-Local Executable 3D Proxies</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10888) • [📄 arXiv](https://arxiv.org/abs/2612.10888) • [📥 PDF](https://arxiv.org/pdf/2612.10888)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Yuanhong-Zheng/proxyeditor)

> ProxyEditor separates video-editing planning from rendering. A multimodal agent writes executable 3D code to represent the requested change in motion, timing, or geometry. The rendered proxy guides a video generator while preserving the source vid...

</details>

<details>
<summary><b>12. Concentrated Gradients Amplify Forgetting: Dominant-direction Projection for Continual Multimodal Learning</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32044) • [📄 arXiv](https://arxiv.org/abs/2612.32044) • [📥 PDF](https://arxiv.org/pdf/2612.32044)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/AMAP-ML/DiGPro) • [⭐ Code](https://github.com/AMAP-ML/DiGPro#try-the-core-algorithm)

> We put the example from the video in AMAP-ML/DiGPro . It runs on a CPU, so you can try it without downloading a model or dataset. After setup , run python -m examples.gradient_projection . Watch what happens to [1, 1] . After two gradients pointin...

</details>

<details>
<summary><b>13. VS-Code Bench: Evaluating Coding Agents as General-Purpose Visual Problem Solvers</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jin Wang, Xing Wang, Junhao Zhou, Yatai Li, WaltonFuture

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.34255) • [📄 arXiv](https://arxiv.org/abs/2612.34255) • [📥 PDF](https://arxiv.org/pdf/2612.34255)

**💻 Code:** [⭐ Code](https://github.com/Zed-deZ/VS-Code-Bench) • [⭐ Code](https://github.com/huggingface)

> To study how well coding agents turn reasoning into visual outputs through code, we introduce ViSual-Code Bench (VS-Code Bench), extending multimodal evaluation beyond visual understanding to visual production and pixel-level prediction.

</details>

<details>
<summary><b>14. Looking Is Not Using: Training-Free LLM Reranking via OV-Circuit Attribution</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yi Yang, Yixuan Tang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.34997) • [📄 arXiv](https://arxiv.org/abs/2612.34997) • [📥 PDF](https://arxiv.org/pdf/2612.34997)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/yixuantt/OVHead)

> Hi everyone! Happy to share our new work, OVHead. We found that scoring what attention heads actually write toward the answer (OV circuit) works much better for training-free reranking than scoring where they look (QK attention). Code: https://git...

</details>

<details>
<summary><b>15. AstraBrain-Agent: Real-Time Agentic Robotics for Concurrent Human Interaction and Standing Roles</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.30173) • [📄 arXiv](https://arxiv.org/abs/2612.30173) • [📥 PDF](https://arxiv.org/pdf/2612.30173)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a robot reply while it plans? Imagine a robot welcoming visitors at a storefront. Someone asks a question while the robot is deciding whom to approach next. Should they have to wait for that plan to finish? In AstraBrain-Agent, one part of the...

</details>

<details>
<summary><b>16. Contrastive Self-Distillation from User Feedback</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35151) • [📄 arXiv](https://arxiv.org/abs/2612.35151) • [📥 PDF](https://arxiv.org/pdf/2612.35151)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/bebr2/CoSD)

> Hi everyone! We are excited to share our ICLR 2027 paper, CoSD: Contrastive Self-Distillation from User Feedback ! 🔗 Code (minimal standalone training script) : https://github.com/bebr2/CoSD 🔍 The Hidden Confound in Feedback Self-Distillation Depl...

</details>

<details>
<summary><b>17. RenderWeave: Toward Texture-Free Games through Object-Centric Neural Rendering</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35623) • [📄 arXiv](https://arxiv.org/abs/2612.35623) • [📥 PDF](https://arxiv.org/pdf/2612.35623)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can games skip hand-made textures? RenderWeave is a neural renderer that takes the structure (depth and object IDs) straight from the engine and the appearance from a separate image reference for each object. Object-routed attention: each object a...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 17 |
| 📅 Today | [`2026-12-23.json`](data/daily/2026-12-23.json) | 17 |
| 📆 This Week | [`2026-W51.json`](data/weekly/2026-W51.json) | 33 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 968 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-23 | 17 | [View JSON](data/daily/2026-12-23.json) |
| 📄 2026-12-22 | 10 | [View JSON](data/daily/2026-12-22.json) |
| 📄 2026-12-21 | 6 | [View JSON](data/daily/2026-12-21.json) |
| 📄 2026-12-20 | 58 | [View JSON](data/daily/2026-12-20.json) |
| 📄 2026-12-19 | 58 | [View JSON](data/daily/2026-12-19.json) |
| 📄 2026-12-18 | 9 | [View JSON](data/daily/2026-12-18.json) |
| 📄 2026-12-17 | 12 | [View JSON](data/daily/2026-12-17.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W51 | 33 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 968 | [View JSON](data/monthly/2026-12.json) |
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
