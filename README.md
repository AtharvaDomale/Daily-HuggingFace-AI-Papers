<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-15-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9390+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">15</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">62</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">997</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9390+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 25, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zhuo Cai, Xichong Zhang, Zinuo Li, Xixuan Hao, ooff123

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32186) • [📄 arXiv](https://arxiv.org/abs/2612.32186) • [📥 PDF](https://arxiv.org/pdf/2612.32186)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 Excited to share our paper ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLMs . Modern hybrid LLMs (interleaving linear recurrence like Mamba-2, Gated DeltaNet, or KDA with full softmax attention) compress r...

</details>

<details>
<summary><b>2. WorldVerse: Any Views To Compose, One World To Traverse</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39578) • [📄 arXiv](https://arxiv.org/abs/2612.39578) • [📥 PDF](https://arxiv.org/pdf/2612.39578)

**💻 Code:** [⭐ Code](https://github.com/YuxueYang1204/WorldVerse) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 I'm Yuxue, co-first author of WorldVerse. Excited to share our work with the community! WorldVerse is a generative world model that lets you freely compose arbitrary viewpoints, continuous camera trajectories, and multiple explorati...

</details>

<details>
<summary><b>3. Organizational AGI: From Autonomous Agents to Self-Evolving Organizations</b> ⭐ 6</summary>

<br/>

**👥 Authors:** Xiang Liu, Haiyuan Wan, Kun Liu, Youjin Wang, Cheng Yang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.31967) • [📄 arXiv](https://arxiv.org/abs/2612.31967) • [📥 PDF](https://arxiv.org/pdf/2612.31967)

**💻 Code:** [⭐ Code](https://github.com/NoetixAI/awesome-org-agi) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 Co-author here sharing Organizational AGI: From Autonomous Agents to Self-Evolving Organizations . Static multi-agent pipelines break over long horizons: session context drifts, unchecked workspace edits cascade, and swapping even o...

</details>

<details>
<summary><b>4. PixRenderer: VAE-Free Streaming Generative Reference Rendering</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41443) • [📄 arXiv](https://arxiv.org/abs/2612.41443) • [📥 PDF](https://arxiv.org/pdf/2612.41443)

**💻 Code:** [⭐ Code](https://github.com/Enderfga/PixRenderer) • [⭐ Code](https://github.com/huggingface)

> Any structure in. Pixels out. PixRenderer turns any structure video from a game engine or an agent into finished video while the structure is still arriving: grey boxes, semantic maps, depth, drawings, point clouds, skeletons, body meshes. 🪶 No VA...

</details>

<details>
<summary><b>5. LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence</b> ⭐ 1.31k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38897) • [📄 arXiv](https://arxiv.org/abs/2612.38897) • [📥 PDF](https://arxiv.org/pdf/2612.38897)

**💻 Code:** [⭐ Code](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5) • [⭐ Code](https://github.com/huggingface)

> Hey everyone! 👋 We're excited to introduce LLaVA-OneVision-2.5 (OV2.5) , a family of 4B and 9B multimodal models that unify offline and streaming video understanding with shared weights, supporting full-frame-rate video streaming at up to 30 FPS ....

</details>

<details>
<summary><b>6. MoRA-World: A World Robots Can Practice In</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40964) • [📄 arXiv](https://arxiv.org/abs/2612.40964) • [📥 PDF](https://arxiv.org/pdf/2612.40964)

**💻 Code:** [⭐ Code](https://github.com/morphi-ai/MoRA-World) • [⭐ Code](https://github.com/huggingface)

> How much practice can a robot get from a single demonstration? We built MoRA-World , a hybrid simulator that combines 3D guidance with video generation. Our One → Many → Photorealistic (OMP) pipeline uses a coding agent to turn one demonstration i...

</details>

<details>
<summary><b>7. From Parts to Sim: Bottom-Up Autoregressive Generation of Sim-Ready 3D Assets</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39800) • [📄 arXiv](https://arxiv.org/abs/2612.39800) • [📥 PDF](https://arxiv.org/pdf/2612.39800)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project page: https://yinoqifu00.github.io/parts-to-sim/

</details>

<details>
<summary><b>8. Human-Venus: A Vision-Language Model for Human-Centric Image and Video Understanding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32047) • [📄 arXiv](https://arxiv.org/abs/2612.32047) • [📥 PDF](https://arxiv.org/pdf/2612.32047)

**💻 Code:** [⭐ Code](https://github.com/ant-research/Human-Venus) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 Excited to share Human-Venus and Individua with the community! VLMs can often describe what is happening but struggle to track who is doing what across frames, viewpoints, and camera cuts. We’re open-sourcing: Human-Venus — A 27B VL...

</details>

<details>
<summary><b>9. Spatial Coding First Exam: Evaluating Native Spatial Coding of VLMs in Metric Space</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39846) • [📄 arXiv](https://arxiv.org/abs/2612.39846) • [📥 PDF](https://arxiv.org/pdf/2612.39846)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project page: https://ganwanshui.github.io/Spatial-Coding-First-Exam/

</details>

<details>
<summary><b>10. DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39741) • [📄 arXiv](https://arxiv.org/abs/2612.39741) • [📥 PDF](https://arxiv.org/pdf/2612.39741)

**💻 Code:** [⭐ Code](https://github.com/bjzhb666/DESA) • [⭐ Code](https://github.com/huggingface)

> An effective merging method for RLVR experts.

</details>

<details>
<summary><b>11. CalibFlow: Self-Calibrated Spectral Flow for Training-Free Model Merging</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38977) • [📄 arXiv](https://arxiv.org/abs/2612.38977) • [📥 PDF](https://arxiv.org/pdf/2612.38977)

**💻 Code:** [⭐ Code](https://github.com/inclusionAI/Uni-merge) • [⭐ Code](https://github.com/huggingface)

> Homepage: https://www.inclusion-ai.org/Uni-merge/ Code: https://github.com/inclusionAI/Uni-merge Model: https://huggingface.co/collections/inclusionAI/uni-merge

</details>

<details>
<summary><b>12. Omni-Agent: Harnessing Agents for Any Modality</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35524) • [📄 arXiv](https://arxiv.org/abs/2612.35524) • [📥 PDF](https://arxiv.org/pdf/2612.35524)

**💻 Code:** [⭐ Code](https://github.com/Omni-Verses/Omni-Agent) • [⭐ Code](https://github.com/huggingface)

> Omni-Agent is an open-source agent harness that lets any LLM perceive, understand and reason over arbitrary modalities, without training. 🎬 Watch the film (3:36, with sound): People and instruments produce far more than text, images, audio and vid...

</details>

<details>
<summary><b>13. Nesterov Policy Optimization</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41057) • [📄 arXiv](https://arxiv.org/abs/2612.41057) • [📥 PDF](https://arxiv.org/pdf/2612.41057)

**💻 Code:** [⭐ Code](https://github.com/callsys/NPO) • [⭐ Code](https://github.com/huggingface)

> How can an LLM learn from stale rollouts without losing ground on general text? Nesterov Policy Optimization (NPO) uses a moving reference policy to keep updates stable as training progresses. With asynchronous FP4 rollouts on Qwen3.6-35B-A3B, NPO...

</details>

<details>
<summary><b>14. SingVL: Strengthening and Unifying Specialist Capabilities in Vision-Language Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.33738) • [📄 arXiv](https://arxiv.org/abs/2612.33738) • [📥 PDF](https://arxiv.org/pdf/2612.33738)

**💻 Code:** [⭐ Code](https://github.com/inclusionAI/SingVL) • [⭐ Code](https://github.com/huggingface)

> Homepage: https://www.inclusion-ai.org/SingVL/ Code: https://github.com/inclusionAI/SingVL

</details>

<details>
<summary><b>15. Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Xuhao Hu, Xiaoya Lu, Jingyi Yang, Qihao Lin, Guanxu Chen

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39353) • [📄 arXiv](https://arxiv.org/abs/2612.39353) • [📥 PDF](https://arxiv.org/pdf/2612.39353)

**💻 Code:** [⭐ Code](https://github.com/biuboomc/Multivac-RSI) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 Author team here — happy to share a quick TL;DR of Multivac-RSI ! Named after the self-evolving computer in Isaac Asimov's The Last Question (1956), Multivac-RSI starts from a simple gap: recursive self-improvement (RSI) is a genera...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 15 |
| 📅 Today | [`2026-12-25.json`](data/daily/2026-12-25.json) | 15 |
| 📆 This Week | [`2026-W51.json`](data/weekly/2026-W51.json) | 62 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 997 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-25 | 15 | [View JSON](data/daily/2026-12-25.json) |
| 📄 2026-12-24 | 14 | [View JSON](data/daily/2026-12-24.json) |
| 📄 2026-12-23 | 17 | [View JSON](data/daily/2026-12-23.json) |
| 📄 2026-12-22 | 10 | [View JSON](data/daily/2026-12-22.json) |
| 📄 2026-12-21 | 6 | [View JSON](data/daily/2026-12-21.json) |
| 📄 2026-12-20 | 58 | [View JSON](data/daily/2026-12-20.json) |
| 📄 2026-12-19 | 58 | [View JSON](data/daily/2026-12-19.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W51 | 62 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 997 | [View JSON](data/monthly/2026-12.json) |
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
