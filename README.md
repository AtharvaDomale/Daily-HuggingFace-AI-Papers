<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-14-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9519+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">14</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">45</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">1126</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9519+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 31, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. PreciseGen: Enabling Precise Image Generation and Editing in Unified Multimodal Models</b> ⭐ 18</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47191) • [📄 arXiv](https://arxiv.org/abs/2612.47191) • [📥 PDF](https://arxiv.org/pdf/2612.47191)

**💻 Code:** [⭐ Code](https://github.com/luo0207/PreciseGen) • [⭐ Code](https://github.com/huggingface)

> TL;DR: PreciseGen enables precise image generation and editing in unified multimodal models by planning object boxes and captions, routing each caption solely to visual tokens inside its box, and shifting boundary tokens' RoPE indices to the exact...

</details>

<details>
<summary><b>2. VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.46430) • [📄 arXiv](https://arxiv.org/abs/2612.46430) • [📥 PDF](https://arxiv.org/pdf/2612.46430)

**💻 Code:** [⭐ Code](https://github.com/SLAI-AITP-Team/VisualFD-27K) • [⭐ Code](https://github.com/huggingface)

> A Large-Scale Audio-Visual Full-Duplex Dialogue Dataset

</details>

<details>
<summary><b>3. Reelvolve: Recursively Self-Evolving Code-Video Agents</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.45391) • [📄 arXiv](https://arxiv.org/abs/2612.45391) • [📥 PDF](https://arxiv.org/pdf/2612.45391)

**💻 Code:** [⭐ Code](https://github.com/merrick-lei/reelvolve) • [⭐ Code](https://github.com/huggingface)

> Can code-video agents improve themselves? Reelvolve enables code-video agents to autonomously discover what code should control and what the video model should generate through controlled experiments and recursive program evolution, improving both...

</details>

<details>
<summary><b>4. OCR Without Neural Nets</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47867) • [📄 arXiv](https://arxiv.org/abs/2612.47867) • [📥 PDF](https://arxiv.org/pdf/2612.47867)

**💻 Code:** [⭐ Code](https://github.com/YesianRohn/ocr-without-neural-nets) • [⭐ Code](https://github.com/huggingface)

> OCR Without Neural Nets is an ambitious experiment in making the entire act of reading open to inspection.

</details>

<details>
<summary><b>5. Dory2.0 4B: A Looped Language Model That Teaches Itself</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47240) • [📄 arXiv](https://arxiv.org/abs/2612.47240) • [📥 PDF](https://arxiv.org/pdf/2612.47240)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> This is a technical report for Dory2.0-4B. Dory2.0 is a 4B-parameter looped language model developed by NVIDIA. Built on a hybrid Gated DeltaProduct (GDP) and attention architecture and trained with Elastic Latent Recurrence, Dory2.0 scales infere...

</details>

<details>
<summary><b>6. InMem: Your VLM Already Knows What to Remember in Streaming Video</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.28931) • [📄 arXiv](https://arxiv.org/abs/2612.28931) • [📥 PDF](https://arxiv.org/pdf/2612.28931)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! I'm the author of InMem . Thanks for checking out our paper! 👋 Motivation: Most streaming video memory pipelines rely heavily on external encoders, captioners, or hand-crafted retrieval heuristics—missing out on the rapidly improving ...

</details>

<details>
<summary><b>7. PanoExchange: Consistent Multi-Agent World Modeling with a Shared Panoramic State</b> ⭐ 17</summary>

<br/>

**👥 Authors:** Wenzhao Zheng, Yanran Zhang, Ruian Zeng, Yiwei Zhang, Haowen Sun

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47118) • [📄 arXiv](https://arxiv.org/abs/2612.47118) • [📥 PDF](https://arxiv.org/pdf/2612.47118)

**💻 Code:** [⭐ Code](https://github.com/sunboy0617/PanoExchange) • [⭐ Code](https://github.com/huggingface)

> Multi-agent world models aim to generate consistent observations of a shared, evolving environment from different viewpoints. However, the limited coverage of individual perspective views makes it difficult to maintain global consistency across ag...

</details>

<details>
<summary><b>8. WorldBind: Surfel-Anchored Memory for Persistent World Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47186) • [📄 arXiv](https://arxiv.org/abs/2612.47186) • [📥 PDF](https://arxiv.org/pdf/2612.47186)

**💻 Code:** [⭐ Code](https://github.com/TencentARC/WorldBind) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! We're excited to share WorldBind: Surfel-Anchored Memory for Persistent World Generation (arXiv:2612.47186). Motivation: Why Existing World Memories Compound Drift In closed-loop world generation, generated frames inevitably suffer fr...

</details>

<details>
<summary><b>9. WEAVE: Warp Every Angle via 3D Geometry for Reference-Guided Image Completion</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.31360) • [📄 arXiv](https://arxiv.org/abs/2612.31360) • [📥 PDF](https://arxiv.org/pdf/2612.31360)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> What if we could reconstruct the missing parts of a photograph using other photos of the same scene? Introducing WEAVE (ICLR 2027) , a collaboration between Netflix and PLAN Lab at UIUC. WEAVE combines 3D geometry with diffusion through two comple...

</details>

<details>
<summary><b>10. Improving Audio Grounding in Referring Audio-Visual Segmentation via Counterfactual Audio-Text Intervention</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.44220) • [📄 arXiv](https://arxiv.org/abs/2612.44220) • [📥 PDF](https://arxiv.org/pdf/2612.44220)

**💻 Code:** [⭐ Code](https://github.com/kyoyachuan/CATI) • [⭐ Code](https://github.com/huggingface)

> Published in Transactions on Machine Learning Research (TMLR), 12/2026.

</details>

<details>
<summary><b>11. BlenderWorks: Can Multimodal Agents Do Real Work in Blender?</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Zhen Fang, Yiran Zhu, Haodong Li, Minhao Jing, Tianfei Ren

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.43824) • [📄 arXiv](https://arxiv.org/abs/2612.43824) • [📥 PDF](https://arxiv.org/pdf/2612.43824)

**💻 Code:** [⭐ Code](https://github.com/nopnor/BlenderWorks) • [⭐ Code](https://github.com/huggingface)

> Hi everyone — sharing BlenderWorks , an engineering-grounded benchmark for end-to-end 3D work in Blender 5.1. 67 archival tasks curated from 61 primary engineering records (342 reference sheets) and 45 CC0 starter .blend scenes (up to 690 objects)...

</details>

<details>
<summary><b>12. GoodRUA: A Practical Recipe for Efficient Post-Training of Robot-Use Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.44628) • [📄 arXiv](https://arxiv.org/abs/2612.44628) • [📥 PDF](https://arxiv.org/pdf/2612.44628)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> GoodRUA: a systematic study of best practices for online reinforcement learning of code-based robotic agents

</details>

<details>
<summary><b>13. DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47551) • [📄 arXiv](https://arxiv.org/abs/2612.47551) • [📥 PDF](https://arxiv.org/pdf/2612.47551)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Searching for a cheaper plan can consume the budget needed to execute it. DECAF coordinates three decisions on a plan graph under one budget. It reserves funds for execution before expanding the graph, prices feasible paths, and requests repairs w...

</details>

<details>
<summary><b>14. Learning the dynamics of clinical trajectories during hospitalization</b> ⭐ 0</summary>

<br/>

**👥 Authors:** The LYNIC Project Team

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47620) • [📄 arXiv](https://arxiv.org/abs/2612.47620) • [📥 PDF](https://arxiv.org/pdf/2612.47620)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can we use the same patient representation to predict outcomes and find patients with similar clinical trajectories? We built LYNIC, a medical world model that learns to predict what happens next during a hospital stay and when. We pretrained LYNI...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 14 |
| 📅 Today | [`2026-12-31.json`](data/daily/2026-12-31.json) | 14 |
| 📆 This Week | [`2026-W52.json`](data/weekly/2026-W52.json) | 45 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 1126 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-31 | 14 | [View JSON](data/daily/2026-12-31.json) |
| 📄 2026-12-30 | 18 | [View JSON](data/daily/2026-12-30.json) |
| 📄 2026-12-29 | 6 | [View JSON](data/daily/2026-12-29.json) |
| 📄 2026-12-28 | 7 | [View JSON](data/daily/2026-12-28.json) |
| 📄 2026-12-27 | 42 | [View JSON](data/daily/2026-12-27.json) |
| 📄 2026-12-26 | 42 | [View JSON](data/daily/2026-12-26.json) |
| 📄 2026-12-25 | 15 | [View JSON](data/daily/2026-12-25.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W52 | 45 | [View JSON](data/weekly/2026-W52.json) |
| 📅 2026-W51 | 146 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 1126 | [View JSON](data/monthly/2026-12.json) |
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
