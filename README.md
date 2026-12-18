<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-9-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9212+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">9</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">131</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">819</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9212+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 18, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. COOK-E: Beyond Solo Tasks, Towards Human-Robot Collaboration in Long-Horizon Kitchen Tasks</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27404) • [📄 arXiv](https://arxiv.org/abs/2612.27404) • [📥 PDF](https://arxiv.org/pdf/2612.27404)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/worv-ai/COOK-E)

> Reliable human-robot collaboration (HRC) requires the joint evaluation of four robot capabilities: manipulation, planning, communication, and latency. In COOK-E, a robot works with an adaptive simulated human partner in a shared kitchen workspace....

</details>

<details>
<summary><b>2. ARISE: Rehearsing Robot Actions with a Self-Evolving Stage-Structured Skill Tree</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24235) • [📄 arXiv](https://arxiv.org/abs/2612.24235) • [📥 PDF](https://arxiv.org/pdf/2612.24235)

**💻 Code:** [⭐ Code](https://github.com/Wrioste/ARISE) • [⭐ Code](https://github.com/huggingface)

> ARISE brings physical reasoning to robot manipulation. A vision-language model rehearses and refines proposed actions before execution, guided by a self-evolving skill tree that accumulates and shares physical knowledge across tasks, policies, and...

</details>

<details>
<summary><b>3. REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27713) • [📄 arXiv](https://arxiv.org/abs/2612.27713) • [📥 PDF](https://arxiv.org/pdf/2612.27713)

**💻 Code:** [⭐ Code](https://github.com/NVIDIA-NeMo/labs-molt) • [⭐ Code](https://github.com/huggingface)

> REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

</details>

<details>
<summary><b>4. DashWorld: Benchmarking Visual World Modeling on Dashboards</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17885) • [📄 arXiv](https://arxiv.org/abs/2612.17885) • [📥 PDF](https://arxiv.org/pdf/2612.17885)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DabiriAghdam/DashWorld)

> First author here! DashWorld tests whether multimodal models can predict how a screen will change before they act, using 188 real dashboards in 12 languages. Vision-language models pick the right future screenshot up to 98.6% of the time, but thei...

</details>

<details>
<summary><b>5. UE-Edit: Engine-Rendered High-Consistency Pairs for Instruction-Based Video Editing</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21694) • [📄 arXiv](https://arxiv.org/abs/2612.21694) • [📥 PDF](https://arxiv.org/pdf/2612.21694)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>6. Φ-WAM: A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Xiuze Xia, He Guan, Yuxi Wang, Jingyi Zhang, shuaiyangX

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06836) • [📄 arXiv](https://arxiv.org/abs/2612.06836) • [📥 PDF](https://arxiv.org/pdf/2612.06836)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/xieshuaiyang02/Phi-WAM)

> 🚀 Introducing Φ-WAM — Predict What Matters. Trust What Is Reliable. Hi everyone! 👋 I'm one of the authors of Φ-WAM. We're excited to share our latest work on World Action Models (WAMs) for robotic manipulation. Our code is now open-source! 🧠 What ...

</details>

<details>
<summary><b>7. Did Your Agent Tell You? Evaluating Deviation Disclosure in LLM Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21511) • [📄 arXiv](https://arxiv.org/abs/2612.21511) • [📥 PDF](https://arxiv.org/pdf/2612.21511)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Blog: https://ayyyq.github.io/did-your-agent-tell-you Dataset: https://huggingface.co/datasets/ayyyq/FIDA-Bench

</details>

<details>
<summary><b>8. LoopHR: Efficient High-Resolution Image Generation via Detail-Aware Loop Allocation</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Anyi Rao, Yue Ma, Yi He, Yinhan Zhang, d4wnnn

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09152) • [📄 arXiv](https://arxiv.org/abs/2612.09152) • [📥 PDF](https://arxiv.org/pdf/2612.09152)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/YeyingLab/LoopHR)

> 🚀 Introducing LoopHR: Efficient High-Resolution Image Generation via Detail-Aware Loop Allocation . Looped transformers offer a unique opportunity to dynamically adapt computational depth to spatial complexity. LoopHR leverages this flexibility to...

</details>

<details>
<summary><b>9. Dataset as Policy: Generalizing Dexterity through Agentic Composition</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14378) • [📄 arXiv](https://arxiv.org/abs/2612.14378) • [📥 PDF](https://arxiv.org/pdf/2612.14378)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a robot learn to scoop salt, stir it into water, and wipe the spoon when no one has demonstrated the whole task? We built Dataset as Policy (DaP) at Sharpa Robotics and NTU’s MARS Lab. A coding agent reuses finger motions from 300 hours of tel...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 9 |
| 📅 Today | [`2026-12-18.json`](data/daily/2026-12-18.json) | 9 |
| 📆 This Week | [`2026-W50.json`](data/weekly/2026-W50.json) | 131 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 819 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-18 | 9 | [View JSON](data/daily/2026-12-18.json) |
| 📄 2026-12-17 | 12 | [View JSON](data/daily/2026-12-17.json) |
| 📄 2026-12-16 | 29 | [View JSON](data/daily/2026-12-16.json) |
| 📄 2026-12-15 | 46 | [View JSON](data/daily/2026-12-15.json) |
| 📄 2026-12-14 | 35 | [View JSON](data/daily/2026-12-14.json) |
| 📄 2026-12-13 | 50 | [View JSON](data/daily/2026-12-13.json) |
| 📄 2026-12-12 | 50 | [View JSON](data/daily/2026-12-12.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W50 | 131 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 819 | [View JSON](data/monthly/2026-12.json) |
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
