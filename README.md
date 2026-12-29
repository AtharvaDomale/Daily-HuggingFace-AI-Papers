<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-6-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9487+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">6</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">13</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">1094</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9487+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 29, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. TerraWeld: Persistent 3D Worlds from Imperfect Generated Views</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.42213) • [📄 arXiv](https://arxiv.org/abs/2612.42213) • [📥 PDF](https://arxiv.org/pdf/2612.42213)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> TerraWeld transforms sparse, inconsistent generated panoramas into persistent, explorable 3D Gaussian worlds by first establishing coherent geometry and then progressively integrating diffusion-restored visual details one location at a time.

</details>

<details>
<summary><b>2. Improving Generalist Policies via Contrastive Flow at Test-Time</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.27445) • [📄 arXiv](https://arxiv.org/abs/2612.27445) • [📥 PDF](https://arxiv.org/pdf/2612.27445)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/dwipddalal/ContrastFlow)

> TL;DR: Generalist robot policies break under distribution shift: when objects move or the scene changes, they keep producing the actions they learned in the training scenes. ContrastFlow fixes this at test time, with no additional training and no ...

</details>

<details>
<summary><b>3. Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41890) • [📄 arXiv](https://arxiv.org/abs/2612.41890) • [📥 PDF](https://arxiv.org/pdf/2612.41890)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NARUTO-2024/Chronicle)

> Chronicle and WavAgentBench provide a unified data, post-training, and evaluation framework for real-time dual-brain voice agents. WavAgentBench includes 1,007 live sandbox instances across code and generalist domains. The framework, benchmark, da...

</details>

<details>
<summary><b>4. Team Agents for Multi-User Collaboration: Coordination Mechanisms and Governance</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yu Liu, Yilin Xiao, Siqi Meng, Wan Huang, Jianxing Liu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.42483) • [📄 arXiv](https://arxiv.org/abs/2612.42483) • [📥 PDF](https://arxiv.org/pdf/2612.42483)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/hw082/awesome-team-agents)

> Our GitHub repository includes the full reference index, figures, and a summary of the empirical evidence reviewed in our survey. Read the paper on arXiv

</details>

<details>
<summary><b>5. Code2World2Action: Code-Guided World Action Models</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Yuzhang Shang, Yunhao Ge, Bin Ren, Xinxin Liu, Wenrui Bao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.42338) • [📄 arXiv](https://arxiv.org/abs/2612.42338) • [📥 PDF](https://arxiv.org/pdf/2612.42338)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/BWR-hhh/Coding-WAM)

> Hi everyone, author here! 👋 What if a robot's imagination could be executed, debugged and verified? In Code2World2Action, a coding agent builds a physics twin of the scene, writes a program, and revises it until the task succeeds in simulation. Th...

</details>

<details>
<summary><b>6. Unsupervised Joint Segmentation and Decipherment of Substitution Ciphers</b> ⭐ 1</summary>

<br/>

**👥 Authors:** prabalg

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38874) • [📄 arXiv](https://arxiv.org/abs/2612.38874) • [📥 PDF](https://arxiv.org/pdf/2612.38874)

**💻 Code:** [⭐ Code](https://github.com/prabal-rje/cipher-lab-solver) • [⭐ Code](https://github.com/huggingface)

> Try Cipher Lab In medieval and pre-industrial Europe, countries sent their diplomatic and military secrets in cipher. Those letters now sit in archives and libraries all over the world. Many are still unread, and they hold important information ab...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 6 |
| 📅 Today | [`2026-12-29.json`](data/daily/2026-12-29.json) | 6 |
| 📆 This Week | [`2026-W52.json`](data/weekly/2026-W52.json) | 13 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 1094 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-29 | 6 | [View JSON](data/daily/2026-12-29.json) |
| 📄 2026-12-28 | 7 | [View JSON](data/daily/2026-12-28.json) |
| 📄 2026-12-27 | 42 | [View JSON](data/daily/2026-12-27.json) |
| 📄 2026-12-26 | 42 | [View JSON](data/daily/2026-12-26.json) |
| 📄 2026-12-25 | 15 | [View JSON](data/daily/2026-12-25.json) |
| 📄 2026-12-24 | 14 | [View JSON](data/daily/2026-12-24.json) |
| 📄 2026-12-23 | 17 | [View JSON](data/daily/2026-12-23.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W52 | 13 | [View JSON](data/weekly/2026-W52.json) |
| 📅 2026-W51 | 146 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 1094 | [View JSON](data/monthly/2026-12.json) |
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
