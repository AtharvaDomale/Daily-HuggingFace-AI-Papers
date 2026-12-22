<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-10-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9344+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">10</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">16</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">951</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9344+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 22, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery</b> ⭐ 20</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18102) • [📄 arXiv](https://arxiv.org/abs/2612.18102) • [📥 PDF](https://arxiv.org/pdf/2612.18102)

**💻 Code:** [⭐ Code](https://github.com/cyberplayground-bench/cyberplayground) • [⭐ Code](https://github.com/huggingface)

> Hi everyone, first author here! Happy to share CyberPlayground. TL;DR: We built a controllable, contamination-free benchmark for repository-level agentic vulnerability discovery (graded via independently replayed executable proofs of vulnerability...

</details>

<details>
<summary><b>2. Riemann-8K: Mining a Riemann Hypothesis Formalization for High-Quality Verified Training Data</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32252) • [📄 arXiv](https://arxiv.org/abs/2612.32252) • [📥 PDF](https://arxiv.org/pdf/2612.32252)

**💻 Code:** [⭐ Code](https://github.com/waltonfuture/Riemann-8K/) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/waltonfuture/Riemann-8K)

> Riemann-8K contains 8,058 proof demonstrations for 4,782 exercises drawn from 4,139 intermediate theorems in a Lean formalization of the Riemann hypothesis. Each demonstration pairs a teacher model’s reasoning with a formal solution checked by Lea...

</details>

<details>
<summary><b>3. Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.25624) • [📄 arXiv](https://arxiv.org/abs/2612.25624) • [📥 PDF](https://arxiv.org/pdf/2612.25624)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/COOLPKU/SpaghettiCodeBench)

> Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer ...

</details>

<details>
<summary><b>4. Mind the Gap: Unraveling Cross-Modal Interference and Evidence Attribution in Omni Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Linjun Li, Yihang Zhang, Yongbo He, Zihan Zhang, Wenxu Jia

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19105) • [📄 arXiv](https://arxiv.org/abs/2612.19105) • [📥 PDF](https://arxiv.org/pdf/2612.19105)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! We are excited to introduce OEABench, a fine-grained benchmark for evaluating evidence attribution in omni models. Rather than only measuring whether a model can perceive audio and visual content, OEABench asks whether it can correctl...

</details>

<details>
<summary><b>5. Waifu2D: We Animate Illustrations For You</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20310) • [📄 arXiv](https://arxiv.org/abs/2612.20310) • [📥 PDF](https://arxiv.org/pdf/2612.20310)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We present Waifu2D, a method that brings static 2D illustrations to life. Given an anime-style illustration, we generate natural, expressive animations while preserving the 2D style. We hope this makes character animation accessible to creators wi...

</details>

<details>
<summary><b>6. StateFlow: Modeling Out-of-Sight State Evolution of Video World Model</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.31529) • [📄 arXiv](https://arxiv.org/abs/2612.31529) • [📥 PDF](https://arxiv.org/pdf/2612.31529)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce StateFlow, a video world model for out-of-sight state evolution: when the camera looks away and returns, the world should keep evolving while preserving consistent static attributes. StateFlow combines Space-Time Aware Memory with a t...

</details>

<details>
<summary><b>7. Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.26994) • [📄 arXiv](https://arxiv.org/abs/2612.26994) • [📥 PDF](https://arxiv.org/pdf/2612.26994)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Observations, insights, and recipes for scaling diffusion reinforcement learning.

</details>

<details>
<summary><b>8. From Failures to Evolution: Behavioral Rubrics for Self-Evolving Agent Harnesses</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jingang Wang, Bowen Ding, Huaisheng Zhu, Xin Ye, Ruishan Fang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.33053) • [📄 arXiv](https://arxiv.org/abs/2612.33053) • [📥 PDF](https://arxiv.org/pdf/2612.33053)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>9. Pixel Perceiver: Turning Latent Video Diffusion Transformers into Pixel-Space Generators</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32684) • [📄 arXiv](https://arxiv.org/abs/2612.32684) • [📥 PDF](https://arxiv.org/pdf/2612.32684)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Video diffusion models generate in the latent space from a separately trained autoencoder. Therefore, their outputs can never be sharper than what autoencoder reconstructs. Although generating raw pixels removes this ceiling, pixel-space models le...

</details>

<details>
<summary><b>10. Sys0.5: Decoupling Action Generation from Physical Execution for Dexterous Manipulation</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Dongping Chen, lyrinerain

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19876) • [📄 arXiv](https://arxiv.org/abs/2612.19876) • [📥 PDF](https://arxiv.org/pdf/2612.19876)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> What happens when a robot queries a slow remote API (~845 ms median latency) during contact-rich dexterous manipulation? Fingertip contacts shift in tens of milliseconds, so objects drop before the next action chunk arrives. We introduce Sys0.5: a...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 10 |
| 📅 Today | [`2026-12-22.json`](data/daily/2026-12-22.json) | 10 |
| 📆 This Week | [`2026-W51.json`](data/weekly/2026-W51.json) | 16 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 951 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-22 | 10 | [View JSON](data/daily/2026-12-22.json) |
| 📄 2026-12-21 | 6 | [View JSON](data/daily/2026-12-21.json) |
| 📄 2026-12-20 | 58 | [View JSON](data/daily/2026-12-20.json) |
| 📄 2026-12-19 | 58 | [View JSON](data/daily/2026-12-19.json) |
| 📄 2026-12-18 | 9 | [View JSON](data/daily/2026-12-18.json) |
| 📄 2026-12-17 | 12 | [View JSON](data/daily/2026-12-17.json) |
| 📄 2026-12-16 | 29 | [View JSON](data/daily/2026-12-16.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W51 | 16 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 951 | [View JSON](data/monthly/2026-12.json) |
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
