<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-5-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9524+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">5</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">5</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">5</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9524+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** January 01, 2027

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?</b> ⭐ 16</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.44359) • [📄 arXiv](https://arxiv.org/abs/2612.44359) • [📥 PDF](https://arxiv.org/pdf/2612.44359)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NJUNLP/webProgramBench)

> Can coding agents reconstruct live applications from scratch through black-box interaction? In webProgramBench, agents explore a live application without access to its source code and rebuild the entire system, from the frontend to the backend and...

</details>

<details>
<summary><b>2. Dropout Forcing: Unbiased Historical Regularization for Minute-Scale Video Generation</b> ⭐ 10</summary>

<br/>

**👥 Authors:** Ziheng Chen, Xiaobo Shu, Xijun Wang, Yizhen Zhang, Zanwei Zhou

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.49296) • [📄 arXiv](https://arxiv.org/abs/2612.49296) • [📥 PDF](https://arxiv.org/pdf/2612.49296)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Zanue/Dropout-Forcing)

> No abstract available.

</details>

<details>
<summary><b>3. Reflex-RUA: Fast and Cost-Effective Robot Use Agents via Co-Evolved Wrappers and Mixture-of-Policies</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Haotian Hou, Chaojun Ni, Ruiqi Yan, Xuecheng Wu, Weifeng Lin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47935) • [📄 arXiv](https://arxiv.org/abs/2612.47935) • [📥 PDF](https://arxiv.org/pdf/2612.47935)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We are excited to share Reflex-RUA , a fast and cost-effective hierarchical Robot Use Agent (RUA) built around a frontier VLM (System 2) and a World-Action Model (System 1). Why Reflex-RUA? Calling a frontier VLM at every control step is slow and ...

</details>

<details>
<summary><b>4. In Search of Lost Consistency in Dataset Distillation</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Yilin Xia, Kaijie Zhu, Weichen Zhou, Haoyang Liu, Dingcheng Duan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.43762) • [📄 arXiv](https://arxiv.org/abs/2612.43762) • [📥 PDF](https://arxiv.org/pdf/2612.43762)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Namelessness5/datadistillbed)

> Can you trust a tiny synthetic dataset to pick your hyperparameters? What about your model architecture? In our ICLR 2027 paper, we introduce DataDistillBed and train over 270,000 networks to find out. Distilled data preserve hyperparameter rankin...

</details>

<details>
<summary><b>5. Compiling Omni-Modality via Unified Programmatic Representation</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.48314) • [📄 arXiv](https://arxiv.org/abs/2612.48314) • [📥 PDF](https://arxiv.org/pdf/2612.48314)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Omni-Galaxies/UniPR)

> Multimodal large language models are moving toward omni-modality, where a system comprehends and generates content across arbitrary combinations of modalities. This requires understanding and generation to work in synergy, so that content inferred...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 5 |
| 📅 Today | [`2027-01-01.json`](data/daily/2027-01-01.json) | 5 |
| 📆 This Week | [`2027-W00.json`](data/weekly/2027-W00.json) | 5 |
| 🗓️ This Month | [`2027-01.json`](data/monthly/2027-01.json) | 5 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2027-01-01 | 5 | [View JSON](data/daily/2027-01-01.json) |
| 📄 2026-12-31 | 14 | [View JSON](data/daily/2026-12-31.json) |
| 📄 2026-12-30 | 18 | [View JSON](data/daily/2026-12-30.json) |
| 📄 2026-12-29 | 6 | [View JSON](data/daily/2026-12-29.json) |
| 📄 2026-12-28 | 7 | [View JSON](data/daily/2026-12-28.json) |
| 📄 2026-12-27 | 42 | [View JSON](data/daily/2026-12-27.json) |
| 📄 2026-12-26 | 42 | [View JSON](data/daily/2026-12-26.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2027-W00 | 5 | [View JSON](data/weekly/2027-W00.json) |
| 📅 2026-W52 | 45 | [View JSON](data/weekly/2026-W52.json) |
| 📅 2026-W51 | 146 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2027-01 | 5 | [View JSON](data/monthly/2027-01.json) |
| 🗓️ 2026-12 | 1126 | [View JSON](data/monthly/2026-12.json) |
| 🗓️ 2026-11 | 665 | [View JSON](data/monthly/2026-11.json) |
| 🗓️ 2026-10 | 1120 | [View JSON](data/monthly/2026-10.json) |
| 🗓️ 2026-09 | 480 | [View JSON](data/monthly/2026-09.json) |
| 🗓️ 2026-08 | 747 | [View JSON](data/monthly/2026-08.json) |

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
