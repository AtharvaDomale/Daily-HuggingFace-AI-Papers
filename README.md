<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-12-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9203+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">12</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">122</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">810</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9203+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 17, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. Embodied-SafeWorld: A Comprehensive Benchmark for Human-Centric Safety in Embodied AI</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21936) • [📄 arXiv](https://arxiv.org/abs/2612.21936) • [📥 PDF](https://arxiv.org/pdf/2612.21936)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> As embodied AI advances toward real-world deployment, evaluating safety requires looking beyond physical constraints and considering the potential harm that robotic behaviors may cause to humans and other stakeholders. Embodied-SafeWorld introduce...

</details>

<details>
<summary><b>2. VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Sihyeon Kim, Jinyoung Park, Jihwan Park, Dohwan Ko, Seohyun Lee

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.26190) • [📄 arXiv](https://arxiv.org/abs/2612.26190) • [📥 PDF](https://arxiv.org/pdf/2612.26190)

**💻 Code:** [⭐ Code](https://github.com/mlvlab/VideoFoundry) • [⭐ Code](https://github.com/huggingface)

> Models learn from data. But what if data could learn from models, too? 👀 We're excited to introduce VideoFoundry, a 𝐬𝐞𝐥𝐟-𝐞𝐯𝐨𝐥𝐯𝐢𝐧𝐠 agentic data engine that autonomously improves how training data is collected and annotated for VideoLLMs. Starting f...

</details>

<details>
<summary><b>3. Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities?</b> ⭐ 8</summary>

<br/>

**👥 Authors:** Chenglong Shi, Yuxuan Cheng, Zilong Huang, Jiaxi Bi, Tongxu Luo

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.26079) • [📄 arXiv](https://arxiv.org/abs/2612.26079) • [📥 PDF](https://arxiv.org/pdf/2612.26079)

**💻 Code:** [⭐ Code](https://github.com/bijiaxihh/Toy-Challenge) • [⭐ Code](https://github.com/huggingface)

> Can frontier AI agents learn how a toy works just by playing with it? We introduce Toy Challenge, a benchmark of 107 interactive tasks inspired by children's toys that evaluates four fundamental abilities: Perception, Control, Exploration, and Ind...

</details>

<details>
<summary><b>4. Grounding Dexterous World Action Models in Physical Representations</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.24998) • [📄 arXiv](https://arxiv.org/abs/2612.24998) • [📥 PDF](https://arxiv.org/pdf/2612.24998)

**💻 Code:** [⭐ Code](https://github.com/Sage-PhysicalAI/Sage-DexMan) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>5. What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction</b> ⭐ 4</summary>

<br/>

**👥 Authors:** Yuqian Yao, Luozhijie Jin, Enxi Wang, Bo Wang, Yang Liu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11568) • [📄 arXiv](https://arxiv.org/abs/2612.11568) • [📥 PDF](https://arxiv.org/pdf/2612.11568)

**💻 Code:** [⭐ Code](https://github.com/Linxi000/attention-misalignment) • [⭐ Code](https://github.com/huggingface)

> Which part of an AI answer will the user pick up on next? Across 40,375 real conversation turns, nearly half of follow-ups focused on something before the end of the assistant’s reply. On those turns, every model tested scored below 46% at predict...

</details>

<details>
<summary><b>6. PoseSpecGS: Pose-Aligned Multimodal Gaussian Splatting with Spectrum-Response Rendering</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22300) • [📄 arXiv](https://arxiv.org/abs/2612.22300) • [📥 PDF](https://arxiv.org/pdf/2612.22300)

**💻 Code:** [⭐ Code](https://github.com/zju3dv/PoseSpecGS) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>7. Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.25599) • [📄 arXiv](https://arxiv.org/abs/2612.25599) • [📥 PDF](https://arxiv.org/pdf/2612.25599)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> New paper on latent reasoning in Looped LLMs! Analyzing 8 pretrained models, we uncover how loops primarily refine predictions and why deeper recurrence differs from explicit chain-of-thought reasoning. https://www.alphaxiv.org/abs/2612.looped-lan...

</details>

<details>
<summary><b>8. Knowing When to Stop: Risk-Controlled Internal Stopping for Vision-Language-Action Policies</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Chaorui Zhang, Haolin Ruan, Weikang Guo, Quan Xue, yaoge777

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19947) • [📄 arXiv](https://arxiv.org/abs/2612.19947) • [📥 PDF](https://arxiv.org/pdf/2612.19947)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! Author here — happy to share Knowing When to Stop . Most manipulation benchmarks terminate an episode the instant a simulator success predicate turns true. When you turn that oracle stop off, pretrained VLAs routinely solve a task and...

</details>

<details>
<summary><b>9. NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.25663) • [📄 arXiv](https://arxiv.org/abs/2612.25663) • [📥 PDF](https://arxiv.org/pdf/2612.25663)

**💻 Code:** [⭐ Code](https://github.com/UCSB-AI/NavRSI) • [⭐ Code](https://github.com/huggingface)

> An agent can solve more tasks and still become less useful if it spends far more tokens or makes riskier tool calls. How can we improve one objective without losing ground on the others? We introduce NavRSI , a way to improve the code around an LL...

</details>

<details>
<summary><b>10. Joint Hiddenness in Risk-Weighted Compute Permit Enforcement</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Joel Naoki Christoph, Justin Szczepaniak, Alex Kreischer, Arjhun Swaminathan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.25838) • [📄 arXiv](https://arxiv.org/abs/2612.25838) • [📥 PDF](https://arxiv.org/pdf/2612.25838)

**💻 Code:** [⭐ Code](https://github.com/compute-permits/joint-hiddenness) • [⭐ Code](https://github.com/huggingface)

> We model AI developers who can conceal training compute, manipulate risk evaluations, or both, under risk-weighted compute permits. We derive the exact audit rate that deters non-compliance, show that capped fines (as in the EU AI Act) can make de...

</details>

<details>
<summary><b>11. Residual Ordered Action Tokenization</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00919) • [📄 arXiv](https://arxiv.org/abs/2612.00919) • [📥 PDF](https://arxiv.org/pdf/2612.00919)

**💻 Code:** [⭐ Code](https://github.com/intcomp/roat) • [⭐ Code](https://github.com/huggingface)

> We introduce Residual Ordered Action Tokenization (ROAT), which enhances ordered action representations through residual refinement without enlarging the vocabulary. ROAT improves action reconstruction fidelity while preserving flexible autoregres...

</details>

<details>
<summary><b>12. Concession Aversion: Why Skeptical Language Model Personas Reject True Claims</b> ⭐ 0</summary>

<br/>

**👥 Authors:** shipitsin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.25095) • [📄 arXiv](https://arxiv.org/abs/2612.25095) • [📥 PDF](https://arxiv.org/pdf/2612.25095)

**💻 Code:** [⭐ Code](https://github.com/the-hugin/persona-truth-masking-bench) • [⭐ Code](https://github.com/huggingface)

> Author here. Most persona-alignment benchmarks test sycophancy on agreeable assistants. When we tested low-agreeableness, skeptical personas on Gemma-4-31B and Qwen3.8-27B , we hit the symmetric failure— Concession Aversion : once a model gets goo...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 12 |
| 📅 Today | [`2026-12-17.json`](data/daily/2026-12-17.json) | 12 |
| 📆 This Week | [`2026-W50.json`](data/weekly/2026-W50.json) | 122 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 810 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-17 | 12 | [View JSON](data/daily/2026-12-17.json) |
| 📄 2026-12-16 | 29 | [View JSON](data/daily/2026-12-16.json) |
| 📄 2026-12-15 | 46 | [View JSON](data/daily/2026-12-15.json) |
| 📄 2026-12-14 | 35 | [View JSON](data/daily/2026-12-14.json) |
| 📄 2026-12-13 | 50 | [View JSON](data/daily/2026-12-13.json) |
| 📄 2026-12-12 | 50 | [View JSON](data/daily/2026-12-12.json) |
| 📄 2026-12-11 | 45 | [View JSON](data/daily/2026-12-11.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W50 | 122 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 810 | [View JSON](data/monthly/2026-12.json) |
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
