<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-14-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9375+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📅 This Week</b><br/><font size="5">47</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">982</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9375+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 24, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.37536) • [📄 arXiv](https://arxiv.org/abs/2612.37536) • [📥 PDF](https://arxiv.org/pdf/2612.37536)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 👋 Hi everyone! We're the MemoraX AI team. 🧠 What should an AI agent actually remember? Most long-term memory systems rely on general-purpose LLMs to write memories through prompting. We explore a different approach: training dedicated models to le...

</details>

<details>
<summary><b>2. LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.34691) • [📄 arXiv](https://arxiv.org/abs/2612.34691) • [📥 PDF](https://arxiv.org/pdf/2612.34691)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ShuqiLu/LiveGeneBench)

> Hi everyone! Sharing LiveGeneBench , a benchmark and 40 GB pre-2022 multiomics research environment testing whether AI agents can rediscover 2022–2026 human disease genes and functional variants and verify their biological mechanisms with code. Ac...

</details>

<details>
<summary><b>3. Touch-AoE: Joint Tactile and Geometric Modeling of Egocentric Hand Manipulation</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.37032) • [📄 arXiv](https://arxiv.org/abs/2612.37032) • [📥 PDF](https://arxiv.org/pdf/2612.37032)

**💻 Code:** [⭐ Code](https://github.com/ant-research/Touch-AoE) • [⭐ Code](https://github.com/huggingface)

> Can we predict touch from first-person video? 🤗 Touch-AoE introduces the Ego Hand Interface (EHI). Our model, FeelFormer, jointly predicts 3D hand pose, vectors to the nearest object surface (SIF), contact, and relative tactile response. We used i...

</details>

<details>
<summary><b>4. Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39625) • [📄 arXiv](https://arxiv.org/abs/2612.39625) • [📥 PDF](https://arxiv.org/pdf/2612.39625)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/inclusionAI/Agent-Venus)

> 🛡️ Why Agent-Venus? Stronger agents aren’t automatically safer, and safety alignment often comes with a “safety tax” of over-refusal and capability drops. We think compact agents should advance capability and intrinsic safety together—completing l...

</details>

<details>
<summary><b>5. SunyaWM: Dissolving Platonic Forms into Co-Arising State-Action Flow</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38982) • [📄 arXiv](https://arxiv.org/abs/2612.38982) • [📥 PDF](https://arxiv.org/pdf/2612.38982)

**💻 Code:** [⭐ Code](https://github.com/Thrillcrazyer/BuddhaWM) • [⭐ Code](https://github.com/Thrillcrazyer/SunyaWM) • [⭐ Code](https://github.com/huggingface)

> Honestly this project started from a weird observation. Higher effective rank and better linear probes don't mean better control in visual world models, and sometimes it's literally the opposite! So we ditched the usual state first setup and built...

</details>

<details>
<summary><b>6. Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.36232) • [📄 arXiv](https://arxiv.org/abs/2612.36232) • [📥 PDF](https://arxiv.org/pdf/2612.36232)

**💻 Code:** [⭐ Code](https://github.com/netease-youdao/Confucius4-T3PO) • [⭐ Code](https://github.com/huggingface)

> 1/4｜Announcement 📄 The Confucius4-T3PO technical report is out! We have already open-sourced the model. Now see how we built it: a text-to-text LLM for simultaneous translation between Chinese and English, trained to advance the quality–latency Pa...

</details>

<details>
<summary><b>7. Understanding Active Perception in MLLM-Based Robot Policies</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Cho-Jui Hsieh, Tong Xie, Sohyun An

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20083) • [📄 arXiv](https://arxiv.org/abs/2612.20083) • [📥 PDF](https://arxiv.org/pdf/2612.20083)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> For general-purpose robotic agents, perception should be an active process rather than a passive input. In this work, we investigate how MLLMs can actively acquire visual information during robotic manipulation. By leveraging 3D scene reconstructi...

</details>

<details>
<summary><b>8. Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38896) • [📄 arXiv](https://arxiv.org/abs/2612.38896) • [📥 PDF](https://arxiv.org/pdf/2612.38896)

**💻 Code:** [⭐ Code](https://github.com/tim-siu/cdup) • [⭐ Code](https://github.com/huggingface)

> 🤔 Deployed LLM agents collect a lot of trajectories. How can we turn them into a data flywheel that improves the model? Even better, can we do this without recreating the environment or relying on expensive RL? 💡 Introducing CDUP. We study context...

</details>

<details>
<summary><b>9. Imagining: Text-Only Training for Streaming Omni-Modal Interaction</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38500) • [📄 arXiv](https://arxiv.org/abs/2612.38500) • [📥 PDF](https://arxiv.org/pdf/2612.38500)

**💻 Code:** [⭐ Code](https://github.com/HarlandZZC/Imagining) • [⭐ Code](https://github.com/huggingface)

> Our new method for training a streaming omni-modal interaction model using pure text!

</details>

<details>
<summary><b>10. Gated and Higher-Rank Delta Learning</b> ⭐ 8</summary>

<br/>

**👥 Authors:** Hossein Valavi, Jianyi Zhang, Shuzhen Li, Yifan Zhang, Steve Ta

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38228) • [📄 arXiv](https://arxiv.org/abs/2612.38228) • [📥 PDF](https://arxiv.org/pdf/2612.38228)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/nanogptpro/nanogptpro)

> Gated and Higher-Rank Delta Learning

</details>

<details>
<summary><b>11. WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.38306) • [📄 arXiv](https://arxiv.org/abs/2612.38306) • [📥 PDF](https://arxiv.org/pdf/2612.38306)

**💻 Code:** [⭐ Code](https://github.com/WURO-AI/WorldRUA) • [⭐ Code](https://github.com/huggingface)

> One hand holds. The other looks. With WorldRUA, an off-the-shelf LLM can operate a robot zero-shot: the robot looks where it needs to and rehearses every move in its own world model before making it. RoboTwin 2.0 (50 tasks, 500 episodes): 90.6% su...

</details>

<details>
<summary><b>12. DMap: Efficient Dense Matching and Bundle Adjustment for Accurate 3D Reconstruction</b> ⭐ 71</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.35478) • [📄 arXiv](https://arxiv.org/abs/2612.35478) • [📥 PDF](https://arxiv.org/pdf/2612.35478)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/cvg/dmap)

> Meet DMap (ICLR 2027): efficient dense matching and GPU bundle adjustment for any feedforward or looped 3D model, scaling to thousands of images. You wouldn't ask an LLM to do matrix inversion in its thinking tokens. Why burn a large patch-token t...

</details>

<details>
<summary><b>13. Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes</b> ⭐ 26</summary>

<br/>

**👥 Authors:** Gangyi Luo, chaoyihuang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.29884) • [📄 arXiv](https://arxiv.org/abs/2612.29884) • [📥 PDF](https://arxiv.org/pdf/2612.29884)

**💻 Code:** [⭐ Code](https://github.com/ChaoyiHuang/sandswap) • [⭐ Code](https://github.com/huggingface)

> Hi! Author of Sandswap here. Instead of paying a 500+ ms suspend/pause/snapshot/resume microVM tax on every agent tool call, Sandswap decouples compute from disk via stateless tinyVM((minimal guest kernel + PID 1 warden) pooling + dynamic rootfs(S...

</details>

<details>
<summary><b>14. Aligning Agent Policies with Preferences: Human-Centered Interpretable Reinforcement Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32469) • [📄 arXiv](https://arxiv.org/abs/2612.32469) • [📥 PDF](https://arxiv.org/pdf/2612.32469)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> An unaddressed challenge in interpretable reinforcement learning (RL) is to enable AI agents to integrate preference feedback into the policy generation process. Existing methods collect feedback only after training is complete, neglecting opportu...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 14 |
| 📅 Today | [`2026-12-24.json`](data/daily/2026-12-24.json) | 14 |
| 📆 This Week | [`2026-W51.json`](data/weekly/2026-W51.json) | 47 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 982 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-24 | 14 | [View JSON](data/daily/2026-12-24.json) |
| 📄 2026-12-23 | 17 | [View JSON](data/daily/2026-12-23.json) |
| 📄 2026-12-22 | 10 | [View JSON](data/daily/2026-12-22.json) |
| 📄 2026-12-21 | 6 | [View JSON](data/daily/2026-12-21.json) |
| 📄 2026-12-20 | 58 | [View JSON](data/daily/2026-12-20.json) |
| 📄 2026-12-19 | 58 | [View JSON](data/daily/2026-12-19.json) |
| 📄 2026-12-18 | 9 | [View JSON](data/daily/2026-12-18.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W51 | 47 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 982 | [View JSON](data/monthly/2026-12.json) |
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
