<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-18-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9505+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">18</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">31</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">1112</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9505+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 30, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. YiMu: Direct Your Avatar in Real Time with Versatile Control</b> ⭐ 22</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.45409) • [📄 arXiv](https://arxiv.org/abs/2612.45409) • [📥 PDF](https://arxiv.org/pdf/2612.45409)

**💻 Code:** [⭐ Code](https://github.com/YiMu-VidGen/YiMu) • [⭐ Code](https://github.com/huggingface)

> We built YiMu v1. One model. 🎬 Audio + video 🎙 Voice ref 🖼 Image ref 🙌 Full & upper-body motion 🏀 Object handling 💬 Live chat & edits ✨ VFX 🎨 Many styles 🐾 Nonhuman avatars

</details>

<details>
<summary><b>2. Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zehong Wang, Xiao-ming Wu, Xiaoguang Guo, Jiatan Huang, Ziming Li

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.43788) • [📄 arXiv](https://arxiv.org/abs/2612.43788) • [📥 PDF](https://arxiv.org/pdf/2612.43788)

**💻 Code:** [⭐ Code](https://github.com/zmli6/ruler-si) • [⭐ Code](https://github.com/huggingface)

> Validation is a critical but often overlooked component of agent self-improvement. Existing optimizers typically rely on fixed evaluation budgets or predefined acceptance criteria, which can lead to unnecessary computation, rejection of beneficial...

</details>

<details>
<summary><b>3. When Agents Can Rewrite Model Weights</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Tiancheng Zhao, Mingshuai Chen, Yue Xu, Yutao Sun

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.44245) • [📄 arXiv](https://arxiv.org/abs/2612.44245) • [📥 PDF](https://arxiv.org/pdf/2612.44245)

**💻 Code:** [⭐ Code](https://github.com/Xxxxxsun/weight-space-programming) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! Sharing our new paper: When Agents Can Rewrite Model Weights. Can coding agents improve an LLM by directly editing its weights without gradients (weight-space programming)? After finding that retrying truncated outputs already brings ...

</details>

<details>
<summary><b>4. HandCrafter: Monocular 3D Hand Motion Reconstruction with Multi-View Video Diffusion Priors</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Wei Min, Lingwei Dang, Ziming Quan, Chenghong Li, Zimu Zhang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.45443) • [📄 arXiv](https://arxiv.org/abs/2612.45443) • [📥 PDF](https://arxiv.org/pdf/2612.45443)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🔗Website: https://handcrafter-project.github.io/ 📄Paper: https://arxiv.org/abs/2612.45443 Code is coming soon~

</details>

<details>
<summary><b>5. One Trajectory, Many Worlds: Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Jiahang Tu, Haoqin Hong, Huafeng Shi, Xinyu Wang, Yuzhuo Chen

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.43752) • [📄 arXiv](https://arxiv.org/abs/2612.43752) • [📥 PDF](https://arxiv.org/pdf/2612.43752)

**💻 Code:** [⭐ Code](https://github.com/Suchenl/ManyWorlds) • [⭐ Code](https://github.com/huggingface)

> ManyWorlds turns each recorded robot demonstration into many visually varied worlds by generative re-rendering while keeping the original actions as labels. To ensure the edited videos remain usable for policy learning, we verify that the edit too...

</details>

<details>
<summary><b>6. Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.37570) • [📄 arXiv](https://arxiv.org/abs/2612.37570) • [📥 PDF](https://arxiv.org/pdf/2612.37570)

**💻 Code:** [⭐ Code](https://github.com/microsoft/FocalRL) • [⭐ Code](https://github.com/huggingface)

> FocalRL improves credit assignment for long-horizon agents by localizing consequential errors and training on short, rubric-scored local rollouts. FocalRL-9B achieves 57.9% accuracy on BrowseComp, setting a new state-of-the-art among sub-10B models.

</details>

<details>
<summary><b>7. LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.46746) • [📄 arXiv](https://arxiv.org/abs/2612.46746) • [📥 PDF](https://arxiv.org/pdf/2612.46746)

**💻 Code:** [⭐ Code](https://github.com/ACEEE-1222/LossSlice) • [⭐ Code](https://github.com/huggingface)

> ⚡ Speeding up DeepSeek-V4.1-Flash post-training by >50% with a simple, architecture-aware training change! Hi everyone! We are excited to share our new work, LossSlice — a post-training system optimization rooted in Shared-KV Transformer architect...

</details>

<details>
<summary><b>8. CodeWorld-Bench: Evaluating Code-to-Video Pipelines from Scene Construction to Video Synthesis</b> ⭐ 11</summary>

<br/>

**👥 Authors:** Dong Liang, Rongjin Guo, Jiale Yuan, Yuhao Liu, Yunqiao Yang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.45348) • [📄 arXiv](https://arxiv.org/abs/2612.45348) • [📥 PDF](https://arxiv.org/pdf/2612.45348)

**💻 Code:** [⭐ Code](https://github.com/YiMu-VidGen/CodeWorld-Bench) • [⭐ Code](https://github.com/huggingface)

> Freeze the athlete in midair for three seconds while the camera circles. None of six video models held the pose with just the prompt and first frame. Five did with our 3D reference animation. We built CodeWorld-Bench to check what the code did, wh...

</details>

<details>
<summary><b>9. TFM-Rank: Efficient In-Context Learning to Rank with Tabular Foundation Models</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.46070) • [📄 arXiv](https://arxiv.org/abs/2612.46070) • [📥 PDF](https://arxiv.org/pdf/2612.46070)

**💻 Code:** [⭐ Code](https://github.com/Stephen-SMJ/TFM-Rank) • [⭐ Code](https://github.com/huggingface)

> Tabular foundation models (TFMs) enable in-context learning to rank, but their limited context windows make per-query retrieval slow and a single global context less accurate. We introduce TFM-Rank, which combines adaptive query clustering, Anchor...

</details>

<details>
<summary><b>10. Probe, Predict, Plan: Hardware-Aware Test-Time Scaling on Personal Devices</b> ⭐ 0</summary>

<br/>

**👥 Authors:** SnehaDeshmukh

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40754) • [📄 arXiv](https://arxiv.org/abs/2612.40754) • [📥 PDF](https://arxiv.org/pdf/2612.40754)

**💻 Code:** [⭐ Code](https://github.com/SnehaDeshmukh28/probe-predict-plan) • [⭐ Code](https://github.com/huggingface)

> Hi, I'm the author. If you run reasoning models on your own laptop, should you use a bigger model, longer thinking, or several samples with voting? Parallel samples are cheap: on an M5 Pro, 8 samples cost only 2.7–6.1× one sample, not 8×. Voting i...

</details>

<details>
<summary><b>11. ChangeJEPA: Learning and Planning in the Space of Changes</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.32781) • [📄 arXiv](https://arxiv.org/abs/2612.32781) • [📥 PDF](https://arxiv.org/pdf/2612.32781)

**💻 Code:** [⭐ Code](https://github.com/1e12Leon/ChangeJEPA) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 We’re excited to share ChangeJEPA! What should a world model predict for planning? We explore a simple idea of learning and planning in the same space of geometric changes. By predicting just 2–6 task-relevant values per horizon, Ch...

</details>

<details>
<summary><b>12. SWE-Xplorer: Scaling Coding Agents through Iterative Tree Search</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Md Rizwan Parvez, Mohammed Eunus Ali, Mahir Labib Dihan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.44936) • [📄 arXiv](https://arxiv.org/abs/2612.44936) • [📥 PDF](https://arxiv.org/pdf/2612.44936)

**💻 Code:** [⭐ Code](https://github.com/kagnlp/SWE-Xplorer) • [⭐ Code](https://github.com/huggingface)

> We are excited to share our recent work titled "SWE-Xplorer: Scaling Coding Agents through Iterative Tree Search". 📃 Paper: https://arxiv.org/abs/2612.44936 💻 Code: https://github.com/kagnlp/SWE-Xplorer 🏠 Homepage: https://mahirlabibdihan.github.i...

</details>

<details>
<summary><b>13. Human-Centered Reinforcement Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.43363) • [📄 arXiv](https://arxiv.org/abs/2612.43363) • [📥 PDF](https://arxiv.org/pdf/2612.43363)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Artificially intelligent (AI) agents are increasingly entrusted with making decisions in medium- to high- stakes domains such as healthcare, education, transportation, and cybersecurity. In these applications, agents make sequences of decisions th...

</details>

<details>
<summary><b>14. GRAM: Geometric Relational Action Model for Robotic Manipulation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.40603) • [📄 arXiv](https://arxiv.org/abs/2612.40603) • [📥 PDF](https://arxiv.org/pdf/2612.40603)

**💻 Code:** [⭐ Code](https://github.com/zhongyingji/gram) • [⭐ Code](https://github.com/huggingface)

> GRAM models geometric relations between interacting entities to mitigate shortcut learning and improve spatial generalization, evaluated on RoboCasa-Geom and a real IRON humanoid.

</details>

<details>
<summary><b>15. MemGist: Towards Autonomous Hybrid Memory for Large Language Models</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Sunhao Dai, Wenjie Wang, Xiang Yu, Wuqiang Zheng, Kaining Liu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.45943) • [📄 arXiv](https://arxiv.org/abs/2612.45943) • [📥 PDF](https://arxiv.org/pdf/2612.45943)

**💻 Code:** [⭐ Code](https://github.com/KainingLiu/MemGist) • [⭐ Code](https://github.com/huggingface)

> What if representing, managing, and using memory wasn't an external pipeline — but a native, trainable capability of the LLM itself?🧠 MemGist introduces a new paradigm for memory foundation models built on autonomous dynamic sparse storage, unifyi...

</details>

<details>
<summary><b>16. PodeRUA: Pointing and Coding Turn Small VLMs into Robot-Use Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.45377) • [📄 arXiv](https://arxiv.org/abs/2612.45377) • [📥 PDF](https://arxiv.org/pdf/2612.45377)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> PodeRUA enables small vision-language models (VLMs) to act as robotic manipulation agents via visual pointing and code generation.

</details>

<details>
<summary><b>17. Robota-PD: Compressing Reasoning and Accelerating Training in Robot-Use Agents via Privileged Distillation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.46308) • [📄 arXiv](https://arxiv.org/abs/2612.46308) • [📥 PDF](https://arxiv.org/pdf/2612.46308)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Introducing Robota-PD: robot-use agents that think less and train faster. LIBERO success at low effort: 13.3% → 46.3%, with 2.5x fewer thinking tokens. Training from the base model: on par with PEAR, with over 2.7x less compute. https://robota-ai....

</details>

<details>
<summary><b>18. From Lexical Baselines to Agentic Retrieval-Augmented Generation: Structured Skill and Responsibility-Level Extraction with the SFIA Framework</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Lasith Gunawardena, U. S. Samarasinghe, Programmer-RD-AI

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2609.35806) • [📄 arXiv](https://arxiv.org/abs/2609.35806) • [📥 PDF](https://arxiv.org/pdf/2609.35806)

**💻 Code:** [⭐ Code](https://github.com/prdai/sfia-structured-skill-extraction) • [⭐ Code](https://github.com/huggingface)

> Most skill extraction tools return flat labels. "Cloud architecture" does not say whether someone follows instructions, works independently or sets strategy. This paper extracts both the skill and its responsibility level, using SFIA 9: 147 skills...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 18 |
| 📅 Today | [`2026-12-30.json`](data/daily/2026-12-30.json) | 18 |
| 📆 This Week | [`2026-W52.json`](data/weekly/2026-W52.json) | 31 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 1112 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-30 | 18 | [View JSON](data/daily/2026-12-30.json) |
| 📄 2026-12-29 | 6 | [View JSON](data/daily/2026-12-29.json) |
| 📄 2026-12-28 | 7 | [View JSON](data/daily/2026-12-28.json) |
| 📄 2026-12-27 | 42 | [View JSON](data/daily/2026-12-27.json) |
| 📄 2026-12-26 | 42 | [View JSON](data/daily/2026-12-26.json) |
| 📄 2026-12-25 | 15 | [View JSON](data/daily/2026-12-25.json) |
| 📄 2026-12-24 | 14 | [View JSON](data/daily/2026-12-24.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W52 | 31 | [View JSON](data/weekly/2026-W52.json) |
| 📅 2026-W51 | 146 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 1112 | [View JSON](data/monthly/2026-12.json) |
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
