<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-21-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9545+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">21</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">26</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">26</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9545+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** January 02, 2027

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. MetaEnv: Learning to Build an Agent-Native World</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.39189) • [📄 arXiv](https://arxiv.org/abs/2612.39189) • [📥 PDF](https://arxiv.org/pdf/2612.39189)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Violet24K/MetaEnv)

> Happy New Year! 🎉 2027 is the year the world goes agent-native. So far, agents have had to adapt to a world built for humans. But life doesn't just adapt to its world, it builds one. With MetaEnv, AI agents learn to do the same, turning human-orie...

</details>

<details>
<summary><b>2. DreamOne: Video-Only Dreaming Enables Self-Improving Unified World-Action Models</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.51192) • [📄 arXiv](https://arxiv.org/abs/2612.51192) • [📥 PDF](https://arxiv.org/pdf/2612.51192)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jyzhang1208/DreamOne)

> DreamOne: Video-Only Dreaming Enables Self-Improving Unified World-Action Models Project page: https://projects.thelabone.org/dreamone/

</details>

<details>
<summary><b>3. ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zheyuan Yang, yilunzhao, SlowGuess

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.49973) • [📄 arXiv](https://arxiv.org/abs/2612.49973) • [📥 PDF](https://arxiv.org/pdf/2612.49973)

**💻 Code:** [⭐ Code](https://github.com/SlowGuess/Abforge) • [⭐ Code](https://github.com/huggingface)

> Author here. ABForge trains an 8B model to design ablation studies: deciding what to test, and how to test it with a comparison that changes only the target factor. The training data is built from 80,327 papers. We complete each ablation's missing...

</details>

<details>
<summary><b>4. ReconViaGen-Agent: Enhancing Open-Weight VLMs for Editable Scene Reconstruction</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.48539) • [📄 arXiv](https://arxiv.org/abs/2612.48539) • [📥 PDF](https://arxiv.org/pdf/2612.48539)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Watch the red toy behind the sofa. At 0:06, the coding agent approximates it with simple shapes. At 0:15, compare the reconstructed toy with the original photo. What if the agent didn’t have to code every object from scratch? With ReconViaGen-Agen...

</details>

<details>
<summary><b>5. webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?</b> ⭐ 20</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.44359) • [📄 arXiv](https://arxiv.org/abs/2612.44359) • [📥 PDF](https://arxiv.org/pdf/2612.44359)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NJUNLP/webProgramBench)

> Can coding agents reconstruct live applications from scratch through black-box interaction? In webProgramBench, agents explore a live application without access to its source code and rebuild the entire system, from the frontend to the backend and...

</details>

<details>
<summary><b>6. Reflex-RUA: Fast and Cost-Effective Robot Use Agents via Co-Evolved Wrappers and Mixture-of-Policies</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Haotian Hou, Chaojun Ni, Ruiqi Yan, Xuecheng Wu, Weifeng Lin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47935) • [📄 arXiv](https://arxiv.org/abs/2612.47935) • [📥 PDF](https://arxiv.org/pdf/2612.47935)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We are excited to share Reflex-RUA , a fast and cost-effective hierarchical Robot Use Agent (RUA) built around a frontier VLM (System 2) and a World-Action Model (System 1). Why Reflex-RUA? Calling a frontier VLM at every control step is slow and ...

</details>

<details>
<summary><b>7. Dropout Forcing: Unbiased Historical Regularization for Minute-Scale Video Generation</b> ⭐ 10</summary>

<br/>

**👥 Authors:** Ziheng Chen, Xiaobo Shu, Xijun Wang, Yizhen Zhang, Zanwei Zhou

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.49296) • [📄 arXiv](https://arxiv.org/abs/2612.49296) • [📥 PDF](https://arxiv.org/pdf/2612.49296)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Zanue/Dropout-Forcing)

> This is an automated message from the Librarian Bot . I found the following papers similar to this paper. The following papers were recommended by the Semantic Scholar API ARMem: Autoregressive Latent Memory for Streaming Video Generation (2026) H...

</details>

<details>
<summary><b>8. Compiling Omni-Modality via Unified Programmatic Representation</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.48314) • [📄 arXiv](https://arxiv.org/abs/2612.48314) • [📥 PDF](https://arxiv.org/pdf/2612.48314)

**💻 Code:** [⭐ Code](https://github.com/Omni-Galaxies/UniPR) • [⭐ Code](https://github.com/huggingface)

> Multimodal large language models are moving toward omni-modality, where a system comprehends and generates content across arbitrary combinations of modalities. This requires understanding and generation to work in synergy, so that content inferred...

</details>

<details>
<summary><b>9. It Takes Two: Learning from Replayed Robot Failures via Proactive and Reactive Takeovers</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Chengjing Yuan, Zeyu Lou, Shiyu Zhang, Yukang Cao, wozengyi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.51119) • [📄 arXiv](https://arxiv.org/abs/2612.51119) • [📥 PDF](https://arxiv.org/pdf/2612.51119)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce RoboITT, a post-training method that replays a failed trial at two points. A proactive takeover teaches prevention before the first visible error. A reactive takeover teaches recovery at error onset.

</details>

<details>
<summary><b>10. HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47860) • [📄 arXiv](https://arxiv.org/abs/2612.47860) • [📥 PDF](https://arxiv.org/pdf/2612.47860)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Excited to share our new work in dLLMs, HiBlock! Unlike AR language models that generate tokens one at a time, diffusion large language models can generate multiple tokens within blocks in parallel. Yet, choosing an appropriate block size remains ...

</details>

<details>
<summary><b>11. CausalMix: Benchmarking Hybrid Causal Discovery with Language Models</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.47348) • [📄 arXiv](https://arxiv.org/abs/2612.47348) • [📥 PDF](https://arxiv.org/pdf/2612.47348)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/chenyuen0103/causalmix-benchmark)

> Can LLMs combine prior knowledge with numerical evidence to outperform classical causal discovery algorithms? And when the two disagree, do LLMs follow the data? We benchmarked seven LLMs and four data-only methods across 31 causal graphs, ranging...

</details>

<details>
<summary><b>12. In Search of Lost Consistency in Dataset Distillation</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Yilin Xia, Kaijie Zhu, Weichen Zhou, Haoyang Liu, Dingcheng Duan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.43762) • [📄 arXiv](https://arxiv.org/abs/2612.43762) • [📥 PDF](https://arxiv.org/pdf/2612.43762)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Namelessness5/datadistillbed)

> Can you trust a tiny synthetic dataset to pick your hyperparameters? What about your model architecture? In our ICLR 2027 paper, we introduce DataDistillBed and train over 270,000 networks to find out. Distilled data preserve hyperparameter rankin...

</details>

<details>
<summary><b>13. ARM-FAT: Adaptive veRtex Mixup Federated Adversarial Training Against Adversarial Attacks</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Mehmet Kemal Güllü, Skyress1

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.51060) • [📄 arXiv](https://arxiv.org/abs/2612.51060) • [📥 PDF](https://arxiv.org/pdf/2612.51060)

**💻 Code:** [⭐ Code](https://github.com/Skyress1/ARM-FAT) • [⭐ Code](https://github.com/huggingface)

> We introduce ARM-FAT, a novel federated adversarial training method designed to enhance the robustness of federated learning systems against adversarial attacks. We evaluate ARM-FAT across four datasets, multiple model architectures, aggregation a...

</details>

<details>
<summary><b>14. Serbian Parliament 2013-2022: 2,150.7 Hours of Speech with the Time of Every Word and Every Letter</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Dejan Čugalj

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.49429) • [📄 arXiv](https://arxiv.org/abs/2612.49429) • [📥 PDF](https://arxiv.org/pdf/2612.49429)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 2,150.7 hours of Serbian parliamentary speech (2013-2022) in 457,865 pieces, with the start and end time of every word and every letter. The set covers 419 sitting days that are not in ParlaSpeech-RS and keeps its columns, so the two can be used t...

</details>

<details>
<summary><b>15. The Return of Classical Operators: Medical Image Segmentation in the LLM Era</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zhen Chen, Qing Xu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.50249) • [📄 arXiv](https://arxiv.org/abs/2612.50249) • [📥 PDF](https://arxiv.org/pdf/2612.50249)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone, author here 👋 Classical operators such as Otsu, Sobel, and morphology were set aside because every formula had to be designed by hand. We asked: what if an LLM does the designing? ReClassic lets an LLM search for segmentation algorith...

</details>

<details>
<summary><b>16. Tracing the Evidence: Faithful Token Attribution Through Vision-Language Reasoning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2609.37656) • [📄 arXiv](https://arxiv.org/abs/2609.37656) • [📥 PDF](https://arxiv.org/pdf/2609.37656)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Step-by-step reasoning makes vision-language models more capable, yet the generated rationale alone doesn't reveal which image regions and prompt words the model actually relied on. To bridge this gap, we introduce VTRACE, a multimodal token-attri...

</details>

<details>
<summary><b>17. MatDuet: Agentic Procedural Material Extraction from Generative Video Models</b> ⭐ 88</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.49288) • [📄 arXiv](https://arxiv.org/abs/2612.49288) • [📥 PDF](https://arxiv.org/pdf/2612.49288)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/iamNCJ/MatDuet) • [⭐ Code](https://github.com/iamNCJ/diff-bpy)

> 🎻 MatDuet (ICLR 2027): one photo or one sentence in → an editable procedural Blender material out! 🎨✨ 🎥 A video model acts as a virtual gonioreflectometer , showing the surface under moving lights and cameras 🧠 A coding agent writes the shader gra...

</details>

<details>
<summary><b>18. Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in LLMs</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.48018) • [📄 arXiv](https://arxiv.org/abs/2612.48018) • [📥 PDF](https://arxiv.org/pdf/2612.48018)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> RII

</details>

<details>
<summary><b>19. PAVE: Paired Asymmetric Views for Efficient and Unified Medical Image Representation Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.49350) • [📄 arXiv](https://arxiv.org/abs/2612.49350) • [📥 PDF](https://arxiv.org/pdf/2612.49350)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Yiming-M/PAVE)

> Hi everyone! Happy new year! 👋 First author here. Can a single vision encoder outperform four modality-specific encoders across CT, MRI, ultrasound, and chest X-ray? We introduce PAVE, an efficient approach to continued self-supervised learning fo...

</details>

<details>
<summary><b>20. Successful, but Lucky: Policy-Free Physical Health Checks and Repair for Robot Demonstrations</b> ⭐ 0</summary>

<br/>

**👥 Authors:** goldlen

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.36489) • [📄 arXiv](https://arxiv.org/abs/2612.36489) • [📥 PDF](https://arxiv.org/pdf/2612.36489)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Was your robot demonstration truly successful, or just lucky? A robot may successfully complete a manipulation task, yet fail when the object becomes slightly heavier or the contact surface becomes more slippery. I introduce a policy-free physical...

</details>

<details>
<summary><b>21. ACGaussian: Atlas-Compressed Object Semantics for 3D Gaussian Splatting</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Yun Zhang, Qiudan Zhang, Lingzhuo Liu, Xu Wang, CCSunrain

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.41929) • [📄 arXiv](https://arxiv.org/abs/2612.41929?utm_source=chatgpt.com) • [📥 PDF](https://arxiv.org/pdf/2612.41929)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/CCSunrain/ACGaussian)

> We are excited to share ACGaussian, accepted at AAAI 2027! ACGaussian is a post-hoc codec for semantic 3D Gaussian Splatting that exploits 3D regional sharing to compress high-dimensional semantic features without modifying the original Gaussian g...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 21 |
| 📅 Today | [`2027-01-02.json`](data/daily/2027-01-02.json) | 21 |
| 📆 This Week | [`2027-W00.json`](data/weekly/2027-W00.json) | 26 |
| 🗓️ This Month | [`2027-01.json`](data/monthly/2027-01.json) | 26 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2027-01-02 | 21 | [View JSON](data/daily/2027-01-02.json) |
| 📄 2027-01-01 | 5 | [View JSON](data/daily/2027-01-01.json) |
| 📄 2026-12-31 | 14 | [View JSON](data/daily/2026-12-31.json) |
| 📄 2026-12-30 | 18 | [View JSON](data/daily/2026-12-30.json) |
| 📄 2026-12-29 | 6 | [View JSON](data/daily/2026-12-29.json) |
| 📄 2026-12-28 | 7 | [View JSON](data/daily/2026-12-28.json) |
| 📄 2026-12-27 | 42 | [View JSON](data/daily/2026-12-27.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2027-W00 | 26 | [View JSON](data/weekly/2027-W00.json) |
| 📅 2026-W52 | 45 | [View JSON](data/weekly/2026-W52.json) |
| 📅 2026-W51 | 146 | [View JSON](data/weekly/2026-W51.json) |
| 📅 2026-W50 | 247 | [View JSON](data/weekly/2026-W50.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2027-01 | 26 | [View JSON](data/monthly/2027-01.json) |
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
