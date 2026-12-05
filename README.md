

<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-78-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8699+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">78</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">335</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">306</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8699+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 05, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. Time to Ground: Can GUI Grounding Match Human Efficiency?</b> ⭐ 36</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41659) • [📄 arXiv](https://arxiv.org/abs/2611.41659) • [📥 PDF](https://arxiv.org/pdf/2611.41659)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DANG-ai/ScreenSpot-Efficiency-Code)

> Time to Ground: Can GUI Grounding Match Human Efficiency? GUI agents locate targets on screen again and again, so every grounding step adds to task time. Existing grounding benchmarks mostly report accuracy. We ask whether agents can ground as fas...

</details>

<details>
<summary><b>2. PuzzleMixEscape: Let Multimodal Large Language Models Explore, Think, and Act</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Haojian Huang, Haodong Wang, r1234chen

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00725) • [📄 arXiv](https://arxiv.org/abs/2612.00725) • [📥 PDF](https://arxiv.org/pdf/2612.00725)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/r1234chen/PuzzleMixEscape)

> PuzzleMixEscape is a 3D escape-room benchmark designed for multimodal large models, featuring 94 interactive levels. Models must explore rooms from a first-person perspective, utilizing discovered clues and items to solve puzzles and ultimately es...

</details>

<details>
<summary><b>3. Recurloop Transformer: Superposition Across Depth and Tokens</b> ⭐ 61</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03907) • [📄 arXiv](https://arxiv.org/abs/2612.03907) • [📥 PDF](https://arxiv.org/pdf/2612.03907)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/zgcagi/Recurloop)

> Hi everyone! We are the authors of Recurloop Transformer ( arXiv:2612.03907 ) from Zhongguancun Academy, ZGCI, USTC, PKU, UCAS, and NJU. How far can we push parameter efficiency at fixed parameter count? Recurloop unifies vertical depth loops (Loo...

</details>

<details>
<summary><b>4. Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky</b> ⭐ 40</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05086) • [📄 arXiv](https://arxiv.org/abs/2612.05086) • [📥 PDF](https://arxiv.org/pdf/2612.05086)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/naver-ai/seoul-world-model-2)

> “What if this district floods? Show me the areas likely to be affected.” Answering that question requires understanding the place, reasoning about the event, and choosing a viewpoint that reveals its consequences. Introducing Seoul World Model 2 (...

</details>

<details>
<summary><b>5. Agentic Geometric Perception</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06322) • [📄 arXiv](https://arxiv.org/abs/2612.06322) • [📥 PDF](https://arxiv.org/pdf/2612.06322)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Existing geometric perception methods rely on a fixed inference procedure designed in advance, limiting their ability to handle challenging or unexpected inputs. Instead, we let an agent search over the inference procedure itself . Given a single ...

</details>

<details>
<summary><b>6. AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05524) • [📄 arXiv](https://arxiv.org/abs/2612.05524) • [📥 PDF](https://arxiv.org/pdf/2612.05524)

**💻 Code:** [⭐ Code](https://github.com/NVlabs/AnyFlow) • [⭐ Code](https://github.com/huggingface)

> Codes and models are released at https://github.com/NVlabs/AnyFlow .

</details>

<details>
<summary><b>7. USDCraft v2: Self-Improving Physics-Typed Programmatic Modeling of Everyday Objects for Simulation</b> ⭐ 106</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03411) • [📄 arXiv](https://arxiv.org/abs/2612.03411) • [📥 PDF](https://arxiv.org/pdf/2612.03411)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NVlabs/USDCraft)

> 🧸 USDCraft v2 turns a photo or a text prompt into a simulation-ready everyday object, from towels, plush toys and squeeze bottles to headphones, cables and bags that combine rigid, rod, shell and volume parts in one asset. All kinds of everyday ob...

</details>

<details>
<summary><b>8. From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05163) • [📄 arXiv](https://arxiv.org/abs/2612.05163) • [📥 PDF](https://arxiv.org/pdf/2612.05163)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> This paper introduces EviPilot, an embodied agent system trained to gather and reason over visual evidence through a unified code-based harness. By combining supervised fine-tuning with agentic reinforcement learning on visual question-answering t...

</details>

<details>
<summary><b>9. Grounded Policy Learning for Computer Use Agents</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04357) • [📄 arXiv](https://arxiv.org/abs/2612.04357) • [📥 PDF](https://arxiv.org/pdf/2612.04357)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/yanghyeonseo/GPL)

> No abstract available.

</details>

<details>
<summary><b>10. Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06137) • [📄 arXiv](https://arxiv.org/abs/2612.06137) • [📥 PDF](https://arxiv.org/pdf/2612.06137)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> This paper lists Anhui SparkShield Intelligent Technology as one of its institutional affiliations (Affiliation 2). Several co-authors, including Tian Gao, are affiliated with the organization. SparkShieldLab is the corresponding Hugging Face orga...

</details>

<details>
<summary><b>11. WBench-Long: Benchmarking Interactive World Models from Minute to Hour</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05396) • [📄 arXiv](https://arxiv.org/abs/2612.05396) • [📥 PDF](https://arxiv.org/pdf/2612.05396)

**💻 Code:** [⭐ Code](https://github.com/meituan-longcat/WBench-Long) • [⭐ Code](https://github.com/huggingface)

> WBench-Long benchmarks interactive world models on continuous first-person navigation from 1 minute to 1 hour. 840 sessions over 120 scenes, across 7 duration tiers (1, 3, 5, 10, 20, 40, 60 min) Planned revisits built from inverse action sequences...

</details>

<details>
<summary><b>12. Divide and Accelerate: Exploiting Source-Target Asymmetry for Efficient Video Editing</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06310) • [📄 arXiv](https://arxiv.org/abs/2612.06310) • [📥 PDF](https://arxiv.org/pdf/2612.06310)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Video editing is prohibitively expensive: it inherits the heavy computational structure of video generation while adding extra cost to process the source video. Yet much of the desired content is already present in the source and need not be gener...

</details>

<details>
<summary><b>13. Rethinking Active Perception with Passive VLMs</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03306) • [📄 arXiv](https://arxiv.org/abs/2612.03306) • [📥 PDF](https://arxiv.org/pdf/2612.03306)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Leesangoh/rethinking-active-perception-code)

> Pretrained VLMs already know how to explore. They just need to be asked the right way. Deciding where to look is often handed to a separate exploration strategy, and the VLM only answers. We let the VLM make that decision itself. Before each move,...

</details>

<details>
<summary><b>14. DR Tulu 2: Scaling Simulated Environments for Deep Research Agents</b> ⭐ 78</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02821) • [📄 arXiv](https://arxiv.org/abs/2612.02821v1) • [📥 PDF](https://arxiv.org/pdf/2612.02821)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/allenai/dr-tulu2)

> We’re releasing DR Tulu 2, a fully open 4B deep research agent trained entirely in simulation with long-horizon RL, without live web access or teacher distillation! We introduce DR-Anything, a framework that automatically turns document collection...

</details>

<details>
<summary><b>15. Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own?</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05675) • [📄 arXiv](https://arxiv.org/abs/2612.05675) • [📥 PDF](https://arxiv.org/pdf/2612.05675)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/google-research/dream-folding-bench)

> The blog: https://zhengkid.github.io/dream-folding-bench/ https://zhengkid.github.io/dream-folding-bench-rna/

</details>

<details>
<summary><b>16. AirViewCars: Aerial Views for Active Fine-Grained Vehicle Recognition</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Xue Jiang, Jue Chen, Haojia Wei, Lan Luo, conquer997

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05439) • [📄 arXiv](https://arxiv.org/abs/2612.05439) • [📥 PDF](https://arxiv.org/pdf/2612.05439)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🚀 Elon Musk wants to make cars fly. But is AI ready to recognize cars from the sky? Introducing AirViewCars, a real-world multi-view aerial benchmark for fine-grained vehicle recognition and active perception. 🚗 68 brands, 315 car models, 1,998 re...

</details>

<details>
<summary><b>17. ABot-World-0.5: Reliable Physical Intelligence via Scaling</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05986) • [📄 arXiv](https://arxiv.org/abs/2612.05986) • [📥 PDF](https://arxiv.org/pdf/2612.05986)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/amap-cvlab/ABot-World)

> Interactive world models shouldn't stop at visual realism—the real bar is Reliable Physical Intelligence , where every action carries an unbroken Chain of Causation into the next state. We are releasing the technical report for ABot-World-0.5 , pa...

</details>

<details>
<summary><b>18. TTT-Drive: Test-Time Scene Memory for Feed-Forward Dynamic Urban Reconstruction</b> ⭐ 10</summary>

<br/>

**👥 Authors:** Jia-Wang Bian, Huanyi Zheng, donydchen, lhmd, dc-walker

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04347) • [📄 arXiv](https://arxiv.org/abs/2612.04347) • [📥 PDF](https://arxiv.org/pdf/2612.04347)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/aim-uofa/TTT-Drive)

> We present TTT-Drive , a feed-forward framework for long-horizon dynamic urban scene reconstruction using Test-Time Training (TTT) scene memory. Key highlights: Local-to-Global TTT Scene Memory : Consolidates synchronized multi-camera views locall...

</details>

<details>
<summary><b>19. SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05210) • [📄 arXiv](https://arxiv.org/abs/2612.05210) • [📥 PDF](https://arxiv.org/pdf/2612.05210)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> TL;DR: By pairing a cache-aware draft student with a single batched teacher step ( Draft-and-Correct Decoding ), SpecWAM cuts 10-step WAM inference down to 1 teacher call ( 23.7× faster ) while costing <1 GPU-hour and 3.3M parameters to train— ove...

</details>

<details>
<summary><b>20. Compatible Multimodal Continual Learning Across Model Upgrades</b> ⭐ 15</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05233) • [📄 arXiv](https://arxiv.org/abs/2612.05233) • [📥 PDF](https://arxiv.org/pdf/2612.05233)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/marco-garosi/CoBe)

> Your continual learner shouldn't be stuck on last year's base model. 🔄 MLLMs get better every few months, but CL systems are usually tied to the backbone they started with. Swapping in a newer model normally means losing everything the old one lea...

</details>

<details>
<summary><b>21. CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning</b> ⭐ 56</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40817) • [📄 arXiv](https://arxiv.org/abs/2611.40817) • [📥 PDF](https://arxiv.org/pdf/2611.40817)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Skywalker-yqz/CodingDINO)

> Can we reverse-engineer the pretraining recipes behind GPT-6 Astra and Fable? What gives these frontier models their emerging capabilities in robotics? 🥳 CodingDINO is our first step toward answering those questions. CodingDINO: Learning to Repres...

</details>

<details>
<summary><b>22. PixelProof: Visual Question Generation through Forward-Inverse Agreement</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Anh Totti Nguyen, JP Lewis, Mohammad Reza Taesiri, loganbolton, brandoncollins

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04657) • [📄 arXiv](https://arxiv.org/abs/2612.04657) • [📥 PDF](https://arxiv.org/pdf/2612.04657)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ProjectPixelProof/PixelProof)

> This is an automated message from the Librarian Bot . I found the following papers similar to this paper. The following papers were recommended by the Semantic Scholar API On-Policy Self-Training: Data-Free Self-Improvement in Large Language Model...

</details>

<details>
<summary><b>23. Programmatic Multimodal Memory: Learning to Read Long Videos with Code</b> ⭐ 17</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41408) • [📄 arXiv](https://arxiv.org/abs/2611.41408) • [📥 PDF](https://arxiv.org/pdf/2611.41408)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Shadow-Weave/PMM)

> PMM keeps a timestamped caption memory of a long video, from 10 s up to 1 h, and a trained 9B model reads it by writing Python, looking at raw frames only when the captions are not enough. After SFT and RL, PMM-9B gains 12.1 points over its zero-s...

</details>

<details>
<summary><b>24. RadGB: Joint Radar-RGB Driving Video Generation, Rain or Shine</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Or Litany, Tomer Borreda, Tzofi Klinghoffer, meravkeidar

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05501) • [📄 arXiv](https://arxiv.org/abs/2612.05501) • [📥 PDF](https://arxiv.org/pdf/2612.05501)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/RadGB/RadGB)

> RadGB is the first generative model of joint camera and radar driving videos. Describe a scene with 3D boxes over time, an ego path, a caption, and optionally camera frames, and RadGB generates both sensors. The radar stays tied to the scene at ni...

</details>

<details>
<summary><b>25. Small Vision-Language Models Are Fast Self-Checking Pointing Decision Models</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38866) • [📄 arXiv](https://arxiv.org/abs/2611.38866) • [📥 PDF](https://arxiv.org/pdf/2611.38866)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/naver-ai/ReadPoint)

> VLMs point at things by writing a coordinate, one digit at a time. This is slow, and the answer comes with no sense of how sure the model is. This work reads the digits instead of waiting for them. The core idea is that each digit is a choice amon...

</details>

<details>
<summary><b>26. Native Autoregressive Few-step Video Diffusion Model</b> ⭐ 21</summary>

<br/>

**👥 Authors:** Yaowei Li, Jun-hao Zhuang, CH3COOK, Wayne-King, Haoyuwu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04334) • [📄 arXiv](https://arxiv.org/abs/2612.04334) • [📥 PDF](https://arxiv.org/pdf/2612.04334)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/CIntellifusion/Native-AR-Video)

> 𝐖𝐡𝐚𝐭 𝐢𝐟 causal video models never needed bidirectional video pretraining? Meet 𝐍𝐀𝐑, the first complete native AR video pipeline from pretraining to few-step distillation.

</details>

<details>
<summary><b>27. LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06318) • [📄 arXiv](https://arxiv.org/abs/2612.06318) • [📥 PDF](https://arxiv.org/pdf/2612.06318)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/samynhn/LiteCa)

> Feature caching accelerates Diffusion Transformers (DiTs) by reusing intermediate features across timesteps. Recently, forecasting-based methods have shown that module features evolve predictably across timesteps, enabling temporal extrapolation f...

</details>

<details>
<summary><b>28. Probabilistic Transformers for Generative Models</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05810) • [📄 arXiv](https://arxiv.org/abs/2612.05810) • [📥 PDF](https://arxiv.org/pdf/2612.05810)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Hleephilip/ProbFormer_public)

> We’re changing the Transformer paradigm. Transformers never let you know whether the output is certain. Ours can. Enter Probabilistic Transformers ( ProbFormer ). No training required. Your Transformer can now track token-level uncertainty and use...

</details>

<details>
<summary><b>29. TensorLean: Formal Verification of Production GPU Kernels</b> ⭐ 229</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05654) • [📄 arXiv](https://arxiv.org/abs/2612.05654) • [📥 PDF](https://arxiv.org/pdf/2612.05654)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/TensorLean/TensorLean)

> GPU kernels are the computational core of modern AI, yet a single correctness bug can silently corrupt frontier models and ML frameworks, putting training and inference at risk. Formal verification promises correctness across all inputs, launch co...

</details>

<details>
<summary><b>30. ZoomLynx: Learning to Zoom In on What Matters</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40816) • [📄 arXiv](https://arxiv.org/abs/2611.40816) • [📥 PDF](https://arxiv.org/pdf/2611.40816)

**💻 Code:** [⭐ Code](https://github.com/Skywalker-yqz/ZoomLynx) • [⭐ Code](https://github.com/huggingface)

> 🦦 How does a vision-language model know when it needs a closer look? In ZoomLynx: Learning to Zoom In on What Matters , we train VLMs to make that decision for themselves. When a detail is too small or ambiguous to resolve from the full image, Zoo...

</details>

<details>
<summary><b>31. What and Where: Side-Decoupled Language-Image Pre-Training</b> ⭐ 28</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02243) • [📄 arXiv](https://arxiv.org/abs/2612.02243) • [📥 PDF](https://arxiv.org/pdf/2612.02243)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/hku-sail/SdLIP)

> SdLIP, a vision encoder that decouples visual representation into composer tokens for semantic inforamtion ("what") and patch tokens for spatial inforamtion ("where") — two token pathways, one visual representation. With the same controlled traini...

</details>

<details>
<summary><b>32. Variable-size Discovery and Representation of Atomic Propositions</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04123) • [📄 arXiv](https://arxiv.org/abs/2612.04123) • [📥 PDF](https://arxiv.org/pdf/2612.04123)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SapienzaNLP/APE)

> APE is a 40M parameters model that turns a sentence into a variable-size set of embeddings , each corresponding to one identified atomic proposition . It does so in a single forward pass using a small decoder with learned query vectors attending o...

</details>

<details>
<summary><b>33. TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Akshay Nambi, Justin Chih-Yao Chen, Runchu Tian, Joykirat Singh, Zaid Khan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04874) • [📄 arXiv](https://arxiv.org/abs/2612.04874) • [📥 PDF](https://arxiv.org/pdf/2612.04874)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/joykirat18/Tmin)

> An open RL recipe for terminal-agent post-training that can improve Qwen3.5-4B and Qwen3.6-27B on academic compute that allows us to study reward hacking during terminal agent RL.

</details>

<details>
<summary><b>34. Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents</b> ⭐ 60</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34778) • [📄 arXiv](https://arxiv.org/abs/2611.34778) • [📥 PDF](https://arxiv.org/pdf/2611.34778)

**💻 Code:** [⭐ Code](https://github.com/google-research/x-as-policies) • [⭐ Code](https://github.com/huggingface)

> Hi everyone — first author here! Just as coding and computer-use agents discovered that harness engineering matters as much as the base model, robot-use agents face an even harder interface problem: bridging high-level VLM reasoning with fast, con...

</details>

<details>
<summary><b>35. Diffusion-Based View Synthesis Revisited</b> ⭐ 58</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06207) • [📄 arXiv](https://arxiv.org/abs/2612.06207alphaXiv) • [📥 PDF](https://arxiv.org/pdf/2612.06207)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/phai-lab/ViewNext)

> 🎬✨ ViewNeXt is now open-source! Using diffusion models for NVS task has been a popular topic in the CV community for a long time, yet few works quantitatively analyze what we are actually leveraging from pretrained models. We hope ViewNeXt offers ...

</details>

<details>
<summary><b>36. Rethinking Text Simplification Evaluation as Preference Learning</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Giulia Venturi, Felice Dell'Orletta, mpapucci

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06254) • [📄 arXiv](https://arxiv.org/abs/2612.06254) • [📥 PDF](https://arxiv.org/pdf/2612.06254)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/michelepapucci/simple-score)

> Accepted at Findings of EACL 2027

</details>

<details>
<summary><b>37. SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning</b> ⭐ 581</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06090) • [📄 arXiv](https://arxiv.org/abs/2612.06090) • [📥 PDF](https://arxiv.org/pdf/2612.06090)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Sage-PhysicalAI/SageVLA-A-series)

> SageVLA-A2 is an embodied foundation model centered on unified any-to-any autoregressive reasoning. Within one vision-language backbone, SageVLA-A2 models long visual history, structured text reasoning (Memory, Scene, and Subtask), future images, ...

</details>

<details>
<summary><b>38. Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games</b> ⭐ 603</summary>

<br/>

**👥 Authors:** Yuze Ma, Longtao Zheng, Bairen Yi, Zhiyuan Hu, Weihao Tan

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02332) • [📄 arXiv](https://arxiv.org/abs/2612.02332) • [📥 PDF](https://arxiv.org/pdf/2612.02332)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LumineResearch/Lumine2)

> Lumine 2 is an open-source generalist game agent that watches the screen, plays with a keyboard and mouse, and thinks adaptively when needed just like a human. It completes full-length modern AAA games in real time and plays games it never saw dur...

</details>

<details>
<summary><b>39. Dynamics-Claw: Harnessing Streaming Video in the Physical 4D World</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Liang Fan, Li Luo, Gaohui Liang, Peiwei Lin, RyanYC

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41695) • [📄 arXiv](https://arxiv.org/abs/2611.41695) • [📥 PDF](https://arxiv.org/pdf/2611.41695)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/RunyuChen/Dynamics-Claw)

> Where is the cable now if it stayed inside a pouch that moved from the desk to the shelf? Dynamics-Claw follows changes like this in streaming first-person video, even when the object leaves the camera's view. A 4D state graph connects persistent ...

</details>

<details>
<summary><b>40. Sol^{3}: Accelerating Video Diffusion for Free via Hierarchical Sparse Attention Routing</b> ⭐ 28</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.32562) • [📄 arXiv](https://arxiv.org/abs/2611.32562) • [📥 PDF](https://arxiv.org/pdf/2611.32562)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/FofGofx/sol3)

> Sol³ is a training-free sparse attention method for video diffusion models. It uses block relevance and variation in keys and values to decide where a block-level approximation is sufficient. For blocks that need a closer look, Sol³ selects indivi...

</details>

<details>
<summary><b>41. Towards Training Your Language Flow Model from Scratch</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06003) • [📄 arXiv](https://arxiv.org/abs/2612.06003) • [📥 PDF](https://arxiv.org/pdf/2612.06003)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Glad to see BFL going into novel directions and not being stagnant :)

</details>

<details>
<summary><b>42. Self-Reinforcing Creativity in Diffusion Generative Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06302) • [📄 arXiv](https://arxiv.org/abs/2612.06302) • [📥 PDF](https://arxiv.org/pdf/2612.06302)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Creativity is commonly understood as the production of content that is both novel and meaningful. While existing diffusion models can synthesize images that appear to generalize beyond the training data, their creative capacity remains limited. In...

</details>

<details>
<summary><b>43. Training Expressive Video Diffusion World Models from Scratch in Under 50 GPU Hours</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06312) • [📄 arXiv](https://arxiv.org/abs/2612.06312) • [📥 PDF](https://arxiv.org/pdf/2612.06312)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/PLAN-Lab/WDDQ)

> TL;DR: We train an expressive, action-controllable world model from scratch in under 50 GPU hours on a single GH200 , with no pretrained video model and no privileged game-engine state. ⚡ WDDQ ( W orld D iffusion D one Q uick) generates Minecraft ...

</details>

<details>
<summary><b>44. Predict the Product, Not the Observation: Product-Level World Models for Coding Agents</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04946) • [📄 arXiv](https://arxiv.org/abs/2612.04946) • [📥 PDF](https://arxiv.org/pdf/2612.04946)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SIMONLQY/PreVision)

> We introduce PreVision , a training approach that internalizes product-level world modeling directly into a coding agent's reasoning, forecasting official test outcomes and rendered product behavior rather than noisy tool observations. On ProWM-Be...

</details>

<details>
<summary><b>45. NetHack+: A Configurable Environment for Long-Horizon Agent Research</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Seth Karten, Alex L. Zhang, Jonathan Liu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06161) • [📄 arXiv](https://arxiv.org/abs/2612.06161) • [📥 PDF](https://arxiv.org/pdf/2612.06161)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Nethack+ and Prime-Agent-Explore

</details>

<details>
<summary><b>46. ScaleTok: How Should Latent Token Budgets Scale for Diffusion Transformers?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06314) • [📄 arXiv](https://arxiv.org/abs/2612.06314) • [📥 PDF](https://arxiv.org/pdf/2612.06314)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Higher-resolution images typically mean more visual tokens and more expensive diffusion transformers. ScaleTok studies how quickly that token budget actually needs to grow. A controlled comparison across image geometries. Using Continuous Aspect-A...

</details>

<details>
<summary><b>47. InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning</b> ⭐ 35</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04415) • [📄 arXiv](https://arxiv.org/abs/2612.04415) • [📥 PDF](https://arxiv.org/pdf/2612.04415)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/InSync-robotics/InSync)

> Modern agentic robotics combines System 2 (slow reasoning) and System 1 (fast execution). Yet the two often fall out of sync, with planners issuing commands inconsistent with the evolving world state as System 1 executes actions. InSync trains Sys...

</details>

<details>
<summary><b>48. KnowinAgent-for-RoboDojo Technical Report</b> ⭐ 11</summary>

<br/>

**👥 Authors:** Wenqian Li, Haojian Huang, Yehang Zhang, Chenxu Wang, Chunyang Zhang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01893) • [📄 arXiv](https://arxiv.org/abs/2612.01893) • [📥 PDF](https://arxiv.org/pdf/2612.01893)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Robo-Harness/KnowinAgent-for-RoboDojo)

> We present KnowinAgent-for-RoboDojo (KARD), an embodied-agent harness for bimanual manipulation built around a fixed vision-language model (VLM) without demonstrations or weight updates. A coding agent controls both arms through short Python progr...

</details>

<details>
<summary><b>49. EmbodiEvo: Continual Experience Evolution for Self-Improving Embodied Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03276) • [📄 arXiv](https://arxiv.org/abs/2612.03276) • [📥 PDF](https://arxiv.org/pdf/2612.03276)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> This paper introduces EmbodiEvo, a framework that continually evolves both reusable experiences and the relations connecting them. Its Compositional Experience Graph represents environmental states as nodes and execution strategies as edges, enabl...

</details>

<details>
<summary><b>50. DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06298) • [📄 arXiv](https://arxiv.org/abs/2612.06298) • [📥 PDF](https://arxiv.org/pdf/2612.06298)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/viiika/DDMD-V)

> The code is released at https://github.com/viiika/DDMD-V .

</details>

<details>
<summary><b>51. LoongForge-Embodied: A Unified Framework for Training Heterogeneous Embodied Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.25460) • [📄 arXiv](https://arxiv.org/abs/2611.25460) • [📥 PDF](https://arxiv.org/pdf/2611.25460)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Training Vision-Language-Action (VLA) models and World-Action Models (WAMs) is computationally expensive, while their heterogeneous architectures and fragmented training stacks make system optimizations difficult to reuse across models. To address...

</details>

<details>
<summary><b>52. Not All Tokens Are Worth Seeing: The Role of Background Tokens in Object-Centric Video Reasoning</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06293) • [📄 arXiv](https://arxiv.org/abs/2612.06293) • [📥 PDF](https://arxiv.org/pdf/2612.06293)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/insait-institute/halotok)

> Not all tokens in a VLM are worth seeing, and we narrow down which ones you can get rid of in object centric VQA tasks!

</details>

<details>
<summary><b>53. DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR</b> ⭐ 21</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04814) • [📄 arXiv](https://arxiv.org/abs/2612.04814) • [📥 PDF](https://arxiv.org/pdf/2612.04814)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/apple-aiml-research/ml-dStreamer)

> The problem. Speculative decoding is hard to make work in the settings where generation is most expensive: High-throughput serving. At large batch sizes, the drafter's compute and its separate draft KV cache compete with the target for the same GP...

</details>

<details>
<summary><b>54. GameStation: Benchmarking Multimodal Agents on Long-Horizon Modern Games</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Qizhi Pei, Tianyao Cai, Zonglin Li, Zhenyu Wu, xrose

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05164) • [📄 arXiv](https://arxiv.org/abs/2612.05164) • [📥 PDF](https://arxiv.org/pdf/2612.05164)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/xrose3159/GameStation)

> We introduce GameStation, a benchmark for fine-grained evaluation of multimodal agents on long-horizon tasks in modern video games. It comprises 130 tasks across nine games covering puzzle and spatial reasoning, strategic planning, compositional e...

</details>

<details>
<summary><b>55. IPE: Inverse Physics Engine for Video</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06280) • [📄 arXiv](https://arxiv.org/abs/2612.06280) • [📥 PDF](https://arxiv.org/pdf/2612.06280)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/phai-lab/IPE)

> Recent works like VGGT-Omega and LingBot-Map have pushed real-world geometry understanding forward, yet physics understanding still feels like a missing piece. ⚙️ To tackle this, we built IPE with a dual-branch Bayesian architecture: an appearance...

</details>

<details>
<summary><b>56. Lost on Campus: Evaluating Embodied Spatial Reasoning of Vision-Language Models in the Wild</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.33145) • [📄 arXiv](https://arxiv.org/abs/2611.33145) • [📥 PDF](https://arxiv.org/pdf/2611.33145)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/dyfcalid/Lost-on-Campus)

> Lost-on-campus is a benchmark for embodied spatial reasoning of VLMs in large-scale real-world outdoor 3DGS environments, which unifies closed-loop interactive navigation with diagnostic QA to probe six fundamental spatial reasoning capabilities.

</details>

<details>
<summary><b>57. Beyond Correspondence: Cross-View Robot State Geometric Similarity from VGGT-Ω</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03699) • [📄 arXiv](https://arxiv.org/abs/2612.03699) • [📥 PDF](https://arxiv.org/pdf/2612.03699)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/shamangary/lpegs)

> Matching the scene can miss a change in robot state. A gripper can move while the table and background still match across cameras. Dense matching methods such as RoMa-Ω can find many valid correspondences on that static background, and geometry-ba...

</details>

<details>
<summary><b>58. From Intervention to Skill: Evolving Small--large Language Model Collaboration</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05100) • [📄 arXiv](https://arxiv.org/abs/2612.05100) • [📥 PDF](https://arxiv.org/pdf/2612.05100)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ModalityDance/I2S)

> We introduce Intervention-to-Skill (I2S), which turns execution-supported large-model interventions into reusable procedural skills for small–large language model collaboration. Skills persist across tasks and evolve with new evidence, while both ...

</details>

<details>
<summary><b>59. Same Answer, Different Evidence: Visual Dependence Rewards for Test-Time Reinforcement Learning</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40308) • [📄 arXiv](https://arxiv.org/abs/2611.40308) • [📥 PDF](https://arxiv.org/pdf/2611.40308)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Zhangzhen258/ViDeR)

> Two vision-language model responses can give the same answer while relying on different evidence. ViDeR gives them different rewards by masking the image regions each response attends to and measuring how much less likely its reasoning becomes. Us...

</details>

<details>
<summary><b>60. PhysGenHOI: Physics-Conditioned Hand-Object Interaction Video Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02329) • [📄 arXiv](https://arxiv.org/abs/2612.02329) • [📥 PDF](https://arxiv.org/pdf/2612.02329)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🔥 PhysGenHOI: Physics-Conditioned Hand-Object Interaction Video Generation 🔥 Coding agents boost hand-object interaction video generation with better physics .

</details>

<details>
<summary><b>61. D^2RO: Local-Global Dual-Relation Reading Order Prediction in End-to-End Document Layout Analysis</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Changda Zhou, Tingquan Gao, Cheng Cui, Yongkun Du, Jiyu Zhuang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03383) • [📄 arXiv](https://arxiv.org/abs/2612.03383) • [📥 PDF](https://arxiv.org/pdf/2612.03383)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> D2RO, a hierarchical dual-relation framework on a purely visual, query-based analyzer: it jointly predicts both relations from shared element queries and coordinates local paths with global order via a Successor-to-Relative (S2R) module, while a f...

</details>

<details>
<summary><b>62. Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05410) • [📄 arXiv](https://arxiv.org/abs/2612.05410) • [📥 PDF](https://arxiv.org/pdf/2612.05410)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Manifestro/caesura)

> Author here. Caesura learns to speak before it learns to read. A 515M speech LM is first pretrained on ~96k hours of conversational audio with no text, then fine-tuned as TTS on 7k hours of transcribed speech. Every new input starts at zero, so fi...

</details>

<details>
<summary><b>63. Native Draft Architectures for Speculative Decoding in the Coding Era</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Weiran Huang, Hoyant-Su

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05048) • [📄 arXiv](https://arxiv.org/abs/2612.05048) • [📥 PDF](https://arxiv.org/pdf/2612.05048)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Hoyant-Su/Spancast)

> This is an automated message from the Librarian Bot . I found the following papers similar to this paper. The following papers were recommended by the Semantic Scholar API ChainFlow: Few-Step Latent Flow Matching for Speculative Decoding (2026) DM...

</details>

<details>
<summary><b>64. Copanion: Towards a Trustworthy Autonomous Research Agent</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ji Zhu, Haotian Li, Jianxun Lian, Ruifeng Hu, Xiaohe Bo

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04936) • [📄 arXiv](https://arxiv.org/abs/2612.04936) • [📥 PDF](https://arxiv.org/pdf/2612.04936)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Copanion is a generalist AI agent for autonomous research. It designs and runs experiments, links reported results to the code and predictions behind them, and lets researchers steer the next experiment. The paper follows two studies. In one, Copa...

</details>

<details>
<summary><b>65. Seeing Through the Glare: A Multi-Source Benchmark and Ocular-Adaptive Pixel MeanFlow for Eyeglass Reflection Removal</b> ⭐ 8</summary>

<br/>

**👥 Authors:** Hanqi Liu, Jiaming Zuo, Kailai Zhou, Youwei Pang, Tao Liu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2610.10703) • [📄 arXiv](https://arxiv.org/abs/2610.10703) • [📥 PDF](https://arxiv.org/pdf/2610.10703)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NTU-AI4X/OcuFlow)

> We are excited to introduce OcuBench and OcuFlow , our latest work on eyeglass reflection removal! OcuBench is a multi-source benchmark comprising: 10,280 controllable synthetic image pairs. 732 real-input pseudo-pairs. 458 independent real-world ...

</details>

<details>
<summary><b>66. ARC3D: Agentic Reconstruction of Complete and Decomposable 3D Environments</b> ⭐ 17</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02599) • [📄 arXiv](https://arxiv.org/abs/2612.02599) • [📥 PDF](https://arxiv.org/pdf/2612.02599)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/nicolasugrinovic/ARC3D)

> ARC3D is a harness that drives an LLM agent to reconstruct driving scenes from multi-view video and LiDAR as complete 3D environments, decomposed into separate, editable objects. On nuScenes, KITTI-360 and SS3DM, it has no invalid vehicle contacts...

</details>

<details>
<summary><b>67. SkillVec: Extracting Composable Skills via Weight-Space Editing</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02295) • [📄 arXiv](https://arxiv.org/abs/2612.02295) • [📥 PDF](https://arxiv.org/pdf/2612.02295)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Rituraj003/SkillVec)

> SkillVec works by performing "weight-space editing" to transform LoRA adapters into composable skill vectors.

</details>

<details>
<summary><b>68. SleepVLM: A Rule-Grounded Vision-Language Model for Auditable Sleep Staging</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2603.26738) • [📄 arXiv](https://arxiv.org/abs/2603.26738) • [📥 PDF](https://arxiv.org/pdf/2603.26738)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Deng-GuiFeng/SleepVLM)

> Hi everyone! Sharing SleepVLM , our work on rule-grounded vision-language modeling for auditable sleep staging from polysomnography (PSG) waveforms. Automatic sleep staging models now approach human-expert accuracy, but black-box predictions and p...

</details>

<details>
<summary><b>69. Multimodal Scaling Laws for Task & Data-Optimized Models of Visual Cortex</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36740) • [📄 arXiv](https://arxiv.org/abs/2611.36740) • [📥 PDF](https://arxiv.org/pdf/2611.36740)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/epflneuroailab/multimodal-brain-scaling)

> This is an automated message from the Librarian Bot . I found the following papers similar to this paper. The following papers were recommended by the Semantic Scholar API Training and Scaling Compute-Optimal Physiological Waveform Foundation Mode...

</details>

<details>
<summary><b>70. A possible path towards intelligence</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Karl Jansen, M. Cristina Diamantini, Tobias Hartung, catrugenberger

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02533) • [📄 arXiv](https://arxiv.org/abs/2612.02533) • [📥 PDF](https://arxiv.org/pdf/2612.02533)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We ask the question of what enables intelligence to go beyond interpolation and make conceptual leaps, like Newton realizing that the same law governs the motion of the Moon and the fall of a stone. We propose that the key lies in structural criti...

</details>

<details>
<summary><b>71. Nostos: Towards Place Permanence in Interactive World Generation</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Guoxi Huang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04759) • [📄 arXiv](https://arxiv.org/abs/2612.04759) • [📥 PDF](https://arxiv.org/pdf/2612.04759)

**💻 Code:** [⭐ Code](https://github.com/BinCVER/nostos) • [⭐ Code](https://github.com/huggingface)

> Nostos: Towards Place Permanence in Interactive World Generation — introduces a view-aligned projective memory for streaming video diffusion transformers (DiTs) adding 0.115% trainable parameters without modifying the backbone or its KV cache, ret...

</details>

<details>
<summary><b>72. SPRINT: Scalable Private Retrieval with Indexed Neighbor Trees</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Hakan Ferhatosmanoglu, Graham Cormode, xuefeng-xu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04567) • [📄 arXiv](https://arxiv.org/abs/2612.04567) • [📥 PDF](https://arxiv.org/pdf/2612.04567)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/xuefeng-xu/sprint)

> TL;DR: Private nearest neighbor search over vector databases using a tree-indexed structure.

</details>

<details>
<summary><b>73. Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Mark Marosi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04520) • [📄 arXiv](https://arxiv.org/abs/2612.04520) • [📥 PDF](https://arxiv.org/pdf/2612.04520)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> parse Mixture-of-Experts (MoE) language models leave hundreds of routed experts inactive on calibration prose, creating dormant parameter banks inside pretrained weights. Here we introduce Dominant-Beacon Orthogonal Preemption, a closed-form, zero...

</details>

<details>
<summary><b>74. A Ground-Truth Lab Dataset for Testing How TLS Scanners Report ML-KEM Key Exchange</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05462) • [📄 arXiv](https://arxiv.org/abs/2612.05462) • [📥 PDF](https://arxiv.org/pdf/2612.05462)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/securagenai/pqc-tls-benchmark-dataset)

> Authors here. We release a small regression dataset for checking how TLS scanners report hybrid and pure ML-KEM key exchange: twelve nginx/OpenSSL 3.5 lab endpoints whose behaviour labels were confirmed from packet captures (1,764 handshakes), wit...

</details>

<details>
<summary><b>75. PunctumOmni: An Evidence-Centric Audiovisual Question Answering Dataset for Temporally Grounded Omni-MLLMs</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jorma Laaksonen, Zixin Guo, Ines Riahi, Iram Fatima Aulakh, abdurad

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05855) • [📄 arXiv](https://arxiv.org/abs/2612.05855) • [📥 PDF](https://arxiv.org/pdf/2612.05855)

**💻 Code:** [⭐ Code](https://github.com/abdurad/PunctumOmni) • [⭐ Code](https://github.com/huggingface)

> We introduce PunctumOmni, an audiovisual QA dataset with temporal evidence supervision, a human-reviewed benchmark, and models trained through SFT and RL.

</details>

<details>
<summary><b>76. A transductive framework for boosting zero-shot out-of-distribution detection</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02323) • [📄 arXiv](https://arxiv.org/abs/2612.02323) • [📥 PDF](https://arxiv.org/pdf/2612.02323)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/mvtodescato/TACO)

> We propose TACO (Transductive Anchor-based CLIP for OOD detection), a versatile framework that can be integrated with existing zero-shot transductive classifiers (e.g. ZLaP). TACO consistently boosts OOD detection performance by a large margin, es...

</details>

<details>
<summary><b>77. Don't Test Where You Trained: Geographic Overlap Inflates End-to-End Driving Scores</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.28177) • [📄 arXiv](https://arxiv.org/abs/2611.28177) • [📥 PDF](https://arxiv.org/pdf/2611.28177)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/w-poh/geosplit-navsim)

> With "Don't Test Where You Trained: Geographic Overlap Inflates End-to-End Driving Scores," we present our new, geographically disjoint NAVSIMv1 train/val/test split, along with an extensive analysis of the benchmark's original, strongly geographi...

</details>

<details>
<summary><b>78. Complete3D: Unified 3D Scene Reconstruction and Completion</b> ⭐ 3</summary>

<br/>

**👥 Authors:** James M. Rehg, Xiang Li, Jieyu Zhang, Weikai Huang, wwwwzr409

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03578) • [📄 arXiv](https://arxiv.org/abs/2612.03578) • [📥 PDF](https://arxiv.org/pdf/2612.03578)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Ziruiwang409/Complete3D)

> 🚀 Excited to introduce Complete3D, a unified framework for faithful 3D scene reconstruction and completion from incomplete real-world observations. Beyond 3D reconstruction, we demonstrate its applications in laser scan completion and embodied nav...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 78 |
| 📅 Today | [`2026-12-05.json`](data/daily/2026-12-05.json) | 78 |
| 📆 This Week | [`2026-W48.json`](data/weekly/2026-W48.json) | 335 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 306 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-05 | 78 | [View JSON](data/daily/2026-12-05.json) |
| 📄 2026-12-04 | 64 | [View JSON](data/daily/2026-12-04.json) |
| 📄 2026-12-02 | 85 | [View JSON](data/daily/2026-12-02.json) |
| 📄 2026-12-01 | 79 | [View JSON](data/daily/2026-12-01.json) |
| 📄 2026-11-30 | 29 | [View JSON](data/daily/2026-11-30.json) |
| 📄 2026-11-29 | 22 | [View JSON](data/daily/2026-11-29.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W48 | 335 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |
| 📅 2026-W45 | 107 | [View JSON](data/weekly/2026-W45.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 306 | [View JSON](data/monthly/2026-12.json) |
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
- **[Playwright](https://playwright.dev/)** - Browser automation for reliable scraping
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
