<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-48-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8936+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">48</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">159</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">543</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8936+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 10, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. PsyPhys-Bench: Can Vision-Language Models Perceive Psychological and Physiological States from Faces?</b> ⭐ 17</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13820) • [📄 arXiv](https://arxiv.org/abs/2612.13820) • [📥 PDF](https://arxiv.org/pdf/2612.13820)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/FacePhys/PsyPhys-Bench)

> Hi everyone! We're the authors of PsyPhys-Bench. VLMs are increasingly used to infer human states from video, but existing human-centric benchmarks mostly test facial cues. PsyPhys-Bench asks whether VLMs can also perceive physiological signals (p...

</details>

<details>
<summary><b>2. Coding2Anything</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11844) • [📄 arXiv](https://arxiv.org/abs/2612.11844) • [📥 PDF](https://arxiv.org/pdf/2612.11844)

**💻 Code:** [⭐ Code](https://github.com/OpenDCAI/Coding2Anything) • [⭐ Code](https://github.com/huggingface)

> Github: https://github.com/OpenDCAI/Coding2Anything arxiv page: https://arxiv.org/abs/2612.11844 welcome to discussion! 🥰

</details>

<details>
<summary><b>3. CausalViT: A Native Causal Vision Encoder at Million-Token Scale</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11463) • [📄 arXiv](https://arxiv.org/abs/2612.11463) • [📥 PDF](https://arxiv.org/pdf/2612.11463)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! We're the authors of CausalViT: A Native Causal Vision Encoder at Million-Token Scale 👋 🌐 Project Page & Interactive Demo: https://causalvit.github.io/ 📄 arXiv: https://arxiv.org/abs/2612.11463 TL;DR Long videos, live streams, and mul...

</details>

<details>
<summary><b>4. WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales</b> ⭐ 1.86k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15097) • [📄 arXiv](https://arxiv.org/abs/2612.15097) • [📥 PDF](https://arxiv.org/pdf/2612.15097)

**💻 Code:** [⭐ Code](https://github.com/Tencent/WeMM-Video) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Tencent/WeMM-Embedding)

> Github Repo: https://github.com/Tencent/WeMM-Embedding WeMM-Embedding-Omni is an omnimodal embedding model family from WeChat Vision that advances the WeMM-Embedding series across modalities, tasks, and scales. It maps text, images, visual documen...

</details>

<details>
<summary><b>5. OpticsLab: Can LLM Agents Run Laboratory Experiments?</b> ⭐ 19</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13082) • [📄 arXiv](https://arxiv.org/abs/2612.13082) • [📥 PDF](https://arxiv.org/pdf/2612.13082)

**💻 Code:** [⭐ Code](https://github.com/qhjqhj00/OpticsLab) • [⭐ Code](https://github.com/huggingface)

> Codes, Dataset, Env: https://github.com/qhjqhj00/OpticsLab Leaderboard: https://runlab.live/

</details>

<details>
<summary><b>6. TWMI-Bench: Benchmarking Active Visual Agents across Multiple Images</b> ⭐ 36</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13699) • [📄 arXiv](https://arxiv.org/abs/2612.13699) • [📥 PDF](https://arxiv.org/pdf/2612.13699)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/lxysl/TWMI-Bench)

> Hi everyone! We're the authors of TWMI-Bench (AAAI 2027). Agents now "think with images" by calling visual tools (function calling) or writing code, but existing evaluations mostly focus on a single image. TWMI-Bench evaluates Think-with-Multiple-...

</details>

<details>
<summary><b>7. SAMTok-v2: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14240) • [📄 arXiv](https://arxiv.org/abs/2612.14240) • [📥 PDF](https://arxiv.org/pdf/2612.14240)

**💻 Code:** [⭐ Code](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2/blob/main/notebooks/demo.ipynb) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2)

> Hi everyone! We are the authors of SAMTok-v2 , and we are excited to share our work and full open-source release (models from 0.8B to 27B, tokenizer, datasets, benchmarks, and code) with the community. Like SAMTok, SAMTok-v2 represents any image o...

</details>

<details>
<summary><b>8. Spec2Repo: Benchmarking Coding Agents on Software Generation from Behavioral Specifications</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Chuan Xiao, Carry27, LumosJiang, iChubai, Juanxi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13254) • [📄 arXiv](https://arxiv.org/abs/2612.13254) • [📥 PDF](https://arxiv.org/pdf/2612.13254)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Spec2Repo evaluates whether coding agents can build a complete software repository from an empty workspace using only a behavioral specification. It covers 150 tasks across five programming languages, with 16,597 tests checking behavior through pu...

</details>

<details>
<summary><b>9. ClickWise: From Target Presence to Actionability in GUI Grounding</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11116) • [📄 arXiv](https://arxiv.org/abs/2612.11116) • [📥 PDF](https://arxiv.org/pdf/2612.11116)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/yoonsik-park/clickwise)

> Hi everyone, author here! Most GUI grounding benchmarks assume any visible target is clickable. ClickWise tests actionability on 3,473 instruction-screenshot pairs across 97 real Ubuntu and Android apps with Actionable , Missing , Blocked , and Di...

</details>

<details>
<summary><b>10. Kairos3.2: Steerability-Centric Scaling of World-Action Pretraining for Reliable Embodied Agents</b> ⭐ 32</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00978) • [📄 arXiv](https://arxiv.org/abs/2612.00978) • [📥 PDF](https://arxiv.org/pdf/2612.00978)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/kairos-agi/kairos32)

> Kairos3.2 Technical Report

</details>

<details>
<summary><b>11. CROSSBOW: Efficient Cross-gated 4D Representation Refinement Built On Frozen Weights for High-Resolution Reconstruction</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15486) • [📄 arXiv](https://arxiv.org/abs/2612.15486) • [📥 PDF](https://arxiv.org/pdf/2612.15486)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Recovering fine geometric detail such as thin structures and sharp object boundaries from videos remains a key challenge for feed-forward 3D and 4D reconstruction models. Reconstruction quality is ultimately bounded by representation quality: No d...

</details>

<details>
<summary><b>12. The Erasure Index: Your Model Still Remembers What It Unlearned</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Elena Tutubalina, Alexander Panchenko, Andrey Savchenko, SwetieePawsss

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05870) • [📄 arXiv](https://arxiv.org/abs/2612.05870) • [📥 PDF](https://arxiv.org/pdf/2612.05870)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Unlearning benchmarks check whether a model stops producing target facts, which cannot separate removed from hidden knowledge. We show that the cost of relearning can tell them apart. The Erasure Index (EI) divides the steps to relearn forgotten f...

</details>

<details>
<summary><b>13. DiFF3R: Distractor-Free Feed-Forward 3D Reconstruction via Cross-View Feature Completion</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15485) • [📄 arXiv](https://arxiv.org/abs/2612.15485) • [📥 PDF](https://arxiv.org/pdf/2612.15485)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project Page: https://cvlab-kaist.github.io/DiFF3R/

</details>

<details>
<summary><b>14. Program2Video: Visual Programs as a Unified Vocabulary for Controllable Video Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13678) • [📄 arXiv](https://arxiv.org/abs/2612.13678) • [📥 PDF](https://arxiv.org/pdf/2612.13678)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Webpage-- https://program2video.github.io/

</details>

<details>
<summary><b>15. MedSWE-Bench: A Benchmark for Biomedical Software Engineering Agents</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zhihua Zhang, Luyao Ma, Zihan Liao, Sicong Li, Zhaoyang Zhu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01540) • [📄 arXiv](https://arxiv.org/abs/2612.01540) • [📥 PDF](https://arxiv.org/pdf/2612.01540)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MedSWE-Bench evaluates coding agents on 81 biomedical software engineering tasks across 33 repositories. The best of the six models we evaluated solved 49.4% of the tasks.

</details>

<details>
<summary><b>16. Exploring Visual Representations for World-Action Models</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12528) • [📄 arXiv](https://arxiv.org/abs/2612.12528) • [📥 PDF](https://arxiv.org/pdf/2612.12528)

**💻 Code:** [⭐ Code](https://github.com/robbyant-research/VR4WAM) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! Sharing our new work, VR4WAM: Exploring Visual Representations for World–Action Models . Most world–action models act directly on the reconstruction latent of a video generator, trained to redraw every pixel. We isolate the choice of ...

</details>

<details>
<summary><b>17. Bind-and-Reconstruct Post-Training for VLA In-Context Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14355) • [📄 arXiv](https://arxiv.org/abs/2612.14355) • [📥 PDF](https://arxiv.org/pdf/2612.14355)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> BRIDGE post-trains VLA policies to adapt to new tasks in-context from demonstrations. It turns all demonstration modalities (observations, instructions, and actions) into a form the policy can readily use when predicting the action for its current...

</details>

<details>
<summary><b>18. Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Bolin Ding, Zhaoyang Liu, Yue Wu, Hao Chen, JiajiDeng

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15352) • [📄 arXiv](https://arxiv.org/abs/2612.15352) • [📥 PDF](https://arxiv.org/pdf/2612.15352)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/tapeo-ai/robot-daily-exam)

> What happens if you put an LLM-controlled robot to work for 10 days? We introduce Robot Daily Exam (RDE), where robot-use agents work across 6 everyday workplaces (Home, Office, Hospital, Library, Restaurant, Supermarket) with reset-free daily phy...

</details>

<details>
<summary><b>19. Training at Long Context via an Adaptive-Size Refreshable Memory</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10052) • [📄 arXiv](https://arxiv.org/abs/2612.10052) • [📥 PDF](https://arxiv.org/pdf/2612.10052)

**💻 Code:** [⭐ Code](https://github.com/atom-llm/atom) • [⭐ Code](https://github.com/huggingface)

> We turn the KV cache into a learned recurrent state. Every key-value pair is re-checked against the latest query each time it crosses a window boundary, and is then kept or evicted. Training runs chunk by chunk, with the compressed memory carried ...

</details>

<details>
<summary><b>20. MaskWM: Object-Centric World Modeling via Mask-Derived Geometry</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07627) • [📄 arXiv](https://arxiv.org/abs/2612.07627) • [📥 PDF](https://arxiv.org/pdf/2612.07627)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MaskWM is an object-centric world model that builds one state per tracked object from the masks of a frozen segmentation model: explicit 5D geometry computed from mask moments (center, size, orientation, elongation) plus appearance features pooled...

</details>

<details>
<summary><b>21. MiniMax Code: Harness Engineering for Agent Efficiency</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13801) • [📄 arXiv](https://arxiv.org/abs/2612.13801) • [📥 PDF](https://arxiv.org/pdf/2612.13801)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MiniMax code

</details>

<details>
<summary><b>22. Interactive Monitoring: Can Questioning Mitigate Misbehavior?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40052) • [📄 arXiv](https://arxiv.org/abs/2611.40052) • [📥 PDF](https://arxiv.org/pdf/2611.40052)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can AI monitors mitigate agent misbehavior by actively questioning agents rather than passively observing them? In our new paper, Interactive Monitoring: Can Questioning Mitigate Misbehavior? , we explore interactive oversight as a mechanism for A...

</details>

<details>
<summary><b>23. Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Kangye Ji, Yufeng Yao, Yuan Meng, Fansen Meng, Hanyun Cui

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15336) • [📄 arXiv](https://arxiv.org/abs/2612.15336) • [📥 PDF](https://arxiv.org/pdf/2612.15336)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>24. Code2LiveDeck: Agentic Generation of Dynamic Presentations</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Zheng Ma, Yilei Jiang, Mingyu Pei, Haosheng Zuo, NJURuizeMa

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11425) • [📄 arXiv](https://arxiv.org/abs/2612.11425) • [📥 PDF](https://arxiv.org/pdf/2612.11425)

**💻 Code:** [⭐ Code](https://github.com/Ruize-Ma/Code2LiveDeck) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! I'm one of the authors of Code2LiveDeck 👋 Can AI-generated presentations go beyond static slides? We study how to generate browser-executable presentations with animations and interactions that support live explanations—revealing cont...

</details>

<details>
<summary><b>25. ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14085) • [📄 arXiv](https://arxiv.org/abs/2612.14085) • [📥 PDF](https://arxiv.org/pdf/2612.14085)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Edit a photo 20 times in a row with an image editing model, and small unintended changes can pile up: colors shift, textures break down, faces change. ReCAST tackles this drift in two ways. First, a high-fidelity dataset of 13,708 editing sequence...

</details>

<details>
<summary><b>26. RobotDLSS: Sim-to-Real Rendering from Reference Images</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14021) • [📄 arXiv](https://arxiv.org/abs/2612.14021) • [📥 PDF](https://arxiv.org/pdf/2612.14021)

**💻 Code:** [⭐ Code](https://github.com/allenai/RobotDLSS) • [⭐ Code](https://github.com/huggingface)

> 𝗥𝗼𝗯𝗼𝘁𝗗𝗟𝗦𝗦: 𝗺𝗮𝗸𝗲 𝘆𝗼𝘂𝗿 𝘀𝗶𝗺𝘂𝗹𝗮𝘁𝗶𝗼𝗻 𝗹𝗼𝗼𝗸 𝗹𝗶𝗸𝗲 𝘁𝗵𝗲 𝗿𝗲𝗮𝗹 𝘄𝗼𝗿𝗹𝗱.  Simulation is how robot learning scales, but simulated images don't look like real camera images. RobotDLSS is a one-step diffusion renderer that produces photorealistic video from simulat...

</details>

<details>
<summary><b>27. Effective Lead Time and Decomposition Leakage in Data-Driven Forecasts of Solar Activity Indices</b> ⭐ 0</summary>

<br/>

**👥 Authors:** tardellirs

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13495) • [📄 arXiv](https://arxiv.org/abs/2612.13495) • [📥 PDF](https://arxiv.org/pdf/2612.13495)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/tardellirs/solar-forecast-leakage)

> Two common choices inflate the reported skill of data-driven forecasts of solar activity indices. Centred smoothing hides the real lead time. On the 13-month smoothed sunspot number, a nominal horizon h is an effective lead time of only h-6 months...

</details>

<details>
<summary><b>28. Text-to-Image Diffusion Distillation with Conditional Attraction and Marginal Repulsion</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zeyu Zheng, Chun Chen, Can Wang, Zhenyu Zhou, rebmit233

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14481) • [📄 arXiv](https://arxiv.org/abs/2612.14481) • [📥 PDF](https://arxiv.org/pdf/2612.14481)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/zju-pi/diff-distiller)

> Hi everyone! We are excited to share our work CAMR ( Conditional Attraction and Marginal Repulsion ). In few-step text-to-image generation, the training costs of DMD and drifting models both stem from estimating the evolving conditional generator ...

</details>

<details>
<summary><b>29. MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09588) • [📄 arXiv](https://arxiv.org/abs/2612.09588) • [📥 PDF](https://arxiv.org/pdf/2612.09588)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MFlashKV

</details>

<details>
<summary><b>30. A^2-R1: Aesthetics Censorship Circumvention via Reinforcement Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14375) • [📄 arXiv](https://arxiv.org/abs/2612.14375) • [📥 PDF](https://arxiv.org/pdf/2612.14375)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> In this paper, we used RL to train a prompt rewriter to force an image generation model to generate "ugly" images

</details>

<details>
<summary><b>31. MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15467) • [📄 arXiv](https://arxiv.org/abs/2612.15467) • [📥 PDF](https://arxiv.org/pdf/2612.15467)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design

</details>

<details>
<summary><b>32. LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03679) • [📄 arXiv](https://arxiv.org/abs/2612.03679) • [📥 PDF](https://arxiv.org/pdf/2612.03679)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/dltmddbs100/LEAN)

> Model Encoder Parameters nlpai-lab/LEAN-base ModernBERT-base 149M nlpai-lab/LEAN-large ModernBERT-large 395M

</details>

<details>
<summary><b>33. Learning to Reason over Long-Horizon Personal Visual Data</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Alexei A. Efros, Eli Shechtman, Krishna Kumar Singh, Viet Nguyen, thaoshibe

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15482) • [📄 arXiv](https://arxiv.org/abs/2612.15482) • [📥 PDF](https://arxiv.org/pdf/2612.15482)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Personal AI agents are gaining popularity, aiming to understand users' context and then act on their behalf, primarily through text-based interactions with users. Yet much of users' data and insights is multimodal, accumulated over years across th...

</details>

<details>
<summary><b>34. Learning to Write Contextualized Visual Memories for Personal AI Agents</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Alexei A. Efros, Eli Shechtman, Krishna Kumar Singh, Viet Nguyen, thaoshibe

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15489) • [📄 arXiv](https://arxiv.org/abs/2612.15489) • [📥 PDF](https://arxiv.org/pdf/2612.15489)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Standard image captioning describes images in isolation, overlooking the personal context and connections across images that make them meaningful. We introduce pix2mem-agent, a memory-writing agent that learns to transform isolated image captions ...

</details>

<details>
<summary><b>35. Learning Variable Length Visual Tokens for Efficient Vision Language Models</b> ⭐ 8</summary>

<br/>

**👥 Authors:** Sachin Kumar, Yuki M Asano, Valentin Hofmann, YusenPeng

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06803) • [📄 arXiv](https://arxiv.org/abs/2612.06803) • [📥 PDF](https://arxiv.org/pdf/2612.06803)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Yusen-Peng/VLVLM)

> VLVLM code

</details>

<details>
<summary><b>36. FreeGround: Unifying 3D Free-Space and Object Grounding with Gaussian Mixture Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14271) • [📄 arXiv](https://arxiv.org/abs/2612.14271) • [📥 PDF](https://arxiv.org/pdf/2612.14271)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/FreeGround/FreeGround)

> Many vision and robotics applications require grounding language to objects, surfaces, and free space in 3D. Yet non (not FAR-1, Molmo-3, or LingBot-Navi) ground 3D free space, even GPT6 struggles. Meet FreeGround. It grounds all from RGB only and...

</details>

<details>
<summary><b>37. Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14317) • [📄 arXiv](https://arxiv.org/abs/2612.14317) • [📥 PDF](https://arxiv.org/pdf/2612.14317)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Speech generators usually pick their target by how well it reconstructs audio. We argue for a second criterion, writability: how close a generator trained under a fixed budget gets to that target's own reconstruction ceiling. We train the same 350...

</details>

<details>
<summary><b>38. Fisher-Weighted Riemannian Model Merging for Orthogonal Finetuning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09279) • [📄 arXiv](https://arxiv.org/abs/2612.09279) • [📥 PDF](https://arxiv.org/pdf/2612.09279)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/EduardoTerres/RiemannianFisherModelMerging)

> Most model-merging methods assume weights live in a flat, Euclidean space. Orthogonal Finetuning (OFT) breaks that assumption: its adapters are rotations on the manifold SO(n), where a plain average falls off the manifold. We extend a classic fram...

</details>

<details>
<summary><b>39. Conformal Uncertainty Calibration for 3D Gaussian Splatting</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15426) • [📄 arXiv](https://arxiv.org/abs/2612.15426) • [📥 PDF](https://arxiv.org/pdf/2612.15426)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/basakmelisocal/conformal-3dgs)

> Code will be made available at https://github.com/basakmelisocal/conformal-3dgs

</details>

<details>
<summary><b>40. Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations</b> ⭐ 26</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13810) • [📄 arXiv](https://arxiv.org/abs/2612.13810) • [📥 PDF](https://arxiv.org/pdf/2612.13810)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Tencent-Hunyuan/Hy-Embodied-Apexio-1.0)

> No abstract available.

</details>

<details>
<summary><b>41. Invisible in Space, Visible in Time: Motion Vision CAPTCHA against GUI Agents</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Xiongkuo Min, Zicheng Zhang, Zijian Chen, Dingyi Rong, Shawnzeyu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2609.27461) • [📄 arXiv](https://arxiv.org/abs/2609.27461) • [📥 PDF](https://arxiv.org/pdf/2609.27461)

**💻 Code:** [⭐ Code](https://github.com/zeyu1998/MVCAP) • [⭐ Code](https://github.com/huggingface)

> Pause an MVCAP clip and you see a field of dots. Play it and a string of characters, a rotating object, or a human action comes into view. Across our six-choice tasks, human participants reached 99.6% accuracy, while the best GUI agent we evaluate...

</details>

<details>
<summary><b>42. ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA</b> ⭐ 0</summary>

<br/>

**👥 Authors:** XingjianZhangDev

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14415) • [📄 arXiv](https://arxiv.org/abs/2612.14415) • [📥 PDF](https://arxiv.org/pdf/2612.14415)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Author here. ProofKV was accepted to Findings of EACL 2027. A multi-hop question needs every link of an evidence chain, but KV-cache eviction and prompt compression score tokens or chunks one at a time. On MuSiQue, SnapKV keeps 90.5% of the gold-e...

</details>

<details>
<summary><b>43. AuthorityKV: Preventing Authority Reversals in KV-Cache Compression</b> ⭐ 0</summary>

<br/>

**👥 Authors:** XingjianZhangDev

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14376) • [📄 arXiv](https://arxiv.org/abs/2612.14376) • [📥 PDF](https://arxiv.org/pdf/2612.14376)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/XingjianZhang-dev/AuthorityKV)

> Author here. AuthorityKV was accepted to the EACL 2027 Main Conference. KV-cache compression can change which instruction a model obeys. Across three instruction-tuned models and three widely used compressors (H2O, K-norm, StreamingLLM), compressi...

</details>

<details>
<summary><b>44. WaDi: Weight Direction-aware Distillation for Few-step Visual Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12549) • [📄 arXiv](https://arxiv.org/abs/2612.12549) • [📥 PDF](https://arxiv.org/pdf/2612.12549)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Despite the impressive performance of diffusion models in image and video generation, their slow inference limits practical deployment. Recent works accelerate inference by distilling multi-step diffusion into one- or few-step generators. To bette...

</details>

<details>
<summary><b>45. Reading and Writing: Testing Natural Language as a Causal Channel for Refusal</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ruqiya

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.08720) • [📄 arXiv](https://arxiv.org/abs/2612.08720) • [📥 PDF](https://arxiv.org/pdf/2612.08720)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! Sharing our preprint on causally auditing Natural Language Autoencoders (NLAs) rather than trusting fluent activation descriptions at face value. Core question: NLAs translate internal LLM activations into fluent English, yet fluency ...

</details>

<details>
<summary><b>46. StreamTAP3D: Streaming 3D Point Tracking with Hybrid Memory</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Chengfeng Zhao, Yanzhe Liang, Andrea Emir Sevincel, Jiahao Lu, Charlie839242

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41415) • [📄 arXiv](https://arxiv.org/abs/2611.41415) • [📥 PDF](https://arxiv.org/pdf/2611.41415)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Charlie839242/StreamTAP3D)

> StreamTAP3D is a streaming framework that causally tracks 3D points from monocular RGB video with bounded memory, using hybrid long-short-term memory and coupled 2D-3D refinement to remain competitive without future frames.

</details>

<details>
<summary><b>47. How Predictable Is Expert Routing in MoE Models?</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Ang Li, Huanwei Di, Shwai He, Ximeng Sun, DaizeDong

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13265) • [📄 arXiv](https://arxiv.org/abs/2612.13265) • [📥 PDF](https://arxiv.org/pdf/2612.13265)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DaizeDong/moe-routing-predictability)

> Author here. Code, the per-model results and the trained predictors are at https://github.com/DaizeDong/moe-routing-predictability , and the web version with all figures is at https://daizedong.github.io/posts/2026/12/moe-routing-predictability/ ....

</details>

<details>
<summary><b>48. Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ming-Ching Chang, Xin Li, Chih-Chung Hsu, Yu-Fan Lin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14234) • [📄 arXiv](https://arxiv.org/abs/2612.14234) • [📥 PDF](https://arxiv.org/pdf/2612.14234)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Frozen Vision-Language-Action (VLA) policies like pi0.5 often ignore the language instruction and follow spatial or training priors—even though their VLM image K/V tokens already encode which object the instruction names. Instruction Write-Back is...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 48 |
| 📅 Today | [`2026-12-10.json`](data/daily/2026-12-10.json) | 48 |
| 📆 This Week | [`2026-W49.json`](data/weekly/2026-W49.json) | 159 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 543 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-10 | 48 | [View JSON](data/daily/2026-12-10.json) |
| 📄 2026-12-09 | 45 | [View JSON](data/daily/2026-12-09.json) |
| 📄 2026-12-08 | 45 | [View JSON](data/daily/2026-12-08.json) |
| 📄 2026-12-07 | 21 | [View JSON](data/daily/2026-12-07.json) |
| 📄 2026-12-06 | 78 | [View JSON](data/daily/2026-12-06.json) |
| 📄 2026-12-05 | 78 | [View JSON](data/daily/2026-12-05.json) |
| 📄 2026-12-04 | 64 | [View JSON](data/daily/2026-12-04.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W49 | 159 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 543 | [View JSON](data/monthly/2026-12.json) |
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
