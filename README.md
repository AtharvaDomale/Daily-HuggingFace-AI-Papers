<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-46-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9162+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">46</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">81</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">769</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9162+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 15, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. OpenPhysics-Bench: Measuring Autonomous AI Research at the Frontier of Physics</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18501) • [📄 arXiv](https://arxiv.org/abs/2612.18501) • [📥 PDF](https://arxiv.org/pdf/2612.18501)

**💻 Code:** [⭐ Code](https://github.com/OpenRSI-Foundation/openphysics-bench) • [⭐ Code](https://github.com/huggingface)

> Can AI agents make genuine scientific discoveries? We introduce OpenPhysics-Bench, featuring 50 verifiable research tasks across seven physics subdomains, including 41 open research problems. Across 1,200 autonomous research runs, AI agents advanc...

</details>

<details>
<summary><b>2. ArcheOne-3D: Grounding Any 3D Object in the Wild</b> ⭐ 61</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19038) • [📄 arXiv](https://arxiv.org/abs/2612.19038) • [📥 PDF](https://arxiv.org/pdf/2612.19038)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ArcheOne-AI/ArcheOne-3D)

> Multimodal large language models (MLLMs) have established a general-purpose interface for visual-language understanding, enabling strong performance across various vision tasks. However, most existing MLLMs remain fundamentally 2D-centric. These p...

</details>

<details>
<summary><b>3. AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21728) • [📄 arXiv](https://arxiv.org/abs/2612.21728) • [📥 PDF](https://arxiv.org/pdf/2612.21728)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> World action models (WAMs) learn robotic manipulation through joint visual prediction and action generation. Yet reconstructing scene appearance does not explicitly constrain the relative 3D positions of the gripper, the object, and the placement ...

</details>

<details>
<summary><b>4. OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems</b> ⭐ 11</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19433) • [📄 arXiv](https://arxiv.org/abs/2612.19433) • [📥 PDF](https://arxiv.org/pdf/2612.19433)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/YesianRohn/OpenOCRv2)

> OpenOCRv2, the next generation of general OCR, supports multiple recognition paradigms, cover more languages, and maintain high accuracy and fast inference.

</details>

<details>
<summary><b>5. CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications</b> ⭐ 18.1k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18082) • [📄 arXiv](https://arxiv.org/abs/2612.18082) • [📥 PDF](https://arxiv.org/pdf/2612.18082)

**💻 Code:** [⭐ Code](https://github.com/camel-ai/camel) • [⭐ Code](https://github.com/huggingface)

> 🚀 We're releasing the CAMEL technical report: "CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications" 🤝 A joint effort by 166 authors from 50+ institutions, including Oxford, KAUST, Peking University and Stanford. ✨...

</details>

<details>
<summary><b>6. NexTron: Next-Generation Training Engine for Frontier Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20313) • [📄 arXiv](https://arxiv.org/abs/2612.20313) • [📥 PDF](https://arxiv.org/pdf/2612.20313)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> NexTron, a next-generation training engine that breaks the traditional dependence of model scale on GPU memory. By moving persistent model states — weights, gradients, and optimizer states — into host RAM and reserving GPU high-bandwidth memory fo...

</details>

<details>
<summary><b>7. SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Size Wu, Guanting Dong, Gengsheng Li, Xu Lin, Yanfei Zhang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20551) • [📄 arXiv](https://arxiv.org/abs/2612.20551) • [📥 PDF](https://arxiv.org/pdf/2612.20551)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Sustained LLM self-evolution depends on continually generating training data suited to the model's current state rather than relying on static corpora or manually escalating surface complexity. We introduce SENS (Self-Evolution via Needs-Driven Sy...

</details>

<details>
<summary><b>8. HiDream Video: Advancing Physical and Causal Intelligence from Native Generation to Agentic, Programmable, and Interactive Worlds</b> ⭐ 12</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22396) • [📄 arXiv](https://arxiv.org/abs/2612.22396) • [📥 PDF](https://arxiv.org/pdf/2612.22396)

**💻 Code:** [⭐ Code](https://github.com/HiDream-ai/API-World) • [⭐ Code](https://github.com/huggingface)

> Can video models understand the physical world and reason about what happens when its rules change? We introduce HiDream Video , advancing physical and causal intelligence through two complementary approaches: native audiovisual generation and age...

</details>

<details>
<summary><b>9. Track Action Model: Repurposing a 3D Point Tracker as a Generalizable Manipulation Policy</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22942) • [📄 arXiv](https://arxiv.org/abs/2612.22942) • [📥 PDF](https://arxiv.org/pdf/2612.22942)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/cvlab-kaist/TAM)

> Track Action Model (TAM) turns a pretrained 3D point tracker into a robot manipulation policy. Trained only on synthetic data, it runs zero-shot on a real robot Learns a new task from 10 demos and handles layouts the demos never showed Follows lan...

</details>

<details>
<summary><b>10. CoGrow: Agentic Co-Evolution for Mastering Long-Horizon Tasks</b> ⭐ 14</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18192) • [📄 arXiv](https://arxiv.org/abs/2612.18192) • [📥 PDF](https://arxiv.org/pdf/2612.18192)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/PKU-VaLuE-Lab/CoGrow)

> Hi everyone! 👋 I'm one of the authors of CoGrow . When an agent repeatedly fails at a task, should it revise its plan or improve its execution skills? What if both could evolve together? 🌱 We introduce CoGrow , an execution-driven self-evolving fr...

</details>

<details>
<summary><b>11. Cheap to Adapt, Easy to Attack: Shared Adversarial Vulnerabilities Across Typed Decision Models</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16507) • [📄 arXiv](https://arxiv.org/abs/2612.16507) • [📥 PDF](https://arxiv.org/pdf/2612.16507)

**💻 Code:** [⭐ Code](https://github.com/Tauhmax/Sibling-Attack) • [⭐ Code](https://github.com/huggingface)

> We identify "lineage-shared vulnerability" in typed decision models: image perturbations crafted on a public sibling adapted from the same checkpoint flip 55.9% of a private target's initially correct decisions, close to the white-box reference (6...

</details>

<details>
<summary><b>12. LiveSpace: Online Spatial Memory and Real-Time Reasoning for Streaming Spatial Intelligence</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Seon Joo Kim, Seoung Wug Oh, yyb8552

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18693) • [📄 arXiv](https://arxiv.org/abs/2612.18693) • [📥 PDF](https://arxiv.org/pdf/2612.18693)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/YoungbeomYoo/LiveSpace)

> How can we enable real-time spatial intelligence from continuous video streams? 👀 🚀 Excited to introduce 𝗟𝗶𝘃𝗲𝗦𝗽𝗮𝗰𝗲: 𝗢𝗻𝗹𝗶𝗻𝗲 𝗦𝗽𝗮𝘁𝗶𝗮𝗹 𝗠𝗲𝗺𝗼𝗿𝘆 𝗮𝗻𝗱 𝗥𝗲𝗮𝗹-𝗧𝗶𝗺𝗲 𝗥𝗲𝗮𝘀𝗼𝗻𝗶𝗻𝗴 𝗳𝗼𝗿 𝗦𝘁𝗿𝗲𝗮𝗺𝗶𝗻𝗴 𝗦𝗽𝗮𝘁𝗶𝗮𝗹 𝗜𝗻𝘁𝗲𝗹𝗹𝗶𝗴𝗲𝗻𝗰𝗲! For wearable AI assistants and embodied agents, s...

</details>

<details>
<summary><b>13. PhysHow: Grounding Procedural Knowledge into Physical Experience</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17324) • [📄 arXiv](https://arxiv.org/abs/2612.17324) • [📥 PDF](https://arxiv.org/pdf/2612.17324)

**💻 Code:** [⭐ Code](https://github.com/PhysHow/PhysHow) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>14. MTVEdit-Bench: Benchmarking Editability and Audio-Visual Quality in Multi-Turn Video Editing</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20174) • [📄 arXiv](https://arxiv.org/abs/2612.20174) • [📥 PDF](https://arxiv.org/pdf/2612.20174)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project Page: https://mtvedit-bench.github.io/ Dataset (MTVEdit-Bench): https://huggingface.co/datasets/lovartai/MTVEdit-Bench Dataset (MTVEdit-Bench-H3): https://huggingface.co/datasets/lovartai/MTVEdit-Bench-H3 Checkpoint (MTVEdit-H3): https://h...

</details>

<details>
<summary><b>15. BiSeek: Repurposing Generative Video--Language Models for Fine-Grained Perception</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Haijun Zhang, Xin Li, Xingsen Huang, Wenzhao Gao, Deshui Miao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20721) • [📄 arXiv](https://arxiv.org/abs/2612.20721) • [📥 PDF](https://arxiv.org/pdf/2612.20721)

**💻 Code:** [⭐ Code](https://github.com/yahooo-m/BiSeek) • [⭐ Code](https://github.com/huggingface)

> 🦉 Introducing BiSeek! Can generative video-language models perform fine-grained video perception without generating an intermediate textual response? BiSeek repurposes native video representations through bidirectional contextualization and struct...

</details>

<details>
<summary><b>16. LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Youngjin Kwon, Sangjin Choi, Seungjae Moon, Jihoon Kim, Sukmin Cho

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20507) • [📄 arXiv](https://arxiv.org/abs/2612.20507) • [📥 PDF](https://arxiv.org/pdf/2612.20507)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> This paper is for efficient serving system supporting adaptive depth LoopLMs.

</details>

<details>
<summary><b>17. EraseAnything: A Unified Video Eraser for Objects and Overlays</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Xin Li, Haijun Zhang, Xingsen Huang, Yun Pei, Deshui Miao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20776) • [📄 arXiv](https://arxiv.org/abs/2612.20776) • [📥 PDF](https://arxiv.org/pdf/2612.20776)

**💻 Code:** [⭐ Code](https://github.com/yahooo-m/EraseAnything) • [⭐ Code](https://github.com/huggingface)

> What should disappear when you select a pedestrian? The mask may miss their shadow. A request to remove subtitles gives no location at all. EraseAnything uses one model and four generation steps for both tasks. It learns from paired clean videos w...

</details>

<details>
<summary><b>18. Thanks for Failing: Better Test-Time Search from Wrong Attempts</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21487) • [📄 arXiv](https://arxiv.org/abs/2612.21487) • [📥 PDF](https://arxiv.org/pdf/2612.21487)

**💻 Code:** [⭐ Code](https://github.com/facebookresearch/flex) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/facebookresearch/FLEx)

> We introduce FLEx (Failure Logit Extrapolation), a training-free decoding method that turns past failures into signals for where not to search. Across 8 models and 6 benchmarks, FLEx improves both test-time search and post-training, achieving up t...

</details>

<details>
<summary><b>19. Flux Learns to Write</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06439) • [📄 arXiv](https://arxiv.org/abs/2612.06439) • [📥 PDF](https://arxiv.org/pdf/2612.06439)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🎨✍️ We turn FLUX.2, a pretrained image generator, into a multimodal reasoner while preserving its image generation capabilities. Multimodal Diffusion Transformers (MM-DiTs) jointly attend to image and text tokens, introducing image-to-text feedbac...

</details>

<details>
<summary><b>20. ArtRL: Adaptively Rewriting Tasks Online for Agentic RL</b> ⭐ 24</summary>

<br/>

**👥 Authors:** Shuhua Yu, Jiacheng Zhu, Fangzhou Zhao, Zhifei Li, Yichuan Wang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21970) • [📄 arXiv](https://arxiv.org/abs/2612.21970) • [📥 PDF](https://arxiv.org/pdf/2612.21970)

**💻 Code:** [⭐ Code](https://github.com/facebookresearch/ArtRL) • [⭐ Code](https://github.com/huggingface)

> What should an agent's experience teach us about the tasks we train it on next? As a policy improves, the same task produces a changing signal: where the agent gets stuck, which skills it has mastered, and which shortcuts it takes. Even when every...

</details>

<details>
<summary><b>21. PreMortem: Predicting the Payoff of Agentic Code Changes</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21234) • [📄 arXiv](https://arxiv.org/abs/2612.21234) • [📥 PDF](https://arxiv.org/pdf/2612.21234)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Autonomous coding and research agents improve programs through iterative experimentation, yet most proposed changes fail to improve the target metric. We investigate whether LLM judges can predict the outcomes of these changes before costly execut...

</details>

<details>
<summary><b>22. SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Zhensu Sun, Jie Yan, Zhehao Yin, yifeilee

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21946) • [📄 arXiv](https://arxiv.org/abs/2612.21946) • [📥 PDF](https://arxiv.org/pdf/2612.21946)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can coding agents that excel on general software benchmarks be trusted in quantitative finance? Unlike general software bugs that crash loudly, quantitative patches often run cleanly yet silently violate mathematical and financial invariants. To c...

</details>

<details>
<summary><b>23. ScaleMore: Scaling Object Motion Representations for Robotic Manipulation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22658) • [📄 arXiv](https://arxiv.org/abs/2612.22658) • [📥 PDF](https://arxiv.org/pdf/2612.22658)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> ScaleMore is a new framework that shifts the focus from pixel generation to spatiotemporal, object-centric motion generation for generalizable object manipulation at scale.

</details>

<details>
<summary><b>24. Valen-Decision-1.5 Technical Report</b> ⭐ 974</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19976) • [📄 arXiv](https://arxiv.org/abs/2612.19976) • [📥 PDF](https://arxiv.org/pdf/2612.19976)

**💻 Code:** [⭐ Code](https://github.com/Valen-Team/Valen) • [⭐ Code](https://github.com/huggingface)

> TL;DR — Valen-Decision-1.5 (0.8B–27B, Apache 2.0) We release Valen-Decision-1.5 , an open family of five fast, non-deliberative ( System One ) multimodal decision models ( 0.8B , 2B , 4B , 9B , 27B ) for text, images, and video. Instead of generat...

</details>

<details>
<summary><b>25. Self-Shot In-Context Learning for Robot-Use Agents</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20074) • [📄 arXiv](https://arxiv.org/abs/2612.20074) • [📥 PDF](https://arxiv.org/pdf/2612.20074)

**💻 Code:** [⭐ Code](https://github.com/ai-nuts/self-shot-code) • [⭐ Code](https://github.com/huggingface)

> General-purpose foundation models can act as robot-use agents that control robots through in-context demonstrations without task-specific training. However, expert demonstrations must be collected for each task and robot, limiting their use when s...

</details>

<details>
<summary><b>26. Irodori-TTS v5 Technical Report</b> ⭐ 1.88k</summary>

<br/>

**👥 Authors:** Chihiro Arata

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20156) • [📄 arXiv](https://arxiv.org/abs/2612.20156) • [📥 PDF](https://arxiv.org/pdf/2612.20156)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Aratako/Irodori-TTS)

> Code: https://github.com/Aratako/Irodori-TTS Model: https://huggingface.co/Aratako/Irodori-TTS-v5-Small

</details>

<details>
<summary><b>27. Dragstrip: Measuring GPU Optimization by Coding Agents as Pass Rates Approach Saturation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21036) • [📄 arXiv](https://arxiv.org/abs/2612.21036) • [📥 PDF](https://arxiv.org/pdf/2612.21036)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> A high pass rate can hide large differences in the speed of generated GPU programs. We introduce Dragstrip, a benchmark that asks coding agents to port 258 OpenMP C++ programs to CUDA. Its public grader checks outputs on hidden inputs and times ea...

</details>

<details>
<summary><b>28. Continual Facial Deepfake Detection Using Relative Representations</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18270) • [📄 arXiv](https://arxiv.org/abs/2612.18270) • [📥 PDF](https://arxiv.org/pdf/2612.18270)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Facial deepfake detection is increasingly challenged by the rapid emergence of new generative models, whose artifacts may differ substantially from those observed during training. While existing detectors often achieve strong closed-set performanc...

</details>

<details>
<summary><b>29. SciSchema.org: A Multidisciplinary Collection of Schemas for Structured Scientific Process Descriptions</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2607.27955) • [📄 arXiv](https://arxiv.org/abs/2607.27955) • [📥 PDF](https://arxiv.org/pdf/2607.27955)

**💻 Code:** [⭐ Code](https://github.com/scischema/awesome-machine-actionable-science) • [⭐ Code](https://github.com/huggingface)

> Imagine asking an AI agent to compare 100 experiments reported across scientific papers. Who decides what the columns of the comparison table should be? 🔬 We introduce SciSchema.org , a collection of 16 expert-curated schemas spanning five scienti...

</details>

<details>
<summary><b>30. Dual Stream Visual Perception for High-Frame-Rate Video Understanding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21727) • [📄 arXiv](https://arxiv.org/abs/2612.21727) • [📥 PDF](https://arxiv.org/pdf/2612.21727)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Mainstream Video Large Language Models (Video-LLMs) rely on a single static image-semantic visual encoder paired with sparse frame sampling. While effective for general scene comprehension, this single-stream paradigm fundamentally struggles with ...

</details>

<details>
<summary><b>31. Direct Text-Driven Humanoid Control as Motion Diffusion</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Huaizu Jiang, Zeyu Han, cr8br0ze

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22772) • [📄 arXiv](https://arxiv.org/abs/2612.22772) • [📥 PDF](https://arxiv.org/pdf/2612.22772)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/neu-3dvi/DIRECT)

> Hi guys, we are releasing DIRECT — Direct Text-Driven Humanoid Control as Motion Diffusion , with code and checkpoints. 🤗 Most text-driven humanoid controllers rely on a separately trained tracking policy. In two-stage pipelines, the tracker execu...

</details>

<details>
<summary><b>32. CG-DIS: Confidence-Gated Dynamic Inference for Energy-Efficient Large Language Models on Consumer Laptops</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Muhammad Adil, Muhammad Uzair, Fuad Al-Yarimi, Sghir Abderrahman, ImAnouar1

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19911) • [📄 arXiv](https://arxiv.org/abs/2612.19911) • [📥 PDF](https://arxiv.org/pdf/2612.19911)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>33. Ego-MINT: Learning Generalist Manipulation Policies from Ego-Centric Human and Robot Data</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Cewu Lu, Panpan Cai, Junxi Lai, Renming Huang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19892) • [📄 arXiv](https://arxiv.org/abs/2612.19892) • [📥 PDF](https://arxiv.org/pdf/2612.19892)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce Ego-MINT, a generalist vision-language-action (VLA) policy trained on 11,128 hours of human and robot data. Ego-MINT learns a shared vocabulary of coarse-to-fine behavior tokens, enabling robots to learn behavioral intent from human v...

</details>

<details>
<summary><b>34. Normal Is Relative: Time-Series Anomaly Detection as In-Context Comparison</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20787) • [📄 arXiv](https://arxiv.org/abs/2612.20787) • [📥 PDF](https://arxiv.org/pdf/2612.20787)

**💻 Code:** [⭐ Code](https://github.com/knoveleng/icad) • [⭐ Code](https://github.com/huggingface)

> Whether a stretch of a time series is anomalous depends on what is normal for the system that produced it. ICAD (In-Context Anomaly Detector) does not learn what is normal: it reads it. A 2.7M-parameter transformer compares a query window with a r...

</details>

<details>
<summary><b>35. Operator Language Model: a world model of PDEs with the precision of numerical solvers</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22806) • [📄 arXiv](https://arxiv.org/abs/2612.22806) • [📥 PDF](https://arxiv.org/pdf/2612.22806)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Today, we introduce 𝗢𝗽𝗲𝗿𝗮𝘁𝗼𝗿 𝗟𝗮𝗻𝗴𝘂𝗮𝗴𝗲 𝗠𝗼𝗱𝗲𝗹 (𝗢𝗟𝗠), a world model for PDEs that reaches the precision of numerical solvers in seconds, even in 3D. Trained with a JEPA, the model directly encodes equations into its latent space. Motivation: In pract...

</details>

<details>
<summary><b>36. How Far Can We Compress? On the Limits of KV Caching for Vision-and-Language Navigation</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yue Zeng, Lizheng Zu, Linrui Xu, Jiabao Wu, asfigh665

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06975) • [📄 arXiv](https://arxiv.org/abs/2612.06975) • [📥 PDF](https://arxiv.org/pdf/2612.06975)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> How much visual memory does a navigation agent really need? Imagine being asked to turn right toward a painting. You need to remember where it hangs. But do you need to remember every brushstroke? We find that visual KV entries can be costly to de...

</details>

<details>
<summary><b>37. Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04027) • [📄 arXiv](https://arxiv.org/abs/2612.04027v3) • [📥 PDF](https://arxiv.org/pdf/2612.04027)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/idiap/optio-audio-jev) • [⭐ Code](https://github.com/QwenAudio/Qwen-Audio-Jev)

> For readers exploring the 50-option setting, we measured the released Qwen-Audio-Jev checkpoints on all 2,000 ESC-50 recordings. We used the same question and 50 labels for each checkpoint, then rotated the options by 25 places. Base kept its top ...

</details>

<details>
<summary><b>38. ReWAM: A Unified Framework for Representation-Centric Analysis of World-Action Modeling</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.22746) • [📄 arXiv](https://arxiv.org/abs/2612.22746) • [📥 PDF](https://arxiv.org/pdf/2612.22746)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/AFARI-Research/ReWAM)

> ReWAM is the first work that unifies multiple world representations, world modeling tasks, and world-action interaction paradigms within the same framework. The ReWAM model is light-weight (698M params) but achieves strong planning performance, re...

</details>

<details>
<summary><b>39. Hierarchical Reinforcement Learning with Temporally-extended Latent Action World Models</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20272) • [📄 arXiv](https://arxiv.org/abs/2612.20272) • [📥 PDF](https://arxiv.org/pdf/2612.20272)

**💻 Code:** [⭐ Code](https://github.com/DanHrmti/TeLAWM) • [⭐ Code](https://github.com/huggingface)

> TL;DR: We propose a temporally-extended latent action model that jointly learns a multi-step action abstraction, a world model conditioned on these actions, and a prior policy, and demonstrate its utility in a hierarchical GCRL framework.

</details>

<details>
<summary><b>40. MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Fei Dou, Jin Lu, Chenxu Zhang, Jiahui Li

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17933) • [📄 arXiv](https://arxiv.org/abs/2612.17933) • [📥 PDF](https://arxiv.org/pdf/2612.17933)

**💻 Code:** [⭐ Code](https://github.com/jimmylihui/MinCPSD) • [⭐ Code](https://github.com/huggingface)

> Code: https://github.com/jimmylihui/MinCPSD Training data: https://huggingface.co/datasets/Jiahuili/MinCPSD

</details>

<details>
<summary><b>41. Stochastic Rounding Enables End-to-End Low-Precision Asynchronous RL</b> ⭐ 0</summary>

<br/>

**👥 Authors:** lbehric

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18291) • [📄 arXiv](https://arxiv.org/abs/2612.18291) • [📥 PDF](https://arxiv.org/pdf/2612.18291)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We RL post-train Inkling 2 Mini end to end in its 4/8-bit release format. With round-to-nearest, none of its 20 billion 4-bit weights change in 250 updates; stochastic rounding at each weight sync fixes this and matches 16-bit training. Standard 1...

</details>

<details>
<summary><b>42. OT-Steering: Inference-time Scaling and Steering of Diffusion Models Via Optimal Transport</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Wenzhe Qian, Yuanchuan Wang, Junyi Zhang, Shizhuo Cheng, qichaowang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16641) • [📄 arXiv](https://arxiv.org/abs/2612.16641) • [📥 PDF](https://arxiv.org/pdf/2612.16641)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> A Geometry-Aware Optimal Transport Framework for Inference-Time Steering of Diffusion and Flow Matching Models

</details>

<details>
<summary><b>43. HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20086) • [📄 arXiv](https://arxiv.org/abs/2612.20086) • [📥 PDF](https://arxiv.org/pdf/2612.20086)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/sciknoworg/HighSchoolBench)

> 🎓 Is your multimodal LLM smarter than a high schooler? And what happens when the exam says “Show your work” ? We introduce HighSchoolBench , a multimodal benchmark comprising 9,856 authentic questions from 24 high-school assessments and competitio...

</details>

<details>
<summary><b>44. Auditing Rank-Based Evaluation with Finite Reference Banks</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Hua Zhou, Qian Kou, Xiaofeng Shi

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.21959) • [📄 arXiv](https://arxiv.org/abs/2612.21959) • [📥 PDF](https://arxiv.org/pdf/2612.21959)

**💻 Code:** [⭐ Code](https://github.com/xiaofengShi/finiterank) • [⭐ Code](https://github.com/huggingface)

> When spatial support is sparse, a rank test can lose precisely the cases a calibrated alternative would reject. We audit finite-bank rank tests via rank symmetry and introduce exact-arithmetic repairs (spatial_rank). On California ETAS (10,000 cat...

</details>

<details>
<summary><b>45. RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ruqiya

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.19103) • [📄 arXiv](https://arxiv.org/abs/2612.19103) • [📥 PDF](https://arxiv.org/pdf/2612.19103)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! I'm the author of RuqLM a controlled scaling study asking what actually improves when you scale a small Arabic language model from scratch at a fixed data budget (76.8M tokens over 50k synthetic MSA stories). Key findings across 5 mod...

</details>

<details>
<summary><b>46. MSP: From Weight-Space Programming to Model-Space Programming for Zero-Gradient Repair of Foundation Models</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Kazunori D Yamada, dengzhe-hou

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.20369) • [📄 arXiv](https://arxiv.org/abs/2612.20369) • [📥 PDF](https://arxiv.org/pdf/2612.20369)

**💻 Code:** [⭐ Code](https://github.com/dengzhe-hou/Model-Space-Programming) • [⭐ Code](https://github.com/huggingface)

> We introduce Model-Space Programming (MSP) for zero-gradient repair of foundation models. MSP-Bench v1 includes 23 tasks that test when a repair requires changes to weights, architecture, or both, and when a model should abstain.

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 46 |
| 📅 Today | [`2026-12-15.json`](data/daily/2026-12-15.json) | 46 |
| 📆 This Week | [`2026-W50.json`](data/weekly/2026-W50.json) | 81 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 769 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-15 | 46 | [View JSON](data/daily/2026-12-15.json) |
| 📄 2026-12-14 | 35 | [View JSON](data/daily/2026-12-14.json) |
| 📄 2026-12-13 | 50 | [View JSON](data/daily/2026-12-13.json) |
| 📄 2026-12-12 | 50 | [View JSON](data/daily/2026-12-12.json) |
| 📄 2026-12-11 | 45 | [View JSON](data/daily/2026-12-11.json) |
| 📄 2026-12-10 | 48 | [View JSON](data/daily/2026-12-10.json) |
| 📄 2026-12-09 | 45 | [View JSON](data/daily/2026-12-09.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W50 | 81 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 769 | [View JSON](data/monthly/2026-12.json) |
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
