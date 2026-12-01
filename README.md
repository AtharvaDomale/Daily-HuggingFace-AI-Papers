<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-79-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8472+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">79</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">108</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">79</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8472+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 01, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?</b> ⭐ 175</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34821) • [📄 arXiv](https://arxiv.org/abs/2611.34821) • [📥 PDF](https://arxiv.org/pdf/2611.34821)

**💻 Code:** [⭐ Code](https://github.com/datamllab/LoopTitan) • [⭐ Code](https://github.com/huggingface)

> Git is the new research paper. Papers (especially, agent → human → paper → human/agent) are lossy and slow for fast-paced ML dev, and am tired of being translator & translation reviewer. Open-source community should change how we share. In the com...

</details>

<details>
<summary><b>2. Skill-Venus: Towards Agent-Oriented Skill Search</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38132) • [📄 arXiv](https://arxiv.org/abs/2611.38132) • [📥 PDF](https://arxiv.org/pdf/2611.38132)

**💻 Code:** [⭐ Code](https://github.com/inclusionAI/Skill-Venus) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/inclusionAI/Skill-Venus/tree/main/training)

> 🔎 Skills are built for agents. We think skill search should be designed around what agents need as they work, and trained on what actually helps them make progress. 🧠 That’s the idea behind Skill-Venus, our open-source framework for agent-oriented...

</details>

<details>
<summary><b>3. EmbodiedExploreGym: Completing Embodied Tasks through Exploration, Interaction, and Memory</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36464) • [📄 arXiv](https://arxiv.org/abs/2611.36464) • [📥 PDF](https://arxiv.org/pdf/2611.36464)

**💻 Code:** [⭐ Code](https://github.com/NJU-LINK/EmbodiedExploreGym) • [⭐ Code](https://github.com/huggingface)

> Multimodal large language models (MLLMs) increasingly serve as embodied brains that plan tasks and invoke tools over extended interactions. Evaluating this role calls for diverse tasks that connect exploration, information acquisition, and subsequ...

</details>

<details>
<summary><b>4. MarrBench: Can Multimodal Agents Solve Classic Vision Tasks?</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38006) • [📄 arXiv](https://arxiv.org/abs/2611.38006) • [📥 PDF](https://arxiv.org/pdf/2611.38006)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/OceanMind-Lab/MarrBench)

> MarrBench tests whether multimodal agents can solve classic computer vision tasks with their own perception. The agent sees the input images only as rendered views, writes a program that draws the result, and that program is re-run without any ima...

</details>

<details>
<summary><b>5. When Does Temporal Grounding Help Video Reasoning?</b> ⭐ 19</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37452) • [📄 arXiv](https://arxiv.org/abs/2611.37452) • [📥 PDF](https://arxiv.org/pdf/2611.37452)

**💻 Code:** [⭐ Code](https://github.com/shuyansy/TGR-Reliance) • [⭐ Code](https://github.com/huggingface)

> Does temporal grounding actually help video reasoning? We take a deep dive into this question and uncover a surprising gap: today's video reasoning models point to where the evidence is, then barely rely on it when answering. We expose this with R...

</details>

<details>
<summary><b>6. DriveStreamBench: Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video</b> ⭐ 23</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40972) • [📄 arXiv](https://arxiv.org/abs/2611.40972) • [📥 PDF](https://arxiv.org/pdf/2611.40972)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/AMAP-ML/DriveStreamBench)

> Hi everyone! We are glad to share DriveStreamBench (accepted at NeurIPS 2026 Evaluations & Datasets Track ), a benchmark for user-conditioned watch-and-notify in streaming driving video. Most driving VLM benchmarks focus on offline, reactive QA ov...

</details>

<details>
<summary><b>7. Eidetic Code World Model</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.28878) • [📄 arXiv](https://arxiv.org/abs/2611.28878) • [📥 PDF](https://arxiv.org/pdf/2611.28878)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Gabrielinger/Eidetic-Code-World-Model)

> No abstract available.

</details>

<details>
<summary><b>8. Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41909) • [📄 arXiv](https://arxiv.org/abs/2611.41909) • [📥 PDF](https://arxiv.org/pdf/2611.41909)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/KlingAIResearch/Semantic-Forcing)

> TL;DR: Semantic Forcing enables users to generate a continuous video stream in real time and guide its evolution with new text instructions at any time. It couples an autoregressive LM planner for online visual semantic planning with a causal DiT ...

</details>

<details>
<summary><b>9. AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt?</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38800) • [📄 arXiv](https://arxiv.org/abs/2611.38800) • [📥 PDF](https://arxiv.org/pdf/2611.38800)

**💻 Code:** [⭐ Code](https://github.com/InfRec-Cardinal/AAAWorld) • [⭐ Code](https://github.com/huggingface)

> We gave GPT-6 Astra the same strategy-game prompt in two coding environments. Both games passed all six functional checks. The automated checklist scored them 90.0 and 87.7 out of 100. Players rated one at 48.0% of the reference game’s quality and...

</details>

<details>
<summary><b>10. Mundo: Towards Customizable World Models</b> ⭐ 345</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37932) • [📄 arXiv](https://arxiv.org/abs/2611.37932) • [📥 PDF](https://arxiv.org/pdf/2611.37932)

**💻 Code:** [⭐ Code](https://github.com/Luo-Yihang/Mundo) • [⭐ Code](https://github.com/huggingface)

> Towards Customizable World Models.

</details>

<details>
<summary><b>11. Native Scalable Memory Models with Transformers</b> ⭐ 13</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37432) • [📄 arXiv](https://arxiv.org/abs/2611.37432) • [📥 PDF](https://arxiv.org/pdf/2611.37432)

**💻 Code:** [⭐ Code](https://github.com/hustvl/MeT) • [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>12. Bowerbird: Evolving and Internalizing Behavioral Strategies for Long-Horizon Visual Coding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37943) • [📄 arXiv](https://arxiv.org/abs/2611.37943) • [📥 PDF](https://arxiv.org/pdf/2611.37943)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 💡 When a coding agent successfully builds a website, which steps are worth learning from? In our pilot study, 62.8% of successful full-stack runs included an edit that caused a previously passed check to fail. 🌟 That observation motivated Bowerbir...

</details>

<details>
<summary><b>13. ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent</b> ⭐ 78</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36517) • [📄 arXiv](https://arxiv.org/abs/2611.36517) • [📥 PDF](https://arxiv.org/pdf/2611.36517)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/OpenMOSS/MOSS-ZETA)

> We're excited to release the technical report of ZETA (Zeroth Embodied Task Agent) , our real-time game agent! In frontier AAA games, the action space is much more complicated as in gatcha games. ZETA interacts with actual game environments at 5 H...

</details>

<details>
<summary><b>14. GuaVAE: Guidance-Aligned End-to-End VAE Training for Latent Diffusion</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Aibek Alanov, Andrey Chugunov, maksim64

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41506) • [📄 arXiv](https://arxiv.org/abs/2611.41506) • [📥 PDF](https://arxiv.org/pdf/2611.41506)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a diffusion transformer (DiT) teach a VAE to produce better latents for image generation? GuaVAE uses CFG-enhanced intermediate features from a pretrained DiT to tune the VAE. Scaling up the DiTs helps the VAE learn an even better latent space...

</details>

<details>
<summary><b>15. LiveCue: Your VLM Is Secretly a Proactive Streaming Assistant</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40933) • [📄 arXiv](https://arxiv.org/abs/2611.40933) • [📥 PDF](https://arxiv.org/pdf/2611.40933)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 👀 Can a general-purpose vision-language model watch a live video stream and know when to speak up, without any additional training? We built LiveCue to find out. Give it a request once, and it uses a frozen VLM to follow the stream, track what it ...

</details>

<details>
<summary><b>16. Native Position Reindexing for Sparse Attention</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37952) • [📄 arXiv](https://arxiv.org/abs/2611.37952) • [📥 PDF](https://arxiv.org/pdf/2611.37952)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Tencent-Hunyuan/RiRoPE)

> Native Position Reindexing for Sparse Attention jointly trains sparse attention with budget-bounded position reindexing (RiRoPE), keeping relative distances within the attention budget rather than full-sequence length to improve long-context model...

</details>

<details>
<summary><b>17. Vision in the Era of Agents: Toward Recursive Self-Improvement</b> ⭐ 55</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41879) • [📄 arXiv](https://arxiv.org/abs/2611.41879) • [📥 PDF](https://arxiv.org/pdf/2611.41879)

**💻 Code:** [⭐ Code](https://github.com/heshuting555/Awesome-Visual-Agent) • [⭐ Code](https://github.com/huggingface)

> 🔭 Visual agents are no longer fixed pipelines. They perceive, act, receive feedback, and increasingly improve from their own experience. But "self-improving" means very different things across papers, so we wrote a survey to sort it out. 🧩 We view...

</details>

<details>
<summary><b>18. ThinkerBell: Understanding Before Generation for Track-Conditioned Video Motion Editing</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40295) • [📄 arXiv](https://arxiv.org/abs/2611.40295) • [📥 PDF](https://arxiv.org/pdf/2611.40295)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> ThinkerBell interprets sparse point tracks in the context of a source video and an editing instruction, then uses that understanding to guide how objects or the camera move in the edited video.

</details>

<details>
<summary><b>19. LiT: Towards Efficient Training for Continual Learning Intelligence</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41224) • [📄 arXiv](https://arxiv.org/abs/2611.41224) • [📥 PDF](https://arxiv.org/pdf/2611.41224)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/declare-lab/LiT)

> We show that random sparse updating can provide a better training result for continual learning than LoRA

</details>

<details>
<summary><b>20. Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40926) • [📄 arXiv](https://arxiv.org/abs/2611.40926) • [📥 PDF](https://arxiv.org/pdf/2611.40926)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Solving a geometry problem from a diagram requires a model to connect the conditions stated in the question with the spatial relationships shown in the figure. In Youtu-VL 2.0, we explore an architectural question behind that ability. Which comput...

</details>

<details>
<summary><b>21. EmbodiedBrain: 3D Visual Harness for Embodied Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39655) • [📄 arXiv](https://arxiv.org/abs/2611.39655) • [📥 PDF](https://arxiv.org/pdf/2611.39655)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! What should an embodied agent see, remember, and do when its task spans multiple rooms and goals? We introduce EmbodiedBrain, a 3D visual harness that connects observations, memory, and actions in a shared spatial workspace. A frozen ...

</details>

<details>
<summary><b>22. PAN 2: Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning</b> ⭐ 118</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38268) • [📄 arXiv](https://arxiv.org/abs/2611.38268) • [📥 PDF](https://arxiv.org/pdf/2611.38268)

**💻 Code:** [⭐ Code](https://github.com/vllm-project/vllm-omni/blob/main/recipes/IFM/PAN2.md) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ifm-ai/PAN2)

> We built PAN 2, an foundation world model for physical intelligence. PAN 2 is an open source model: its model weights, training, and inference code are all publicly available. Model Weights : https://huggingface.co/IFM/PAN2 Training Code : https:/...

</details>

<details>
<summary><b>23. Edits Without Abilities: Weight-Space Programming on a Small Vision-Language Model</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39858) • [📄 arXiv](https://arxiv.org/abs/2611.39858) • [📥 PDF](https://arxiv.org/pdf/2611.39858)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/misraj-ai/wsp-vlm)

> We test weight-space programming on VLM. We've used Claude to edit the Qwen3.5 model weights without gradient descent; Claude was able to increase the model's performance on English OCR on Omnibench by 40%, and for foreign languages like Arabic ha...

</details>

<details>
<summary><b>24. FrontierVideo: Benchmarking Coding Agents for Professional Video Production</b> ⭐ 214</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39988) • [📄 arXiv](https://arxiv.org/abs/2611.39988) • [📥 PDF](https://arxiv.org/pdf/2611.39988)

**💻 Code:** [⭐ Code](https://github.com/FrontierVideo/FrontierVideo) • [⭐ Code](https://github.com/huggingface)

> A code-to-video benchmark based on object-level verification.

</details>

<details>
<summary><b>25. RoboRecast: Intent-Preserving Demonstration Augmentation via Diagnosis-Driven Optimization</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.32622) • [📄 arXiv](https://arxiv.org/abs/2611.32622) • [📥 PDF](https://arxiv.org/pdf/2611.32622)

**💻 Code:** [⭐ Code](https://github.com/zju3dv/RoboRecast) • [⭐ Code](https://github.com/huggingface)

> Through diagnosis-driven optimization, RoboRecast augments real-world human and robot demonstrations for new layouts, objects, and robots while preserving task intent. Our project page includes side-by-side comparisons of source demonstrations and...

</details>

<details>
<summary><b>26. Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation</b> ⭐ 156</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.31098) • [📄 arXiv](https://arxiv.org/abs/2611.31098) • [📥 PDF](https://arxiv.org/pdf/2611.31098)

**💻 Code:** [⭐ Code](https://github.com/real2worlds2real/real2worlds2real) • [⭐ Code](https://github.com/huggingface)

> We introduce a self-improving agentic Real2Sim2Real framework that turns an RGB input into diverse, physically executable simulation worlds and generalizable real-robot policies: Agentic Real → Worlds : Reconstructs a digital twin, checks visual &...

</details>

<details>
<summary><b>27. Harness^2: Building Robotic Harnesses with a VLM Harness for Fine-Grained Manipulation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41846) • [📄 arXiv](https://arxiv.org/abs/2611.41846) • [📥 PDF](https://arxiv.org/pdf/2611.41846)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Harness^2: Building Robotic Harnesses with a VLM Harness for Fine-Grained Manipulation

</details>

<details>
<summary><b>28. Ref-Renderer: Beyond Geometric Proxies for Appearance-Aware Video Worlds</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41277) • [📄 arXiv](https://arxiv.org/abs/2611.41277) • [📥 PDF](https://arxiv.org/pdf/2611.41277)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> ref-renderer

</details>

<details>
<summary><b>29. Progress-Aware On-Policy Distillation for Multimodal Agents</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40952) • [📄 arXiv](https://arxiv.org/abs/2611.40952) • [📥 PDF](https://arxiv.org/pdf/2611.40952)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We gave forward and reverse KL a shift schedule. Each turn, we check whether the agent is making progress, then decide which one clocks in. Turns out, our little model really stepped up. Simple idea, carefully worked-out details and thorough testi...

</details>

<details>
<summary><b>30. ReSQue: Representative Surrogate Query for Streaming Video KV Cache Compression</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41446) • [📄 arXiv](https://arxiv.org/abs/2611.41446) • [📥 PDF](https://arxiv.org/pdf/2611.41446)

**💻 Code:** [⭐ Code](https://github.com/KAIST-Visual-AI-Group/ReSQue) • [⭐ Code](https://github.com/huggingface)

> ReSQue: Representative Surrogate Query for Streaming Video KV Cache Compression Authors: Daehyeon Choi, Sangwoo Youn, Chanho Park, Jaihoon Kim, Phillip Y. Lee, Byung-Kwan Lee, Minhyuk Sung Affiliation: KAIST, NVIDIA Project Page: https://resque-st...

</details>

<details>
<summary><b>31. ANON: Asymmetric and Narrated Outward-expansion Network for Photo Composition Repair</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Yu-Lun Liu, Chih-Heng Chang, Chia-Che Chang, Yuan-Kang Lee, BrianChen54923

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37640) • [📄 arXiv](https://arxiv.org/abs/2611.37640) • [📥 PDF](https://arxiv.org/pdf/2611.37640)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/BrianChen1120/ANON)

> Cropping inward can't recover a subject that's already cut off by the frame. ANON reads a badly framed photo, explains why the framing fails, and decides how far to expand each of the four sides; any outpainter then fills the new canvas. Inference...

</details>

<details>
<summary><b>32. Kiln: Asynchronous Flow for Artist Mesh Generation, Editing, and Refinement</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37349) • [📄 arXiv](https://arxiv.org/abs/2611.37349) • [📥 PDF](https://arxiv.org/pdf/2611.37349)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Introducing Kiln, a generative model for artist-style meshes that you can edit and refine locally. A mesh is rarely finished on the first pass. An artist might add a hat to a character, rebuild a patch of poorly connected faces, or make a lighter ...

</details>

<details>
<summary><b>33. RoboAgentLab: A Taxonomy and Open Research Platform for Agentic Robotics Across Acting, Building, and Evolving</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39431) • [📄 arXiv](https://arxiv.org/abs/2611.39431) • [📥 PDF](https://arxiv.org/pdf/2611.39431)

**💻 Code:** [⭐ Code](https://github.com/RoboAgentLab/awesome-agentic-robotics) • [⭐ Code](https://github.com/RoboAgentLab/RoboAgentLab) • [⭐ Code](https://github.com/huggingface)

> RoboAgentLab: a taxonomy and an open research platform for agentic robotics, where foundation-model agents do more than execute tasks and also build and improve robot code and capabilities. We organize the field around three roles an agent can tak...

</details>

<details>
<summary><b>34. IdeaReward: Benchmarking and Training Reward Models for Research Idea Generation</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36487) • [📄 arXiv](https://arxiv.org/abs/2611.36487) • [📥 PDF](https://arxiv.org/pdf/2611.36487)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/THU-KEG/IdeaReward)

> Research idea generation aims to produce research ideas that can be developed into publication-worthy research projects. However, as large language model (LLM)-based systems generate research ideas at scale, the central bottleneck shifts from prod...

</details>

<details>
<summary><b>35. IrisMix: Compositional Makeup Transfer and Editing with Layered Diffusion</b> ⭐ 13</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35956) • [📄 arXiv](https://arxiv.org/abs/2611.35956) • [📥 PDF](https://arxiv.org/pdf/2611.35956)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ming053l/IrisMix)

> IrisMix makes makeup transfer compositional and editable by keeping makeup as an explicit layer inside a diffusion model. One FLUX.2 [klein] 4B transformer decomposes each reference photo into a bare face and a reusable makeup layer, then renders ...

</details>

<details>
<summary><b>36. Adversarial Procedural Modeling: Learning Programs for Building Interiors</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40922) • [📄 arXiv](https://arxiv.org/abs/2611.40922) • [📥 PDF](https://arxiv.org/pdf/2611.40922)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Don't Generate Scenes, Generate the Generator: Agents Learn a Program That Builds Thousands of Furnished Homes. New SOTA on complete-home generation. Most agentic 3D scene generators refine one scene at a time in a slow, expensive LLM loop. We fli...

</details>

<details>
<summary><b>37. When to Respond, Where to Ground: Streaming 3D Affordance Grounding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34067) • [📄 arXiv](https://arxiv.org/abs/2611.34067) • [📥 PDF](https://arxiv.org/pdf/2611.34067)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Given a continuous RGB-D stream and a language request, streaming 3D affordance grounding requires an agent to decide when to respond and where to locate the requested functional part using only observations available so far. Existing 3D affordanc...

</details>

<details>
<summary><b>38. Sharing Corrections across Tasks: A Study of Generalizable Action Editing for Pretrained Robot Policies</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38517) • [📄 arXiv](https://arxiv.org/abs/2611.38517) • [📥 PDF](https://arxiv.org/pdf/2611.38517)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! I'm one of the authors of this work. Online action-editing methods refine frozen robot policies effectively, but are usually trained one task at a time. We study whether one shared editor trained across many tasks can generalize to ed...

</details>

<details>
<summary><b>39. Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Zefeng He, Xiaoyang Chen, Yunkai Chai, Tong Zhu, zdh2026

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39694) • [📄 arXiv](https://arxiv.org/abs/2611.39694) • [📥 PDF](https://arxiv.org/pdf/2611.39694)

**💻 Code:** [⭐ Code](https://github.com/ddshif/TALA) • [⭐ Code](https://github.com/huggingface)

> 12x KV cache compression, 28.4% FLOPs reduction, with equivalent or higher performance compared with the  looped transformer baseline. All the magic comes from sharing the latent.

</details>

<details>
<summary><b>40. Acting on Recorded Events: Agentic Viewpoint Authoring via Dynamic Target Grounding and Correction</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40544) • [📄 arXiv](https://arxiv.org/abs/2611.40544) • [📥 PDF](https://arxiv.org/pdf/2611.40544)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We study intent-driven viewpoint authoring, in which users take a monocular recording and a filming instruction as input and produce a camera trajectory with a new video of the same event.

</details>

<details>
<summary><b>41. VimRobo: Empowering Spatio-Temporal Reasoning over Long-Horizon Embodied Experience via In-Context Scene Relation Reconstruction</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37268) • [📄 arXiv](https://arxiv.org/abs/2611.37268) • [📥 PDF](https://arxiv.org/pdf/2611.37268)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/AtomRecur/VimRobo)

> Remembering and recalling memories with strong temporal and spatial associations has long been an essential task for robots. Code: https://github.com/AtomRecur/VimRobo

</details>

<details>
<summary><b>42. Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40408) • [📄 arXiv](https://arxiv.org/abs/2611.40408) • [📥 PDF](https://arxiv.org/pdf/2611.40408)

**💻 Code:** [⭐ Code](https://github.com/namespace-ERI/FrontierSD) • [⭐ Code](https://github.com/huggingface)

> FrontierSD Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation Teach at the current bottleneck. Revisit it as the agent learns. FrontierSD combines frontier localization , hindsight ...

</details>

<details>
<summary><b>43. Granite Docling V2: Technical Report</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37727) • [📄 arXiv](https://arxiv.org/abs/2611.37727) • [📥 PDF](https://arxiv.org/pdf/2611.37727)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We release Granite Docling V2, two compact open vision-language models (2B and 500M, Apache 2.0) that convert a document page into DocLang in a single pass: an open markup that keeps every element's type, position on the page and reading order, in...

</details>

<details>
<summary><b>44. SE-JEPA: Self-Evolving Latent World Models</b> ⭐ 6</summary>

<br/>

**👥 Authors:** Bin Li, Haotian Pu, Jiacheng Zhou, Tu Yiyang, Chen Lin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39434) • [📄 arXiv](https://arxiv.org/abs/2611.39434) • [📥 PDF](https://arxiv.org/pdf/2611.39434)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Celveen/SE-JEPA)

> No abstract available.

</details>

<details>
<summary><b>45. Metacognitive Unison Self-Evolution</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38731) • [📄 arXiv](https://arxiv.org/abs/2611.38731) • [📥 PDF](https://arxiv.org/pdf/2611.38731)

**💻 Code:** [⭐ Code](https://github.com/AgentEvolution-MUSE/MUSE) • [⭐ Code](https://github.com/huggingface)

> 133 pages, 21 figures, 35 tables, project page: https://agentevolution-muse.github.io/

</details>

<details>
<summary><b>46. RAR^2: Reliability-Aware Rubrics as Rewards for Reinforcement Learning</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Hao Ma, Zongwei Li, Xiong Kuang, Yufei Huang, Zhangyue Yin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39795) • [📄 arXiv](https://arxiv.org/abs/2611.39795) • [📥 PDF](https://arxiv.org/pdf/2611.39795)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> LLMs are increasingly deployed across open-ended tasks, where high-quality outputs must satisfy multiple, task-specific criteria. Rubric-based evaluation makes these criteria explicit and is used to assess complex outputs in specialized, high-stak...

</details>

<details>
<summary><b>47. TransHarness: From Benchmark Overfitting to Transferable Harness Evolution</b> ⭐ 28</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.33757) • [📄 arXiv](https://arxiv.org/abs/2611.33757) • [📥 PDF](https://arxiv.org/pdf/2611.33757)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/hustvl/TransHarness)

> Can coding-agent harnesses improve on tasks outside their evolution benchmark? TransHarness learns when and how to intervene by comparing successful and failed runs of the same source task. Using 300 trajectories per configuration from an independ...

</details>

<details>
<summary><b>48. Clipstral: Image, Video, and Multilingual Text Embedder</b> ⭐ 20</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40240) • [📄 arXiv](https://arxiv.org/abs/2611.40240) • [📥 PDF](https://arxiv.org/pdf/2611.40240)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/mistral/mistral-multimodal-embed)

> Mistral Multimodal Embed, aka Clipstral, is a powerful 1.2B-parameter open-weight multimodal model that unifies images, videos, and multilingual text into a shared embedding space, outperforming larger models in zero-shot image and video retrieval...

</details>

<details>
<summary><b>49. Art2Sim: Learning Physically Executable Full-Body Humanoid Interaction with Articulated Objects from Video Priors</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41803) • [📄 arXiv](https://arxiv.org/abs/2611.41803) • [📥 PDF](https://arxiv.org/pdf/2611.41803)

**💻 Code:** [⭐ Code](https://github.com/AlvinYH/Art2Sim) • [⭐ Code](https://github.com/huggingface)

> Can a humanoid learn to open a door or pull a drawer from video? We introduce Art2Sim, a video-to-physics pipeline for whole-body humanoid manipulation. Given a monocular interaction video and a matching articulated 3D asset, Art2Sim reconstructs ...

</details>

<details>
<summary><b>50. Beyond Task Success: A Tool-Use Agent Efficiency Benchmark</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38972) • [📄 arXiv](https://arxiv.org/abs/2611.38972) • [📥 PDF](https://arxiv.org/pdf/2611.38972)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SeerRay-Lab/TAE-Bench)

> Datasets: https://huggingface.co/datasets/SeerRay-Lab/TAE-Bench

</details>

<details>
<summary><b>51. Tracing LLM Bias across Training: an Empirical Study on Bias Emergence, Training Configurations, and Mechanisms</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41054) • [📄 arXiv](https://arxiv.org/abs/2611.41054) • [📥 PDF](https://arxiv.org/pdf/2611.41054)

**💻 Code:** [⭐ Code](https://github.com/notrandomath/bias-across-training) • [⭐ Code](https://github.com/huggingface)

> When and how do LLMs acquire social biases, and can post-training alignment effectively mitigate them? Through a large-scale empirical study of 780+ model checkpoints, 10 random seeds, and 25 pre-training data recipes, we trace the emergence, evol...

</details>

<details>
<summary><b>52. Privileged Teachers Were Never About Teaching Knowledge:They Were Thinking Switches All Along</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38946) • [📄 arXiv](https://arxiv.org/abs/2611.38946) • [📥 PDF](https://arxiv.org/pdf/2611.38946)

**💻 Code:** [⭐ Code](https://github.com/qiangqiang-he/thinking-switches) • [⭐ Code](https://github.com/huggingface)

> I am a co-author of this paper. My name is Qiangqiang He, and I am listed as an author in the original arXiv submission. I am requesting to verify my authorship and associate this paper with my Hugging Face account ( @ qqiang ).

</details>

<details>
<summary><b>53. TERZI: Three-dimensional Garment Generation and Retargeting via Optimization-free Inference</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38028) • [📄 arXiv](https://arxiv.org/abs/2611.38028) • [📥 PDF](https://arxiv.org/pdf/2611.38028)

**💻 Code:** [⭐ Code](https://github.com/emirhanbilgic/TERZI) • [⭐ Code](https://github.com/huggingface)

> From a single image and an estimated body, TERZI generates separate, image-aligned 3D garment meshes, one per garment or the whole outfit, in just 1 second. The same model also retargets garments directly to new bodies and poses, without skinning ...

</details>

<details>
<summary><b>54. RxnPFN: Towards Universal Training-free Prediction of Reaction Properties from Enantioselectivity to Yield</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38505) • [📄 arXiv](https://arxiv.org/abs/2611.38505) • [📥 PDF](https://arxiv.org/pdf/2611.38505)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Choosing a chiral catalyst for a new substrate is usually an exercise in analogy. Each measurement costs a synthesis and chiral analysis, so a screen rarely yields more than a few dozen enantioselectivities before a decision is needed, while the l...

</details>

<details>
<summary><b>55. Long-horizon Compositional Manipulation via Meta-Network Dynamic Adaptation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37211) • [📄 arXiv](https://arxiv.org/abs/2611.37211) • [📥 PDF](https://arxiv.org/pdf/2611.37211)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> VLA policies learn skills as entangled behaviors inside one parameter set, so new long-horizon compositions remain hard: the policy must work out which skills are needed, in which order, and when to switch. SPELL moves composition into weight spac...

</details>

<details>
<summary><b>56. From Knowing to Judging Temporal Relations in Video LLM-as-a-Judge via Self-Generated Comparisons</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41711) • [📄 arXiv](https://arxiv.org/abs/2611.41711) • [📥 PDF](https://arxiv.org/pdf/2611.41711)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>57. Less Is More: Semantic Curation of Earth Observation Data for Self-Supervised Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41412) • [📄 arXiv](https://arxiv.org/abs/2611.41412) • [📥 PDF](https://arxiv.org/pdf/2611.41412)

**💻 Code:** [⭐ Code](https://github.com/gastruc/GeoSelect) • [⭐ Code](https://github.com/huggingface)

> Earth-observation (EO) foundation models are pretrained on large satellite archives with substantial spatial redundancy. While these archives are often sampled using hand-designed geographic and metadata-based rules, they are rarely curated semant...

</details>

<details>
<summary><b>58. MoTA: Moment-Tilted Attention for Looped Transformers</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jiajun Zhang, Xiaomian Kang, Yu Li, Bingke Zhu, Long Qian

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39477) • [📄 arXiv](https://arxiv.org/abs/2611.39477) • [📥 PDF](https://arxiv.org/pdf/2611.39477)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce Moment-Tilted Attention (MoTA), which uses the same attention weights to retrieve content and write a compact target for the next loop. To guide the next read, MoTA uses soft moment matching to move the attention-weighted mean of lear...

</details>

<details>
<summary><b>59. Eureka: Lean Proofs as a Public Research Service</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41292) • [📄 arXiv](https://arxiv.org/abs/2611.41292) • [📥 PDF](https://arxiv.org/pdf/2611.41292)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/by-eureka/eureka)

> EUREKA is a public service that completes proofs in Lean. It runs an open-weight model, DeepSeek-V4.1-Flash, with no task-specific training, on research computing at the Texas Advanced Computing Center (TACC). A proof is returned after an independ...

</details>

<details>
<summary><b>60. RELAY: Readout-Driven Early Stopping and Visual Relay for Multimodal Multi-Agent Reasoning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37149) • [📄 arXiv](https://arxiv.org/abs/2611.37149) • [📥 PDF](https://arxiv.org/pdf/2611.37149)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Multi-agent collaboration has become an effective test-time paradigm for complex reasoning in vision–language models (VLMs), yet existing methods execute a fixed chain of agents on every input regardless of question difficulty. On easy multimodal ...

</details>

<details>
<summary><b>61. PRFT: Prefix Rejection Fine-Tuning for Multimodal Reasoning Distillation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37223) • [📄 arXiv](https://arxiv.org/abs/2611.37223) • [📥 PDF](https://arxiv.org/pdf/2611.37223)

**💻 Code:** [⭐ Code](https://github.com/showlab/PRFT) • [⭐ Code](https://github.com/huggingface)

> In multimodal reasoning distillation, post-training methods such as supervised fine-tuning (SFT) enable a student visionlanguage model (VLM) to learn stronger reasoning capabilities from a teacher model. However, on complex figures, teacher trajec...

</details>

<details>
<summary><b>62. Mixture of Looped Modalities</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41582) • [📄 arXiv](https://arxiv.org/abs/2611.41582) • [📥 PDF](https://arxiv.org/pdf/2611.41582)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Mixture-of-Transformers unties weights across modalities, and looped transformers make depth dynamic, but every modality still shares one loop count. MoLo unties depth as well, giving each modality its own loop along a continuous flow, so one chec...

</details>

<details>
<summary><b>63. Measure Then Revise: Budgeted Compute Routers From a Harness Self-Improvement Loop</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Saroj Pradhan, Tanya Sah, Harshul Jain, Dolly Sah, Tanmay Sah

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39968) • [📄 arXiv](https://arxiv.org/abs/2611.39968) • [📥 PDF](https://arxiv.org/pdf/2611.39968)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone, sharing our paper on automated harness self-improvement around a frozen open-weight executor ( openai/gpt-oss-120b ) on tau-bench. Most self-improving agent loops report gains without separating search tasks from unseen test tasks, tr...

</details>

<details>
<summary><b>64. What Compact MoE Models Reveal About Coding Harnesses</b> ⭐ 0</summary>

<br/>

**👥 Authors:** pzarzycki

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38385) • [📄 arXiv](https://arxiv.org/abs/2611.38385) • [📥 PDF](https://arxiv.org/pdf/2611.38385)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Switching coding harnesses can help one model and hurt another. On the same 411 issues, Qwen solved more with SWE-agent than with mini-SWE-agent, and Nemotron solved fewer. A leaderboard built with one harness can therefore point to a different mo...

</details>

<details>
<summary><b>65. Scaffold3D: SfM-Conditioned Pointmap Prediction for Multi-View 3D Reconstruction</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41905) • [📄 arXiv](https://arxiv.org/abs/2611.41905) • [📥 PDF](https://arxiv.org/pdf/2611.41905)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Scaffold3D turns an SfM “scaffold” (cameras + 3D points) into patch-aligned point tokens and injects them into the image-token decoder for more accurate multi-view 3D reconstruction.

</details>

<details>
<summary><b>66. Beyond Hierarchical Alignment: Distilling Teacher Diversity for Brain Visual Decoding</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Mei Wang, Chen Wei, Jiayu Zuo, Peng Jiang, LidongYang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.36444) • [📄 arXiv](https://arxiv.org/abs/2611.36444) • [📥 PDF](https://arxiv.org/pdf/2611.36444)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi, first author here. BHA distils four vision teachers (OpenCLIP, DFN, MAE and DINOv2) into a brain encoder and keeps them apart instead of fusing them into one target, so each teacher has its own prediction space and a learned gate composes thei...

</details>

<details>
<summary><b>67. Semantic Detour Flow: Pixel Diffusion that Decides Semantics First</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Quyen Tran, Duc Vu, Anh Nguyen, Tuan Pham, quandao10

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38522) • [📄 arXiv](https://arxiv.org/abs/2611.38522) • [📥 PDF](https://arxiv.org/pdf/2611.38522)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/quandao10/detour-flow)

> Diffusion models trained in semantic latent spaces converge much faster than pixel-space models, but rely on decoders that limit fine details. We attribute this gap to the denoising target at high noise: the posterior mean of pixels is blurry, whe...

</details>

<details>
<summary><b>68. Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38504) • [📄 arXiv](https://arxiv.org/abs/2611.38504) • [📥 PDF](https://arxiv.org/pdf/2611.38504)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/yihuaihong/manifolds)

> Interpretability has found that language models represent concepts on manifolds, such as a helix for numbers. We turn these findings into a training technique, manifold pretraining engineering: an auxiliary loss that pulls each item's representati...

</details>

<details>
<summary><b>69. LandV: Multimodal World Modeling for Autonomous Driving via Modality-Aligned Asymmetric Dual-Stream Architecture</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Mofan Zhou, Yimeng Li, Zhanjie Zhang, Chen Liu, Jiasong Feng

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38945) • [📄 arXiv](https://arxiv.org/abs/2611.38945) • [📥 PDF](https://arxiv.org/pdf/2611.38945)

**💻 Code:** [⭐ Code](https://github.com/fjscfy/LandV) • [⭐ Code](https://github.com/huggingface)

> Joint video-LiDAR generation is essential for multimodal driving world models to simulate dynamic scenes with consistent visual and geometric observations. However, existing approaches either compromise modality-specific modeling through shared ge...

</details>

<details>
<summary><b>70. Osler: Open Medical Decision Models and MedDecide-Bench</b> ⭐ 2</summary>

<br/>

**👥 Authors:** abhinand

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39842) • [📄 arXiv](https://arxiv.org/abs/2611.39842) • [📥 PDF](https://arxiv.org/pdf/2611.39842)

**💻 Code:** [⭐ Code](https://github.com/abhinand5/MedDecide) • [⭐ Code](https://github.com/huggingface)

> Osler is a pair of open JEV-style decision models for medicine (9B and 4B). Instead of generating text, they score a fixed set of options (2 to 255) in a single forward pass and return calibrated probabilities, at about 30 ms per item. Some result...

</details>

<details>
<summary><b>71. Universal Procedural Boundary Decision Map: Constant-Storage Real-Time Edge Triage Across Heterogeneous Domains</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2609.25498) • [📄 arXiv](https://arxiv.org/abs/2609.25498) • [📥 PDF](https://arxiv.org/pdf/2609.25498)

**💻 Code:** [⭐ Code](https://github.com/pCwOrM/werr) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/pCwOrM/answerr)

> 📢 Author Clarification: Updated Abstract, Public JevBench Labeling & Werracle EVM Release Authors: Volkan Dağlı ( @ pCwOrM @ pCwOrM ), Dr. Zerrin Dağlı, Dağhan Dağlı Lead Author Correspondence: ask@answerr.me / pcworm@pcworm.net Platform & Live Te...

</details>

<details>
<summary><b>72. Orbital Error Dynamics: Self-Organized Boundary Surfing, Heavy-Tailed Stochastic Escape, and Adaptive Gradient Gating in Zero-Storage Procedural Neural Synthesis</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2609.30115) • [📄 arXiv](https://arxiv.org/abs/2609.30115) • [📥 PDF](https://arxiv.org/pdf/2609.30115)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> OED v4.0 (synchronized with FNS v4.0, arXiv:2611.32393) explores how a 24-byte procedural seed can adapt during streaming updates without storing weight tensors: keeping evolution on a smooth boundary corridor, escaping flat interior traps with he...

</details>

<details>
<summary><b>73. TeleMedBench: Evaluating Clinical Agents in Interactive Online Consultations</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38796) • [📄 arXiv](https://arxiv.org/abs/2611.38796) • [📥 PDF](https://arxiv.org/pdf/2611.38796)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! I'm one of the authors of TeleMedBench, excited to share our work here. Most medical benchmarks test static QA or isolated turns, so we built TeleMedBench (996 cases, including a 579-case public split) to evaluate clinical agents acro...

</details>

<details>
<summary><b>74. HumanDec: Are System One Decision Models Better Predictors of Human Visual Choices?</b> ⭐ 0</summary>

<br/>

**👥 Authors:** dengzhe-hou

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41675) • [📄 arXiv](https://arxiv.org/abs/2611.41675) • [📥 PDF](https://arxiv.org/pdf/2611.41675)

**💻 Code:** [⭐ Code](https://github.com/dengzhe-hou/HumanDec) • [⭐ Code](https://github.com/huggingface)

> Can a vision model predict the specific mistakes people make on degraded images? HumanDec compares two pairs of base and System One decision checkpoints before and after training on human choices. On ImageNet16H, human-choice training more often m...

</details>

<details>
<summary><b>75. Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Jinglin Cao, Lukun He, Xinyue Wang, Kun Zhou, Songyao-Jin

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37247) • [📄 arXiv](https://arxiv.org/abs/2611.37247) • [📥 PDF](https://arxiv.org/pdf/2611.37247)

**💻 Code:** [⭐ Code](https://github.com/Songyao-Jin/less-fusion-same-action) • [⭐ Code](https://github.com/huggingface)

> 🚀 Excited to share our new paper, Less Fusion, Same Action ! Do pretrained robot policies really need dense expert connectivity across all Transformer layers during downstream adaptation? We systematically investigate expert connectivity redundanc...

</details>

<details>
<summary><b>76. LensLapse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41539) • [📄 arXiv](https://arxiv.org/abs/2611.41539) • [📥 PDF](https://arxiv.org/pdf/2611.41539)

**💻 Code:** [⭐ Code](https://github.com/iamtatsuki05/lenslapse) • [⭐ Code](https://github.com/huggingface)

> AACL-IJCNLP2026 Demo

</details>

<details>
<summary><b>77. What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.41554) • [📄 arXiv](https://arxiv.org/abs/2611.41554) • [📥 PDF](https://arxiv.org/pdf/2611.41554)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/iamtatsuki05/MIREI)

> EACL2027 Main

</details>

<details>
<summary><b>78. Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability?</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38097) • [📄 arXiv](https://arxiv.org/abs/2611.38097) • [📥 PDF](https://arxiv.org/pdf/2611.38097)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Yangxinyee/steering-out-of-the-loop)

> Author here. Our contribution is the beyond-reach test, a way to tell whether an intervention on a looping reasoning model adds problems it can newly solve or only releases ability it already had. It pools the unedited model's decoding reach under...

</details>

<details>
<summary><b>79. Teaching Students to Stand on Their Own: Distilling Vision Foundation Models for Fine-Grained Few-Shot Class-Incremental Learning</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.33749) • [📄 arXiv](https://arxiv.org/abs/2611.33749) • [📥 PDF](https://arxiv.org/pdf/2611.33749)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce STAND, a method for distilling vision foundation models into lightweight students for fine-grained few-shot class-incremental learning.

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 79 |
| 📅 Today | [`2026-12-01.json`](data/daily/2026-12-01.json) | 79 |
| 📆 This Week | [`2026-W48.json`](data/weekly/2026-W48.json) | 108 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 79 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-01 | 79 | [View JSON](data/daily/2026-12-01.json) |
| 📄 2026-11-30 | 29 | [View JSON](data/daily/2026-11-30.json) |
| 📄 2026-11-29 | 22 | [View JSON](data/daily/2026-11-29.json) |
| 📄 2026-11-28 | 22 | [View JSON](data/daily/2026-11-28.json) |
| 📄 2026-11-27 | 13 | [View JSON](data/daily/2026-11-27.json) |
| 📄 2026-11-26 | 30 | [View JSON](data/daily/2026-11-26.json) |
| 📄 2026-11-25 | 34 | [View JSON](data/daily/2026-11-25.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W48 | 108 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |
| 📅 2026-W45 | 107 | [View JSON](data/weekly/2026-W45.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 79 | [View JSON](data/monthly/2026-12.json) |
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
