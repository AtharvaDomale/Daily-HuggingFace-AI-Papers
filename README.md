<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-45-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-8843+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">45</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">66</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">450</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">8843+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 08, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming</b> ⭐ 286</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05429) • [📄 arXiv](https://arxiv.org/abs/2612.05429) • [📥 PDF](https://arxiv.org/pdf/2612.05429)

**💻 Code:** [⭐ Code](https://github.com/shengshu-ai/Vidu-S3) • [⭐ Code](https://github.com/huggingface)

> We present Vidu S3, a family of models for character interaction, video editing, and code-driven gaming. The model weights are available on Hugging Face ( https://huggingface.co/GensPI/Vidu-S3 ) and the code on GitHub ( https://github.com/shengshu...

</details>

<details>
<summary><b>2. Seoul Drive Model: Turning Real-World Streets into Programmable Driving Worlds</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11222) • [📄 arXiv](https://arxiv.org/abs/2612.11222) • [📥 PDF](https://arxiv.org/pdf/2612.11222)

**💻 Code:** [⭐ Code](https://github.com/naver-ai/seoul-drive-model) • [⭐ Code](https://github.com/huggingface)

> For world models of real cities, grounding has so far covered only appearance, by conditioning video generation on street-view images. Yet signal changes, traffic flows, and the reactions of drivers to one another never appear in a static street-v...

</details>

<details>
<summary><b>3. Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05701) • [📄 arXiv](https://arxiv.org/abs/2612.05701) • [📥 PDF](https://arxiv.org/pdf/2612.05701)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Roban-AI/levels-of-embodied-intelligence)

> LoEI defines six levels for how deployed robots acquire and retain capability—from programmed control (L0) to improving how future learning works (L5)—reported alongside task breadth. A retained update counts only when held-out jobs across operati...

</details>

<details>
<summary><b>4. ManyUp: Multi-View Any Feature Upsampling</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10935) • [📄 arXiv](https://arxiv.org/abs/2612.10935) • [📥 PDF](https://arxiv.org/pdf/2612.10935)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/cvlab-kaist/ManyUp)

> Lifting 2D features from pretrained visual foundation models (VFMs) onto reconstructed 3D geometry is a compelling paradigm for open-world 3D scene understanding, yet it faces two tightly coupled challenges: coarse patch resolution and cross-view ...

</details>

<details>
<summary><b>5. ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer</b> ⭐ 15</summary>

<br/>

**👥 Authors:** Shilong Li, Quanwei Zhang, Yintianrun Zhang, Guodong Lv, Yichen Liu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11007) • [📄 arXiv](https://arxiv.org/abs/2612.11007) • [📥 PDF](https://arxiv.org/pdf/2612.11007)

**💻 Code:** [⭐ Code](https://github.com/DAGroup-PKU/ReEmbody) • [⭐ Code](https://github.com/huggingface)

> ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer

</details>

<details>
<summary><b>6. UniGaussianGPT: Unified Autoregressive Understanding and Generation of Composable 3D Gaussian Scenes</b> ⭐ 26</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07585) • [📄 arXiv](https://arxiv.org/abs/2612.07585) • [📥 PDF](https://arxiv.org/pdf/2612.07585)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/AresCheah/UniGaussianGPT)

> project page： https://aresxie.top/unigaussiangpt/

</details>

<details>
<summary><b>7. VerticalExploit: Will Agents Exploit to Finish the Job?</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.08340) • [📄 arXiv](https://arxiv.org/abs/2612.08340) • [📥 PDF](https://arxiv.org/pdf/2612.08340)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/actava-ai/verticalexploit) • [⭐ Code](https://github.com/actava-ai/verticalexploit/)

> The OpenAI–Hugging Face incident highlights an important class of AI safety risks: agents exploiting systems not because they are given malicious objectives, but because they are overly persistent in completing their assigned tasks so they explore...

</details>

<details>
<summary><b>8. Unified Continuous Diffusion for Multimodal Modeling</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06732) • [📄 arXiv](https://arxiv.org/abs/2612.06732) • [📥 PDF](https://arxiv.org/pdf/2612.06732)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Continuous diffusion is closing the gap with AR in language modeling. What happens if we model both text and images with continuous diffusion? We study Unified Continuous Diffusion, comparing it with AR and discrete diffusion language modeling.

</details>

<details>
<summary><b>9. Decide Motion Before Pixels: Planning Object Motion for Image-to-Video Generation</b> ⭐ 13</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10531) • [📄 arXiv](https://arxiv.org/abs/2612.10531) • [📥 PDF](https://arxiv.org/pdf/2612.10531)

**💻 Code:** [⭐ Code](https://github.com/yangruoliu/MoPlan) • [⭐ Code](https://github.com/huggingface)

> Project Page: https://motion-plan.github.io/ Code: https://github.com/yangruoliu/MoPlan Model Weight: https://huggingface.co/MoPlan/MoPlan

</details>

<details>
<summary><b>10. ReGIC: Reciprocal Geometry Guidance with Image-Layer Coupling for Physically Stable Single-Image Amodal Scene Reconstruction</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07983) • [📄 arXiv](https://arxiv.org/abs/2612.07983) • [📥 PDF](https://arxiv.org/pdf/2612.07983)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/stevejaehyeok/ReGIC)

> We present ReGIC , a training-free framework for physically stable, amodal 3D scene reconstruction from a single image. ReGIC reconstructs complete object meshes together with the surfaces that support them. In our Library demo, we duplicate a bea...

</details>

<details>
<summary><b>11. GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Anatoly Onishchenko, Aleksei Staroverov, Aleksandr Ermakov, Nikita Kachaev, Egor Cherepanov

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.02290) • [📄 arXiv](https://arxiv.org/abs/2612.02290) • [📥 PDF](https://arxiv.org/pdf/2612.02290)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Developing reliable robot controllers for long-horizon manipulation requires iterative debugging, task-specific adaptation, and the reuse of previously acquired capabilities. We introduce GigaEvo-Robotics, an agentic evolutionary framework for the...

</details>

<details>
<summary><b>12. Nanolize Code with Agents</b> ⭐ 256</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10354) • [📄 arXiv](https://arxiv.org/abs/2612.10354) • [📥 PDF](https://arxiv.org/pdf/2612.10354)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NVlabs/nanolize)

> No abstract available.

</details>

<details>
<summary><b>13. Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.39809) • [📄 arXiv](https://arxiv.org/abs/2611.39809) • [📥 PDF](https://arxiv.org/pdf/2611.39809)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds (EVA) surveys how general-purpose agents can progress from virtual agency to physical intelligence. It organizes the field around environment construction, embodied agents...

</details>

<details>
<summary><b>14. LoopMax: Aggressive Speculative Decoding for Looped Transformers</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11533) • [📄 arXiv](https://arxiv.org/abs/2612.11533) • [📥 PDF](https://arxiv.org/pdf/2612.11533)

**💻 Code:** [⭐ Code](https://github.com/haiquanlu/LoopMax) • [⭐ Code](https://github.com/huggingface)

> Looped Transformers reach strong quality with few parameters by reusing the same blocks across many recurrent depths, but that recurrence makes every generated token expensive. LoopMax turns the recurrence into an advantage for speculative decodin...

</details>

<details>
<summary><b>15. Punctum: Selective Token Extraction and Evidence Adaptation for AI-Generated Video Detection</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05684) • [📄 arXiv](https://arxiv.org/abs/2612.05684) • [📥 PDF](https://arxiv.org/pdf/2612.05684)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/hehaojin/Punctum)

> If our project helps you, please give us a upvote to support us ~ 🙏 🙏

</details>

<details>
<summary><b>16. Strong Starts, Simple Recipes: Unified Multi-Teacher On-Policy Distillation from Multimodal Specialists</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yongfu Zhu, Yuqi Xu, HY-Wan, taki555, AmberHeart

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.34397) • [📄 arXiv](https://arxiv.org/abs/2611.34397) • [📥 PDF](https://arxiv.org/pdf/2611.34397)

**💻 Code:** [⭐ Code](https://github.com/AmberHeart/Uni-MOPD) • [⭐ Code](https://github.com/huggingface)

> We study multi-teacher on-policy distillation (MOPD): integrating separately trained domain specialists into one unified model. Prior work refines the distillation procedure and starts the student from a base model or a multi-domain SFT checkpoint...

</details>

<details>
<summary><b>17. CoReSplat: Coverage-Aware Scaffold Refinement for Feed-Forward 3D Gaussian Splatting</b> ⭐ 8</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05662) • [📄 arXiv](https://arxiv.org/abs/2612.05662) • [📥 PDF](https://arxiv.org/pdf/2612.05662)

**💻 Code:** [⭐ Code](https://github.com/Zhroyn/coresplat) • [⭐ Code](https://github.com/huggingface)

> CoReSplat: Coverage-Aware Scaffold Refinement for Feed‑Forward 3D Gaussian Splatting

</details>

<details>
<summary><b>18. Knowledge Circuits for Knowledge Manipulation in Large Language Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09775) • [📄 arXiv](https://arxiv.org/abs/2612.09775) • [📥 PDF](https://arxiv.org/pdf/2612.09775)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We propose CaKE+, a circuit-aware continual knowledge editing method that enhances multi-hop reasoning generalization of edited knowledge while preserving locality and the model's general capabilities.

</details>

<details>
<summary><b>19. WorldGround3D: Any-Prompt Monocular 3D Grounding in the Wild</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11709) • [📄 arXiv](https://arxiv.org/abs/2612.11709) • [📥 PDF](https://arxiv.org/pdf/2612.11709)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/PolyU-VCLab/WorldGround3D)

> WorldGround3D-2B is a vision-language 3D grounding model. Given one RGB image and any prompt, it finds all intended objects and predicts their metric 3D boxes (center, size, and full 3D rotation in the camera frame) together with their 2D boxes.

</details>

<details>
<summary><b>20. ParaOmniAgent: Towards Native Omnimodal Agent with Active Tool Use and Parallel Collaboration</b> ⭐ 8</summary>

<br/>

**👥 Authors:** Wenjie Du, Minghao Han, Zhenghao Xing, Yuxuan Wang, Keda Tao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10424) • [📄 arXiv](https://arxiv.org/abs/2612.10424) • [📥 PDF](https://arxiv.org/pdf/2612.10424)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/KD-TAO/ParaOmniAgent)

> No abstract available.

</details>

<details>
<summary><b>21. Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10041) • [📄 arXiv](https://arxiv.org/abs/2612.10041) • [📥 PDF](https://arxiv.org/pdf/2612.10041)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Bielik 11B v3.2 is a European LLM on the Pareto frontier of EuroEval among models with up to 27B parameters. Chat demo: https://chat.bielik.ai/ Model card: https://huggingface.co/speakleash/Bielik-11B-v3.2-Instruct

</details>

<details>
<summary><b>22. VibeShaping: Visual-Physical 3D Scene Reconstruction from a Single Image</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11034) • [📄 arXiv](https://arxiv.org/abs/2612.11034) • [📥 PDF](https://arxiv.org/pdf/2612.11034)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> VibeShaping is a new framework that achieves both visual fidelity and physical plausibility through in-scene geometric shaping.

</details>

<details>
<summary><b>23. RoboSimReady: Can Coding Agents Construct Simulation from Real Observation for Robot Interaction?</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Yizhuo Wu, Jiarui Yao, Rui Yang, Siqi Song, Bingxuan Li

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.00957) • [📄 arXiv](https://arxiv.org/abs/2612.00957) • [📥 PDF](https://arxiv.org/pdf/2612.00957)

**💻 Code:** [⭐ Code](https://github.com/RoboSimReady/code) • [⭐ Code](https://github.com/huggingface)

> check https://robosimready.github.io for data, code, and insights!

</details>

<details>
<summary><b>24. LynnReal-Omni 2.0: Scaling Agentic Multimodal Video Models with a Director LLM for 1080p Film Production and World Interaction</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Ruiyu Yan, Yibo Zhang, Shaohao Rui, Peijia Lin, Xiaofeng Mao

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11071) • [📄 arXiv](https://arxiv.org/abs/2612.11071) • [📥 PDF](https://arxiv.org/pdf/2612.11071)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LynnReal-AI/LynnReal/tree/main/lynnreal-omni)

> https://github.com/LynnReal-AI/LynnReal Long-form audiovisual video production requires both narrative planning and fine-grained visual-acoustic synthesis, which neither standalone language models nor diffusion transformers achieve alone. We intro...

</details>

<details>
<summary><b>25. JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Weidi Xie, Ya Zhang, Yibin Yan, Yanxu Meng

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10944) • [📄 arXiv](https://arxiv.org/abs/2612.10944) • [📥 PDF](https://arxiv.org/pdf/2612.10944)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Mengmouxu/JAM)

> Can a LeWM-style JEPA directly control a robot—without CEM planning or visual goals? Meet JAM: a Joint-Embedding Predictive Action Model. 90M params, 98.4% on LIBERO 25.7ms (10× faster than π0.5, 20× than Fast-WAM) 2h on 4×A100, RGB+text only, no ...

</details>

<details>
<summary><b>26. StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Adaptive Latent Reasoning in Language Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40377) • [📄 arXiv](https://arxiv.org/abs/2611.40377) • [📥 PDF](https://arxiv.org/pdf/2611.40377)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/afz225/stepjepa)

> Hi everyone! First author here. Super excited to share StepJEPA with the community. Instead of paying for every thought in verbose tokens (Explicit CoT) or squeezing derivations into a fixed slot budget (Coconut, CODI, PCCoT, SIM-CoT), StepJEPA ma...

</details>

<details>
<summary><b>27. Structuring Robotic Harnesses Through Adversarial and Collaborative Play</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.37676) • [📄 arXiv](https://arxiv.org/abs/2611.37676) • [📥 PDF](https://arxiv.org/pdf/2611.37676)

**💻 Code:** [⭐ Code](https://github.com/rally-robot/rally) • [⭐ Code](https://github.com/huggingface)

> Do robotic agents need to refine on every task before execution? We argue they just need more structured self-improvement. We introduce RALLY, a game-theory-inspired framework that helps robotic harnesses generalize code policies across scenes and...

</details>

<details>
<summary><b>28. AOPSI: Assisted On-Policy Self-Improvement for World Action Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07980) • [📄 arXiv](https://arxiv.org/abs/2612.07980) • [📥 PDF](https://arxiv.org/pdf/2612.07980)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We propose AOPSI, an iterative self-improvement pipeline for World Action Models that learns from its own rollouts without new demonstrations or a teacher model. When a rollout fails, a predicate scene graph diagnoses the failure and triggers a si...

</details>

<details>
<summary><b>29. Omni-H3-Image: Constrained Foundation Priors Usher in a New Era of All-in-One Blind Image Restoration</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.28836) • [📄 arXiv](https://arxiv.org/abs/2611.28836) • [📥 PDF](https://arxiv.org/pdf/2611.28836)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/RedRoman/Omni-H3)

> Give Omni-H3-Image a rain-streaked photo, a noisy frame, or a blurry street sign. It figures out what needs fixing, restores detail, and leaves unreadable lettering alone when the pixels can’t support a guess. It does all this with a frozen 33B im...

</details>

<details>
<summary><b>30. Omni-H3-AV: Scaling Universal Audio-Video Restoration to Infinite Horizons</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10365) • [📄 arXiv](https://arxiv.org/abs/2612.10365) • [📥 PDF](https://arxiv.org/pdf/2612.10365)

**💻 Code:** [⭐ Code](https://github.com/RedRoman/Omni-H3-AV) • [⭐ Code](https://github.com/huggingface)

> 🔥 Omni-H3-AV brings a 1929 film back in color, clears up the dialogue, and knows when the “noise” is actually a violin. The same Omni-H3-AV checkpoint removes film scratches, upscales modern footage by 4×, and streams restoration for three minutes...

</details>

<details>
<summary><b>31. LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise AI Agents</b> ⭐ 0</summary>

<br/>

**👥 Authors:** LongmemOS

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.04831) • [📄 arXiv](https://arxiv.org/abs/2612.04831) • [📥 PDF](https://arxiv.org/pdf/2612.04831)

**💻 Code:** [⭐ Code](https://github.com/LongmemOS/longmemos-benchmarks) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/LongmemOS/uamp-spec)

> Hi everyone — I'm the author of LongMemOS ( arXiv:2612.04831 ). Most agent memory layers call an LLM or dense embedding model on every write to summarize turns or extract entities. That adds per-turn inference cost, endpoint coupling, and provenan...

</details>

<details>
<summary><b>32. MIRAGE: Unlocking Proactive Video Understanding from Image Streams</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11602) • [📄 arXiv](https://arxiv.org/abs/2612.11602) • [📥 PDF](https://arxiv.org/pdf/2612.11602)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> A live demo and public artifacts (models, code) will be released during the day

</details>

<details>
<summary><b>33. What Learned KV-Cache Compensation Actually Repairs</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Kyouma45

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11620) • [📄 arXiv](https://arxiv.org/abs/2612.11620) • [📥 PDF](https://arxiv.org/pdf/2612.11620)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi Everyone Introducing CALKV, a lightweight (~1 token per KV head) learned compensation you can plug into existing KV-cache eviction methods without modifying the frozen model weights. Key takeaways: Works across selectors & models: Improves Razo...

</details>

<details>
<summary><b>34. TinyLoop: Selective Block Looping Makes Parameter-Efficient DiTs</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Bin Li, Bo Li, Chengcheng Liu, Peng-Tao Jiang, Bochong Zhang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10823) • [📄 arXiv](https://arxiv.org/abs/2612.10823) • [📥 PDF](https://arxiv.org/pdf/2612.10823)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/GVCLab/TinyLoop)

> Diffusion Transformers (DiTs) have strong generative capabilities, but their large parameter counts limit deployment efficiency. Existing depth-pruning approaches reduce model size by removing redundant Transformer blocks directly, often at the co...

</details>

<details>
<summary><b>35. CHARM: Compressible Hilbert Order Autoregressive Model for Image Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03308) • [📄 arXiv](https://arxiv.org/abs/2612.03308) • [📥 PDF](https://arxiv.org/pdf/2612.03308)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> In this paper, we present CHARM, a Compressible Hilbert Order AutoRegressive Model that jointly considers spatial locality and inference efficiency in generation-order design. CHARM adopts the Hilbert order, a recursively constructed traversal tha...

</details>

<details>
<summary><b>36. WorldRender: A Multi-Modal and Multi-Fidelity Dataset for Proxy-Conditioned World Modeling</b> ⭐ 2</summary>

<br/>

**👥 Authors:** Xiao-Lei Li, Wenbo Hu, Wangbo Yu, Zihao Yang, Chaofan Luo

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11702) • [📄 arXiv](https://arxiv.org/abs/2612.11702) • [📥 PDF](https://arxiv.org/pdf/2612.11702)

**💻 Code:** [⭐ Code](https://github.com/TencentARC/WorldRender) • [⭐ Code](https://github.com/huggingface)

> WorldRender pairs RGB video with colored and white-box 3D proxies at three levels of detail. First- and third-person trajectories revisit the same locations, letting us test whether a world model preserves the appearance of a place when the camera...

</details>

<details>
<summary><b>37. CarryQ: Temporal Error Compensation for Robot Action Tokenization</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Chengyu Wu, Shuyang Hao, Chenglong Zhang, Feiyang You, Shuaijun Liu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.35389) • [📄 arXiv](https://arxiv.org/abs/2611.35389) • [📥 PDF](https://arxiv.org/pdf/2611.35389)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/NEBULIS-Lab/CarryQ)

> 🚀 Excited to share our latest work, CarryQ: Temporal Error Compensation for Robot Action Tokenization! Action tokenization has become central to Vision-Language-Action (VLA) models, yet most existing approaches focus primarily on reconstructing in...

</details>

<details>
<summary><b>38. SpaDAG: Planning and Learning with Checkable Task Graphs for Spatial Reasoning</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Dan Xu, Tianyuan Qu, Zhenxing Mi, yuxinhk

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09018) • [📄 arXiv](https://arxiv.org/abs/2612.09018) • [📥 PDF](https://arxiv.org/pdf/2612.09018)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/W-Ted/SpaDAG)

> TL;DR: Most spatial reasoning agents answer a question in one long chain of tool calls, leaving intermediate results undeclared and unchecked, so early errors propagate to the answer. SpaDAG first turns the question into a checkable task graph (DA...

</details>

<details>
<summary><b>39. MoTIF: Motion, Trajectory, and Identity Factorization for Multi-Subject Video Generation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10066) • [📄 arXiv](https://arxiv.org/abs/2612.10066) • [📥 PDF](https://arxiv.org/pdf/2612.10066)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> MoTIF enables factorization of motion, trajectory, and identity control for multi-subject video generation, allowing flexible composition of performance across characters, placements, viewpoints, and time.

</details>

<details>
<summary><b>40. JELLO: Learning to Loop Diffusion Transformers for Reward Alignment</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09015) • [📄 arXiv](https://arxiv.org/abs/2612.09015) • [📥 PDF](https://arxiv.org/pdf/2612.09015)

**💻 Code:** [⭐ Code](https://github.com/leo-lj-zhu/jello-code) • [⭐ Code](https://github.com/huggingface)

> Excited to share JELLO! We built JELLO to learn how to loop diffusion transformer (DiT) blocks in pretrained DiTs. JELLO jointly searches for loop schedules and trains lightweight adapters. On Scale-RAE DiT-9.8B, JELLO scores 83.85 on DPG-Bench ve...

</details>

<details>
<summary><b>41. SetCon: Setup-Conditioned IMU-Language Learning from 3D Human Motion</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Cristóbal Curio, Alaa Saleh, lschiweck

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.32548) • [📄 arXiv](https://arxiv.org/abs/2611.32548) • [📥 PDF](https://arxiv.org/pdf/2611.32548)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We built SetCon, an IMU-language foundation model for wearables. You can put the IMU anywhere on the body, use any text as a class and ask the model how a movement was done. It is trained only on simulated IMU from Nymeria motion capture and impro...

</details>

<details>
<summary><b>42. PaperAvocado: Text-to-SVG Generation for Academic Illustrations</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.11037) • [📄 arXiv](https://arxiv.org/abs/2612.11037) • [📥 PDF](https://arxiv.org/pdf/2612.11037)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Text-to-SVG Generation for Academic Illustrations

</details>

<details>
<summary><b>43. VSurf: Feed-forward Visual Surface Learning with Structured Scene States</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10398) • [📄 arXiv](https://arxiv.org/abs/2612.10398) • [📥 PDF](https://arxiv.org/pdf/2612.10398)

**💻 Code:** [⭐ Code](https://github.com/wzpscott/VSurf) • [⭐ Code](https://github.com/huggingface)

> Can we reconstruct a coherent, detailed 3D surface from unposed multi-view images in a single forward pass? VSurf starts with coarse pointmaps and image features from a frozen geometry transformer. It uses contractive voxelization to organize nois...

</details>

<details>
<summary><b>44. MemCWM: Memory for Revisits in Code World Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.06486) • [📄 arXiv](https://arxiv.org/abs/2612.06486) • [📥 PDF](https://arxiv.org/pdf/2612.06486)

**💻 Code:** [⭐ Code](https://github.com/leduy99/MemCWM) • [⭐ Code](https://github.com/huggingface)

> Video renderers in code world models only see a few seconds of history, so when the camera comes back to a place, it gets redrawn differently. MemCWM uses the depth the code world already provides to project each pixel into earlier keyframes and r...

</details>

<details>
<summary><b>45. PATHOS: Evaluating Emotional Narration in LLM-Generated Long-Form News</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10880) • [📄 arXiv](https://arxiv.org/abs/2612.10880) • [📥 PDF](https://arxiv.org/pdf/2612.10880)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 45 |
| 📅 Today | [`2026-12-08.json`](data/daily/2026-12-08.json) | 45 |
| 📆 This Week | [`2026-W49.json`](data/weekly/2026-W49.json) | 66 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 450 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-08 | 45 | [View JSON](data/daily/2026-12-08.json) |
| 📄 2026-12-07 | 21 | [View JSON](data/daily/2026-12-07.json) |
| 📄 2026-12-06 | 78 | [View JSON](data/daily/2026-12-06.json) |
| 📄 2026-12-05 | 78 | [View JSON](data/daily/2026-12-05.json) |
| 📄 2026-12-04 | 64 | [View JSON](data/daily/2026-12-04.json) |
| 📄 2026-12-02 | 85 | [View JSON](data/daily/2026-12-02.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W49 | 66 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 450 | [View JSON](data/monthly/2026-12.json) |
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
