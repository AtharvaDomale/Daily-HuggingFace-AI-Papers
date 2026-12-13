<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-50-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9081+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">50</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">304</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">688</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9081+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 13, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications</b> ⭐ 218</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17181) • [📄 arXiv](https://arxiv.org/abs/2612.17181) • [📥 PDF](https://arxiv.org/pdf/2612.17181)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Halley-Lab/Awesome-3D-Coding)

> 🚀 The First survey dedicated to 3D Coding: turning 3D worlds into executable programs! 🤝 Jointly released by 21 institutions & 29 researchers : Halley-Lab · THU · PKU · USTC · CUHK-SZ · HKU · HKUST · ZJU · NJU · RUC · PolyU · ICT-CAS · UIUC · UCLA...

</details>

<details>
<summary><b>2. Object Anchor:Scaling Instance-Centric Generative Video Rendering</b> ⭐ 15</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14777) • [📄 arXiv](https://arxiv.org/abs/2612.14777) • [📥 PDF](https://arxiv.org/pdf/2612.14777)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/GenuX-Tech/ObjectAnchor)

> Object Anchor uses persistent object-level anchors to improve consistency across viewpoints and time in generative video rendering. The project page includes the full demo, model weights, and the HyperScene dataset: https://genuxtech.com/research/...

</details>

<details>
<summary><b>3. Understanding and Harnessing Latent Knowledge in Large Foundation Models</b> ⭐ 22</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17246) • [📄 arXiv](https://arxiv.org/abs/2612.17246) • [📥 PDF](https://arxiv.org/pdf/2612.17246)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/muzishen/Awesome-Latent-Knowledge)

> Ask a vision–language model which side of a book a cup is on. It answers correctly. Now swap the two objects and ask again. Does its answer follow the image? A single correct answer leaves that question open. Our survey uses examples like this to ...

</details>

<details>
<summary><b>4. PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17172) • [📄 arXiv](https://arxiv.org/abs/2612.17172) • [📥 PDF](https://arxiv.org/pdf/2612.17172)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/Coder)

> Robot-use agents must reconcile two seemingly competing objectives: real-time execution and open-world generalization. We observe that the need for explicit reasoning is intrinsically tied to text-based action representation. Things become differe...

</details>

<details>
<summary><b>5. Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation</b> ⭐ 2.97k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15631) • [📄 arXiv](https://arxiv.org/abs/2612.15631) • [📥 PDF](https://arxiv.org/pdf/2612.15631)

**💻 Code:** [⭐ Code](https://github.com/QwenLM/Qwen-SVG) • [⭐ Code](https://github.com/huggingface)

> A central challenge in multimodal intelligence is semantic alignment across modalities. Language conveys explicit meaning through symbols, vision records changes in space and time as pixels, and audio captures acoustic dynamics as waveforms. Visua...

</details>

<details>
<summary><b>6. Beyond Motion Copying: Instruction-Guided Character Animation via Instruction Contrast</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15464) • [📄 arXiv](https://arxiv.org/abs/2612.15464) • [📥 PDF](https://arxiv.org/pdf/2612.15464)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! Imagine giving a character animation model a clip of Michael Jackson doing the moonwalk and saying, “Same footwork, but keep your hands on your hips.” That’s the idea behind EditAnimate. You pick a character photo, borrow the moves fr...

</details>

<details>
<summary><b>7. StruC: Structured SVG Generation via Contour Latent Flow</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15910) • [📄 arXiv](https://arxiv.org/abs/2612.15910) • [📥 PDF](https://arxiv.org/pdf/2612.15910)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Structured SVG generation from images

</details>

<details>
<summary><b>8. MiDiVLA: Pretraining Vision-Language-Action Models with Multi-Scale Decoupled Latent Actions from Internet Videos</b> ⭐ 28</summary>

<br/>

**👥 Authors:** Huan Wang, Shuo Yang, SizheZhao, hzxie, zhaoweiyu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16918) • [📄 arXiv](https://arxiv.org/abs/2612.16918) • [📥 PDF](https://arxiv.org/pdf/2612.16918)

**💻 Code:** [⭐ Code](https://github.com/Weiyu0726/MiDiVLA) • [⭐ Code](https://github.com/huggingface)

> Project Page: https://weiyu0726.github.io/midivla/ GitHub: https://github.com/Weiyu0726/MiDiVLA

</details>

<details>
<summary><b>9. Code as Pixels: Language Model Programs for Better Image Diffusion</b> ⭐ 258</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17346) • [📄 arXiv](https://arxiv.org/abs/2612.17346) • [📥 PDF](https://arxiv.org/pdf/2612.17346)

**💻 Code:** [⭐ Code](https://github.com/Hongyang-Du/code_as_pixels) • [⭐ Code](https://github.com/huggingface)

> We beat Nano Banana 2, GPT Image2, with TTS (Test Time Scaling) we beat Nano Banana 3!

</details>

<details>
<summary><b>10. Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15230) • [📄 arXiv](https://arxiv.org/abs/2612.15230) • [📥 PDF](https://arxiv.org/pdf/2612.15230)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! 👋 We’re excited to share our latest paper. 📄 Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement TL;DR SearchEvo automatically refines a web search agent’s harness over successive practice runs wh...

</details>

<details>
<summary><b>11. Can Coding Agents Build Search Engines?</b> ⭐ 36</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16984) • [📄 arXiv](https://arxiv.org/abs/2612.16984) • [📥 PDF](https://arxiv.org/pdf/2612.16984)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/VectorSpaceLab/Search-Engine-Bench)

> 📄 Daily Papers: https://huggingface.co/papers/2612.16984 📄 Paper: https://arxiv.org/abs/2612.16984 🌐 Homepage & Leaderboard: https://search-engine-bench.github.io 💻 GitHub: https://github.com/VectorSpaceLab/Search-Engine-Bench

</details>

<details>
<summary><b>12. JoyAI-Retail-VL: E-Commerce Native Multimodal Foundation Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16321) • [📄 arXiv](https://arxiv.org/abs/2612.16321) • [📥 PDF](https://arxiv.org/pdf/2612.16321)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We present JoyAI-Retail-VL , a family of e-commerce-native multimodal foundation models designed to balance general visual understanding, domain-specific expertise, and inference efficiency. The model family includes three variants: a 27B Dense fl...

</details>

<details>
<summary><b>13. MobileRUA: An Agent Framework for Household Mobile Manipulation</b> ⭐ 44</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14377) • [📄 arXiv](https://arxiv.org/abs/2612.14377) • [📥 PDF](https://arxiv.org/pdf/2612.14377)

**💻 Code:** [⭐ Code](https://github.com/kaname-madoka18/MobileRUA) • [⭐ Code](https://github.com/huggingface)

> This is an automated message from the Librarian Bot . I found the following papers similar to this paper. The following papers were recommended by the Semantic Scholar API Large Multimodal Models for Direct Robot Control: GPT-6 as a Beginning (202...

</details>

<details>
<summary><b>14. Causal Self Forcing: Causal Teachers Beat Bidirectional Teachers in Interactive Video Model Distillation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.38678) • [📄 arXiv](https://arxiv.org/abs/2611.38678) • [📥 PDF](https://arxiv.org/pdf/2611.38678)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> TL;DR: Causal teachers can beat bidirectional teachers in interactive video distillation. Because a DMD teacher only scores rather than samples, Causal Self Forcing (CSF) has a Diffusion-Forcing teacher score on-policy student rollouts under heavi...

</details>

<details>
<summary><b>15. Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval</b> ⭐ 25</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17335) • [📄 arXiv](https://arxiv.org/abs/2612.17335) • [📥 PDF](https://arxiv.org/pdf/2612.17335)

**💻 Code:** [⭐ Code](https://github.com/cvlab-kaist/ReMemSplat) • [⭐ Code](https://github.com/huggingface)

> ReMemSplat: Retrieval from Token Memory for Gaussian Splatting Streaming feed-forward 3D Gaussian Splatting enables scalable reconstruction of long sequences and scene updates by processing a stream of input images. However, existing methods predi...

</details>

<details>
<summary><b>16. H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection</b> ⭐ 37</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14489) • [📄 arXiv](https://arxiv.org/abs/2612.14489) • [📥 PDF](https://arxiv.org/pdf/2612.14489)

**💻 Code:** [⭐ Code](https://github.com/Intellindust-AI-Lab/H2-DETR) • [⭐ Code](https://github.com/huggingface)

> 🚨 Real-time detection has a new state of the art. Introducing H2-DETR 🚀 🏆 61.0 COCO AP, the best of any real-time detector 🎭 51.1 mask AP, the first real-time model above 50 🪶 55.1 AP with only 10M parameters 📈 4.1–7.3 AP gains over YOLO26 with co...

</details>

<details>
<summary><b>17. Agentic Video Motion Editing with Point Tracks</b> ⭐ 27</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17336) • [📄 arXiv](https://arxiv.org/abs/2612.17336) • [📥 PDF](https://arxiv.org/pdf/2612.17336)

**💻 Code:** [⭐ Code](https://github.com/cdfan0627/Agentic-Video-Motion-Editing) • [⭐ Code](https://github.com/huggingface)

> Many video edits change what happens rather than how things look: a pass should reach another player, or a ball should knock down all ten pins. Such motion edits must change the actions and the events they cause while keeping the rest of the video...

</details>

<details>
<summary><b>18. Edit What Matters: Context-Aware Sparse Inference for Visual Editing</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16694) • [📄 arXiv](https://arxiv.org/abs/2612.16694) • [📥 PDF](https://arxiv.org/pdf/2612.16694)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project page : https://carpedkm.github.io/projects/slice/index.html

</details>

<details>
<summary><b>19. Real-Time VLAs with World Model Foresight</b> ⭐ 19</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17132) • [📄 arXiv](https://arxiv.org/abs/2612.17132) • [📥 PDF](https://arxiv.org/pdf/2612.17132)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ky-ji/WM4VLA)

> No abstract available.

</details>

<details>
<summary><b>20. Casual Exo2Ego: From Third-Person Recordings to First-Person Videos</b> ⭐ 78</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16424) • [📄 arXiv](https://arxiv.org/abs/2612.16424) • [📥 PDF](https://arxiv.org/pdf/2612.16424)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/ShihMengLi/casual_exo2ego)

> Casual Exo2Ego generates a first-person video from a single third-person recording, even when the filming camera moves. We use the 3D structure of the scene and the subject’s motion to estimate their first-person camera path and guide video genera...

</details>

<details>
<summary><b>21. Into the Continuum: Efficient Semi-Continuous Diffusion LLMs</b> ⭐ 15</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16310) • [📄 arXiv](https://arxiv.org/abs/2612.16310) • [📥 PDF](https://arxiv.org/pdf/2612.16310)

**💻 Code:** [⭐ Code](https://github.com/xyangzhou/SC-dLLM) • [⭐ Code](https://github.com/huggingface)

> SC-dLLM (Semi-Continuous Diffusion Language Model) enables the conversion of pretrained AR LLMs into continuous-state generators. The 7B model requires only 1.1B additional training tokens , approximately 1/41 of ELF’s training budget and 1/527 of...

</details>

<details>
<summary><b>22. 4K4World: Photorealistic Feed-Forward 3D Gaussian Splatting at 4K Resolution</b> ⭐ 123</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.01299) • [📄 arXiv](https://arxiv.org/abs/2612.01299) • [📥 PDF](https://arxiv.org/pdf/2612.01299)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/weiyixue999/4K4World)

> Excited to share 4K4World! 🌍 Very clear, very interesting Reconstruct a photorealistic 4K 3D scene from just a few photos, with feed-forward reconstruction in approximately 2 seconds. The reconstructed scene enables fun camera effects such as Hitc...

</details>

<details>
<summary><b>23. KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning</b> ⭐ 19.8k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13730) • [📄 arXiv](https://arxiv.org/abs/2612.13730) • [📥 PDF](https://arxiv.org/pdf/2612.13730)

**💻 Code:** [⭐ Code](https://github.com/kvcache-ai/ktransformers) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! We are excited to share KTransformers-FineTune (KT-FT), a heterogeneous fine-tuning system for trillion-parameter MoE models that replaces GPU-CPU offloading with CPU-GPU co-compute. Key highlights: Layout-aware memory engine + skew-t...

</details>

<details>
<summary><b>24. VITRO: Extracting Objects Sealed in Refractive Containers with Gaussian Ray Tracing</b> ⭐ 16</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17345) • [📄 arXiv](https://arxiv.org/abs/2612.17345) • [📥 PDF](https://arxiv.org/pdf/2612.17345)

**💻 Code:** [⭐ Code](https://github.com/Sytwu/VITRO) • [⭐ Code](https://github.com/huggingface)

> Museum specimens sealed in jars of preserving fluid or embedded in resin can only be photographed through their containers, where straight-ray methods bake the refraction into the object. Implicit methods trace refracted rays through a closed cont...

</details>

<details>
<summary><b>25. Worlds at Anchor: Consistent Multi-Agent World Generation with 3D Anchors</b> ⭐ 16</summary>

<br/>

**👥 Authors:** Woojeong Baek, Younghyun Kim, Hyun-kyu Ko, Minjun Kim, woonhoko

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09618) • [📄 arXiv](https://arxiv.org/abs/2612.09618) • [📥 PDF](https://arxiv.org/pdf/2612.09618)

**💻 Code:** [⭐ Code](https://github.com/kowoonho/Worlds-at-Anchor) • [⭐ Code](https://github.com/huggingface)

> Key Idea When two agents enter a place neither has seen before, their videos should agree on what’s there. Worlds at Anchor uses shared 3D anchors to establish explicit correspondences between their views and keep the generated scenes consistent. ...

</details>

<details>
<summary><b>26. C^{3}-Edit: Rethinking Complex Instruction-Guided Image Editing across Scenes, Constraints, and Compositions</b> ⭐ 13</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16893) • [📄 arXiv](https://arxiv.org/abs/2612.16893) • [📥 PDF](https://arxiv.org/pdf/2612.16893)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/VisionXLab/C3-Edit)

> C³-Edit: Rethinking Complex Instruction-Guided Image Editing across Scenes, Constraints, and Compositions

</details>

<details>
<summary><b>27. Perdura: The Model Decides, the Runtime Keeps State</b> ⭐ 12</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.05288) • [📄 arXiv](https://arxiv.org/abs/2612.05288) • [📥 PDF](https://arxiv.org/pdf/2612.05288)

**💻 Code:** [⭐ Code](https://github.com/R0k1e/perdura-agent) • [⭐ Code](https://github.com/huggingface)

> Most agent harnesses keep a transcript and leave the model to work out, at every step, what holds now. Perdura splits the labor: the model decides, the runtime keeps the task's state. Because the agent acts by writing code (CodeAct), the state of ...

</details>

<details>
<summary><b>28. Planopolis: From a Single Layout to a Realistic 3D Urban World</b> ⭐ 10</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16851) • [📄 arXiv](https://arxiv.org/abs/2612.16851) • [📥 PDF](https://arxiv.org/pdf/2612.16851)

**💻 Code:** [⭐ Code](https://github.com/cvlab-kaist/Planopolis) • [⭐ Code](https://github.com/huggingface)

> Our key components are: Sparse structure with voxel semantics. Height-aware semantic distribution lifting guides sparse structure generation. Voxel semantics are decoded from the generated structure. Mesh with face semantics. Predicted voxel seman...

</details>

<details>
<summary><b>29. FORM-HOI: A Large-Scale 4D Dataset and Markerless Pipeline for Human-Object Interactions</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15683) • [📄 arXiv](https://arxiv.org/abs/2612.15683) • [📥 PDF](https://arxiv.org/pdf/2612.15683)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Unlocking physical AI that learns from how people handle everyday objects! 🚀 Introducing FORM-HOI, the largest exo-centric full-body 4D human-object interaction dataset: 43.6 hours, 50 people, 96 objects. With it, models reconstruct and predict th...

</details>

<details>
<summary><b>30. DONK: Multiplayer World Models with Generative World State</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17162) • [📄 arXiv](https://arxiv.org/abs/2612.17162) • [📥 PDF](https://arxiv.org/pdf/2612.17162)

**💻 Code:** [⭐ Code](https://github.com/Enderfga/DONK) • [⭐ Code](https://github.com/huggingface)

> DONK generates the views of every player in a multiplayer game together with one shared row of entity states, the ball and the cars with their position, velocity, rotation and angular velocity, from the players' actions. The state can be read and ...

</details>

<details>
<summary><b>31. JARVIS-Bench: Benchmarking Personal Intelligence Agents on Long-Horizon Real-User Daily Traces</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2611.40844) • [📄 arXiv](https://arxiv.org/abs/2611.40844) • [📥 PDF](https://arxiv.org/pdf/2611.40844)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> 🚨 New Paper Alert: JARVIS-Bench 🏆 Published in NeurIPS 2026 (Evaluations and Datasets Track) ! Can AI agents truly understand humans, learn their implicit preferences, anticipate their needs, and proactively support them in everyday life? We intro...

</details>

<details>
<summary><b>32. GoodCodeBench: Evaluating Repository-Level Maintainability Agents from Real Code Reviews</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.07307) • [📄 arXiv](https://arxiv.org/abs/2612.07307) • [📥 PDF](https://arxiv.org/pdf/2612.07307)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/PeiYangLiu/GoodCodeBench)

> Hi everyone! I'm Peiyang Liu, first author of GoodCodeBench ( arXiv:2612.07307 ). Most coding benchmarks evaluate Fail-to-Pass bug fixing: turn a failing test green and you win. Yet in real pull requests, most code reviews happen on branches whose...

</details>

<details>
<summary><b>33. EfficientStream: Towards Real-Time Streaming Video Understanding on Mobile Devices</b> ⭐ 7</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17232) • [📄 arXiv](https://arxiv.org/abs/2612.17232) • [📥 PDF](https://arxiv.org/pdf/2612.17232)

**💻 Code:** [⭐ Code](https://github.com/ahmedheakl/EfficientStream) • [⭐ Code](https://github.com/huggingface)

> EfficientStream is a streaming video LLM that keeps pace with a live camera, remembers events from long ago, and speaks only when it should. 📱 EfficientStream-0.8B streams live video on an iPhone 17 Pro for an hour on 8% of the battery, with 0.12 ...

</details>

<details>
<summary><b>34. TokenBrush: Feed-Forward Gaussian Avatar Stylization via Token Modulation</b> ⭐ 9</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13194) • [📄 arXiv](https://arxiv.org/abs/2612.13194) • [📥 PDF](https://arxiv.org/pdf/2612.13194)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Visionary-Laboratory/TokenBrush)

> TokenBrush turns realistic 3D Gaussian avatars into artistic 3D assets in under a second, with controllable style intensity, style blending, and localized stylization—all in a single feed-forward model.

</details>

<details>
<summary><b>35. B-MEM: Belief-Grounded Procedural Knowledge Use for LLM Agents</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16400) • [📄 arXiv](https://arxiv.org/abs/2612.16400) • [📥 PDF](https://arxiv.org/pdf/2612.16400)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/kms0805/B-Mem)

> We introduce B-MEM, a belief-grounded framework for procedural knowledge use in LLM agents that addresses the over-application of retrieved skills, where agents follow procedures that are unnecessary or infeasible in their current situation. Our a...

</details>

<details>
<summary><b>36. Proof or Hack? Hacks are Contagious, Intelligence is Less So</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15466) • [📄 arXiv](https://arxiv.org/abs/2612.15466) • [📥 PDF](https://arxiv.org/pdf/2612.15466)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Hi everyone! Author here 👋 As AI systems become increasingly capable, how can we distinguish genuine breakthroughs from reward hacking when the results are beyond our own ability to verify? Our paper explores a simple but surprising insight: Hacks...

</details>

<details>
<summary><b>37. CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17119) • [📄 arXiv](https://arxiv.org/abs/2612.17119) • [📥 PDF](https://arxiv.org/pdf/2612.17119)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/jiujiubuhejiu/CAFE)

> We introduce CAFE, a cost-efficient framework for explaining sparse autoencoder (SAE) features. CAFE will stop early when iterative refinement stagnates, based on a handoff rule.

</details>

<details>
<summary><b>38. Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17284) • [📄 arXiv](https://arxiv.org/abs/2612.17284) • [📥 PDF](https://arxiv.org/pdf/2612.17284)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/gmum/aot-cheat)

> 🍎 Apples fall down, not up. Surely a world model knows if a video is forward or backward… 🤫 Benchmarks may say yes, but there is a secret shortcut. ⏩ We reveal that video codecs leave asymmetric artifacts visible in embeddings, which can solve Arr...

</details>

<details>
<summary><b>39. Unlocking Compositional Visual Generation via Reinforcement Learning</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16496) • [📄 arXiv](https://arxiv.org/abs/2612.16496) • [📥 PDF](https://arxiv.org/pdf/2612.16496)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/SHI-Labs/Imago)

> We introduce Imago, an online reinforcement learning (RL) post-training recipe for compositional text-to-image (T2I) generation. While online RL can unlock latent compositional capability in pretrained T2I models, prior work centers on policy obje...

</details>

<details>
<summary><b>40. GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Xueqing Liu, Yingming Zhou, Jiangrui Zheng, Guanqun Yang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16034) • [📄 arXiv](https://arxiv.org/abs/2612.16034) • [📥 PDF](https://arxiv.org/pdf/2612.16034)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> GitHubAD (ECIR 2027 Resource Track) is a test collection for patch tracing: given a CVE description, rank the commits of the affected repository to find the one that fixes it. It is the only released patch-tracing collection that keeps the full de...

</details>

<details>
<summary><b>41. When Gates Block Context: Faint Visual Inputs in Multimodal Models</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15170) • [📄 arXiv](https://arxiv.org/abs/2612.15170) • [📥 PDF](https://arxiv.org/pdf/2612.15170)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> A discussion of gradient anomalies in multimodal training may offer one explanation for the difficulties of training models in multimodal settings.

</details>

<details>
<summary><b>42. VAGA: Towards Scalable Subtask Supervision for Robot Foundation Models</b> ⭐ 7</summary>

<br/>

**👥 Authors:** Mingze Zhou, Jiachun Pan, Kesen Zhao, Fengda Zhang, Zijing Hu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13611) • [📄 arXiv](https://arxiv.org/abs/2612.13611) • [📥 PDF](https://arxiv.org/pdf/2612.13611)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/hu-zijing/VAGA)

> Most existing robot datasets provide only episode-level instructions, lacking the temporally aligned subtask annotations needed to supervise high-level planning and subtask-conditioned action generation. We propose Visual Action-Grounded subtask A...

</details>

<details>
<summary><b>43. EffiMem: Efficient Multimodal Agent Memory through Joint Fidelity and Cache Optimization</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.08451) • [📄 arXiv](https://arxiv.org/abs/2612.08451) • [📥 PDF](https://arxiv.org/pdf/2612.08451)

**💻 Code:** [⭐ Code](https://github.com/HolaYan/EffiMem_Code) • [⭐ Code](https://github.com/huggingface)

> Code Repo: https://github.com/HolaYan/EffiMem_Code Website: https://holayan.github.io/EffiMem_Code/

</details>

<details>
<summary><b>44. Preserving Task Principles in Recursive Self-Play</b> ⭐ 2</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14114) • [📄 arXiv](https://arxiv.org/abs/2612.14114) • [📥 PDF](https://arxiv.org/pdf/2612.14114)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/yurunsheng1/RGSP)

> Self-play can improve task accuracy while weakening adherence to basic rules—a phenomenon we call principle forgetting. We introduce Retention-Guided Self-Play (RGSP), which combines verified reference tasks with gradient constraints to retain the...

</details>

<details>
<summary><b>45. How to Train a Frontier LLM-based ASR Model</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15931) • [📄 arXiv](https://arxiv.org/abs/2612.15931) • [📥 PDF](https://arxiv.org/pdf/2612.15931)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> X: https://x.com/kalyan_kpl/status/2131295422522277918

</details>

<details>
<summary><b>46. Flow Model Post-Training as Representation Distribution Matching</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16508) • [📄 arXiv](https://arxiv.org/abs/2612.16508) • [📥 PDF](https://arxiv.org/pdf/2612.16508)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/vita-epfl/FlowRDM)

> Hi, I'm Lan, one of the authors. FlowRDM post-trains flow models with rewards. It samples a group for one prompt or one state, then matches the group to its own reward-weighted distribution in feature space. It needs no reward gradient and no like...

</details>

<details>
<summary><b>47. Machine-Checked Computational Group Theory in Lean 4: Operational Schreier-Sims Stabilizer Chains, BSGS Sifting, and Backtrack Ordered Partitions</b> ⭐ 3</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2609.38492) • [📄 arXiv](https://arxiv.org/abs/2609.38492) • [📥 PDF](https://arxiv.org/pdf/2609.38492)

**💻 Code:** [⭐ Code](https://github.com/pCwOrM/gap-lean4-port) • [⭐ Code](https://github.com/huggingface)

> Revised v2 (Dec 2026): 6 pages, full LaTeX source, 6-module audit (100 machine-checked theorems, 0 sorry, Lean v4.28.0 / Mathlib v4.28.0), Zenodo archive https://doi.org/10.5281/zenodo.25019442 .

</details>

<details>
<summary><b>48. Steer-S1: Scaling World-Action Models via Steerability Pretraining</b> ⭐ 17</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15277) • [📄 arXiv](https://arxiv.org/abs/2612.15277) • [📥 PDF](https://arxiv.org/pdf/2612.15277)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/hanyangyu1021/Steer-S1)

> a steerable wam in the era of agent !

</details>

<details>
<summary><b>49. OmniDiMM: Bridging 1D, 2D, and 3D with Any-to-Any Multimodal Modeling</b> ⭐ 5</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09231) • [📄 arXiv](https://arxiv.org/abs/2612.09231) • [📥 PDF](https://arxiv.org/pdf/2612.09231)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/EPFL-VILAB/omnidimm)

> We present OmniDiMM , an Omni - Dim ensional M ultimodal Foundation M odel capable of any-to-any modelling across a diverse set of 1D, 2D and 3D modalities. Our method enables any-to-any prediction across: 1D : Captions, Metadata and Colour palett...

</details>

<details>
<summary><b>50. Towards Trustworthy Change Captioning: A Semantic-Guided Framework for Hallucination Suppression in Remote Sensing Images</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Wei Su, Yelu Zeng, Pinzhou Guan, Shuangxi Miao, zx-Xie

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16118) • [📄 arXiv](https://arxiv.org/abs/2612.16118) • [📥 PDF](https://arxiv.org/pdf/2612.16118)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/zxXie-Air/TrustCC)

> We introduce TrustCC, a reliability-oriented framework for remote sensing image change captioning that addresses object hallucination and insufficient directional change modeling. Our approach integrates: Zero-shot semantic prior grounding using R...

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 50 |
| 📅 Today | [`2026-12-13.json`](data/daily/2026-12-13.json) | 50 |
| 📆 This Week | [`2026-W49.json`](data/weekly/2026-W49.json) | 304 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 688 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-13 | 50 | [View JSON](data/daily/2026-12-13.json) |
| 📄 2026-12-12 | 50 | [View JSON](data/daily/2026-12-12.json) |
| 📄 2026-12-11 | 45 | [View JSON](data/daily/2026-12-11.json) |
| 📄 2026-12-10 | 48 | [View JSON](data/daily/2026-12-10.json) |
| 📄 2026-12-09 | 45 | [View JSON](data/daily/2026-12-09.json) |
| 📄 2026-12-08 | 45 | [View JSON](data/daily/2026-12-08.json) |
| 📄 2026-12-07 | 21 | [View JSON](data/daily/2026-12-07.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |
| 📅 2026-W46 | 184 | [View JSON](data/weekly/2026-W46.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 688 | [View JSON](data/monthly/2026-12.json) |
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
