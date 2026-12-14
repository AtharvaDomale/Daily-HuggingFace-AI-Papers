<div align="center">

# 🤖 Daily HuggingFace AI Papers

### 📊 Your Automated AI Research Companion

> **Never miss groundbreaking AI research again!** Get daily updates on the hottest papers from HuggingFace, automatically curated and archived. Perfect for researchers, ML engineers, and AI enthusiasts. 🔥

[![Update Daily](https://img.shields.io/badge/Update-Daily-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/AtharvaDomale/Daily-HuggingFace-AI-Papers/actions)
[![Papers Today](https://img.shields.io/badge/Papers%20Today-35-blue?style=for-the-badge&logo=arxiv)](data/latest.json)
[![Total Papers](https://img.shields.io/badge/Total%20Papers-9116+-orange?style=for-the-badge&logo=academia)](data/)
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
<td align="center"><b>📄 Today</b><br/><font size="5">35</font><br/>papers</td>
<td align="center"><b>📅 This Week</b><br/><font size="5">35</font><br/>papers</td>
<td align="center"><b>📆 This Month</b><br/><font size="5">723</font><br/>papers</td>
<td align="center"><b>🗄️ Total Archive</b><br/><font size="5">9116+</font><br/>papers</td>
</tr>
</table>

**Last Updated:** December 14, 2026

---

## 🔥 Today's Trending Papers

> Latest AI research papers from HuggingFace Papers, updated daily

<details>
<summary><b>1. LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16318) • [📄 arXiv](https://arxiv.org/abs/2612.16318) • [📥 PDF](https://arxiv.org/pdf/2612.16318)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We introduce LingSante-3.1-flash, an open-weight mixture-of-experts model with 560B total parameters and 25B activated parameters per token, designed to strengthen medical reasoning and professional judgment while retaining general capabilities. W...

</details>

<details>
<summary><b>2. From My Robot to Yours: Turning Local Experience into Transferable Robot Skills</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Yutao Wang, Yunfan Lou, Tianyi Xia, ShiyuHuang, LPY

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17072) • [📄 arXiv](https://arxiv.org/abs/2612.17072) • [📥 PDF](https://arxiv.org/pdf/2612.17072)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> TL;DR: OpenSauce lets coding agents turn what one lab learned about a robot task into a readable, shareable task skill , which another agent then adapts to a different robot through that robot's environment MCP , with no demonstrations and no trai...

</details>

<details>
<summary><b>3. Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18627) • [📄 arXiv](https://arxiv.org/abs/2612.18627) • [📥 PDF](https://arxiv.org/pdf/2612.18627)

**💻 Code:** [⭐ Code](https://github.com/RLinf/RPent) • [⭐ Code](https://github.com/RLinf/RUAInfer) • [⭐ Code](https://github.com/RLinf/RLark)

> Hi everyone! 👋 We're excited to introduce Lento 1.0 , an open-weight, real-time generalist Robot-Use Agent (RUA) built on Qwen3.8-27B . Trained at a Minimal-Complete Agent-Robot Interface (Min ARI, $I^ $) * via pure-simulation closed-loop trajecto...

</details>

<details>
<summary><b>4. Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17541) • [📄 arXiv](https://arxiv.org/abs/2612.17541) • [📥 PDF](https://arxiv.org/pdf/2612.17541)

**💻 Code:** [⭐ Code](https://github.com/worv-ai/collaparte) • [⭐ Code](https://github.com/huggingface)

> Robot policies learned from demonstrations know what to do with a partner, but not when . We introduce CollaParte , a benchmark that splits bimanual demonstrations so a learned policy controls only the left arm while the right arm moves on its own...

</details>

<details>
<summary><b>5. Action-Conditioned Video World Model as a Generalist Robotic Data Platform</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18985) • [📄 arXiv](https://arxiv.org/abs/2612.18985) • [📥 PDF](https://arxiv.org/pdf/2612.18985)

**💻 Code:** [⭐ Code](https://github.com/WayneJin0918/Echo-RoboWorld) • [⭐ Code](https://github.com/huggingface)

> The fully opened Robotic Data Platform based on Video World Model is released!

</details>

<details>
<summary><b>6. SuperArt: Articulated Object Decomposition with Consistent Superquadrics</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.10413) • [📄 arXiv](https://arxiv.org/abs/2612.10413) • [📥 PDF](https://arxiv.org/pdf/2612.10413)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Project page (interactive demos): https://da-eun07.github.io/superart

</details>

<details>
<summary><b>7. StreamJIT: Duplex inference for Timely Proactive Video Interaction</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15490) • [📄 arXiv](https://arxiv.org/abs/2612.15490) • [📥 PDF](https://arxiv.org/pdf/2612.15490)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/YXY0807/StreamJIT)

> 👋 Hi everyone! We're excited to share StreamJIT , our work on timely and proactive video interaction. Can a video assistant keep watching, prepare responses in advance, and speak up at exactly the right moment? We introduce a duplex inference arch...

</details>

<details>
<summary><b>8. CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Jiayu Liu, Yisen Gao, Zecong Tang, Yue Guo, zongqing0068

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18226) • [📄 arXiv](https://arxiv.org/abs/2612.18226) • [📥 PDF](https://arxiv.org/pdf/2612.18226)

**💻 Code:** [⭐ Code](https://github.com/HKUST-KnowComp/CoWISE) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! Happy to share our paper CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information, along with our open-source code, checkpoints, and cold-start dataset. When equipping LLM agents with world models to a...

</details>

<details>
<summary><b>9. RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement</b> ⭐ 15</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18769) • [📄 arXiv](https://arxiv.org/abs/2612.18769) • [📥 PDF](https://arxiv.org/pdf/2612.18769)

**💻 Code:** [⭐ Code](https://github.com/hypervolve-ai/rsi-compass) • [⭐ Code](https://github.com/huggingface)

> TL;DR — What is RSI-Compass? We built RSI-Compass to turn self-improvement (SI) and recursive self-improvement (RSI) from speculation into empirical, leakage-free evaluation across realistic long-horizon R&D tasks (2–8 h sandboxes, independent ver...

</details>

<details>
<summary><b>10. Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model</b> ⭐ 2.35k</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18943) • [📄 arXiv](https://arxiv.org/abs/2612.18943) • [📥 PDF](https://arxiv.org/pdf/2612.18943)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/QwenLM/Qwen-Image-2.1)

> huggingface: https://huggingface.co/Qwen/Qwen-Image-2.1 modelscope: https://modelscope.cn/models/Qwen/Qwen-Image-2.1 github: https://github.com/QwenLM/Qwen-Image-2.1 blog: https://qwen.ai/blog?id=qwen-image-2.1

</details>

<details>
<summary><b>11. WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models</b> ⭐ 5</summary>

<br/>

**👥 Authors:** Yijun Chen, Shengpeng Ji, Yifu Chen, Chong Deng, Tianle Liang

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18324) • [📄 arXiv](https://arxiv.org/abs/2612.18324) • [📥 PDF](https://arxiv.org/pdf/2612.18324)

**💻 Code:** [⭐ Code](https://github.com/MM-Speech/WaveRL) • [⭐ Code](https://github.com/huggingface)

> Large Audio Language Models (LALMs) must not only generate semantically correct responses but also produce natural, appropriate, and expressive speech. However, compared with specialized text-to-speech (TTS) models, current LALMs still lag in acou...

</details>

<details>
<summary><b>12. ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16368) • [📄 arXiv](https://arxiv.org/abs/2612.16368) • [📥 PDF](https://arxiv.org/pdf/2612.16368)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>13. SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.09384) • [📄 arXiv](https://arxiv.org/abs/2612.09384) • [📥 PDF](https://arxiv.org/pdf/2612.09384)

**💻 Code:** [⭐ Code](https://github.com/Zhiman-BJ/SiliconCoder) • [⭐ Code](https://github.com/huggingface)

> Hi everyone! We are excited to open-source SiliconCoder , a 27B code LLM built for semiconductor engineering across the chip design flow, jointly developed by researchers from Tsinghua University, Zhiman AI, UCAS, Tongji University, and Beihang Un...

</details>

<details>
<summary><b>14. Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents</b> ⭐ 58</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13193) • [📄 arXiv](https://arxiv.org/abs/2612.13193) • [📥 PDF](https://arxiv.org/pdf/2612.13193)

**💻 Code:** [⭐ Code](https://github.com/robota-ai/robota) • [⭐ Code](https://github.com/huggingface)

> One shared harness, evolved through execution. Robota-RSI improves a strategy and tool library while keeping model weights fixed. Pre-training and consolidation produce Robota-Harness, shared across RoboDojo configurations and transferred directly...

</details>

<details>
<summary><b>15. Harnessing Intact Semantic Representation for Discrete Visual Generation</b> ⭐ 1</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03282) • [📄 arXiv](https://arxiv.org/abs/2612.03282) • [📥 PDF](https://arxiv.org/pdf/2612.03282)

**💻 Code:** [⭐ Code](https://github.com/yuemingPAN/IRD) • [⭐ Code](https://github.com/huggingface)

> ✨ Highlights We propose Intact Semantic Representation-Guided Discrete Diffusion (IRD) , a joint image–representation modeling framework that combines the benefits of semantic guidance with high-fidelity image reconstruction. We identify incomplet...

</details>

<details>
<summary><b>16. Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion</b> ⭐ 7</summary>

<br/>

**👥 Authors:** Han Cai, Song Han, Yu Cheng, Yuyang Zhao, JusenK

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16349) • [📄 arXiv](https://arxiv.org/abs/2612.16349) • [📥 PDF](https://arxiv.org/pdf/2612.16349)

**💻 Code:** [⭐ Code](https://github.com/JusenD/FrameAttention) • [⭐ Code](https://github.com/huggingface)

> Sparse attention accelerates video diffusion transformers by computing softmax attention on a small subset of key blocks, but the attention on the remaining blocks is either discarded or approximated from the current queries and keys. We view atte...

</details>

<details>
<summary><b>17. Vibrics: Evaluating, Diagnosing, and Refining Video Generation Pipelines</b> ⭐ 1</summary>

<br/>

**👥 Authors:** Shasha Guo, Can Wang, Yuexiang Xie, Haoran Chen, gaohaowen

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12662) • [📄 arXiv](https://arxiv.org/abs/2612.12662) • [📥 PDF](https://arxiv.org/pdf/2612.12662)

**💻 Code:** [⭐ Code](https://github.com/Siaaaaaa1/vibrics-project) • [⭐ Code](https://github.com/huggingface)

> Both videos show the bee. Which one gives it a close-up? Vibrics fixes a rubric for each request before scoring. It checks the rewritten prompt, available process records and final video to locate missed requirements. Vibrics-Refine uses that diag...

</details>

<details>
<summary><b>18. AnyTool-Agent: API-Guided Tool Use for Data-Scarce Ecosystems via Execution-Grounded Policy Optimization</b> ⭐ 3</summary>

<br/>

**👥 Authors:** Zhaoyang Liu, Haoran Chen, Liang Pang, Shasha Guo, gaohaowen

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12533) • [📄 arXiv](https://arxiv.org/abs/2612.12533) • [📥 PDF](https://arxiv.org/pdf/2612.12533)

**💻 Code:** [⭐ Code](https://github.com/Siaaaaaa1/anytool-agent) • [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Siaaaaaa1/anytool-agent#quickstart)

> How can one verified run both generate training data and guide credit assignment in reinforcement learning? An agent finds both bills and gets the $44.50 total right. But it creates one reminder when the user asked for one per bill. Should every s...

</details>

<details>
<summary><b>19. LatentCommBench: Benchmarking and Diagnosing Latent Communication in Multi-Agent LLM Systems</b> ⭐ 4</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.03355) • [📄 arXiv](https://arxiv.org/abs/2612.03355) • [📥 PDF](https://arxiv.org/pdf/2612.03355)

**💻 Code:** [⭐ Code](https://github.com/timechess/LatentCommBench) • [⭐ Code](https://github.com/huggingface)

> We introduce LatentCommBench , a controlled benchmark and diagnostic study comparing 7 training-free and learned latent communication methods (exchanging hidden states or KV caches) across shared-input collaboration and private-evidence transfer. ...

</details>

<details>
<summary><b>20. Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Masato Motomura, Susumu Takeuchi, Daichi Fujiki, Daiki Chijiwa, h-otsuka

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18631) • [📄 arXiv](https://arxiv.org/abs/2612.18631) • [📥 PDF](https://arxiv.org/pdf/2612.18631)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Hikari43/RF-for-TFL)

> We prove that attention linearization using random features suffers from unavoidable approximation errors that grow exponentially, even under practical input configurations.

</details>

<details>
<summary><b>21. MAGE: Metric Agentic Geometry Estimation using Accidental Rulers</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17342) • [📄 arXiv](https://arxiv.org/abs/2612.17342) • [📥 PDF](https://arxiv.org/pdf/2612.17342)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> What if Your metric depth model could achieve 187% accuracy by knowing to "Google"? Introducing MAGE from Google DeepMind and Cornell University, where we let agents search the Internet for solving physical scene scales using Accidental Rulers, tu...

</details>

<details>
<summary><b>22. Thinking with Spatial Evidence: 3D-Grounded Evidence Learning for Video Spatial Understanding</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17323) • [📄 arXiv](https://arxiv.org/abs/2612.17323) • [📥 PDF](https://arxiv.org/pdf/2612.17323)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> A correct answer does not necessarily mean a model understands the scene. A correct answer does not necessarily mean a model understands the scene. Excited to share Thinking with Spatial Evidence (EvidenceThinker)! 🚀 We propose shifting video spat...

</details>

<details>
<summary><b>23. X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents</b> ⭐ 45</summary>

<br/>

**👥 Authors:** Xie Chen, Yifan Duan, Ningkai Wu, Zhanxun Liu, HengtaoWu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14829) • [📄 arXiv](https://arxiv.org/abs/2612.14829) • [📥 PDF](https://arxiv.org/pdf/2612.14829)

**💻 Code:** [⭐ Code](https://github.com/HengtaoWu/xlive) • [⭐ Code](https://github.com/huggingface)

> X-Live:ConcurrentSpeakingandActinginReal-TimeVoiceAgents

</details>

<details>
<summary><b>24. Practice to Recover, Learn to Practice: Recursive Self-Improvement of Assembly Recovery through Real-to-Sim Practice</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Mohsen Imani, Ruimin Chen, Guanxiang Jing, Jingzhan Ge, Zhiling Chen

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18043) • [📄 arXiv](https://arxiv.org/abs/2612.18043) • [📥 PDF](https://arxiv.org/pdf/2612.18043)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> RePract: when a precision assembly fails on the real robot, we detect it with a laser profiler, reproduce the failure in simulation, and let coding agents practice recovery there before redeploying. Laser inspection catches seating errors that loo...

</details>

<details>
<summary><b>25. MolParser-2-Evolving: A Self-Evolving OCSR System without Human Annotation</b> ⭐ 42</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18167) • [📄 arXiv](https://arxiv.org/abs/2612.18167) • [📥 PDF](https://arxiv.org/pdf/2612.18167)

**💻 Code:** [⭐ Code](https://github.com/dptech-corp/MolParser) • [⭐ Code](https://github.com/huggingface)

> The first self-evolving OCSR model

</details>

<details>
<summary><b>26. Loxi-Edit: Real-Time Reference-Guided Character Replacement for Live Video Streams</b> ⭐ 108</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12697) • [📄 arXiv](https://arxiv.org/abs/2612.12697) • [📥 PDF](https://arxiv.org/pdf/2612.12697)

**💻 Code:** [⭐ Code](https://github.com/Soul-AILab/Loxi-Edit) • [⭐ Code](https://github.com/huggingface)

> Loxi-Edit is a 1.3B, four-step autoregressive diffusion model for real-time, reference-guided character replacement. It replaces the performer in a live video stream with a character from a single reference image—whether a realistic person, an ani...

</details>

<details>
<summary><b>27. TRACER: Dual Evidence Modeling for Generalizable Image Forgery Detection</b> ⭐ 18</summary>

<br/>

**👥 Authors:** Yuliang Liu, Haisu Guan, LangShiyun

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.18922) • [📄 arXiv](https://arxiv.org/abs/2612.18922) • [📥 PDF](https://arxiv.org/pdf/2612.18922)

**💻 Code:** [⭐ Code](https://github.com/LangShiyun/TRACER) • [⭐ Code](https://github.com/huggingface)

> We are excited to share TRACER , a generalizable image forgery detection framework for diverse forgery forms. Can a single model detect diverse forms of image forgery? 🔍 Our Contributions We introduce Image Forgery Evidence Localization and Analys...

</details>

<details>
<summary><b>28. SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions</b> ⭐ 6</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17741) • [📄 arXiv](https://arxiv.org/abs/2612.17741) • [📥 PDF](https://arxiv.org/pdf/2612.17741)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/nextBillyonair/SwingState)

> We introduce SwingState, a capability and safety benchmark for AI forecasting agents. First, it evaluates forecast accuracy against the collective judgment reflected in prediction market prices. Second, it enables human oversight and control by tr...

</details>

<details>
<summary><b>29. VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Peng Xu, Xinze Liu, Dayan Wu, Bo Wang, Hengjie Zhu

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.14598) • [📄 arXiv](https://arxiv.org/abs/2612.14598) • [📥 PDF](https://arxiv.org/pdf/2612.14598)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/Senmo996/VistaSpec-official-code)

> Welcome discussion!

</details>

<details>
<summary><b>30. PatchlessBench: Can Coding Agents Spot High-Severity Fixes Inside the Patchless Window?</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13924) • [📄 arXiv](https://arxiv.org/abs/2612.13924) • [📥 PDF](https://arxiv.org/pdf/2612.13924)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Can a coding agent spot a security fix before the advisory comes out? In PatchlessBench, each task asks an agent to review 200 recent commits across five repositories. The best agent missed 59% of high-severity fixes. Across eight configurations a...

</details>

<details>
<summary><b>31. DecisionScore: Exploring Decision Models for Summarization Evaluation</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.15773) • [📄 arXiv](https://arxiv.org/abs/2612.15773) • [📥 PDF](https://arxiv.org/pdf/2612.15773)

**💻 Code:** [⭐ Code](https://github.com/huggingface) • [⭐ Code](https://github.com/HaohanYuan01/DecisionScore)

> We introduce DecisionScore, a framework that uses decision models to evaluate summary faithfulness and coverage. The zero-shot version reaches 0.888 overall faithfulness at about 1/70 of G-Eval’s estimated API cost. Our fine-tuned 2B model evaluat...

</details>

<details>
<summary><b>32. ProbTraj: Benchmarking and Post-Training for Probabilistic Forecasting</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Lin William Cong, Hengshen Chen, Yixuan Zhang, whw199833, YICHEN013

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.12443) • [📄 arXiv](https://arxiv.org/abs/2612.12443) • [📥 PDF](https://arxiv.org/pdf/2612.12443)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> We present ProbTraj for benchmarking and post-training probabilistic forecasters. ProbTraj-Bench pairs precisely defined events with forecast cutoffs, frozen evidence, and resolved outcomes, evaluating probability quality alongside valid-output co...

</details>

<details>
<summary><b>33. Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.16782) • [📄 arXiv](https://arxiv.org/abs/2612.16782) • [📥 PDF](https://arxiv.org/pdf/2612.16782)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> PwC: https://x.com/paperswithcodee/status/2132385450572595471

</details>

<details>
<summary><b>34. Async Attention</b> ⭐ 0</summary>

<br/>

**👥 Authors:** Kristian Kersting, Philipp Scholl, Sohir Maskey, Jonas Knupp

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.13771) • [📄 arXiv](https://arxiv.org/abs/2612.13771) • [📥 PDF](https://arxiv.org/pdf/2612.13771)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> No abstract available.

</details>

<details>
<summary><b>35. From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking</b> ⭐ 0</summary>

<br/>

**🔗 Links:** [🤗 HuggingFace](https://huggingface.co/papers/2612.17179) • [📄 arXiv](https://arxiv.org/abs/2612.17179) • [📥 PDF](https://arxiv.org/pdf/2612.17179)

**💻 Code:** [⭐ Code](https://github.com/huggingface)

> Specifically trained for RTL Verilog Testbench Stimulus generation and Functional Checking.

</details>

---

## 📅 Historical Archives

### 📊 Quick Access

| Type | Link | Papers |
|------|------|--------|
| 🕐 Latest | [`latest.json`](data/latest.json) | 35 |
| 📅 Today | [`2026-12-14.json`](data/daily/2026-12-14.json) | 35 |
| 📆 This Week | [`2026-W50.json`](data/weekly/2026-W50.json) | 35 |
| 🗓️ This Month | [`2026-12.json`](data/monthly/2026-12.json) | 723 |

### 📜 Recent Days

| Date | Papers | Link |
|------|--------|------|
| 📌 2026-12-14 | 35 | [View JSON](data/daily/2026-12-14.json) |
| 📄 2026-12-13 | 50 | [View JSON](data/daily/2026-12-13.json) |
| 📄 2026-12-12 | 50 | [View JSON](data/daily/2026-12-12.json) |
| 📄 2026-12-11 | 45 | [View JSON](data/daily/2026-12-11.json) |
| 📄 2026-12-10 | 48 | [View JSON](data/daily/2026-12-10.json) |
| 📄 2026-12-09 | 45 | [View JSON](data/daily/2026-12-09.json) |
| 📄 2026-12-08 | 45 | [View JSON](data/daily/2026-12-08.json) |

### 📚 Weekly Archives

| Week | Papers | Link |
|------|--------|------|
| 📅 2026-W50 | 35 | [View JSON](data/weekly/2026-W50.json) |
| 📅 2026-W49 | 304 | [View JSON](data/weekly/2026-W49.json) |
| 📅 2026-W48 | 413 | [View JSON](data/weekly/2026-W48.json) |
| 📅 2026-W47 | 173 | [View JSON](data/weekly/2026-W47.json) |

### 🗂️ Monthly Archives

| Month | Papers | Link |
|------|--------|------|
| 🗓️ 2026-12 | 723 | [View JSON](data/monthly/2026-12.json) |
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
