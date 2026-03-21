
# HypeTree: A Neuro-Symbolic Decision Tree for Explainable Texas Hold'em

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> This is the official implementation of the paper **"Integrating Neural Intuition with Symbolic Logic: An Explainable Poker Agent"**.

## 📖 Overview

While Large Language Models (LLMs) exhibit remarkable reasoning capabilities, they frequently suffer from **strategic hallucinations**, **over-aggression**, and **logical inconsistencies** when applied to imperfect-information games like Texas Hold'em. 

To address these critical flaws, we introduce **HypeTree** (Hybrid Poker Explainable Tree), a novel neuro-symbolic framework. HypeTree strictly grounds the decision-making process by integrating:
- 🛡️ **Symbolic Logic Units (SLUs)**: Hard-coded mathematical constraints (e.g., pot odds) that provide an unexploitable defensive floor.
- 🧠 **Neural Intuition Unit (NIU)**: A Graph Neural Network to capture deceptive strategies and bluffing opportunities.
- 🗣️ **LLM Refiner**: Translates the deterministic logical trace into fluent, professional poker commentary with **zero hallucinations**.

---

## 🗂️ Repository Structure

```text
HypeTree/
├── data/                       # Dataset folder (PokerBench-E subset)
├── src/
│   ├── HypeTree.py             # Core neuro-symbolic decision engine
│   ├── convert_df_to_graph.py  # Graph construction module
│   ├── niu_inference.py        # NIU model inference
├── scripts/
│   ├── train.py                # Training script for the NIU 
│   ├── batch_inference.py      # Batch testing for LLM baselines
│   ├── evaluate_explanations.py # LLM-as-a-Judge evaluation script
├── models/                     # Pre-trained NIU weights (.pth)
└── README.md
``` 

## ⚙️ Installation & Quick Start

**1. Clone the repository**
```bash
git clone https://github.com/Zyx1111j/Explainable-Texas-Hold-em.git
cd [Explainable-Texas-Hold-em]
```
**2.Install dependencies**
```bash
pip install torch torchvision;
pip install torch_geometric;
pip install pandas openai tqdm tenacity;
```
**3.Run HypeTree Inference**
```bash
export OPENAI_API_KEY="your-api-key";
export BASE_URL="https://api.deepseek.com";
python scripts/batch_inference.py;
```
## 📊 Main Results
```bash
HypeTree achieves State-of-the-Art performance, vastly outperforming leading LLMs in decision accuracy while eradicating defensive blindness and formatting errors.
Models	Hard Acc (%) ⬆	Illegal Act (%) ⬇	Aggression Rate	Logic Consistency (1-5) ⬆
Ground Truth	100.0	-	48.8%	-
Standard LLM (DeepSeek)	44.1	4.2	77.5%	3.11
Standard LLM (Kimi)	34.2	6.8	93.2%	-
HypeTree (Ours)	47.9	0.0	45.8%	3.60
Note: HypeTree aligns almost perfectly with the Ground Truth Aggression Rate (45.8% vs 48.8%), whereas pure LLMs act as exploitable "maniacs" (>77%).
```
