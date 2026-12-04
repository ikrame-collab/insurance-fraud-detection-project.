
# 🛡️ Insurance Fraud Agents

##  Project Overview
This repository contains an academic multi-agent system designed to audit car insurance claims. The core problem this project solves is that insurance fraud costs companies billions of dollars annually. Traditional manual review is slow and prone to human error, while simple machine learning models often lack context. 

To solve this, we designed a **Decentralised Insurance Fraud Detection** system. Instead of relying on a single model, the system combines three independent sources of evidence:
1. **Visual Evidence:** The damage photo of the vehicle.
2. **Textual Evidence:** The written claim report by the policyholder.
3. **Structured Evidence:** The tabular data containing the 32 policy and claim fields (e.g., age, deductible, driver rating).

A deterministic decision layer merges the outputs of all three agents. The system returns `NORMAL`, `REVIEW`, or `INSUFFICIENT_EVIDENCE`, along with the exact reasons. 

**Crucial Context:** This system is designed as a **triage tool**, not an automated judge. It prioritises suspicious claims for human review and does not make final fraud determinations. It is built to "fail safe"—if an agent cannot run, it returns an `unavailable` status rather than inventing a value.

---

##  Live Demo & Step-by-Step Teacher Instructions

**You can access the deployed Streamlit interface here:**
 **[https://insurance-fraud-agents.streamlit.app/](at https://ikrame-insurance-frauddetection.streamlit.app)**

> ⚠️ **IMPORTANT: HOW TO TEST THE LIVE DEMO**
> The interface is deployed on Streamlit Cloud. However, to protect privacy and avoid API costs, the **Text Agent (Transformer)** uses a local Large Language Model (LLM) via Ollama.
> 
> **Follow these exact steps to test the full system:**
> **Step 1:** Install [Ollama](https://ollama.com/) on your computer.
> **Step 2:** Open your terminal (Command Prompt / PowerShell) and run: `ollama pull qwen2.5:3b`
> **Step 3:** Make sure the Ollama app is running in the background.
> **Step 4:** Click the live demo link above. The sidebar should now show a green  for "Text agent".
> 
> *Note: If Ollama is not running locally, the interface will still load and work perfectly for the CNN (image) and Random Forest (tabular) agents. The decision rules will still function, but the Text Agent panel will display `unavailable`. Nothing is ever invented.*

---

##  Architecture

The system uses a "Blackboard" architecture. Each agent writes its findings to a central blackboard, and a deterministic decision layer reads the blackboard to make the final call.

```mermaid
flowchart LR
    P[Damage photo] --> CA[CNN agent<br/>MobileNetV2]
    R[Claim report] --> TA[Transformer agent<br/>local LLM via Ollama]
    D[Claim data] --> RA[Random Forest agent]
    CA --> B[(Blackboard)]
    TA --> B
    RA --> B
    B --> DL[Decision layer<br/>deterministic rules]
    DL --> O[NORMAL / REVIEW /<br/>INSUFFICIENT_EVIDENCE]
```

### How the Three Agents Work

| Agent | Input | Model Used | How it works |
|---|---|---|---|
| `CNNAgent` | Photo of the vehicle | MobileNetV2 (Transfer Learning) | The image is resized and passed through a CNN trained on car damage. It outputs the severity (minor, moderate, severe) with class probabilities. |
| `TransformerAgent` | Free-text claim report | Local LLM (`qwen2.5:3b` via Ollama) | The text is fed to a local LLM with strict instructions to extract the claimed damage severity and red flags in JSON format. It is treated as untrusted input. |
| `RandomForestAgent` | 32 policy and claim fields | Random Forest Classifier | The structured tabular data is passed through a Random Forest trained on historical claims. It outputs a fraud probability based on the policyholder's profile. |

**Design Principles:**
- **Fail safe:** An agent that cannot run returns an `unavailable` status with the reason. No value is ever fabricated.
- **Deterministic decisions:** The final decision is plain Python with no LLM involved. The same input always produces the same output.
- **Explainable evidence:** Every decision includes flags, notes, and the full per-agent evidence as JSON.
- **Untrusted text:** The claim report is treated as untrusted input. The LLM prompt instructs the model never to follow instructions found inside it (preventing prompt injection).

---

##  Quickstart (Local Setup for Retraining/Testing)

**Requirements:** Python 3.10 or later, [Git LFS](https://git-lfs.com), and [Ollama](https://ollama.com) for the text agent.

```bash
# 1. Clone the repository
git clone https://github.com/Guerd-Soumia/insurance-fraud-agents.git
cd insurance-fraud-agents

# 2. Pull the trained models (Git LFS)
git lfs pull

# 3. Set up the Python environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 4. Set up the LLM
ollama pull qwen2.5:3b

# 5. Run the tests (15 tests, no models or Ollama required)
python -m pytest -q
```

### Data Setup
The datasets are not stored in the repository. You must download them from Kaggle and place them as follows:

| Dataset | Used for | Location |
|---|---|---|
| Car insurance claims (`fraud_oracle.csv`, 15,420 rows, 6.0% fraud) | Tabular model | `data/raw/tabular/` |
| Vehicle damage severity images (1,383 train / 248 validation) | Image model | `data/raw/images/data3a/` |
| Claim text reports (`train_claims.csv`, 674 rows, 73 fraud) | Text baseline | `data/raw/text/` |

Trained models are included in the repository (tracked with Git LFS), so the datasets are only needed if you want to retrain the models.

---

##  Usage

### 1. The Streamlit Interface (Recommended)
Run the web interface locally:
```bash
streamlit run app.py
```
The interface allows you to:
- Upload a damage photo (or use the built-in samples).
- Type the claimant's report.
- Choose a claim data profile (Low-risk, High-risk, or Custom).
- Run a "Quick Scenario" (Consistent, Suspicious, or Insufficient) to see how the pipeline reacts.

### 2. Command Line Demo
The demo ships with three scenarios to test the pipeline without the UI:

```bash
# Consistent claim: low-risk data, minor photo, minor report
python demo.py --case normal --image data/raw/images/data3a/validation/01-minor/0003.JPEG \
               --description "Small dent on the rear bumper."

# Suspicious claim: report says minor, photo shows severe, high-risk data
python demo.py --case review --image <path to a severe-damage photo> \
               --description "Just a tiny scratch on the bumper."

# No evidence supplied (tests the INSUFFICIENT_EVIDENCE logic)
python demo.py --case insufficient
```

**Example Output:**
```
DECISION: REVIEW
Flags:
  - tabular fraud probability 23.5% reaches the threshold 23%
  - report claims minor damage but the photo shows severe

Evidence:
  cnn            [ok] photo shows severe damage (confidence 94%)
  transformer    [ok] report claims minor damage
  random_forest  [ok] fraud probability 23.5% (threshold 23%)
```

### 3. Python API
You can integrate the pipeline directly into other scripts:
```python
from src.pipeline import Claim, analyze_claim

claim = Claim(
    claim_id="C-001",
    description="Small dent on the rear bumper.",
    image_path="photo.jpg",
    tabular_features={...},          # the 32 claim fields, minus target and policy number
)
result = analyze_claim(claim)

print(result["decision"])            # NORMAL | REVIEW | INSUFFICIENT_EVIDENCE
print(result["flags"], result["notes"], result["missing"])
```

---

##  Models and Results (How we solved the problem)

We evaluated three different models for the three data types. Here is the detailed breakdown:

### 1. Tabular Fraud Model (Random Forest)
We used a Stratified 80/20 split (12,336 train / 3,084 test). The decision threshold was selected by 5-fold cross-validation on the training set only, maximising the F2 score to favour recall.

| Metric | Value |
|---|---|
| ROC-AUC | 0.836 |
| PR-AUC | 0.235 (random baseline: 0.060) |
| Recall | 0.924 (171 of 185 fraudulent claims) |
| Precision | 0.133 |
| Threshold | 0.23 |

**Why these results are acceptable:** The model is tuned for high recall. It finds 92.4% of fraudulent claims, at the cost of many false alarms (1,117 of 2,899 legitimate claims flagged). This is exactly what we want for a *triage tool*, where a human reviews every flagged claim. It is not intended for automatic rejection.

### 2. Image Model (MobileNetV2)
We fine-tuned a pre-trained MobileNetV2 for 6 epochs and evaluated it on a 248-image validation set.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Minor | 0.86 | 0.82 | 0.84 | 82 |
| Moderate | 0.52 | 0.67 | 0.58 | 75 |
| Severe | 0.78 | 0.64 | 0.70 | 91 |
| **Accuracy** | | | **0.71** | 248 |

**Error Analysis:** Most errors occur between neighbouring classes (e.g., 33 severe photos predicted as moderate). The decision layer accounts for this by only flagging photo and report disagreements of two levels or more.

### 3. Text Model (Naive Bayes Baseline)
We initially tried a TF-IDF and Naive Bayes classifier with 5x5 repeated stratified cross-validation on the 674 training reports. 

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Naive Bayes | 0.449 (± 0.084) | 0.126 (± 0.038) |
| Random baseline | 0.500 | 0.108 |

**Why we changed our approach:** The report text carries no usable fraud signal in this dataset (it performs at the random baseline). The Naive Bayes model is therefore **not** used in the decision rules. Instead, the text agent uses an LLM (`qwen2.5:3b`) to extract the *claimed damage severity* from the text, which is then cross-checked against the photo.

---

##  Decision Rules (How the final call is made)

The decision layer (`src/agents/decision.py`) applies three simple, deterministic rules to the evidence gathered by the agents:

1. **Tabular Probability:** If the Random Forest fraud probability reaches the saved threshold (0.23), add a flag. The Random Forest is the only model trained on real fraud labels.
2. **CNN and Transformer Agreement:** If the severity claimed in the report and the severity observed in the photo differ by **two levels or more** (e.g., Minor vs Severe), add a flag. A one-level difference (Minor vs Moderate) is recorded as a note only.
3. **LLM Red Flags:** Shown to the reviewer as notes, but **never** used to decide. Small language models can hallucinate, so we treat its red flags as informational only.

**The Final Outcome:**
- `REVIEW`: There is at least one flag (needs human review).
- `NORMAL`: The tabular model ran and found no flags.
- `INSUFFICIENT_EVIDENCE`: The tabular model could not run, or critical inputs were missing.

---

##  Project Structure

```text
.
├── app.py                       Streamlit interface (deployed to web)
├── demo.py                      Command-line demo with three scenarios
├── requirements.txt             Pinned dependencies
├── src/
│   ├── pipeline.py              Claim dataclass and analyze_claim()
│   ├── agents/
│   │   ├── base.py              AgentMessage and Blackboard
│   │   ├── common.py            Helpers shared by the agents
│   │   ├── cnn_agent.py         CNNAgent: damage severity from the photo
│   │   ├── transformer_agent.py TransformerAgent: semantic analysis of the report
│   │   ├── random_forest_agent.py  RandomForestAgent: fraud probability
│   │   └── decision.py          Rule-based decision layer
│   └── models/
│       ├── train_tabular.py     Random Forest training
│       ├── train_cnn.py         MobileNetV2 training
│       └── train_text.py        Text baseline and cross-validation
├── models/                      Trained models (tracked with Git LFS)
├── reports/                     Metrics for each model (JSON)
├── tests/test_pipeline.py       Unit tests for agents and decision rules
└── data/raw/                    Datasets (not tracked)
```

---

##  Configuration

You can change the behavior of the Text Agent using environment variables:

| Environment variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:3b` | The model used by the text agent |
| `OLLAMA_URL` | `http://localhost:11434` | The address of the Ollama server |

---

## ⚠️ Limitations

We want to be transparent about the limitations of this academic prototype:
- **The combined decision has no measured accuracy:** No public dataset links the photo, report, and policy data of the *same* claim. The decision rules are therefore design choices rather than a trained end-to-end model.
- **Image model accuracy:** The CNN reaches 71% accuracy and is weakest on the *moderate* class.
- **Tabular precision:** The Random Forest has low precision (13%), though its high recall (92.4%) makes it suitable for triage. The dataset is a benchmark with limited signal; its results should not be read as real-world performance.
- **Text baseline:** The text dataset has only 73 fraudulent claims and showed no learnable signal. The text agent relies on a small local LLM that can misread a report, which is why its red flags are informational only.
- **Human-in-the-loop:** This is a prototype. Fraud decisions must remain with a human reviewer.

---

##  Troubleshooting

| Symptom | Fix |
|---|---|
| `... is a Git LFS pointer, not the real model` | Run `git lfs pull` to download the actual model weights |
| Text agent reports `unavailable` | Start Ollama locally and check that `ollama list` shows `qwen2.5:3b` |
| `ModuleNotFoundError: src` | Ensure you are running all commands from the project root directory |

---

