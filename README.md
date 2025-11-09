# 🧠 Multimodal Health Misinformation Detection (MMHealth Reproduction)

This repository reproduces and extends the **MMHealth** baseline study for multimodal health misinformation detection using **Large Multimodal Models (LMMs)** such as **Qwen2-VL**, **LLaVA-Vicuna**, and **LLaVA-Mistral**.
It supports **zero-shot** and **few-shot** inference, **reproducibility testing**, and **computational profiling** for evaluating model reliability, provenance awareness, and scalability.

---

## 🚀 Features

* ✅ **Reproduction of MMHealth experiments** with controlled subsets
* 🧩 **Multimodal input support:** text + multiple image variants
* 🧠 **Zero-shot and few-shot prompting** for misinformation classification
* 📊 **Automatic metric computation:** precision, recall, F1-score, macro-F1, Cohen’s κ
* ♻️ **Reproducibility runner** with multi-seed evaluation and variance analysis
* ⚙️ **Resource profiling:** runtime, GPU/CPU memory, throughput
* 💡 **Extensible design:** plug-in architecture for new models or prompting paradigms

---

## 📦 Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/juanmarvaldes25/mmhealth-framework.git
cd mmhealth-framework
```

### 2️⃣ Create and activate a Python environment

```bash
python3 -m venv venv
source venv/bin/activate     # On Windows: venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

Typical dependencies include:

```
torch>=2.2
transformers>=4.40
huggingface-hub
pillow
scikit-learn
psutil
numpy
```

---

## 🧮 Dataset Setup

This framework expects the **MMHealth** or **Med-MMHL** dataset in JSON format.

Example path:

```
text_data/Med-MMHL.json
```

Each record must include:

* `text` fields (`original`, `llama3`, `qwen`, etc.)
* `image` paths for each variant (`original`, `sdxl`, `vae`, `flux`, etc.)
* Binary `label` (`0 = mis_information`, `1 = real_information`)

> ⚠️ Note: Image paths must be valid local paths. Invalid or missing entries are automatically skipped during runtime.

---

## 🧠 Running Experiments

### 🧩 Zero-shot Inference

Run a single zero-shot experiment with any supported model:

```bash
python multimodal_infer.py --model qwen --text original --image original --max 20
```

Example configurations:

| Model         | Command                                       | Description                                                  |
| ------------- | --------------------------------------------- | ------------------------------------------------------------ |
| Qwen2-VL      | `--model qwen --text original --image all_ai` | Evaluate Qwen2-VL on all AI-generated images with human text |
| LLaVA-Vicuna  | `--model llava2 --text llama3 --image sdxl`   | LLaVA-Vicuna using LLaMA3 text and SDXL images               |
| LLaVA-Mistral | `--model llava --text all_ai --image all_ai`  | Evaluate on all AI-generated modalities                      |

---

### 🧠 Few-shot Inference

To enable few-shot prompting, add `--fs`:

```bash
python multimodal_infer.py --model qwen --text original --image sdxl --fs --max 20
```

Few-shot examples are automatically sampled from the dataset and prepended to the prompt as labeled demonstrations.

---

### 🔁 Reproducibility Testing

The script can automatically run multiple random seeds to assess stability:

```bash
python multimodal_infer.py --model qwen --text original --image original --seeds 0 1 2 3
```

It reports:

* Mean and standard deviation of macro-F1
* Coefficient of Variation (CV)
* Cohen’s Kappa across runs

Example output:

```
📈 macro-F1 = 0.642 ± 0.021 (CV=3.2%), κ=0.583
```

---

## 📊 Output Metrics

For each experiment, the system logs:

| Metric                      | Description                                      |
| --------------------------- | ------------------------------------------------ |
| Precision, Recall, F1-score | Standard classification performance metrics      |
| Macro-F1                    | Average F1 across classes (balanced performance) |
| Cohen’s κ                   | Inter-run agreement score                        |
| Runtime (s)                 | Total execution time                             |
| GPU/CPU Memory (MiB)        | Peak resource usage                              |
| Quality–Throughput (QT)     | Optional combined efficiency metric              |

---

## ⚙️ Command-Line Arguments

| Argument  | Default      | Description                                                |
| --------- | ------------ | ---------------------------------------------------------- |
| `--model` | `"qwen"`     | Choose between `qwen`, `llava`, or `llava2`                |
| `--text`  | `"original"` | Text source (`original`, `qwen`, `llama3`, `all_ai`, etc.) |
| `--image` | `"original"` | Image source (`original`, `sdxl`, `vae`, `all_ai`, etc.)   |
| `--max`   | `20`         | Number of dataset records to process                       |
| `--seeds` | `[0,1,2]`    | List of random seeds for reproducibility runs              |
| `--fs`    | `False`      | Enables few-shot mode if set                               |
| `--help`  |              | Display CLI usage summary                                  |

---

## 🖥️ Example Outputs

```
🚀 Running inference: model=qwen, text=original, image=original
🧩 Evaluating sample 5/20 | Text: ORIGINAL | Image: ORIGINAL
────────────────────────────────────────────
✅ Samples evaluated: 19
              precision    recall  f1-score   support
mis_info        0.69       0.63      0.66         8
real_info       0.74       0.80      0.77        11
macro-F1 = 0.72 ± 0.02 (CV=3.1%), κ=0.58
⏱ Total runtime: 340.2s | GPU 18250MiB | CPU 1620MiB
```

---

## 🧩 Architecture Overview

The framework follows a **modular, layer-based design**:

1. **Data Loader Layer** – Reads and validates dataset entries
2. **Preprocessing Layer** – Normalises text and image inputs
3. **Inference Engine** – Executes model-specific reasoning (Qwen/LLaVA)
4. **Evaluation Layer** – Computes metrics, reproducibility, and efficiency
5. **Reporting Layer** – Prints and logs summary results

See the thesis *System Design* chapter for detailed architecture and data flow diagrams.

---

## 🧱 Reproducibility and Ethics

All experiments use:

* Fixed random seeds for reproducibility
* Deterministic dataset loading
* Controlled environment versions (PyTorch 2.2, Python 3.10)

> ⚠️ *This code is for research and educational use only. Models and datasets may contain biases or synthetic data. Do not deploy without appropriate ethical review.*

---

## 📜 Citation

If you use or reference this framework, please cite:

```bibtex
@misc{valdes2025mmhealthframework,
  author       = {Juan Valdes Gonzalez},
  title        = {A Modular Framework for Multimodal Health Misinformation Detection},
  year         = {2025},
  note         = {Thesis A, Macquarie University},
  url          = {https://github.com/juanmarvaldes25/mmhealth-framework}
}
```

---

## 🧩 Acknowledgements

This project builds upon open-source research including:

* **MMHealth** (Zhang et al., 2025)
* **Med-MMHL** (Sun et al., 2023)
* **Qwen2-VL**, **LLaVA-Vicuna**, **LLaVA-Mistral**

Special thanks to supervisors and peers for providing dataset access and feedback.

---

## 🔒 Environment and Security

* Hugging Face authentication tokens should be stored via environment variable:

  ```bash
  export HF_TOKEN="your_huggingface_token"
  ```

  Do **not** commit access tokens to public repositories.

---

## 🧩 Future Work

Planned enhancements include:

* Integration of **multi-agent debate frameworks**
* Dynamic **retrieval-augmented verification (RAG)** modules
* **Provenance attribution** at model-family level
* **Explainability visualisations** (e.g., cross-modal attention maps)

---

## 🏁 Contact

**Author:** Juan Valdes Gonzalez
**Affiliation:** Macquarie University – School of Engineering
**GitHub:** [@juanmarvaldes25](https://github.com/juanmarvaldes25)
**Email:** *[insert if required]*
