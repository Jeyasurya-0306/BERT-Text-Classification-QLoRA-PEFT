# Parameter-Efficient Fine-Tuning (PEFT) of BERT using QLoRA

## 💡 Project Summary

This project implements **Parameter-Efficient Fine-Tuning (PEFT)**, specifically **Quantized Low-Rank Adaptation (QLoRA)**, to fine-tune a pre-trained **BERT-base-uncased** model for binary text classification (IMDB sentiment dataset).

The core achievement is significantly **reducing memory consumption** and the number of **trainable parameters** while maintaining high predictive performance, demonstrating expertise in **resource-efficient deep learning deployment** for production environments.

---

## 🎯 Technical Execution & Efficiency

The architecture demonstrates a deep understanding of resource management and modern deep learning optimization techniques:

### 1. QLoRA & Quantization
* **Memory Efficiency:** Applied **4-bit quantization** using `bitsandbytes` to the BERT model, drastically reducing the GPU/RAM footprint required for training.
* **PEFT Implementation:** Integrated **QLoRA adapters** (`r=8`, `lora_alpha=32`) into the model's `query` and `value` attention matrices, restricting training to only the small, efficient adapter layers.

### 2. Optimized Training & Evaluation
* **Training Rigor:** Used the HuggingFace **`Trainer` API`** with **Early Stopping** (`patience=2`) to prevent overfitting.
* **Optimization Target:** The process was optimized for **F1-Score** (`metric_for_best_model="f1"`), ensuring the classifier is balanced, not just accurate.

### 📊 Parameter Analysis

The project includes a utility (`parameters.py`) to quantify the massive reduction in trainable parameters:

| Metric | Full Fine-Tuning (Theoretical) | QLoRA Implementation (Actual) |
| :--- | :--- | :--- |
| **Total Parameters** | 110M+ | 110M+ |
| **Trainable Parameters** | 110M+ | **[INSERT YOUR CALCULATED QLoRA TRAINABLE PARAMETER COUNT HERE]** |

---

## 🏗️ Project Workflow & Code Files

The repository is structured to separate concerns, making the pipeline clear and scalable:

| File Name | Description | Role in Pipeline |
| :--- | :--- | :--- |
| **`data.py`** | Loads, tokenizes, and formats the IMDB dataset for use with the HuggingFace `Trainer`. | Data Preprocessing |
| **`model.py`** | Configures **4-bit quantization**, loads BERT, and applies the **QLoRA adapter configuration**. | Model Configuration |
| **`training.py`** | Defines training arguments, implements **Early Stopping**, and executes the QLoRA fine-tuning process. | Training & Optimization |
| **`evaluation.py`** | Loads the final PEFT model and computes comprehensive metrics (F1, Precision, Recall, Accuracy). | Model Testing |
| **`prediction.py`** | Script for running live, interactive sentiment predictions using the optimized model. | Deployment Example |
| **`parameters.py`** | Utility to quantify and report the exact PEFT parameter reduction. | Technical Analysis |

---

## ⚙️ Setup and Execution

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/Jeyasurya-0306/BERT-Text-Classification-QLoRA-PEFT.git](https://github.com/Jeyasurya-0306/BERT-Text-Classification-QLoRA-PEFT.git)
    cd BERT-Text-Classification-QLoRA-PEFT
    ```
2.  **Install Dependencies:** (Ensure all libraries listed in your `requirements.txt` are installed, including `transformers`, `peft`, and `bitsandbytes`).
3.  **Run Pipeline (Sequential):**
    ```bash
    python data.py    # Prepares the dataset
    python training.py  # Fine-tunes the model with QLoRA
    python evaluation.py # Tests the model
    python prediction.py # Runs live predictions
    ```

## 📄 Documentation

* **`Parameter-Efficient Fine-Tuning of BERT for Text Classification using QLoRA.docx`**: The full project report detailing the objective, methodology, hyperparameter comparison, and technical conclusions.

## 🧑‍💻 Author

| Contact | Detail |
| :--- | :--- |
| **LinkedIn** | [Jeya Surya's Profile](https://www.linkedin.com/in/jeya-surya-2b8931378?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=android_app) |
| **Email** | jeyasurya.m02@GMAIL.COM |

***
