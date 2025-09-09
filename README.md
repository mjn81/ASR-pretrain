# Speech Recognition Using Pre-trained Models (Whisper Fine-Tuning)

This repository contains the implementation, training, and evaluation of **Whisper (small)** for **Persian Automatic Speech Recognition (ASR)**. The project follows a **two-phase training strategy**:  
1. Training only the decoder (frozen encoder).  
2. Fine-tuning the entire model.  

The work is based on the report *Speech Recognition Using Pre-trained Models* (Spring 2025) by *Mohammad Javad Najafi*.

---

## 📌 Project Overview

### 🎯 Goal
To fine-tune a pre-trained **Whisper model** for Persian ASR and compare results across two training phases, analyzing performance with **greedy vs. beam search decoding**.

---

### 🔹 Dataset
- **Corpus**: Multi-speaker Persian dataset.  
- **Sampling Rate**: Resampled to **16kHz** (Whisper requirement).  
- **Durations**: Filtered to **0.5–20s** (removes extreme short/long utterances).  
- **Splits**:  
  - Training: 13,332 samples  
  - Validation: 1,489 samples  
  - Test: 749 samples  
- **Text Normalization**:  
  - Unified Arabic/Persian characters (ي → ی, ك → ک).  
  - Removed diacritics/punctuation.  
  - Converted Persian → Arabic numerals (۰–۹ → 0–9).  
  - Cleaned whitespace.  

---

## 🧩 Model

### Whisper (small)
- **Architecture**: Transformer encoder–decoder.  
- **Encoder**: Log-Mel spectrogram → hidden features.  
- **Decoder**: Autoregressive token prediction.  
- **Tokenizer**: Multilingual, handles Persian.  
- **Training Strategy**:  
  - **Phase 1**: Frozen encoder, trained decoder.  
  - **Phase 2**: Entire model fine-tuned.  

---

## 📊 Results

### Phase 1 (Frozen Encoder)
| Dataset   | Greedy WER | Beam (3) | Beam (5) |
|-----------|------------|----------|----------|
| Validation| 15.37%     | 31.99%   | 32.12%   |
| Test      | 18.66%     | 31.77%   | 32.06%   |

### Phase 2 (Full Fine-Tuning)
| Dataset   | Greedy WER | Beam (3) | Beam (5) |
|-----------|------------|----------|----------|
| Validation| 12.42%     | 29.36%   | 29.77%   |
| Test      | 15.81%     | 29.23%   | 29.87%   |

- **Greedy decoding outperformed beam search** — a counterintuitive but consistent result, possibly due to dataset size and over-optimization.  
- Fine-tuning improved test WER from **18.66% → 15.81%** (absolute gain of 2.85%).  

---

## 🔎 Sample Outputs

### Phase 1
- **Correct**: ناامن ها این اوج نقطه مرجع:  
- **Incorrect**: به سپس و م دهیم شهر را سرتیفلایی فرمانده...

### Phase 2
- Improved corrections of Phase 1 errors.  
- Errors remain in **proper names** (e.g., فلاح → الله) and **similar-sounding substitutions** (اعزامش → احسامش).  

---

## ⚙️ Training Details

### Learning Rates
- Phase 1: **2e-4** (decoder only).  
- Phase 2: **1e-5** (entire model fine-tuning).  

### Memory Optimizations
- **Gradient Accumulation** (effective batch size 48).  
- **Mixed Precision (fp16)**.  
- **Gradient Checkpointing**.  
- Manual **CUDA memory management** (`torch.cuda.empty_cache()`).  

---

## 📂 Repository Structure
```

├── data/                    # Preprocessed Persian dataset
├── preprocessing/           # Resampling, filtering, normalization
├── whisper\_finetune/
│   ├── train\_phase1.py      # Train decoder only
│   ├── train\_phase2.py      # Full fine-tuning
│   ├── evaluate.py          # Evaluation scripts
├── results/
│   ├── training\_curves.png
│   ├── evaluation\_phase1.csv
│   ├── evaluation\_phase2.csv
│   └── sample\_outputs.txt
└── README.md

````

---

## 🚀 Getting Started

### Install Dependencies
```bash
pip install torch transformers datasets librosa soundfile jiwer matplotlib
````

### Train Models

```bash
# Phase 1 (frozen encoder)
python whisper_finetune/train_phase1.py --config configs/phase1.yaml

# Phase 2 (full fine-tuning)
python whisper_finetune/train_phase2.py --config configs/phase2.yaml
```

### Evaluate

```bash
python whisper_finetune/evaluate.py --checkpoint checkpoints/phase2.pth --decode greedy
```

---

## 📌 Conclusion

* Fine-tuning Whisper on Persian improved WER by **\~3% absolute**.
* **Greedy decoding > Beam search** for this dataset.
* Pre-trained models (Whisper) vastly outperform traditional HMM/GMM-based ASR pipelines.
* Challenges: Neutralizing dataset inconsistencies, VRAM limits, and proper handling of long utterances.

---

## 📜 License

MIT License © 2025 Mohammad Javad Najafi
