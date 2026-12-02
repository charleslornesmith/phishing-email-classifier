# Phishing Email Classifier

A phishing email detector built by fine-tuning DistilBERT in PyTorch, compared against a TF-IDF + logistic regression baseline. Most of the interesting work turned out to be in the data: the public dataset had the answer written into every email, and the two classes could be told apart by their email headers alone. Fixing both was necessary before any of the scores meant anything.

## Results

Held-out test set of 2,858 emails (1,197 phishing, 1,661 safe), evaluated once after all choices were made on the validation set.

| Model | Precision | Recall | F1 | False alarms | Missed phishing |
|:--|--:|--:|--:|--:|--:|
| TF-IDF + logistic regression | 0.996 | 0.982 | 0.989 | 5 | 22 |
| DistilBERT, threshold 0.5 | 0.996 | 0.993 | 0.995 | 5 | 8 |
| **DistilBERT, threshold 0.2** | **0.995** | **0.995** | **0.995** | **6** | **6** |

At the chosen threshold, DistilBERT misses **73% fewer phishing emails** than the baseline (6 vs 22) for one extra false alarm.

## What I found in the data

**1. Label leakage in every email.** The dataset was formatted for training a chatbot: each email starts with *"Is the following email safe or phishing??"* and ends with *"Email type is: phishing email"* (or *safe email*). All 30,651 emails contained their own label. A model trained on this only has to read the last line, so I stripped the prompt and the answer before doing anything else.

**2. The models were recognising the source, not phishing.** After removing the leak, DistilBERT still scored 0.9986 F1 on validation, which seemed too good. The baseline's highest-weighted features showed why:

- phishing side: `ceas challenge`, `gvc`, `receiver user7`, `0300`
- safe side: `python`, `opensuse`, `receiver user6`, `2007`

The phishing emails come from the CEAS 2008 spam challenge (anonymised addresses like `user7@gvc.ceas-challenge.cc`) and the safe emails are mostly from tech mailing lists, each with different header patterns. I removed the `Date`, `Sender`, `Receiver` and similar header lines. That also exposed **2,080 emails that were duplicates apart from their headers**, which I removed (30,651 → 28,571 emails). After this, the top features were mostly real content (`replica`, `watches`, `love`, `health` vs `wrote`, `thanks`, `re`).

## Approach

- **Data:** 28,571 emails after cleaning (58% safe, 42% phishing), stratified 80/10/10 train/validation/test split.
- **Baseline:** TF-IDF on words and word pairs (50k features, fit on train only) with logistic regression.
- **DistilBERT:** `distilbert-base-uncased` with a 2-class head, trained for 2 epochs using a PyTorch training loop with AdamW (lr 3e-5), linear learning-rate warmup and decay, fp16 mixed precision and gradient clipping. About 3 minutes on a Colab T4 GPU.

## Experiments (validation set)

**Input length.** Halving the token limit from 256 to 128 gave the same F1 at about half the training time, so I used 128.

| Max tokens | Val F1 | Training time |
|--:|--:|--:|
| 128 | 0.9975 | ~3 min |
| 256 | 0.9967 | ~5 min |

**Decision threshold.** For a security filter, letting a phishing email through is worse than a false alarm. I swept thresholds from 0.1 to 0.9 on validation and picked 0.2. On the test set this cut missed phishing from 8 to 6 for one extra false alarm.

## Error analysis

Reading the remaining test mistakes was more useful than the scores:

- **Many "errors" are labelling problems.** Several false alarms are marketing emails labelled safe (a survey reward offer, a "30 days free" subscription offer), and some "missed phishing" emails look legitimate (a mailing-list reply, a spam-filter bounce notice, a newsletter). The model was arguably right on these.
- **Very short emails** ("Please deduct $164 from the money you have. Ta, Rachel") give the model almost nothing to work with.
- **Casual social engineering is the real weakness.** A friendly romance-scam opener with no links or spam vocabulary was scored as completely safe. The model has learned what spammy *language* looks like, not manipulation written like a normal personal email.

## Limitations and next steps

- The "phishing" class is mostly general spam (deals, offers) from 2008 rather than credential-theft phishing, and the safe class is mostly tech mailing lists. The model may do worse on modern phishing or everyday work email.
- Phishing emails are much shorter than safe ones (median 288 vs 736 characters), so length is likely part of what both models use.
- Next: evaluate on a different, more recent phishing dataset to see whether the model generalises, and quantize the model for faster CPU inference.

## How to run

Open `phishing_classifier.ipynb` in Google Colab, select a T4 GPU (Runtime → Change runtime type), and run all cells. The dataset downloads automatically from HuggingFace. Results can vary slightly between runs because of GPU non-determinism.

## Data

[drorrabin/phishing_emails-data](https://huggingface.co/datasets/drorrabin/phishing_emails-data) on HuggingFace, derived from the Kaggle "Phishing Emails" dataset by subhajournal. No license is listed on the dataset page.

## Tools

Python, PyTorch, HuggingFace Transformers and Datasets, scikit-learn, pandas.
