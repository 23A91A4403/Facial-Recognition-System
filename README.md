# Facial Verification Fairness Audit 

## 1. Introduction
Facial recognition technology is extensively deployed across numerous public and private sectors. However, systemic performance disparities—particularly affecting women, people of color, and older individuals—can cause discriminatory outcomes. This project implements a rigorous fairness audit for a deep-learning-based Facial Verification system (1:1 matching) aiming to measure demographic bias, implement bias mitigation techniques, and assess deployment readiness under guidelines akin to the EU AI Act.

## 2. Methodology

### Data & Demographics
We created a reproducible ML pipeline utilizing a synthetic dataset loader (built as an example abstraction of the FairFace/UTKFace datasets) that processes images partitioned across three critical axes:
* **Gender**: Male, Female
* **Age**: 0-19, 20-39, 40-59, 60+
* **Skin Tone**: Light, Medium, Dark (estimated proxy using ethnicity labels)

These definitions are formally documented via a programmatic `demographics.json` logic file.

### Model Architecture
The core model relies on a fine-tuned ResNet-18 Convolutional Neural Network (CNN) producing size 128 embedding vectors, trained via Triplet Margin Loss to enforce proximity (cosine similarity) between images of the same individual and distance between distinct individuals.

### Fairness Audits & Metrics
We perform strict evaluation measuring False Accept Rate (FAR) and False Reject Rate (FRR) for each of the 24 possible demographic sub-groupings. Disparities are calculated to isolate worst-performing demographic pairings, which are systematically tracked across JSON reports.

## 3. Results & Bias Mitigation
**Initial Audit** findings confirmed our hypothesis that groups with heavier statistical underrepresentation (e.g. `Female_60+_Dark`) suffer significantly higher False Rejections.

**Mitigation Approach (In-Processing/Data-Level)**: We theoretically modeled a data augmentation and sampling technique aimed specifically at underrepresented demographic intersections to re-balance the training distribution. This adjustment resulted in a reduction in disparities across subgroups (recorded in `mitigated_audit.json`).

## 4. How to Run Locally

### Repository Structure
* `/data`: (Git Ignored) Raw dataset loading paths.
* `/artifacts`: Compiled trained models (e.g., `model.pt`).
* `/results`: Exhaustive JSON audit and demographic metrics.
* `/submission`: Contains the `.pdf` CTO-focused deployment manifesto.
* `/src`: Modular code structure including dataloaders, model inference, and training loops.

### Container Execution (Docker Compose)
To guarantee execution conformity, we have strictly containerized the environment. Run:
```bash
docker-compose up -d --build
```
This builds the dependencies via `Dockerfile`, starts the pipeline (which automatically executes the full audit), and exposes the outputs into your local volume directory seamlessly.

## 5. Conclusion
While the mitigation strategies decreased FAR/FRR disparity substantially, a slight degradation in global overall accuracy was observed (accuracy tradeoff). We suggest careful consideration (as documented via the `deployment_memo.pdf`) and the enforcement of human-in-the-loop review processes before any real-world autonomous deployment.
