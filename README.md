# PayGuard: Fraud Detection and Complaint Triage

## Project Overview

This project explores two problems for PayGuard, a fictional digital payments company:

- **Part A:** Detect potentially fraudulent card transactions using machine learning.
- **Part B:** Classify and summarize customer complaints using a Large Language Model (LLM).
- **Part C:** Evaluate whether these solutions are suitable for production and recommend appropriate next steps.

The main focus is not only building working prototypes, but also evaluating their reliability, limitations, and business value.

---

## Part A: Fraud Detection

**Dataset:** Credit Card Fraud Detection Dataset (Kaggle).

The dataset contains 284,807 transactions, including 492 fraudulent transactions (0.173%). No missing values were found.

### Data Preparation

I sorted transactions chronologically using the `Time` column and divided the dataset into:

- 70% training data
- 15% validation data
- 15% testing data

The `Time` column was retained for chronological sorting but excluded from the predictive features.

This approach helps evaluate the model on later transactions rather than randomly mixing past and future records.

The dataset is highly imbalanced because fraudulent transactions represent only 0.173% of all transactions. Therefore, accuracy alone is not sufficient to evaluate model performance.

### Model Comparison

I compared three classification approaches:

- **Gaussian Naive Bayes:** Baseline model.
- **Logistic Regression:** Uses StandardScaler and balanced class weights.
- **Random Forest:** Uses balanced subsampling to address class imbalance.

All models were compared using Average Precision on the same validation set.

| Model                | Validation Average Precision |
| -------------------- | ---------------------------: |
| Gaussian Naive Bayes |                        4.96% |
| Logistic Regression  |                       83.97% |
| Random Forest        |                       87.37% |

Random Forest achieved the highest validation Average Precision, indicating better ranking of fraudulent transactions across classification thresholds.

### Cost-Based Threshold Selection

Instead of selecting a threshold arbitrarily, I evaluated different thresholds using an illustrative business cost function.

The estimated cost includes:

- The total transaction amount of missed fraud cases, used as a proxy for potential exposure.
- The assumed manual-review cost for each false-positive alert.

The cost calculation is:

**Estimated Cost = Missed Fraud Amount + (False Positives × Review Cost per Alert)**

I tested five different assumptions for the manual-review cost.

| Review Cost per Alert | Logistic Regression | Random Forest |
| --------------------: | ------------------: | ------------: |
|                     1 |              229.55 |        169.08 |
|                     5 |              501.55 |        189.08 |
|                    10 |              841.55 |        214.08 |
|                    25 |             1698.81 |        289.08 |
|                    50 |             2998.81 |        403.56 |

Random Forest produced a lower estimated validation cost in all five scenarios.

The selected threshold was **0.12**, using an assumed review cost of 5 per alert.

The threshold remained 0.12 across the first four review-cost scenarios and changed to 0.28 in the highest-cost scenario.

**Important assumptions:** The review cost of 5 is illustrative, not an actual PayGuard operational cost. Transaction amounts are also used only as an exposure proxy because the dataset does not establish PayGuard's currency or actual financial losses. These assumptions must be replaced with real business data before deployment.

### Final Test Results

The selected Random Forest model with threshold 0.12 was evaluated on the held-out test set.

| Metric            | Result |
| ----------------- | -----: |
| Accuracy          | 99.94% |
| Precision         | 78.00% |
| Recall            | 75.00% |
| F1-score          | 76.47% |
| Average Precision | 77.36% |
| True Positives    |     39 |
| True Negatives    | 42,659 |
| False Positives   |     11 |
| False Negatives   |     13 |

The model correctly detected 39 of the 52 fraudulent transactions in the test set. However, it missed 13 fraudulent transactions and incorrectly flagged 11 genuine transactions.

The estimated test cost was 2427.40 under the assumed review cost of 5 per alert. The missed fraud transactions had a combined dataset transaction amount of 2372.40.

The test Average Precision was lower than the validation Average Precision, indicating a generalization gap that requires further investigation.

These results support further controlled testing, but do not justify automatic transaction blocking.

### Real-Time Inference Considerations

The trained model is saved and can be loaded through `predict.py` to generate fraud scores and predictions for sample transactions.

For a production system:

- Input features must follow the same format and order used during training.
- The dataset's anonymized PCA features (V1–V28) must be available or consistently generated.
- Only features available at transaction time should be used.
- Prediction latency, model performance, and changing fraud patterns must be monitored.

The current prediction script demonstrates inference on historical dataset records. It is not a live payment-processing integration.

---

## Part B: Complaint Triage

**Dataset:** `CCDB_Export_21_August_2026.csv` (CFPB Consumer Complaint Database).

I prepared a sample of 400 complaints for the complaint-triage experiment.

**LLM Used:** GPT-OSS-20B through the Groq API.

### System Functionality

The system processes customer complaints and returns structured JSON containing:

- `category`
- `urgency`
- `summary`
- `requires_human`
- `confidence_note`

Python validates the model output and applies additional checks to identify sensitive complaints that should be reviewed by a human.

The system includes error handling, retries, and fallback behaviour for unsuccessful API responses.

### Evaluation

I manually labelled a subset of 60 complaints and compared the AI-generated results against these human labels.

The AI's more detailed categories were mapped into four broader human-labelled categories for comparison:

- Billing refunds
- Account access
- Fraud security
- General support

This mapping makes comparison possible, but it reduces category-level detail and may group different complaint types together.

**Evaluation results:**

| Metric                              | Result |
| ----------------------------------- | -----: |
| Human-labelled complaints           |     60 |
| Successfully evaluated              |     60 |
| Broad-category routing accuracy     | 58.33% |
| Human-review recall                 | 90.91% |
| Human-review precision              | 74.07% |
| Correct human-review cases detected |     40 |
| Human-review cases missed           |      4 |
| Unnecessary human-review flags      |     14 |

The system detected 40 of the 44 complaints marked for human review, but missed four cases.

The results show that the system can identify many complaints requiring human attention, but its broad-category routing accuracy is not yet reliable enough for independent production use.

### Limitations

- Evaluation was performed on only 60 manually labelled complaints.
- The mapping from seven AI categories to four human-labelled categories loses detail.
- The evaluation sample is not sufficient to establish performance across all complaint types.
- Human labels and evaluation results require further independent verification.
- API rate limits can affect batch processing.
- Actual provider token usage and total operating costs need to be measured.

### API Cost Estimation

An initial API cost estimate was calculated using assumed token usage and pricing.

**Cost per Complaint:**

`[(Input Tokens × Input Price) + (Output Tokens × Output Price)] / 1,000,000`

Assumptions:

- Input tokens: 800
- Output tokens: 200
- Input price: $0.075 per million tokens
- Output price: $0.30 per million tokens

Estimated cost per complaint: **$0.00012**

Estimated cost for 50,000 complaints: **$6.00**

This is an illustrative estimate, not a measured production cost. Actual token usage, retries, infrastructure, and human-review expenses are not included. Real provider usage and pricing must be measured before making a deployment decision.

---

## Part C: Production Recommendation

The experiments demonstrate potential, but neither system is ready for fully autonomous production use.

### Fraud Detection

I recommend a controlled, human-reviewed fraud-detection pilot using Random Forest with a threshold of 0.12 as the initial candidate.

The model should generate alerts rather than automatically block transactions.

Before deployment, PayGuard should:

- Validate the model using representative company transaction data.
- Establish actual fraud-loss and manual-review costs.
- Monitor missed fraud cases and false-positive alerts.
- Reassess the threshold using real operational costs.
- Investigate the validation-to-test performance gap.

### Complaint Triage

I recommend keeping complaint triage in a limited, human-supervised testing stage.

Human agents should verify category assignments and review sensitive or uncertain complaints.

Before expanding the system, PayGuard should:

- Evaluate a larger independently labelled complaint sample.
- Improve category-routing accuracy.
- Investigate the four missed human-review cases.
- Measure actual API usage and operating costs.
- Assess data-residency requirements before using an external LLM provider with customer information.

### Overall Decision

Both solutions are suitable for further experimentation, but the evidence does not support autonomous decision-making.

Fraud detection should proceed to a controlled shadow-mode pilot, where predictions are monitored without automatically blocking transactions.

Complaint triage should remain human-supervised until routing accuracy and escalation reliability improve.

A more detailed production recommendation is provided in `Memof.pdf`.

---

## Project Setup

### Requirements

Python, pandas, numpy, scikit-learn, joblib, groq, and python-dotenv.

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

For complaint triage, add the `GROQ_API_KEY` to a local `.env` file. Do not include the API key in the submission.

### Run Part A

From the project root:

```bash
python fraud_detection/train.py
python fraud_detection/predict.py
```

### Run Part B

From the project root:

```bash
python complain_triage/prepare_data.py
python complain_triage/batch_triage.py
```

API rate limits should be considered before running larger batches.

---

## AI Usage

ChatGPT was used for code generation, debugging, implementation guidance, and documentation assistance.

Groq's GPT-OSS-20B model was used for complaint classification and summarization.

The problem understanding, evaluation decisions, interpretation of results, and final responsibility were mine.

Further details are provided in `AI_USAGE.md`.

---

## Scope Decisions: What I Cut and Why

- **Complex ensemble models:** I focused on three manageable classification approaches rather than implementing more complex ensembles.
- **Extensive hyperparameter tuning:** I prioritized model comparison, validation-based threshold selection, and cost sensitivity analysis over exhaustive optimization.
- **Full complaint batch processing:** I prepared 400 complaints but used a manually labelled subset of 60 for evaluation. API rate limits also limited larger-scale processing.
- **User interface and production deployment:** I did not implement a UI or deploy a live service because the assignment focused on prototypes, evaluation, and production recommendations.
- **LLM fine-tuning:** I used prompting and output validation instead of fine-tuning to keep the complaint-triage solution lightweight and within scope.
