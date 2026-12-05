# AI Usage Disclosure

## AI Tools Used

- **ChatGPT:** Used for understanding assignment requirements, discussing model evaluation approaches, debugging errors, improving documentation, and reviewing code logic.
- **Groq API (GPT-OSS-20B):** Used in the complaint triage component to classify customer complaints, generate summaries, assign urgency, and identify cases requiring human review.
- **VS Code / AI coding assistance:** Used during development for code suggestions and troubleshooting where applicable.

## How AI Was Used

### Part A: Fraud Detection

- Helped understand class imbalance and chronological train-validation-test splitting.
- Assisted with comparing Gaussian Naive Bayes, Logistic Regression, and Random Forest.
- Helped implement evaluation metrics and business-cost-based threshold analysis.
- Assisted with debugging and documenting results.

### Part B: Complaint Triage

- Groq API was used to process complaint text and generate structured triage outputs.
- AI assistance helped develop the classification logic, retry handling, validation, and evaluation workflow.
- I manually labelled 60 complaints to compare AI predictions against human labels.
- I reviewed the evaluation results and identified missed human-review cases and unnecessary escalations.

### Part C: Production Recommendations

- ChatGPT helped organize the production memo and explain technical findings in business terms.
- Final recommendations were based on the measured results, limitations, and evaluation evidence.

## My Contribution and Responsibility

I was responsible for:

- Understanding the assignment and deciding the implementation approach.
- Running the experiments and reviewing the outputs.
- Checking model performance and comparing results.
- Manually labelling complaints and evaluating triage predictions.
- Reviewing generated code, debugging issues, and verifying the final outputs.
- Making the final decisions about limitations, risks, and production recommendations.

I reviewed and tested the submitted implementation and take responsibility for explaining and modifying it.

## Approximate AI Contribution

AI tools assisted with code suggestions, debugging, explanations, and documentation. The Groq API also performs the complaint classification task at runtime.

**Estimated AI assistance during development: approximately 40%.**

This is a rough estimate, not a measured percentage. I remain responsible for the implementation, testing, evaluation, and final decisions.
