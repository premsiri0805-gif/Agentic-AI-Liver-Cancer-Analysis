# Agentic AI-Based Liver Cancer Analysis System

## Project Overview

The Agentic AI-Based Liver Cancer Analysis System is an educational healthcare application that integrates Artificial Intelligence, Machine Learning, Gemini AI, SQLite and Gradio to analyze liver cancer clinical records.

The system uses a Random Forest model with SMOTENC to estimate BCLC stage categories, analyze patient medical history, provide AI-powered educational explanations and generate structured PDF reports.

The project demonstrates the integration of Machine Learning and AI-assisted clinical data analysis within a unified interactive dashboard.

## Objectives

- Develop an AI-powered liver cancer analysis system.
- Explore BCLC stage classification using Machine Learning.
- Address class imbalance using SMOTENC.
- Compare multiple Machine Learning algorithms.
- Retrieve and analyze patient medical records.
- Provide educational explanations using Gemini AI.
- Generate automated PDF reports.
- Develop an interactive and user-friendly dashboard.

## Key Features

- BCLC stage classification
- Automatic patient data filling
- Machine Learning model comparison
- Held-out testing results
- Patient record retrieval
- Patient medical history analysis
- Gemini AI assistant
- Automated PDF report generation
- SQLite database integration
- Interactive Gradio dashboard

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Gemini AI | AI-powered educational explanations |
| Gradio | Interactive dashboard |
| Scikit-learn | Machine Learning |
| SMOTENC | Class imbalance handling |
| SQLite | Patient database management |
| Pandas | Data processing |
| NumPy | Numerical computations |
| Joblib | Model storage and loading |
| ReportLab | PDF report generation |
| GitHub | Version control and documentation |

## System Architecture

```mermaid
flowchart TD
    A[Clinical Dataset] --> B[Data Preprocessing]
    B --> C[Training and Testing Split]
    C --> D[Training Dataset]
    C --> E[Held-out Testing Dataset]
    D --> F[SMOTENC]
    F --> G[Machine Learning Models]
    G --> H[Random Forest Model]
    H --> I[Model Evaluation]
    E --> I
    H --> J[Gradio Dashboard]
    I --> J
    K[SQLite Patient Database] --> J
    L[Gemini AI Assistant] <--> J
    J --> M[Patient History Analysis]
    J --> N[Educational Stage Classification]
    J --> O[PDF Report Generation]
```

## Machine Learning Algorithms

The following Machine Learning algorithms were evaluated:

1. Random Forest
2. Gradient Boosting
3. Logistic Regression
4. Support Vector Machine

Random Forest achieved the highest overall cross-validation accuracy among the evaluated algorithms.

## Dataset and SMOTENC

The project uses SMOTENC (Synthetic Minority Over-sampling Technique for Nominal and Continuous features) to address class imbalance in the training dataset.

| Parameter | Value |
|---|---:|
| Original training samples | 83 |
| Augmented training samples | 208 |
| Held-out testing samples | 10 |
| Input features | 5 |
| Model output categories | A, B, C, D |

The augmented training dataset includes both original and synthetic samples.

## Machine Learning Input Features

The classification model uses five input features:

- Tumor Size (cm)
- Alpha-Fetoprotein - AFP (ng/mL)
- Albumin (g/dL)
- Bilirubin (mg/dL)
- Portal Vein Thrombosis

## Machine Learning Performance

| Algorithm | CV Accuracy | Balanced Accuracy | Macro F1 | Stage C Recall |
|---|---:|---:|---:|---:|
| Random Forest | 71.21% | 61.75% | 57.51% | 38.89% |
| Gradient Boosting | 66.40% | 57.34% | 52.50% | 63.89% |
| Logistic Regression | 55.60% | 46.90% | 41.12% | 19.44% |
| SVM | 52.03% | 46.12% | 38.97% | 38.89% |

### Final Model Testing Results

| Performance Metric | Result |
|---|---|
| Selected Algorithm | Random Forest + SMOTENC |
| Cross-validation Accuracy | 71.21% |
| Held-out Testing Accuracy | 70.00% |
| Testing Samples | 10 |
| Correct Predictions | 7 |
| Incorrect Predictions | 3 |

### Key Findings

- Random Forest achieved the highest cross-validation accuracy.
- Gradient Boosting achieved the highest Stage C recall.
- SMOTENC was used to address training dataset imbalance.
- Performance varies across BCLC categories.
- The small testing dataset limits the reliability and generalizability of the results.

## Agentic AI and Gemini Integration

The system integrates Gemini AI to provide educational assistance alongside Machine Learning and database-driven workflows.

### AI-Assisted Capabilities

- Explanation of liver cancer terminology
- Explanation of BCLC stages
- Clinical record summarization
- Patient medical history interpretation
- Educational follow-up information
- Interactive question answering

The AI assistant is designed to support understanding of medical information rather than provide medical diagnoses or treatment decisions.

## Dashboard Modules

### 1. ML Stage Prediction

Allows users to enter five clinical measurements and explore experimental BCLC stage classification using the trained Random Forest model.

### 2. Model Testing Results

Displays actual versus predicted BCLC categories and summarizes model testing performance.

### 3. Existing Patient Records

Retrieves stored clinical information from the SQLite database and supports structured PDF report generation.

### 4. Patient Medical History

Displays recorded medical conditions and available clinical information.

### 5. Gemini AI Assistant

Provides educational explanations about liver cancer, BCLC stages, clinical measurements and Machine Learning.

## Dashboard Screenshots

### Gemini AI Assistant

![Gemini AI Assistant](screenshots/08_gemini_ai_assistant.png)

Additional dashboard screenshots can be included using fictional demonstration records or appropriately authorized data.

## Project Structure

```text
Agentic-AI-Liver-Cancer-Analysis/
│
├── app_smote_five_tabs_autofill.py
├── smote_bclc_model.py
├── split_dataset.py
├── smote_model_comparison.csv
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
    └── 08_gemini_ai_assistant.png
```

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/premsiri0805-gif/Agentic-AI-Liver-Cancer-Analysis.git
```

### Step 2: Open the Project Directory

```bash
cd Agentic-AI-Liver-Cancer-Analysis
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For macOS and Linux:

```bash
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure Gemini API

Create a local `.env` file and configure your own Gemini API key using the environment variable expected by the application.

Never upload the `.env` file or expose your API key.

### Step 7: Configure Dataset and Model

The complete application requires the following local files:

- clinical_data.csv or a compatible SQLite database
- smote_bclc_model.pkl
- smote_test_results.csv
- test_patients.csv

These files must be obtained or generated separately if they cannot be publicly distributed.

### Step 8: Run the Application

```bash
python app_smote_five_tabs_autofill.py
```

Open the local Gradio URL displayed in the terminal.

## Applications

- Academic healthcare AI research
- Machine Learning classification demonstrations
- Clinical data management demonstrations
- Educational medical information assistants
- Healthcare dashboard development
- AI-assisted report generation

## Future Enhancements

- Expand the dataset for improved model evaluation.
- Improve minority-class classification performance.
- Perform independent external validation.
- Implement explainable AI techniques such as SHAP.
- Enhance AI agent coordination and verification.
- Implement secure user authentication.
- Improve database security and privacy protection.
- Develop a synthetic-data demonstration for public deployment.
- Improve dashboard visualization and reporting.

## Data Privacy and Security

- API keys must be stored securely.
- Confidential patient records must not be publicly uploaded.
- Public demonstrations should use fictional patient information.
- Generated patient reports must be protected.
- Dataset and model redistribution must follow applicable permissions.

## Limitations

- The held-out testing dataset contains only 10 samples.
- Model performance is preliminary.
- Model scores are not calibrated clinical probabilities.
- The application has not undergone independent clinical validation.
- Gemini-generated explanations may contain inaccuracies.
- The public repository requires additional data and model files for full execution.

## Disclaimer

This project is developed strictly for academic, research and educational purposes.

The Machine Learning outputs and AI-generated explanations must not be used as substitutes for professional medical advice, clinical diagnosis or treatment decisions.

## Author

Prem S. Dodamani

Electronics and Communication Engineering

GitHub: https://github.com/premsiri0805-gif

## Conclusion

This project demonstrates the integration of Agentic AI concepts, Machine Learning, SMOTENC, Gemini AI, SQLite and Gradio within an educational liver cancer analysis system.

The application combines experimental stage classification, patient record management, AI-assisted explanations and automated PDF reporting in a unified dashboard.

The project provides a foundation for further research in responsible AI-assisted healthcare applications.
## Dashboard Screenshots

All patient information shown is synthetic and intended
for educational demonstrations.

### 1. ML Stage Prediction
![ML Stage Prediction](01_ml_stage_prediction.png)

### 2. ML Prediction Output
![ML Prediction Output](02_ml_prediction_output.png)

### 3. Model Testing Results
![Model Testing Results](03_model_testing_results.png)

### 4. Model Accuracy
![Model Accuracy](04_model_accuracy.png)

### 5. Existing Patient Records
![Existing Patient Records](05_existing_patient_records.png)

### 6. PDF Report and Explanation
![PDF Report](06_pdf_report_and_explanation.png)

### 7. Patient Medical History
![Patient Medical History](07_patient_medical_history.png)

### 8. Gemini AI Assistant
![Gemini AI Assistant](08_gemini_ai_assistant.png)
