# Agentic AI-Based Liver Cancer Analysis System

## Project Overview
An educational AI-based healthcare system integrating Agentic AI,
Machine Learning, SMOTE and clinical data analysis through an
interactive Gradio dashboard.

## Objectives
- Analyze liver cancer clinical data.
- Explore BCLC stage classification using Machine Learning.
- Address dataset imbalance using SMOTE.
- Generate AI-powered clinical explanations.
- Support patient history analysis.
- Generate structured PDF reports.

## Key Features
- Interactive Gradio dashboard
- Patient search and automatic data filling
- Machine Learning classification
- Gemini-powered AI agents
- Clinical data visualization
- Model performance evaluation
- Automated PDF report generation
- SQLite database integration

## AI Agent Capabilities
- Clinical report explanation
- Report verification
- Data quality analysis
- General follow-up information

## Technologies Used
- Python
- Agentic AI
- Google Gemini API
- Machine Learning
- Scikit-learn
- SMOTE
- Gradio
- Pandas and NumPy
- SQLite
- Joblib
- ReportLab

## System Architecture

Clinical Dataset
    -> Data Preprocessing
    -> SMOTE and Model Training
    -> ML Classification
    -> AI Agent Analysis
    -> Gradio Dashboard
    -> PDF Report Generation

## Installation

Install the required dependencies:

    pip install -r requirements.txt

Configure your own Gemini API credentials locally.

Run the application:

    python app_smote_five_tabs_autofill.py

## Model Evaluation
The project includes model comparison and testing results
for evaluating classification performance.

## Data Privacy
API keys, private patient records and generated patient reports
are excluded from the public repository.

Required datasets must be obtained separately if they cannot
be publicly distributed.

## Disclaimer
This project is developed for academic and educational purposes.
It is not a clinically validated diagnostic system and must not
be used for medical diagnosis or treatment decisions.
