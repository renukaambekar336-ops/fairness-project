# Model Fairness & Explainability

## Overview

This project analyzes a machine learning model for:

* Explainability using SHAP and LIME
* Bias detection across gender
* Bias mitigation

## Setup
pip install -r requirements.txt

##  Run

```bash
cd src
python train_model.py```

cd ../notebooks
python fairness_analysis.py

## Explainability

* Feature importance shows key features
* SHAP explains overall model behavior
* LIME explains individual predictions

## Bias Detection

--Before mitigation:

* Male accuracy: 1.0
* Female accuracy: 0.8

 --Model shows bias

##Mitigation

Removed gender feature and retrained model

After mitigation:

* Male accuracy: 1.0
* Female accuracy: 1.0

  Bias reduced

## Requirements

 ```bash
pip install -r requirements.txt```

## Reproducibility

* Python 3.12
* Exact dependencies in 'requirements.txt'

# Pretrained Model
  The trained model (model.pkl) is hosted on Google Drive:
  [Download model](https://drive.google.com/file/d/1np5oLuLsnE_Heev8yuu_laWNMQc77TCl/view?usp=drive_link)

 How to use:
 1. Download the model
 2. Place it in the project folder
 3. Run th scripts
