An Investigation into Models for Diabetes Status Using Everyday Health Indicators

# An Investigation into Models for Diabetes Status Using Everyday Health Indicators

Classifying people as non-diabetic, pre-diabetic, or diabetic from everyday self-reported health indicators in CDC survey data, comparing a KNN baseline with a tuned neural network.

## Summary
- **Data:** 253,680 responses from the 2015 CDC BRFSS survey (84% non-diabetic, 14% diabetic, 2% pre-diabetic).
- **Models:** K-Nearest Neighbors baseline vs. a PyTorch neural network (9-64-32-16-3, batch normalization, dropout, class-weighted loss).
- **Key finding:** accuracy is misleading with this imbalance, since always guessing "non-diabetic" scores 84%. The tuned network catches more diabetic cases than KNN (recall 67% vs. 42%) at the cost of more false alarms.
- **Limitation:** pre-diabetes stays hard to detect (precision about 2.6%).

## Results

Results vary by run

| Model | Accuracy | Recall (non / pre / diabetic) |
|---|---|---|
| KNN (K=3) | 74.65% | 82% / 5% / 42% |
| Final neural network | 63.5% | 65% / 24% / 67% |

![Network architecture](figures/nn_diagram.png)

## How it works
1. Split the data into train and test sets.
2. Handle class imbalance (SMOTE for early models, class-weighted loss for the final one).
3. Select the 9 features most correlated with the label (HighBP, HighChol, BMI, HeartDiseaseorAttack, GenHlth, PhysHlth, DiffWalk, Age, Income).
4. Train, tune, and evaluate with per-class recall, precision, and F1.

## Run it
```bash
git clone https://github.com/JRonald-Tamanaha/Diabetes_Status_prediction.git
cd Diabetes_Status_prediction
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Open `notebooks/Final_project.ipynb` in VS Code or Jupyter and run all cells.

## Limitations
- Self-reported survey data, so labels and answers can be inaccurate (many pre-diabetic people may report as non-diabetic).
- Data is from 2015 and can't separate Type 1 from Type 2.
- This is a class project and **not medical advice**.

## Data
[Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) (CDC BRFSS 2015).

## Authors
JRonald Tamanaha, Paul Santos, and Tyler Steinmetz. Built for CSCI 4521, University of Minnesota.