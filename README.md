## Intructions

### 1. Install Dependencies
Run the following command to install the necessary libraries:
```bash
pip install pandas scikit-learn matplotlib
```

### 2. Run Files
Run the files sequentially with:
```bash
make
```
The makefile automates the following workflow:

1. **find_comebacks.py**: Generates *Comebacks.csv*

2. **gameplay_behavior.py**: Generates *GameplayFeatures.csv*

3. **roster_behavior.py**: Generates *RosterFeatures.csv*

4. **performance_history.py**: Generates *PerformanceFeatures.csv*

5. **model_comebacks.py**: Trains the ML models and generates *model_comeback_results.pdf*

## Expected Output

- **Terminal**: Real-time progress updates for each script

- **Files**: *Comebacks.csv*, *GameplayFeatures.csv*, *RosterFeatures.csv*, *PerformanceFeatures.csv*, *model_comeback_results.pdf*

## Libraries Used

- **pandas**: Data manipulation

- **scikit-learn**: Model training (Logistic Regression, Random Forest, Gradient Boosting) and evaluation

- **matplotlib**: Generation of figures and PDF
