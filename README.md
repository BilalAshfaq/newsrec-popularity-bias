# Analyzing Popularity Bias in News Recommendation using User Interaction History

## Project Overview
This project analyzes popularity bias in news recommendation systems using the MIND-small dataset.

We implement several baseline and advanced models to study the trade-off between recommendation accuracy and exposure to less popular items.

The project includes:
- Most Popular baseline  
- Co-occurrence-based recommendation  
- Debiased and adaptive variants  
- SASRec (neural sequential model)  
- A proposed Hybrid model combining co-occurrence and SASRec  

## Summary of Findings
- Popularity is a strong baseline but introduces bias.  
- Co-occurrence improves ranking accuracy but still favors popular items.  
- Debiasing reduces popularity bias but introduces an accuracy trade-off.  
- SASRec naturally reduces popularity bias but has lower accuracy on MIND-small.  
- The Hybrid model achieves a strong balance between accuracy and exposure.  
- Parameter analysis shows that small values of lambda significantly affect co-occurrence, while further increases have limited effect. Neural and hybrid models are more responsive to lambda.

## Required Packages
- Python 3.8+  
- PyTorch  
- NumPy  
- Matplotlib  

Install dependencies using:
pip install torch numpy matplotlib

## Dataset
We use the MIND (Microsoft News Dataset).

Download from:  
https://msnews.github.io/

Use:
- MINDsmall_train  
- MINDsmall_dev  

Update dataset paths in `mind_baselines.py`:
TRAIN_BEHAVIORS = Path("path_to_train/behaviors.tsv")  
DEV_BEHAVIORS = Path("path_to_dev/behaviors.tsv")  

## How to Run the Code

### Full Pipeline
Running the following two scripts executes the complete pipeline.

### 1. Train SASRec model
bash train_sasrec.sh

This script:
- sets up the environment  
- trains the SASRec model  
- saves the trained model (sasrec_mind_small_r.pt)  

### 2. Evaluate all models and generate results
bash eval_all.sh

This script:
- evaluates all models (Most Popular, Co-occurrence, Debiased, SASRec, Hybrid)  
- computes metrics (MRR, Recall, nDCG)  
- computes popularity statistics  
- generates plots (bar charts and trade-off plots)  
- saves results  

## Output Files
All outputs are stored in the `output/` folder.

This includes:
- evaluation metrics (JSON, TXT, CSV)  
- popularity statistics  
- plots (MRR, Recall, nDCG, trade-off)  

Note: Outputs using the current parameter settings are already available in the `output/` folder for direct inspection.

## Key Parameters
- lambda: controls popularity penalty  
- beta: controls hybrid model balance  

Current values:
- lambda = 0.05  
- beta = 0.5  

These can be modified in:
- eval_sasrec.py  
- popularity_analysis.py  

## Project Structure
.
├── mind_baselines.py  
├── train_sasrec.py  
├── eval_sasrec.py  
├── popularity_analysis.py  
├── make_tradeoff_plot.py  
├── utils.py  
├── train_sasrec.sh  
├── eval_all.sh  
├── output/  

## Notes 
- The system works on impression-level recommendation (not explicit sessions)  

## Author
- Bilal Ashfaq  
