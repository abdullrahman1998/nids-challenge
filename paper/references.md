# Verified references (checked via web search on 2026-11-30)

Each entry says which claim in the paper it may support. Do not cite any reference for anything beyond that.

| Key | Reference | Supports |
|---|---|---|
| sharafaldin2018 | I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," *Proc. ICISSP*, 2018, pp. 108–116. doi:10.5220/0006639801080116 | Origin of the CIC dataset generation methodology (CIC-IDS2017, B-profile benign traffic); the dataset family used here. |
| leevy2020 | J. L. Leevy, T. M. Khoshgoftaar, "A survey and analysis of intrusion detection models based on CSE-CIC-IDS2018 Big Data," *J. Big Data*, vol. 7, art. 104, 2020. doi:10.1186/s40537-020-00382-x | CSE-CIC-IDS2018 is about 16.2 M instances over 10 days. Most prior works do not address class imbalance. Data-cleaning documentation is inadequate, which raises reproducibility concerns. Reported scores are suspiciously high. |
| engelen2021 | G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," *IEEE SPW*, 2021, pp. 7–12. doi:10.1109/SPW53761.2021.00009 | Problems in traffic generation, flow construction (CICFlowMeter), feature extraction and labelling of CICIDS2017. |
| liu2022 | L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen, "Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018," *IEEE CNS*, 2022, pp. 254–262. doi:10.1109/CNS56114.2022.9947235 | Documented labelling and feature-generation errors in CSE-CIC-IDS2018. Motivates our label-conflict analysis. |
| sommer2010 | R. Sommer, V. Paxson, "Outside the Closed World: On Using Machine Learning for Network Intrusion Detection," *IEEE S&P*, 2010, pp. 305–316. doi:10.1109/SP.2010.25 | Challenges of applying ML to NIDS (cost of errors and false positives, semantic gap, evaluation difficulties). |
| he2009 | H. He, E. A. Garcia, "Learning from Imbalanced Data," *IEEE TKDE*, vol. 21, no. 9, pp. 1263–1284, 2009. doi:10.1109/TKDE.2008.239 | Survey of imbalanced learning: sampling, cost-sensitive learning, assessment metrics. |
| chawla2002 | N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *JAIR*, vol. 16, pp. 321–357, 2002. | The SMOTE algorithm. |
| lipton2014 | Z. C. Lipton, C. Elkan, B. Narayanaswamy, "Optimal Thresholding of Classifiers to Maximize F1 Measure," *ECML PKDD*, 2014. | F1 is maximised by tuning the decision threshold, not by using 0.5. Justifies tuning per-class biases. |
| breiman2001 | L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. | The Random Forest baseline. |
| chen2016 | T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *Proc. KDD*, 2016, pp. 785–794. | XGBoost. |
| ke2017 | G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *NeurIPS*, 2017. | LightGBM (histogram-based, leaf-wise GBDT). |
| pedregosa2011 | F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, vol. 12, pp. 2825–2830, 2011. | Software used. |
| paszke2019 | A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS*, 2019. | Software used (MLP). |
