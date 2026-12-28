## IBEX Machine Learning Studio v1.2.0

Download **IBEX.MLStudio-1.2.0-win-x64.exe**: a single Windows x64 executable, nothing to install (the .NET runtime and Visual C++ runtime are included). The `.sha256` file holds its checksum.

### New
- **No data leakage**: feature scaling, anomaly removal, PCA and Box-Cox / Yeo-Johnson transforms are now chosen on each model page and fitted on the training rows only, separately for every fold. 0/1 (one-hot) columns are never scaled.
- **Prepare data**: find and remove duplicate rows, a skewness check with suggested transforms, and "Explore" cards for outliers and PCA. All steps write one working copy (`<name>_edited.csv`); the imported file is never changed.
- **Validation**: one choice on every training page: None, Holdout % or K-fold.
- **Automatic tuning**: hyperparameter search for Linear, Advanced regression and Classification, scored on validation rows only; automatic degree selection for Polynomial regression.
- **Regularization**: added to Polynomial (L1 / L2), MLP, LightGBM and XGBoost.
- **KNN**: KD Tree and Ball Tree search with a leaf size setting, and tuning of k over a range with an accuracy-by-k chart.
- **Clustering**: K-Medoids and K-Modes, K-Means++ initialization and restarts, purity against a removed label column, silhouette and purity by k, rows by cluster, and clustering runs in Compare models (Davies-Bouldin, Calinski-Harabasz, ARI, NMI).
- **K-fold tables**: Train, Validation and Test columns are separate, and the empty validation columns are fixed.
- Unexpected errors are shown and logged to `%LOCALAPPDATA%\IBEX.MLStudio\error.log` instead of closing the app.

Full changes: pull requests #12 to #28.
