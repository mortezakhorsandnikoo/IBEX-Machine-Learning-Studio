## IBEX Machine Learning Studio v1.1.0

Download **IBEX.MLStudio-1.1.0-win-x64.exe**: a single Windows x64 executable, nothing to install (the .NET runtime and Visual C++ runtime are included). The `.sha256` file holds its checksum.

### New
- **Data**: Parquet import; text columns load and can be removed or encoded (Label Encoder merged into the text-column tools). The Data page always shows the original imported file.
- **Splits**: Train / Validation / Test boxes (validation optional), a Random seed box (default 42) and an editable K-fold count. Features are no longer scaled inside models unless "Standardize features inside the model" is ticked.
- **Polynomial regression**: interaction terms (scikit-learn order), train/test metrics, clearer charts with train/test point shapes.
- **Random Forest regression**: typed hyperparameters like classification; 1 tree allowed.
- **KNN classifier**: weight mode (uniform / distance) and distance metric (Euclidean / Manhattan / Chebyshev).
- **Classification**: confusion matrix, per-class F1 and per-class metrics for Train, Validation and Test side by side, so overfitting is easy to spot.
- **Compare models**: train and test columns, training duration, and the settings that differ between runs.
- New navy / brick chart palette with fixed chart proportions.

Full changes: pull requests #5 to #10.
