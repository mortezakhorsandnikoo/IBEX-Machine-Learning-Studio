"""Build the offline guide from reviewed, app-specific instructions."""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'Help'
(OUT / 'Images').mkdir(parents=True, exist_ok=True)
topics = []
def p(text): return {'Kind':'paragraph', 'Text':text}
def h(text): return {'Kind':'heading', 'Text':text}
def note(text): return {'Kind':'note', 'Text':text}
def steps(*items): return {'Kind':'steps', 'Items':items}
def bullets(*items): return {'Kind':'bullets', 'Items':items}
def image(name, caption): return {'Kind':'image', 'Image':name, 'Caption':caption}
def topic(id, category, title, summary, blocks, related=(), keywords=''):
    topics.append(dict(Id=id, Category=category, Title=title, Summary=summary,
                       Keywords=keywords, Blocks=blocks, Related=related))

topic('start','Getting started','Welcome to IBEX Machine Learning Studio',
      'A practical guide from your first CSV to a trained model, predictions and exported results.', [
    image('home.png','The Home page introduces the studio and its workflow.'),
    h('Your first project'),
    steps('Open Dataset and import a CSV with a header row and numeric data.',
          'Inspect the preview, distributions and correlation matrix. Check what each column means and its units.',
          'Use Prepare data to inspect missing values and encode categories. Its Explore cards show outliers and PCA for the whole file and can remove outlier rows when you ask. Feature scaling, anomaly removal and PCA for a model are chosen later, inside each model, so they are fitted on the training rows only.',
          'Choose Regression for a continuous target, Classification for categories, or Clustering to find groups without a target.',
          'Select your settings, train, and inspect held-out results. Use K-fold evaluation when you need to see performance across several splits.',
          'Enter original feature values in Predict. Save the model where that option is available, and export the figures and tables you need.'),
    h('Find an answer'),
    p('Open Help and user guide in the sidebar to browse all topics. Type words into Search the user guide: for example PCA prediction, K-fold, missing values, or epsilon. All entered words must occur in a topic. Use the category filter to narrow results, or Clear to see everything again. Matching text is highlighted in the article. Ctrl+F focuses search. Press F1 from a workspace page to open its instructions. Click an illustration to open it with a zoom slider; press Esc to close it. Back to workspace returns to your previous page without clearing its results.'),
    note('This guide and its illustrations are included in the application and work offline. Screenshots show example datasets; your numbers and plots will depend on your own data.'),
    p('Designed by Morteza Khorsand Nikoo. Contact: morteza.khorsandnikoo@uibk.ac.at. Optional support: https://ko-fi.com/mortezakhorsand.'),
    p('The workspace is held in memory during the session. Export results and save trained models explicitly before closing the application; there is no automatic save of an entire project.')
], ('dataset','choose-task','save','reset'))

topic('choose-task','Getting started','Choose the right task',
      'Decide what you want to predict before choosing an algorithm.',[
    bullets('Regression predicts a number, such as a measured response, cost or temperature. Select one target column; the other columns become input features.',
            'Classification predicts a category, such as class 0, 1 or 2. Store categories as numeric codes. A class code is a label, not a continuous quantity.',
            'Clustering groups similar rows without a target. Every numeric column is used, so remove identifiers and any outcome column that should not influence the groups before importing the clustering dataset.'),
    h('Start with a baseline'),
    p('Try Linear Regression for a numeric target or Logistic Regression for class labels. Compare a more flexible model only after you understand the baseline. Use the same rows, target and evaluation procedure for a fair comparison.'),
    note('Remove columns that reveal the answer, such as an output calculated directly from the target or measurements only available after the event you want to predict. High scores from this kind of leakage do not demonstrate useful prediction.')
],('regression','classification','clustering','evaluation'))

topic('dataset','Dataset','Import and inspect a dataset',
      'Load a CSV or Parquet file on the Dataset page and check that the imported rows and columns are correct.',[
    steps('Open Dataset, choose Import dataset, and select a .csv or .parquet file.',
          'Check the column names and numeric row count. The preview displays up to the first 500 numeric rows; exported dataset tables can contain the full numeric dataset.',
          'Select columns to inspect distributions and descriptive statistics. Look for unexpected ranges, constant columns and unusual values.',
          'Read the correlation matrix and its color scale. Continue to Prepare data when the values are ready for cleaning or transformation.'),
    image('dataset.png','Dataset preview and diagnostic charts from an example CSV.'),
    h('CSV format'),
    bullets('Use a comma delimiter, one header row, the same number of columns on each row, and a decimal point for decimal values.',
            'Use clear, unique column names and finite numeric values. Record units separately; the application does not infer them.',
            'The current loader splits on commas directly. Do not use commas inside quoted cells or thousands separators. Rows with a different column count are skipped.',
            'The initial numeric view includes rows only when every cell parses as a number. Missing or text-containing rows may be absent from this view even when available to the preparation tools.',
            'Import requires at least two numeric rows and two columns. A file containing only text categories or missing values cannot be imported directly; prepare numeric data first.'),
    h('Parquet files'),
    bullets('Parquet files are read one row group at a time, so very large files do not need to fit in memory while importing.',
            'Files with more than 200,000 rows offer an evenly spaced sample of about 200,000 rows (recommended) or all rows.',
            'Top-level columns are converted to a CSV working copy next to the file (or in the temporary folder if that folder is read-only): numbers as numbers, true/false as 1/0, dates as text and missing values as empty cells. Nested columns are skipped.'),
    note('Importing a different dataset replaces the shared workspace data. Save important results first. Keep an unchanged copy of the source CSV so you can restart preparation.'),
    h('A small synthetic example'),
    p('A CSV can begin with headers Length,Width,Response and rows such as 1.0,2.0,5.1 and 2.0,1.5,6.4. Use substantially more rows for meaningful model evaluation; two rows only illustrate the file structure.')
],('correlation','missing','prepare','troubleshooting'), 'csv import delimiter comma header numeric rows file')

topic('correlation','Dataset','Read the correlation matrix',
      'Use the table and its color ribbon to compare linear relationships between numeric columns.',[
    image('correlation.png','The ribbon maps negative through zero to positive Pearson correlation.'),
    bullets('Values near +1 indicate a strong positive linear relationship: the two columns tend to increase together.',
            'Values near −1 indicate a strong negative linear relationship: one tends to decrease as the other increases.',
            'Values near 0 indicate little linear relationship. A curved or other nonlinear relationship may still exist.',
            'The diagonal compares each column with itself. Constant columns do not provide meaningful correlation information.'),
    p('Use the numeric labels as well as color. The adjacent ribbon explains the minimum and maximum colors. Inspect highly correlated input columns before interpreting regression weights or using covariance-based anomaly detection.'),
    note('Correlation does not establish cause and effect. A strong target correlation may also reflect duplicated information or leakage. Check the meaning and timing of each measurement.')
],('dataset','pca','anomalies'))

topic('prepare','Prepare data','Prepare data: recommended workflow',
      'Inspect and clean the current dataset before training.',[
    steps('Run Describe to inspect count, range, mean and spread for every column.',
          'Detect missing values and choose a handling method. Check how many rows remain.',
          'Find duplicate rows and remove copies that are mistakes, so the same row cannot be both trained on and tested.',
          'Encode categories if necessary and retain the mapping from original labels to codes.',
          'Feature scaling, anomaly removal and PCA are not on this page: choose them on each model page, where they are fitted on the training rows only.',
          'Review the resulting columns before selecting a target and training.'),
    p('Preparation changes the dataset used for subsequent training. Every change (removing columns or rows, encoding, filling missing values) is saved into one working copy, <name>_edited.csv, beside the imported file. Each step overwrites it, so removing three columns one after another still leaves a single file. The imported CSV itself is never changed. If its folder is not writable, the working copy goes to the temp folder. A Reset page action clears preparation reports only; it does not undo transformations or change the data and models retained by other pages.'),
    note('Steps that learn from the data (scaling, anomaly removal, PCA) moved into the model pages so they can be fitted on the training rows only and applied unchanged to the validation and test rows. Missing-value filling with a column mean, mode, minimum or maximum still uses the whole file; for a strict benchmark, remove incomplete rows or fill them from training data outside the app.')
],('missing','encoding','anomalies','normalization','pca','reset'))

topic('describe','Prepare data','Describe: understand each column',
      'Check the scale and distribution of the data before choosing a model.',[
    steps('Open Prepare data and run Describe.', 'Compare counts, minimum, maximum, mean and standard deviation across columns.',
          'Investigate impossible ranges, nearly constant features, duplicated columns and extreme values before training.'),
    p('A large standard deviation does not automatically mean a useful feature. It may simply reflect different units. A mean can be misleading for skewed data; also inspect a histogram on Dataset.'),
    note('Statistics describe the current numeric dataset. While the Describe table is shown, it is computed again after every change on Prepare data (removed columns, encoding, filled values, transforms). Reimport the original CSV to inspect the original measurements again.')
],('dataset','skewness','normalization','anomalies'))

topic('skewness','Prepare data','Skewness check and transforms',
      'Find skewed columns in the current data and make them more symmetric with log, square root, Box-Cox or Yeo-Johnson.',[
    steps('Open Prepare data. The Skewness check table on the right lists every numeric column of the current data, after any removed or encoded columns.',
          'Red rows are highly skewed (|skewness| ≥ 1), amber rows moderately skewed (0.5 to 1). Rows without colour are roughly symmetric.',
          'Each skewed column shows a suggested transform (★) and the skewness it would leave. Pick another transform in the list if you prefer.',
          'Click a row to compare its histogram now and after the transform.',
          'Tick the columns to change (red columns with a helpful transform are ticked already) and press Apply selected transforms.'),
    p('Skewness is the adjusted Fisher-Pearson coefficient, the same number as pandas .skew() and Excel SKEW. Positive values mean a long tail to the right (a few very large values), negative values a long tail to the left.'),
    bullets("Right skew: log(x) for positive values, log(x + 1) when the column contains 0, square root for non-negative values, cube root and 1 / x.",
            "Left skew: x² for non-negative values.",
            "Box-Cox (positive values only) and Yeo-Johnson (any values, also negative) choose their power λ by maximum likelihood, like scipy and scikit-learn's PowerTransformer. They handle both right and left skew.",
            "The suggestion is the simple transform (log, root, square, ...) that leaves the least skewness. Box-Cox or Yeo-Johnson is suggested only when no simple transform brings the column close to symmetric.",
            "1 / x reverses the order of the values: large values become small."),
    p("Log, square root, cube root, 1 / x and x² use nothing learned from the data, so they are written into the data that every model page uses: the working copy <name>_edited.csv. The column gets a new name such as log_price or sqrt_area, and the list under the table shows the formula. The imported file is not changed."),
    p("Box-Cox and Yeo-Johnson learn λ from the data. To avoid data leakage they are never written into the file: the table only previews them with a λ from all rows. When you apply them, every model page (Anomalies and PCA panel) fits λ on its own training rows, on each training fold under K-fold, and applies that λ unchanged to the validation, test and new rows, before anomaly removal and PCA. Predict replays the same λ. Clustering has no test rows and fits λ on all rows. Use Remove Box-Cox / Yeo-Johnson transforms to stop."),
    note("Columns with only two values (0/1 flags), constant columns and encoded category codes are not transformed. Box-Cox and Yeo-Johnson are applied to feature columns only, never to the target. If you transform the target with log or another fixed transform, predictions, errors and plots are in the new units (for log_y, take exp of a prediction to return to y).")
],('describe','dataset','normalization','missing'))

topic('missing','Prepare data','Detect and handle missing values',
      'Choose whether to fill missing cells or remove incomplete rows.',[
    steps('Open Prepare data and select Detect Missing. This examines the CSV values used by the preparation tool.',
          'Choose Mean, Max, Min, Mode or RemoveRow, then select Handle Missing.',
          'Review the resulting data and row count before continuing.'),
    bullets('Mean fills from the available average and is sensitive to extreme values.',
            'Mode uses a frequent value and may be suitable for coded categories; inspect the result.',
            'Min or Max uses an extreme observed value. Use these only when that assumption is meaningful.',
            'RemoveRow discards incomplete observations and can reduce your sample size or introduce selection bias.'),
    note('Do not fill a missing target merely to manufacture a known answer. Keep a separate prediction dataset for rows with unknown outcomes. If an entire column lacks usable values, fix or remove it before modeling.'),
    p('Because the numeric preview excludes rows containing nonnumeric cells, a preview that appears complete does not prove the original file had no missing or text values.')
],('dataset','prepare','evaluation','duplicates'))

topic('duplicates','Prepare data','Find and remove duplicate rows',
      'Find rows that repeat an earlier row and remove the copies, keeping the first one.',[
    steps('Open Prepare data and select Find Duplicates. Every column of the imported file is compared, text columns included.',
          'Read the Duplicate Rows Report: how many rows repeat an earlier row, and a table with Row in file (the copy) and Same as row (the first copy it repeats).',
          'Select Remove Duplicates to keep the first copy of each row and remove the later copies. The result is saved into the working copy <name>_edited.csv beside the file (the imported file is not changed) and becomes the current dataset.'),
    bullets('Values are compared, not typed text: in number columns 1, 1.0 and 1e0 are the same value.',
            'Every missing marker (empty, NA, NaN, null, ? or -) counts as the same missing value, so two rows with a missing cell in the same place can be duplicates.',
            'Text is compared after removing leading and trailing spaces. Tick Ignore upper/lower case in text columns to treat Graz and graz as equal.',
            'Rows are duplicates only when every column matches. Rows that differ in one column, for example an ID or a time stamp, are not duplicates.'),
    note('Duplicates can make test scores look too good: the same row can land in both the training and the test rows, so the model is tested on a row it has already seen. Check for duplicates before training. Remove them only when they are mistakes (the same record entered twice); repeated measurements that really happened are real data.'),
    p('Removing duplicates keeps the lines that remain exactly as they were in the file. Find Duplicates only reports and never changes the data.')
],('missing','prepare','evaluation'), 'duplicate duplicated rows copies repeated drop_duplicates')

topic('encoding','Prepare data','Encode categorical values',
      'Convert text categories into numeric codes and keep their meaning available.',[
    steps('Open Prepare data and find Text columns & Encoding. It lists every column with its type; text columns are shown in brick.',
          'Select the columns to encode, or select nothing to encode every text column. To encode a numeric column that holds category codes (for example 1, 5, 9), also tick Also encode selected numeric columns as categories.',
          'Choose the Encoding method. Label gives codes 0, 1, 2 in alphabetical order. Ordinal gives codes in an order you write, one line per column such as size: small, medium, large (Fill order from selected columns writes the values for you to reorder). One-hot replaces a column with one 0/1 column per category; Drop first category removes one redundant column.',
          'Select Encode. The preview table below updates at once. Click an encoded column in the list to see its codes. The encoded data is saved next to the original file; record the mapping so future inputs use exactly the same codes.',
          'Columns the model should not use, such as IDs or free text, can be selected and removed with Remove selected columns. Removed values are kept aside, not deleted: Clustering can compare its groups with a removed class label (purity).'),
    p('Label codes follow alphabetical order and do not describe an ordered quantity. A distance-based or linear model can treat the difference between codes as a real distance, which is wrong for unordered categories such as cities. Use Ordinal when the categories have a natural order (small < medium < large) and One-hot when they do not.'),
    note('Each model keeps its own feature scaling and PCA for prediction, but it is not a general text-category encoder. Enter the expected numeric category codes when predicting. If your CSV is entirely categorical, encode it before importing.')
],('dataset','classification','prediction'))

topic('anomalies','Prepare data','Remove anomalies from the training rows',
      'Drop unusual training rows inside the model, without ever removing validation or test rows.',[
    steps('On a model page (Linear, Polynomial or Advanced regression, or Classification), find the Anomaly removal section under Feature scaling.',
          'Tick Remove anomalies (Gaussian, Mahalanobis) and set Threshold; the default is 0.001.',
          'Train as usual. The results text reports how many training rows were removed.'),
    p('The detector is fitted on the training rows only: it standardizes them, estimates their mean and covariance, and evaluates a multivariate Gaussian density with the Mahalanobis distance. A training row is dropped when its density falls below the threshold. Increasing the threshold generally removes more rows. For regression the target takes part in the detection together with the features; for classification only the features do.'),
    note('Validation and test rows are never removed: a real new observation cannot be dropped either, so it is always predicted and scored. Under K-fold each fold detects anomalies again on its own training part. The threshold is a density cutoff, not a p-value or the probability that a row is wrong. Constant or dependent columns can cause covariance problems.'),
    p('Rare but valid operating conditions may be essential examples. Removing them can make prediction less reliable exactly where you most need it, so compare the scores with and without removal. Clustering does not offer removal, because its results refer to row numbers.'),
    p('Prepare data also has Explore: outliers. It uses the same detector on the whole file (all numeric columns) and only lists and plots the outliers; nothing changes until you click Remove these rows from the data, which saves the data without them into the working copy <name>_edited.csv (the imported file is not changed). The card then says how many rows were removed (rows before and after) and the chart shows the rows that are left; if no row is below the threshold it says that there is nothing to remove (a larger threshold flags more rows). This is data cleaning before the split: rows that would have been test rows are removed too, so test scores can look better than they really are. It is the right tool for rows that are clearly wrong, such as typing errors or impossible values; for unusual but real rows, use Anomaly removal on the model page instead.')
],('normalization','pca','evaluation','prepare'), 'anomaly anomalies outlier outliers gaussian mahalanobis density threshold remove rows')

topic('normalization','Prepare data','Feature scaling (normalization) inside each model',
      'Scale features inside the model, with statistics from the training rows only, so no test information leaks into it.',[
    steps('Open a training page (Linear, Polynomial or Advanced regression, Classification or Clustering) and find Feature scaling under the random seed.',
          'Choose None (the default), Z-score, Min-Max or Max-Abs, then train as usual.',
          'In Predict, enter original feature values: the model stores its scaling and applies it for you.'),
    bullets('Z-score subtracts the training-row mean and divides by the training-row standard deviation. It is useful when columns have different units or magnitudes.',
            'Min-Max maps the training range of each feature to 0 to 1. Validation, test and new values outside that range fall outside 0 to 1, which is expected.',
            'Max-Abs divides by the largest absolute training value, preserving zero and the sign of values.',
            'Columns that hold only 0 and 1 on the training rows (one-hot columns and yes/no flags) are never scaled, like scikit-learn\'s passthrough for dummy columns. Z-scoring them would turn a rare category into a large value (for example 0 and 1 become -0.3 and 3.3), which gives it extra weight in distance-based models such as KNN, K-Means and SVM, and makes coefficients harder to read.'),
    note('Why inside the model: the mean, standard deviation, minimum or maximum are computed from the training rows only and then applied unchanged to the validation and test rows. Under K-fold every fold computes them again from its own training part. If they were computed from the whole file, information from the test rows would enter the preparation of the model (data leakage) and the test score would look better than it really is. For this reason the old Normalize step on Prepare data was removed. The target column is never scaled.'),
    p('Clustering has no test rows, so its scaling uses all rows. Tree models (Random Forest, FastTree, LightGBM, XGBoost) give the same splits with or without scaling. Scaling does not remove outliers or make a nonlinear relationship linear.')
],('prediction','pca','evaluation','reset'),'normalize normalization standardize standardization z-score zscore min-max minmax max-abs maxabs scaling data leakage one-hot dummy binary')

topic('pca','Prepare data','PCA inside the model: reduce dimensions and keep original prediction inputs',
      'Train on principal components fitted on the training rows, while entering familiar original features at prediction time.',[
    steps('On a model page, find the PCA section under Feature scaling (below Anomaly removal).',
          'Choose Keep a share of the variance and type a share such as 0.95, or Fixed number of components and type a count.',
          'Train as usual. The results text reports how many components were kept and how much of the variance they explain.',
          'In Predict, enter the original feature values; the model applies its saved PCA transformation internally. Save the model to keep it.'),
    image('pca-prediction.png','Prediction inputs retain original feature names even when training uses PCA components.'),
    p('PCA standardizes the features and forms new axes ordered by explained variance. PC1 explains the most feature variance, PC2 the next most, and so on. The target is never part of PCA. On the supervised pages the means, scales and components are learned from the training rows only (each training fold under K-fold, after any anomaly removal) and every other row is projected with them unchanged. Clustering has no test rows, so its PCA uses all rows.'),
    note('A 0.95 variance threshold means 95% of feature variance, not 95% predictive accuracy. PCA can discard information useful for a target. Compare performance against a model using the original features.'),
    p('Prepare data also has Explore: PCA. It runs PCA on the whole file to show the scree plot, the cumulative variance and a PC1 / PC2 map (outliers found with Explore: outliers are drawn in red). It is for looking only and never changes the data; to train on components, use the PCA section on the model page.'),
    p('Older models saved with a whole-file PCA from the previous Prepare data page still load and predict with their own recipe.')
],('prediction','normalization','save','evaluation'), 'principal components explained variance PCA1 PCA2 PC1 PC2 original features reduce dimensions')

topic('regression','Regression','Train a regression model',
      'Predict a continuous target and inspect error on data not used to fit the model.',[
    steps('Import and prepare your dataset. Select Regression.',
          'Choose an algorithm and select the target column. All remaining current columns are inputs.',
          'Type the Test % and choose the Validation method: None (default), Holdout % (a fixed validation share, fast for large data or slow models) or K-fold (k folds over the train rows). Train % is what is left. Then set the algorithm settings. Start with defaults, then change one setting at a time.',
          'The Validation method is None by default; choose K-fold (set Folds (k)) or Holdout % to validate on the non-test rows. The Random seed (default 42) fixes the row shuffle for the split and the folds. Train the model and wait for completion.',
          'Optional: tick Tune hyperparameters automatically (Linear with L1 or L2, and the advanced algorithms) to try a small grid of settings on validation rows only; the best values are written into the boxes, trained and scored once on the test set. It needs Holdout % or K-fold.',
          'Review train and test R², MAE, RMSE and the available diagnostic plots. When using K-fold, inspect every fold and the Combined row.',
          'Open Predict and enter feature values in the fields shown. Save the model and export your results.'),
    image('regression.png','Example polynomial regression workflow with synthetic data.'),
    h('Read the charts'),
    bullets('Actual versus predicted: values close to the diagonal indicate close agreement. Check both the range and outlying errors.',
            'Residuals: inspect systematic patterns and changes in spread. A curved pattern can signal a missing nonlinear relationship.',
            'Cost or loss: shows the training objective during optimization where supported. A decreasing loss does not by itself prove good test performance.',
            'Importance or weights: interpretation depends on the model, scaling and any PCA or polynomial expansion. A large weight is not evidence of causation.'),
    note('Regression uses R² rather than classification accuracy. R² can be negative. Metrics on a normalized target are not automatically in the original physical units.')
],('linear','polynomial','reg-metrics','cross-validation','prediction','tuning'))

regressors = [
 ('linear','Linear Regression','A readable baseline for approximately linear relationships.',
  ['Iterations controls optimization steps; Learning rate controls step size. If loss rises or becomes invalid, reduce the learning rate and check feature scales.',
   'Regularization can be None, L1 (LASSO) or L2 (Ridge). L1 encourages sparse weights; L2 discourages large weights. When L1 or L2 is chosen, Lambda (λ) sets the penalty strength (default 0.01): L2 adds λ·Σw² and L1 adds λ·Σ|w| to the cost.'],
  'Compare residuals against actual values. Structured curvature suggests a linear model may be too simple; poor train and test scores can also indicate weak features.',('normalization','reg-metrics')),
 ('polynomial','Polynomial Regression','Add powers and products of features to capture curvature and interactions.',
  ['Degree controls the highest total power of a term; supported degrees are 1 through 8. Start with degree 2, or tick Find the best degree automatically so the degree is chosen on validation rows instead of by comparing test scores.',
   'Find the best degree automatically trains every degree from 1 to Max degree (N, default 5, up to 8) and scores each one on validation rows only: K-fold over the train rows or the Holdout validation share, following the Validation method (with None it asks you to choose one). The test rows are never used for the choice. Choose best by picks the highest validation R² or the lowest validation RMSE; ties go to the lower degree. With K-fold, Prefer the simpler degree (1-SE rule, on by default) takes the lowest degree whose mean score is within one standard error (std / √k) of the top score. The Degree selection card shows R² and RMSE by degree for train and validation, with the chosen degree marked in brick, and a table with the terms, scores (mean ± std under K-fold), time and result of each degree; a degree that diverges is listed with the reason and skipped. The chosen degree is then trained and scored once on the test set, and the usual metrics, equation and charts describe that model. A training score that keeps improving while the validation score gets worse means the higher degrees overfit.',
   'Iterations and Learning rate control optimization. Higher degrees can be numerically difficult, especially for large unscaled inputs.',
   'Regularization works as in Linear regression: None (default), L1 (LASSO) or L2 (Ridge), with Lambda (λ, default 0.01) as the penalty strength. L2 adds λ·Σw² and L1 adds λ·Σ|w| to the cost of the polynomial terms (the intercept is not penalized), which keeps high degrees from fitting noise; L1 can push weak terms to zero. With a Feature scaling chosen, the penalty applies to the scaled terms. The automatic degree search uses the same setting for every degree.',
   'Like scikit-learn PolynomialFeatures, every term up to the degree is created: powers (a², a³) and products between features (a·b, a²·b). No scaling happens unless you choose a Feature scaling (Z-score is recommended when values are large, since raw powers can make gradient descent diverge); it scales every term with statistics from the training rows only. The number of terms grows quickly with the degree and the number of features (up to 2,000 terms are allowed); the Coefficient magnitude chart lists the largest 40 terms, sorted; Enlarge opens every term in a scrollable, zoomable window, and exported images are widened so each term label has its own slot. If training diverges, choose Z-score under Feature scaling: it scales the powers and products themselves, not only the original columns.'],
  'A high degree can fit noise and behave badly outside the training range. Check held-out error, residuals and the stability of predictions near the range limits.',('linear','normalization')),
 ('normal-equation','Normal Equation','Solve a linear regression problem directly rather than iterating gradient steps.',
  ['ridge adds regularization to stabilize the linear solution. Its default is 0; increasing it penalizes larger coefficients.'],
  'Useful for a compact linear baseline. Highly dependent columns or too many features relative to rows can make an unregularized solution unstable.',('linear','correlation')),
 ('lwr','Locally Weighted Regression','Fit a local relationship around each prediction point.',
  ['tau (τ) is the bandwidth. Smaller values emphasize nearby observations; larger values create smoother, less local fits. τ is in the units of the features: the raw prepared units by default, standard deviations with Feature scaling = Z-score, or fractions of the training range with Min-Max or Max-Abs. Choose a scaling when columns have different units; otherwise the widest column dominates the distance, and a yellow warning appears when the feature spreads differ more than 10×.',
   'λ (Ridge / L2) is a ridge penalty added to each local weighted least-squares solve, (XᵀWX + λI)·β = XᵀWy. It keeps the solve stable when few rows are nearby or columns are collinear and keeps local coefficients small; 0 means no regularization. L1 (Lasso) is not offered: it has no closed form and would need an iterative solve for every prediction point.'],
  'Local methods need nearby examples. Inputs far outside the observed region may be unreliable, and prediction can become slower as the dataset grows.',('normalization','prediction')),
 ('reg-forest','Random Forest regression','Average many trees to model nonlinear relationships and interactions.',
  ['Trees, Max Depth and Min Samples / Leaf are typed into boxes, the same way as in Random Forest classification. Trees sets the number of trees; more trees generally cost more time and memory. Trees = 1 trains a single tree (on a bootstrap sample of the rows), which works like one decision tree, and the tree diagram then shows the whole model.',
   'Max Depth limits tree complexity; Min Samples / Leaf controls the minimum leaf size. All three must be whole numbers of 1 or more. Shallower trees and larger leaves tend to smooth predictions.'],
  'Compare training and test error before increasing depth. The optional tree diagram illustrates one tree, not the entire forest. Forest predictions are not a reliable way to extrapolate trends beyond the training domain.',('curves','evaluation')),
 ('reg-mlp','Neural Net (MLP) regression','Use a multilayer neural network for flexible nonlinear regression.',
  ['hiddenSize controls units per hidden layer; hiddenLayers controls depth.',
   'epochs controls training passes; learningRate controls update size. Scaling inputs is particularly useful.','L2 alpha (default 0.0001, as in scikit-learn MLPRegressor) is the weight-decay penalty on the network weights (not the biases); raise it when the network overfits, 0 turns it off.'],
  'Begin with a small network. If training error improves while test error worsens, reduce capacity or training duration and reconsider the data. Larger networks require more data and time.',('normalization','curves')),
 ('rbf','RBF Surrogate','Approximate a smooth response with Gaussian radial basis functions.',
  ['epsilon controls the Gaussian basis width: the kernel is exp(−(epsilon × distance)²), so larger epsilon makes each basis function narrower.',
   'smoothing regularizes the fit. Zero favors interpolation; positive smoothing can be useful for noisy measurements.'],
  'Feature scale strongly affects distance. The method uses a dense matrix tied to the number of samples, so large datasets can be expensive. Predictions far from observations need particular care.',('normalization','prediction')),
 ('reg-fasttree','FastTree (boosted) regression','Build an additive ensemble of regression trees.',
  ['numberOfTrees sets the boosting length; numberOfLeaves controls the complexity of each tree.',
   'learningRate controls the contribution of each new tree; minExamplesPerLeaf controls how small a leaf may be.'],
  'Smaller learning rates may need more trees. More leaves or very small leaves can overfit. Inspect held-out scores rather than optimizing training fit alone.',('curves','evaluation')),
 ('reg-lightgbm','LightGBM regression','Use gradient-boosted trees for nonlinear tabular data.',
  ['numberOfIterations sets the number of boosting rounds; numberOfLeaves limits tree complexity.',
   'learningRate controls update size; minExamplesPerLeaf limits leaf size.','L2 (lambda_l2, default 0.01) and L1 (lambda_l1, default 0) penalize large leaf values; raise them to make the boosted trees more conservative when they overfit.'],
  'Increase model complexity gradually. Compare results using the same target, data and validation method as other regressors.',('curves','compare')),
 ('ogd','Online Gradient Descent regression','Fit a linear model through iterative updates.',
  ['iterations sets the number of training passes; learningRate controls the update size; l2 is the L2 penalty on the weights (default 0.001).'],
  'Scale inputs and inspect held-out error. The algorithm name describes its optimization method; this app trains from the imported dataset and does not provide a live streaming data service.',('linear','normalization')),
 ('reg-xgboost','XGBoost regression','Use boosted trees to capture nonlinear tabular relationships.',
  ['numRounds controls boosting rounds; maxDepth controls the depth of trees.',
   'eta is the learning rate; subsample is the fraction of training rows sampled for each boosting round.','reg_lambda (L2, default 1) and reg_alpha (L1, default 0) penalize large leaf weights, as in the XGBoost library; raise them to reduce overfitting.'],
  'Deep trees and many rounds can overfit. Adjust depth and learning rate together thoughtfully and compare held-out error after each experiment.',('curves','evaluation'))
]
for id,title,summary,settings,advice,related in regressors:
    topic(id,'Regression algorithms',title,summary,[
        steps('Open Regression and select '+title+'.','Choose the target, type the Test % and choose the Validation method: None (default), Holdout % (a fixed validation share) or K-fold (k folds over the train rows). Train % is what is left.','Set the controls described below, then train and inspect the results.'),
        h('Settings'),bullets(*settings),h('Interpret and refine'),p(advice),
        p('Use Predict with the feature names shown. Enter original feature values: the model\'s own PCA and feature scaling are applied for you. Save the model to retain them.')],
        ('regression',)+related+('cross-validation','prediction'))

topic('reg-metrics','Evaluation','Understand regression scores',
      'Read R², MAE and RMSE together, with the target scale in mind.',[
    bullets('R² measures improvement over predicting the mean. A value of 1 is perfect, 0 matches that baseline, and a negative value is worse. Some summary cards display R² as a percentage; the fold table uses raw R².',
            'MAE is mean absolute error. Lower values mean smaller typical absolute errors, in the units of the target used in that evaluation.',
            'RMSE is root mean squared error. It penalizes larger errors more strongly than MAE and is also in the evaluated target units.'),
    image('regression-scatter.png','Actual versus predicted values: inspect spread and outliers as well as the overall score.'),
    note('R² is not meaningful for a constant target or a fold with fewer than two evaluated observations. N/A is more informative than treating such a score as zero. A high R² does not mean every prediction has a small error.'),
    p('If training scores are much better than test scores, investigate overfitting, leakage, small samples or distribution differences. If both are weak, examine data quality, features, optimization settings and model suitability.')
],('evaluation','cross-validation','normalization'))

topic('curves','Evaluation','Learning and validation curves',
      'Use optional advanced-regression curves to explore sample size and a parameter setting.',[
    steps('Select an advanced regression algorithm and enable Generate learning/validation curves.',
          'Train and allow extra time: these curves require multiple additional fits.',
          'Read both training and test curves rather than selecting a setting from training performance alone.'),
    p('The learning curve fits increasing fractions of the training rows (20%, 40%, 60%, 80% and 100%) and evaluates against the same held-out test rows. It helps show whether additional training examples might be useful.'),
    p('The validation curve varies the first listed hyperparameter across seven values while keeping other parameters fixed. It does not tune every setting and does not select or retrain the best model; use Tune hyperparameters automatically for that.'),
    note('Repeatedly choosing settings based on the same test data makes that test less independent. Keep a separate final evaluation dataset when an unbiased final performance estimate matters.')
],('regression','evaluation','compare','tuning'))

topic('classification','Classification','Train a classification model',
      'Predict numeric class labels and check which classes the model confuses.',[
    steps('Import data with numeric class codes and select Classification.',
          'Choose the algorithm and target class column. Type the Test % and choose the Validation method (None by default, Holdout % or K-fold), then set the settings visible for that algorithm.',
          'The Validation method is None by default; choose K-fold (set Folds (k)) or Holdout % to validate on the non-test rows. The Random seed (default 42) fixes the row shuffle. Train the classifier.',
          'Optional: tick Tune hyperparameters automatically to try a small grid of settings (for example K, weighting and metric for KNN) on validation rows only; the best values are written into the boxes, trained and scored once on the test set. It needs Holdout % or K-fold.',
          'Review accuracy, precision, recall, F1 and the confusion matrix. The confusion matrix, per-class F1 chart and per-class table show Train, Validation (only with Holdout %) and Test side by side. With K-fold, inspect the fold table and Combined test accuracy.',
          'Use Predict with the expected feature values. Save the classifier as .aiclf and export results as needed.'),
    image('classification.png','Classification example with fold-by-fold training and test results.'),
    note('Class labels are categories even when represented by numbers. Class 2 is not necessarily twice class 1. Features are used as prepared unless you choose a Feature scaling; with one chosen, avoid interpreting scaled feature weights as raw-unit effects. The scaling is fitted on the training rows only and applied unchanged to the validation and test rows.'),
    p('Random splitting is not stratified or grouped. With few examples in a class, a training fold may not represent that class adequately. Inspect class counts before trusting a high overall accuracy.')
],('cls-logistic','cls-metrics','cross-validation','prediction','tuning'))

classifiers = [
 ('cls-logistic','Logistic Regression','A baseline classifier using linear decision scores.','Iterations and Learning rate control optimization. The multiclass implementation uses one-vs-rest models. Regularization (None, L2, L1 or Elastic-Net) and Lambda (λ) set the penalty, with the same meaning as in Linear regression: L2 with λ = 0.01 is the default, a larger λ regularizes more, and L1 can set weak features\' weights to exactly zero. L1 ratio appears only for Elastic-Net and sets the share of L1 (0 = pure L2, 1 = pure L1). scikit-learn\'s C is the inverse of λ.','Use it when a simple, interpretable baseline is valuable. Nonlinear class boundaries may require richer features or a different classifier.'),
 ('cls-knn','K-Nearest Neighbors','Assign a class using nearby training examples.','K is the number of neighbors. Small K is sensitive to individual observations; larger K smooths the decision but can obscure small classes. Weight mode: Uniform (default) gives each neighbor one vote; Distance weights votes by 1 / distance, and rows at distance 0 decide alone, as in scikit-learn. Distance metric: Euclidean (default), Manhattan (sum of absolute differences) or Chebyshev (largest single difference). Algorithm: Brute force (default), KD Tree or Ball Tree decides how neighbors are found; all three give the same predictions, only the speed differs. Leaf size (KD Tree and Ball Tree only, default 30 as scikit-learn leaf_size) is the most training rows a tree leaf may hold; it changes speed and memory, never the predictions. To choose k automatically, tick Tune hyperparameters automatically: KNN: what to tune = Only k, over a range (default) tries k from to k to by Step on validation rows only and plots train and validation accuracy and macro-F1 against k; the best k (ties go to the smaller k) is written into the Neighbors (k) box and trained.','Distances depend on scaling and on which features you include. Training accuracy need not be 100% when K is greater than one.'),
 ('cls-naive','Naive Bayes','Use a Gaussian probability model within each class.','The Gaussian model estimates a mean and variance for features within each class. It does not use a neighbor count or a tree depth.','This is a useful fast baseline. Strongly dependent features or non-Gaussian class distributions can limit its assumptions.'),
 ('cls-svm','SVM (linear)','Separate classes using linear margin-based decision rules.','Regularization chooses None, L2 (default), L1 or Elastic-Net, and Lambda (λ) sets its strength: a larger λ gives a wider margin and smaller weights. L1 ratio appears only for Elastic-Net. The algorithm shown is a linear SVM, not an RBF-kernel SVM.','Scaling matters. A curved class boundary may remain difficult even after changing C.'),
 ('cls-forest','Random Forest','Combine decision trees for nonlinear class boundaries.','Trees, Max depth and Min leaf control ensemble size and tree complexity. More depth and smaller leaves allow a closer fit.','Inspect per-class scores and held-out accuracy. A very accurate training fit alone does not establish generalization.'),
 ('cls-fasttree','FastTree (boosted)','Use boosted trees for classification.','Trees controls the number of trees; Learning rate controls each boosting step; Min leaf controls the minimum examples per leaf. In this classifier, Max depth is converted to a leaf limit of twice its value, rather than a direct depth limit. The displayed Iterations field is not used. Multiclass training uses one-versus-all models.','Change settings one at a time and compare class-specific errors, not only overall accuracy.'),
 ('cls-lightgbm','LightGBM','Fit boosted decision trees to numeric tabular features.','lambda_l2 (default 0.01) and lambda_l1 (default 0) penalize leaf weights; larger values give more conservative trees. Other settings use the LightGBM trainer defaults; the shared Iterations, Learning rate and tree controls are not passed to this trainer.','Compare against Logistic Regression and Random Forest using the same data and validation procedure.'),
 ('cls-xgboost','XGBoost','Fit a gradient-boosted tree classifier.','Trees sets the number of boosting rounds; Max depth controls tree depth; Learning rate controls update size. reg_lambda (L2, default 1) and reg_alpha (L1, default 0) penalize leaf weights. The shared Iterations and Min leaf fields are not used by this classifier.','Check minority-class recall. Improvements in overall accuracy can conceal a worse result for a rare class.'),
 ('cls-ann','Neural Net (ANN)','Learn nonlinear boundaries with a feed-forward neural network.','Hidden size and Hidden layers set capacity; Iterations and Learning rate control optimization. L2 alpha (default 0.0001, as in scikit-learn) penalizes large weights; raise it if the training score is far above the test score.','Start small and inspect training versus test performance. More units or layers do not guarantee better predictions.')
]
for id,title,summary,settings,advice in classifiers:
    topic(id,'Classification algorithms',title+' classifier',summary,[
        steps('Select Classification and choose '+title+'.','Choose the numeric class target and evaluation settings.','Train, then review the confusion matrix and per-class results.'),
        h('Settings and behavior'),p(settings),h('What to check'),p(advice),
        note('If you choose a Feature scaling, its statistics come from the training rows only (each training fold under K-fold) and are applied unchanged to the validation and test rows, so the test score stays honest. Anomaly removal and PCA, chosen under Anomalies and PCA, are fitted on the training rows in the same way.')],
        ('classification','cls-metrics','evaluation','cross-validation'))

topic('cls-metrics','Evaluation','Accuracy, precision, recall, F1 and confusion matrix',
      'Look beyond the headline accuracy to understand class-specific mistakes.',[
    bullets('Accuracy is the fraction of correctly predicted labels. A percentage near 100 is better, but a dominant majority class can make this misleading.',
            'Precision for a class asks: among predictions of this class, how many were correct?',
            'Recall for a class asks: among actual examples of this class, how many did the model find?',
            'F1 combines precision and recall. Macro F1 gives each class equal weight rather than letting a large class dominate.',
            'In the confusion matrix, rows represent actual classes and columns represent predicted classes. Diagonal cells are correct predictions; off-diagonal cells identify the confusions. Support is the number of actual rows of each class in the chosen split.'),
    note('The confusion matrices, Per-Class F1 Score and Per-Class Metrics show the Train, Validation and Test rows side by side. Compare Train with Test: if a class has F1 near 1 on Train but much lower on Test, the model has memorized the training rows (overfitting), which is common with deep decision trees or a Random Forest with few trees. Exports include a confusion matrix and per-class table for every split. In K-fold mode the fold table is the place to read held-out fold accuracy; the matrices and per-class results show the final model on its fit rows (Train (final model) = all non-test rows, the rows it was fitted on) and on the test rows, and should not be treated as a pooled out-of-fold confusion matrix.'),
    p('For example, if a rare class contains 10 observations and the model finds only 2, its recall is poor even when overall accuracy is high. Decide which errors matter for your use case before selecting a model.')
],('classification','cross-validation','evaluation'))

topic('cross-validation','Evaluation','K-fold: per-fold and combined results',
      'See training and test scores for each fold and understand the final Combined row.',[
    steps('On the regression or classification training page, choose Validation: K-fold and set Folds (k).',
          'Choose the number of folds, commonly 5. The test share is held out first; the folds split the remaining (train + validation) rows into train and validation, and the final model, refitted on those rows, is scored once on the test set. With a 0 test share the folds use every row. The Random seed controls how rows are shuffled into folds. Ensure each fold has enough observations and that classes are adequately represented.',
          'Train. The fold table records training and test sample counts and scores for each split.',
          'Read the Combined test score, then inspect variation between folds. Export the table to keep all fold results.'),
    image('folds.png','Example fold table. The Combined row summarizes predictions across folds.'),
    h('What the Combined row means'),
    p('Each observation is tested once across the held-out folds. Combined classification test accuracy is total correct held-out predictions divided by total held-out observations; it is weighted by sample count, not an unweighted average of percentages.'),
    p('Combined regression R² is calculated from pooled predictions and targets. It is not the arithmetic mean of the fold R² values. This matters especially when fold sizes or target distributions differ.'),
    p('Combined training results pool the training predictions made in every fold. Each observation is used for training repeatedly, typically k−1 times, so this count is larger than the dataset row count. It is not an independent test result.'),
    h('Final model and plots'),
    p('After evaluation, a model can be fitted to all available rows for prediction. Its fit is distinct from held-out CV performance. In linear/polynomial regression and classification, final-fit diagnostics should not be interpreted as out-of-fold plots. Advanced regression also presents its separate holdout diagnostics alongside the CV table.'),
    note('Folds are randomly shuffled, not stratified, grouped or time-aware. Preparation is not refitted within each fold. For time series, repeated subjects, grouped measurements or rigorous preprocessing validation, use an evaluation workflow designed for those conditions.'),
    p('R² can be N/A for a fold with a constant target or too few test samples. Reduce the fold count or obtain more suitable data. Do not replace undefined scores with zero.')
],('evaluation','reg-metrics','cls-metrics','save','tuning'), 'k folds cross validation final combined accuracy train test CV')

topic('tuning','Evaluation','Tune hyperparameters automatically',
      'Let the studio try a small grid of settings on validation rows and train the best one.',[
    steps('On Linear regression, an advanced regression algorithm or Classification, set the Test % and choose Validation: Holdout % or K-fold. Tuning never uses the test rows, so it does not run with Validation None.',
          'Tick Tune hyperparameters automatically. The line under it lists the values that will be tried; other settings keep the values typed in their boxes.',
          'Choose best by: validation R² or RMSE for regression, validation accuracy or macro-F1 for classification.',
          'Train. A progress bar shows how far the search is; Cancel stops it after the current fit and trains nothing.',
          'Read the Hyperparameter tuning card, then the usual results: the best values are written into the settings boxes and that model is trained and scored once on the test set.'),
    h('What is tried'),
    bullets('Linear regression (L1 or L2): λ = 0, 0.0001, 0.001, 0.01, 0.1, 1.',
            'Logistic regression and SVM: λ (penalty strength) = 0.0001 to 1. Penalty None is tuned as L2.',
            'KNN: by default only k, from k from to k to in steps of Step (default 1 to 30), shown as accuracy and macro-F1 against k; or, with KNN: what to tune = small grid, K = 1, 3, 5, 7, 9, 15, 21 (values above the training rows are skipped) × uniform / distance weighting × Euclidean / Manhattan / Chebyshev.',
            'Random Forest (classification and regression): trees 25, 50, 100 × max depth 4, 8, 16 × min leaf 1, 5.',
            'FastTree, LightGBM and XGBoost, Neural nets, Normal Equation (ridge), LWR (tau), RBF, OGD: a few values of their main settings, including the L2 penalty for MLP, LightGBM and XGBoost regression. Naive Bayes has nothing to tune.'),
    h('How it is scored'),
    p('The test share is split off first with the same Random seed as the final model. With Holdout %, each combination is trained on the train rows and scored on the validation rows. With K-fold, each combination runs the same folds as a normal K-fold run, and the score is the mean over the folds (± standard deviation). The best validation score wins; ties go to the earlier row of the table. The test rows score only the final model, so the test result remains an honest estimate.'),
    p('The card shows two charts (R² and RMSE, or accuracy and macro-F1) with the training and validation score of every combination, numbered as in the table, and the chosen one marked in brick. A training score far above the validation score means that combination overfits. The table lists the values, train and validation scores, time and result of each combination; a combination that fails is listed with the reason. Save tables and diagrams include the card.'),
    note('Each combination is trained once per fold, so K-fold with a slow model (Random Forest, neural nets, RBF, LWR) on a large dataset can take minutes. Use Holdout % for a quicker search. The grid is deliberately small: it is a good starting point, not a guarantee of the best possible settings.')
],('cross-validation', 'evaluation', 'curves', 'regression', 'classification'), 'hyperparameter tuning grid search best settings K neighbors lambda regularization depth trees validation')

topic('evaluation','Evaluation','Evaluate without misleading yourself',
      'Separate exploratory comparisons from an independent final performance estimate.',[
    bullets('Training performance measures fit to examples the model has already seen. Test performance estimates behavior on held-out rows from the selected split.',
            'Keep the target, features, data rows and evaluation procedure consistent when comparing algorithms.',
            'Do not include outcome-derived columns or future information among inputs.',
            'A random row split does not respect time order, subjects or groups. Related observations can make scores look too optimistic.',
            'Preprocessing fitted on all data and repeated tuning against the same test rows reduce evaluation independence.'),
    p('Feature scaling, anomaly removal and PCA are fitted inside each model on the training rows only (each training fold under K-fold), so they do not leak test information into the model. Missing-value filling on the Prepare data page still uses the whole file; keep that in mind for a strict benchmark.'),
    note('For a final benchmark, reserve independent observations and use a pipeline that fits transformations only on training data, applying the fitted transforms unchanged to evaluation data. Report the exact procedure with your scores.'),
    p('Large differences between folds can reflect small samples, unusual observations, imbalanced classes or real variability. Investigate rather than reporting only the best fold.')
],('cross-validation','compare','prepare','reg-metrics','cls-metrics'))

topic('clustering','Clustering','Find groups without a target',
      'Cluster observations and inspect whether the resulting groups are useful.',[
    image('clustering.png','K-Means run on 90 synthetic observations in three groups. This example is generated for illustration, not a real-world benchmark.'),
    steps('Import a dataset containing the columns you want to influence similarity. Remove identifiers and the class label, if the file has one, in Prepare data → Remove selected columns. A removed label is kept aside (never clustered) so the results can report purity. For categorical (text) data, use K-Modes.',
          'Open Clustering, choose an algorithm and set its parameters.',
          'Run clustering and inspect labels, cluster sizes, silhouette and the scatter plot.',
          'Use Assign for an additional observation where available, and export the assignments and chart.'),
    p('Clustering uses all current numeric columns as prepared; choose a Feature scaling (Z-score, Min-Max or Max-Abs) to scale them first. Clustering has no test rows, so this scaling uses all rows. K-Modes is the exception: it uses the categorical columns you tick, including text columns from the file. The two-dimensional scatter uses a PCA projection for display. Groups that overlap in this projection may be better separated in the full feature space, and visually separated points do not prove useful clusters.'),
    p('Silhouette compares within-cluster closeness with separation from other clusters. Values closer to 1 generally indicate clearer separation; negative values can indicate a questionable assignment. The app may show zero when fewer than two clusters exist, where the score is not a useful quality measure. The results also list Davies–Bouldin (lower = better) and Calinski–Harabasz (higher = better), and with a kept-aside label the Adjusted Rand Index and Normalized Mutual Information next to purity. Every run is added to Compare models, where runs of different algorithms can be compared side by side.'),
    p('After a run, Rows by cluster lists every clustered row with its cluster, tinted with the cluster\'s chart colour: Row in file is the row number in the imported file (it follows the rows through removed rows), the kept-aside columns appear next to it, and the values are those of the prepared data. Pick a cluster under Show to see only its rows, or click a header to sort. Cluster summary gives each cluster\'s size and share, the most common kept-aside label when one is chosen, the medoid\'s file row for K-Medoids, and the mean of each numeric column (or, for K-Modes, the most common category). Save tables (CSV) exports both tables.'),
    p('Under the elbow chart (K-Means, K-Medoids, K-Modes) or the dendrogram (Hierarchical), two charts sit side by side: Silhouette by k and Purity by k. They use the same runs as the elbow curve, or the tree cut at k = 1 to 10, so no extra clustering is needed. Pick the k where silhouette is high; purity is drawn only when a label column is kept aside and chosen under Compare with true labels (purity). Purity keeps rising with k, so look for where it levels off rather than for its maximum. Click a point on either chart to choose k. Each k is fitted exactly as RUN CLUSTERING fits it (same seed, restarts and settings), so the cost and silhouette at a k match the results of a run with that k. With more than 5000 rows, silhouette in these charts is computed on a fixed random sample of 5000 rows, so it can differ slightly from the run\'s silhouette, which uses every row. Save charts / images exports both charts, and Save tables (CSV) adds a scores_by_k table.'),
    p('Purity compares the clusters with known classes. When you remove a column in Prepare data (for example the species of each flower), its values are kept aside and follow the rows through later steps such as removing rows with missing values. Choose the column under Compare with true labels (purity): the most recently removed column is chosen for you. Each cluster is matched with its most common class, and purity = rows in their cluster\'s most common class ÷ rows scored, from 0 to 1. The results list the matched class and its share for every cluster. Rows without a value in the column are left out, and DBSCAN noise rows count as not matched. Purity is an external check, available only when such a column exists; it rises with the number of clusters (one cluster per row gives 1.0), so compare runs with the same number of clusters. Export adds the true value next to each row\'s cluster and a cluster × class count table.'),
    note('Cluster numbers are identifiers, not ordered quality scores or known ground-truth classes. Different settings or runs can change both the grouping and its numbering.')
],('kmeans','kmedoids','kmodes','dbscan','hierarchical','fuzzy','save'))

for id,title,summary,settings,behavior in [
 ('kmeans','K-Means','Partition observations around a chosen number of centers, started with k-means++ or random rows.',
  'Initialization: k-means++ (default, as in scikit-learn) picks spread-out starting centers, each new one drawn with probability proportional to its squared distance from the centers already chosen (greedy variant: the best of 2 + ln k candidates). random starts from k random rows. Restarts (n_init, default 1) runs that many independent starts and keeps the one with the lowest WCSS. Click Show elbow method first: it plots the within-cluster sum of squares (WCSS) for k = 1 up to the largest k you enter and suggests the bend, using the chosen initialization. Click a point (or type k) to choose the number of clusters, then run. Iterations limits optimization; the results list the final WCSS (inertia), sizes and silhouette.',
  'Works best for compact groups under the selected distance representation. It assigns new observations to the nearest center and does not identify noise by itself.'),
 ('dbscan','DBSCAN','Find dense groups and identify noise without fixing the number of clusters.',
  'Eps sets the neighborhood radius in feature space (scaled only when a Feature scaling is chosen); MinPts sets the required neighborhood density. Increase Eps if almost everything is noise, or reduce it if separate groups merge too readily.',
  'Noise has label −1. Assign uses the nearest non-noise labeled training observation; it does not rerun a density test for the new point. Even a distant input may receive a cluster label. If every training point is noise, assignment remains −1.'),
 ('hierarchical','Hierarchical clustering','Merge nearby groups until the requested number remains.',
  'Choose a linkage rule, then click Show dendrogram to see the full merge tree. Click the tree at a height (or type the number of clusters): every branch crossing the red cut line becomes one cluster. Then run. Single linkage uses the nearest pair and can form chains; Complete uses the farthest pair; Average uses average pairwise distance.',
  'The dendrogram supports up to 2000 rows. Assignment uses the nearest labeled training observation, not a new hierarchical fit.'),
 ('fuzzy','Fuzzy C-Means','Fit cluster centers with soft memberships during training.',
  'K sets the number of centers; Iterations limits optimization; fuzziness M must be greater than 1 and controls the softness of memberships.',
  'The app displays a hard label from the strongest membership. New assignment uses the nearest center; it should not be read as a calibrated class probability.')]:
    topic(id,'Clustering algorithms',title,summary,[
        steps('Open Clustering and select '+title+'.','Set the parameters below and run clustering.','Inspect the scatter, group sizes and silhouette, then export assignments.'),
        h('Settings'),p(settings),h('Interpretation and new observations'),p(behavior),
        note('All current numeric columns influence clustering. Choose inputs based on meaningful similarity, not merely on which columns are available.')],('clustering','normalization','visualize'))

# K-Medoids and K-Modes: own notes, keywords and related topics.
topic('kmedoids','Clustering algorithms','K-Medoids','Partition observations around actual data rows (medoids) using PAM or the alternate method.',[
    steps(*['Open Clustering and select K-Medoids.', 'Set the parameters below and run clustering.', 'Inspect the scatter, group sizes and silhouette, then export assignments.']),
    h('Settings'),p('K-Medoids works like K-Means but every center (medoid) is a real row of the data, and the objective is the total distance from each row to its medoid, not squared distance. That makes it less sensitive to outliers and lets it use Manhattan distance. Method: PAM (default) builds the starting medoids greedily (BUILD) and then keeps making the medoid/non-medoid swap that lowers the total distance most, until no swap helps (SWAP); it is deterministic and supports up to 5000 rows. Alternate starts from k-medoids++ and repeatedly moves each medoid to the row of its cluster with the smallest total distance; it is faster and has no row limit but can stop at a weaker solution, so Restarts can help. Distance metric: Euclidean (straight line) or Manhattan (sum of absolute differences). Iterations limits the number of swaps or update rounds. Click Show elbow method first: it plots the total distance to the medoids for each k. The results list the row number of each medoid.'),h('Interpretation and new observations'),p('A new observation is assigned to the nearest medoid under the chosen metric. Medoids are actual rows, so you can open them in the Dataset page and read them as typical examples of each cluster.'),
    note('All current numeric columns influence clustering. Choose inputs based on meaningful similarity, not merely on which columns are available.')],('clustering', 'kmeans', 'normalization', 'visualize'),'pam k-medoids kmedoids medoid manhattan alternate build swap')
topic('kmodes','Clustering algorithms','K-Modes','Cluster categorical (text) columns around the most frequent value per column.',[
    steps(*['Open Clustering and select K-Modes.', 'Set the parameters below and run clustering.', 'Inspect the scatter, group sizes and silhouette, then export assignments.']),
    h('Settings'),p('K-Modes (Huang) clusters categorical data: each center is a mode, the most frequent value of every column in the cluster, and the distance between two rows is the number of columns in which they differ. Tick the categorical columns to use under Categorical columns. Every column of the imported file is listed, text columns included; by default text columns and numeric columns with at most 20 distinct values are ticked. Each distinct value is one category, and empty or missing values form their own (missing) category. Continuous numeric columns are not suitable: almost every value would be its own category. Initialization: Cao (default, as in the Python kmodes package) is deterministic and chooses rows that are both common and different from each other; Huang draws starting values by frequency; random starts from k distinct rows. Restarts apply to Huang and random. Click Show elbow method first: it plots the total number of mismatches for each k. Feature scaling does not apply to K-Modes.'),h('Interpretation and new observations'),p('The results list the mode of every cluster. Assign takes one value per selected column and returns the cluster with the fewest mismatching columns. Silhouette uses the same mismatch count. Because categories are not numbers, K-Modes shows no PC1/PC2 scatter: a Cluster profile chart shows, for the column you pick, how many rows of each category fall in each cluster, and the Cluster summary lists each cluster\'s most common category per column with its share.'),
    note('Only the ticked columns influence K-Modes. Remove identifiers such as names or IDs: each of their values is unique and adds no shared structure.')],('clustering', 'kmeans', 'encoding', 'visualize'),'k-modes kmodes categorical text cao huang mismatch hamming')

topic('prediction','Prediction and saving','Predict with original feature values',
      'Apply the trained model and its saved preparation recipe to new observations.',[
    steps('Train a regression or classification model, or load a compatible saved model in the appropriate algorithm page.',
          'Read the feature names shown in Predict. Enter one finite numeric value for every required field, using the same units and meaning as the source data.',
          'For a model trained with PCA, enter original feature values rather than inventing PC1 or PC2 values.',
          'Run prediction and read the numeric response or class label. For supported normalized targets, the prediction is restored to the original target scale.'),
    image('pca-prediction.png','Original-feature prediction after PCA: the stored transformation is applied internally.'),
    note('Do not scale an input manually: a model with a Feature scaling stores it and applies it to the original values you enter, so scaling by hand would apply it twice. For encoded categories, use the correct numeric code and keep the mapping.'),
    p('The recipe is available when preparation and training occur through the supported workflow and is retained by newly saved models. A standalone CSV of principal components or a legacy model without metadata cannot reconstruct the original feature mapping.'),
    p('A numerical prediction is not a guarantee. Inputs far outside the observed ranges can be unreliable. Check whether the new observation resembles the data on which you trained.')
],('pca','normalization','encoding','save','troubleshooting'))

topic('save','Prediction and saving','Save models, tables, charts and page images',
      'Choose the export that preserves the information you need.',[
    bullets('Save page image captures the current page view. It is useful for a quick record of visible controls and results.',
            'Save charts/images exports the available charts, including charts below the current viewport. Use export title, font size, number formatting and stroke settings when preparing figures.',
            'Save tables exports CSV data for the available page tables. Keep the K-fold table if you need every fold and the Combined score.',
            'Regression Save model writes an .aimodel file; classification uses .aiclf. Load it in the appropriate model family. Newly saved supported models include the preprocessing recipe.',
            'Clustering provides exported assignments and charts; the page does not offer the same saved-model workflow as regression and classification.'),
    steps('Run the analysis so its results are present.','Choose the relevant save action and a writable output location.','Open the exported file and verify that it contains the expected rows, labels, legend and values.'),
    note('A screenshot is not a substitute for a numeric results table, and a model file is not a complete workspace backup. Keep the source CSV, preparation choices, target, parameters and evaluation results together.'),
    p('The Home page is an introduction and has no cover-image export. Import CSV is on Dataset. Help content is embedded in the application; users do not need a separate help folder or an internet connection.')
],('cross-validation','prediction','reset'))

topic('compare','Insights','Compare models in this session',
      'Review recorded experiments while keeping their evaluation procedures in context.',[
    steps('Train the models you want to examine, keeping the dataset and target consistent.',
          'Open Compare models and refresh the history if needed.',
          'Compare the recorded metrics and review the original page for diagnostic plots and fold tables.',
          'Export the table before clearing history or closing the application.'),
    note('The history is a session record, not a uniform cross-validation leaderboard. Stored metrics depend on the training path: some CV runs record final-fit values, polynomial CV records its CV summary (with the all-data fit as Train), and advanced regressors retain holdout metrics. Each run shows Train and Test values side by side, and Duration is how long training and evaluation took. Hover a run (table row or chart bar) to see the settings that differ from the other runs of the same algorithm; settings they share are not listed. Use the original Combined fold tables for a consistent held-out CV comparison.'),
    p('Do not compare R² with classification accuracy, or raw-target error with error after target normalization. Record dataset, target, transformations and split settings alongside each experiment.'),
    p('Clustering runs are recorded too, one row per run, with the algorithm, number of clusters, Duration and these scores (scikit-learn definitions). Silhouette (−1..1, higher = better). Davies–Bouldin (0 is best, lower = better): average similarity of each cluster to its most similar other cluster. Calinski–Harabasz (higher = better): between-cluster spread relative to within-cluster spread. These three need no labels and use the data as clustered; DBSCAN noise rows are left out of Davies–Bouldin and Calinski–Harabasz, and the Noise column counts them. When a removed label column is chosen under Compare with true labels on the Clustering page, the run also records Purity, the Adjusted Rand Index (ARI: 1 = the same grouping, about 0 = no better than random, can be negative) and Normalized Mutual Information (NMI, 0..1); the Target column names that label. Purity rises with the number of clusters, while ARI and NMI do not reward extra clusters, so prefer them when runs have different k. K-Modes has no Davies–Bouldin or Calinski–Harabasz because its data are categories. The clustering chart shows Silhouette, and Purity, ARI and NMI when recorded. Compare runs made on the same prepared data.'),
    p('Clear history or Reset page removes comparison records without deleting models retained on other pages.')
],('evaluation','cross-validation','reg-metrics','cls-metrics'))

topic('visualize','Insights','Visualize data and sort a line chart',
      'Choose a chart, select its columns and optionally order values from minimum to maximum.',[
    steps('Open Visualize and choose Line, Bar, Scatter, Pie or Radar.',
          'Select X and Y, and optional Y2 when the chart supports it.',
          'For a line chart, enable Sort X: min → max to connect points in ascending numeric X order. Toggle it off to return to the source row order.',
          'Inspect axis labels and export the chart or its table.'),
    image('visualize.png','Sorting X changes the display order while keeping each row’s X and Y values paired.'),
    bullets('Line connects observations in their display order. Sorting is helpful for a response-versus-input curve, but preserve source order when it represents time or a meaningful sequence.',
            'Scatter shows pairs without implying a connecting order.',
            'Bar limits the displayed series to the first 40 rows after ordering. Check what is included before interpreting it.',
            'Pie summarizes up to ten large absolute Y values with an Other group. Avoid using a pie chart to communicate signed positive/negative changes.',
            'Radar compares feature axes for a selected row. X sorting does not apply to it; different feature scales can dominate the shape.'),
    note('Sorting affects the chart and its exported series order; it does not reorder the shared dataset or retrain a model. Duplicate X values remain paired with their original Y values and can create vertical line segments.')
],('dataset','save','normalization'), 'sort ascending minimum maximum line diagram chart')

topic('reset','Getting started','Reset one page',
      'Clear the current workspace page without clearing information from other pages.',[
    steps('Open the workspace page you want to clear.','Select the green Reset page button after Save tables.','Start a new analysis on that page when ready.'),
    bullets('Regression reset clears that page’s models, results, plots and prediction fields across its algorithms.',
            'Classification and Clustering clear their own page results and relevant state.',
            'Prepare data reset clears its visible reports only. It keeps the prepared dataset and transformation information available to other pages.',
            'Dataset reset clears the page display while preserving shared data used elsewhere; reimport to populate its view again.',
            'Compare models reset clears comparison history, and Visualize reset clears its chart setup/results.'),
    note('Reset page is not an undo for data preparation. To restore original values, reimport the original CSV, which begins a new shared dataset workflow. Export anything you want to retain before clearing a page.')
],('prepare','dataset','save'))

topic('troubleshooting','Reference','Troubleshooting common problems',
      'Check input format, evaluation settings and model state before changing algorithms.',[
    h('CSV cannot load or rows are missing'),
    p('Check comma delimiters, decimal points, header names and equal column counts. Embedded commas in quoted cells are unsupported. The numeric loader excludes rows containing text or missing cells and requires at least two complete numeric rows and two columns. Use Detect Missing for the raw data where available.'),
    h('Prediction asks for PC1 or PC2'),
    p('Check whether you imported an already transformed PCA CSV or loaded an older model without its preprocessing recipe. Reimport the original data, preserve the final target column during PCA, retrain, and save the new model.'),
    h('R² is negative or N/A'),
    p('Negative R² means the model is worse than the mean baseline on the evaluated observations. N/A can mean a constant target or too few test rows. Inspect the data and reduce the fold count if necessary.'),
    h('Training loss is invalid or increasing'),
    p('Check for non-finite values, extreme magnitudes, a learning rate that is too high, or an unnecessarily high polynomial degree. Try a smaller step size and appropriate scaling, starting again from the original CSV when needed.'),
    h('No plot or an empty export'),
    p('Confirm that training completed successfully and the selected algorithm has results. Scroll to its chart area. Reset clears charts, and changing datasets invalidates prior results. Save charts/images exports chart content; Save page image only captures the visible page.'),
    h('Nearly every point is DBSCAN noise'),
    p('Check the chosen features and their variation. Try a larger Eps or a smaller MinPts thoughtfully, and inspect resulting group sizes. A dataset need not contain natural dense clusters.'),
    h('Anomaly detection cannot fit covariance'),
    p('Look for constant, duplicate or perfectly dependent numeric columns, and too few observations relative to features. Remove unsuitable columns in a copy of the data and retry.'),
    h('Export or preparation cannot write a file'),
    p('Select a writable folder, close a file that another application may have locked, and retry. Some preparation tools write derived CSV files alongside the source.'),
    h('Help search has no results'),
    p('Choose All topics and use fewer words. Search requires every entered word to occur in a topic. Try the exact control or algorithm name. Clear restores the full contents list.')
],('dataset','pca','reg-metrics','save'))

topic('cheat-sheet','Reference','Printable machine-learning cheat sheet',
      'An illustrated two-page A4 quick reference to workflow, preparation, metrics and every algorithm.',[
    steps('Click ML cheat sheet directly below Help and user guide in the sidebar to open the illustrated PDF immediately. These buttons stay visible even when the workspace navigation scrolls.',
          'Use Save cheat sheet PDF at the top of Help to choose where to save your copy.',
          'Use Open / print cheat sheet to open the embedded PDF in your default PDF reader.',
          'Press Ctrl+P in the PDF reader. Select A4 paper and Actual size or 100%. For Letter paper, choose Fit to printable area. For one double-sided sheet, select duplex printing with long-edge binding.'),
    p('The PDF uses illustrated plots, selectable text, embedded fonts and vector graphics for sharp printing at any zoom. It is included in the app and works offline; no separate help download is needed.'),
    p('Page 1 illustrates regression, classification, clustering, scaling, PCA, K-fold evaluation and overfitting. Page 2 shows actual-versus-predicted values, residual patterns, a worked confusion matrix and clusters with noise. An algorithm map summarizes all 11 regression, 9 classification and 4 clustering algorithms. Diagrams are illustrative rather than measured app results.'),
    note('Open / print opens your PDF reader; it does not send anything to a printer automatically. If opening fails, save the PDF and open it manually.')
],('choose-task','evaluation','glossary'), 'download print printable PDF cheat sheet quick reference A4')

topic('glossary','Reference','Glossary',
      'Quick definitions of the terms used throughout the studio.',[
    bullets('Observation / sample / row: one example in the dataset.',
            'Feature / input / X: a value available to the model when making a prediction.',
            'Target / outcome / Y: the quantity or label the supervised model learns to predict.',
            'Parameter / hyperparameter: a learned model quantity, or a user-selected setting such as degree, depth or learning rate.',
            'Training set: examples used to fit a model. Test set: held-out examples used for evaluation.',
            'Overfitting: learning detail or noise that does not generalize to new observations.',
            'Leakage: evaluation information entering training or preparation in a way that makes scores overly optimistic.',
            'PCA: principal component analysis, a feature transformation ordered by explained variance.',
            'Cross-validation / CV: repeated fitting and evaluation over different held-out folds.',
            'Residual: the difference between observed and predicted values; check the displayed axis convention.',
            'Ensemble: a combination of multiple models, such as a forest or boosted trees.',
            'Extrapolation: predicting outside the range or conditions represented by training data.',
            'Purity: the share of rows that fall in their cluster\'s most common true class; it needs a label column kept aside in Prepare data.')
],('choose-task','evaluation','pca','cross-validation'))

images = {
    'home.png': 'Tests/help-regression-verification/home.png',
    'dataset.png': 'Tests/help-regression-verification/dataset.png',
    'correlation.png': 'image/regression/linear/chart_correlation_matrix.png',
    'regression.png': 'Tests/help-regression-verification/polynomial.png',
    'classification.png': 'Tests/help-regression-verification/cv-classification.png',
    'folds.png': 'Tests/help-regression-verification/cv-polynomial-small.png',
    'pca-prediction.png': 'Tests/help-regression-verification/pca-original-feature-prediction.png',
    'visualize.png': 'Tests/help-regression-verification/visualization-sorted.png',
    'pca-variance.png': 'image/regression/linear/chart_cumulative_variance.png',
    'anomalies.png': 'image/regression/linear/chart_anomaly.png',
    'regression-scatter.png': 'image/regression/linear/chart_test_scatter.png',
    'clustering.png': 'Tests/help-verification/clustering.png',
}
for dest, source in images.items():
    if (ROOT / source).is_file():  # screenshots are optional; keep the committed image otherwise
        shutil.copyfile(ROOT / source, OUT / 'Images' / dest)
ids = {t['Id'] for t in topics}
assert len(ids) == len(topics)
for t in topics:
    assert set(t['Related']) <= ids, t['Id']
    for block in t['Blocks']:
        if block['Kind'] == 'image': assert (OUT/'Images'/block['Image']).is_file()
(OUT/'guide.json').write_text(json.dumps(topics, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'Built {len(topics)} topics with {len(images)} embedded illustrations.')
