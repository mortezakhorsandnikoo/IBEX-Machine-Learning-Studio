using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace ArchiAI.ML
{
    public enum ClassifierType { LogisticRegression = 0, KNN = 1, NaiveBayes = 2, SVM = 3, RandomForest = 4, FastTree = 5, LightGBM = 6, XGBoost = 7, ANN = 8 }

    // Confusion matrix and per-class metrics of one split (train, validation or test).
    public class ClassMetrics
    {
        public int Count { get; set; }
        public int[,] Confusion { get; set; }          // [actualClassIdx, predClassIdx]
        public double[] Precision { get; set; }
        public double[] Recall { get; set; }
        public double[] F1 { get; set; }
        public double Accuracy { get; set; } = double.NaN;   // percent
        public double MacroF1 { get; set; } = double.NaN;

        public static ClassMetrics From(int[] actual, int[] predicted, int nClasses)
        {
            var conf = new int[nClasses, nClasses];
            int correct = 0;
            for (int i = 0; i < actual.Length; i++) { conf[actual[i], predicted[i]]++; if (actual[i] == predicted[i]) correct++; }
            var prec = new double[nClasses];
            var rec = new double[nClasses];
            var f1 = new double[nClasses];
            for (int c = 0; c < nClasses; c++)
            {
                int tp = conf[c, c], fp = 0, fn = 0;
                for (int k = 0; k < nClasses; k++)
                    if (k != c) { fp += conf[k, c]; fn += conf[c, k]; }
                prec[c] = (tp + fp) == 0 ? 0 : (double)tp / (tp + fp);
                rec[c] = (tp + fn) == 0 ? 0 : (double)tp / (tp + fn);
                f1[c] = (prec[c] + rec[c]) == 0 ? 0 : 2 * prec[c] * rec[c] / (prec[c] + rec[c]);
            }
            return new ClassMetrics
            {
                Count = actual.Length,
                Confusion = conf, Precision = prec, Recall = rec, F1 = f1,
                Accuracy = actual.Length == 0 ? double.NaN : 100.0 * correct / actual.Length,
                MacroF1 = actual.Length == 0 ? double.NaN : f1.Average()
            };
        }
    }

    public class ClassificationResult
    {
        public PredictionRecipe Pipeline { get; set; }
        public string TargetName { get; set; }
        public string[] InputNames => Pipeline?.InputNames ?? FeatureNames;
        public double PredictRaw(double[] raw) => Pipeline == null ? Predict(raw) : Pipeline.RestoreTarget(Predict(Pipeline.Transform(raw)));
        public ClassifierType Type { get; set; }
        public string[] FeatureNames { get; set; }
        // Anomaly removal / PCA of this fit (PCA becomes a step of the prediction recipe). Not saved itself.
        public FittedTrainPrep Prep { get; set; }
        public string PrepSummary { get; set; }
        public double[] Classes { get; set; }          // distinct class labels (sorted)

        public double TrainAccuracy { get; set; }
        public double TestAccuracy { get; set; }
        public double[] Precision { get; set; }        // per class (test)
        public double[] Recall { get; set; }
        public double[] F1 { get; set; }
        public double MacroF1 { get; set; }
        public double TrainMacroF1 { get; set; }        // macro F1 on the training rows
        public double ValAccuracy { get; set; } = double.NaN;   // validation split (NaN without one)
        public double ValMacroF1 { get; set; } = double.NaN;
        public bool HasTest => TestActual != null && TestActual.Length > 0;
        public int[,] Confusion { get; set; }          // [actualClassIdx, predClassIdx] on test
        // Confusion matrix + per-class precision/recall/F1 for each split (null when the split is empty / unknown).
        public ClassMetrics TrainMetrics { get; set; }
        public ClassMetrics ValMetrics { get; set; }
        public ClassMetrics TestMetrics { get; set; }
        public double[] TestActual { get; set; }
        public double[] TestPredictions { get; set; }
        public string ConvergenceMessage { get; set; }

        // ---- model (for manual predict) ----
        public double[] FeatureMeans { get; set; }
        public double[] FeatureStds { get; set; }
        public double[][] LogRegWeights { get; set; }  // [nClasses][nFeat+1], bias at last index
        public double[][] KnnX { get; set; }           // standardized training features
        public int[] KnnY { get; set; }                // class index per training row
        public int K { get; set; }

        // Trained classifier operating on STANDARDIZED features -> class index.
        // Set for every algorithm; used by Predict (in-memory model).
        public Func<double[], int> ClassifyStd { get; set; }

        // Serializable parameters (for Save/Load).
        public ClassifierState Model { get; set; }

        private double[] Std(double[] x)
        {
            var xin = new double[x.Length];
            for (int j = 0; j < x.Length; j++)
            {
                double s = (FeatureStds == null || FeatureStds[j] == 0) ? 1e-10 : FeatureStds[j];
                double mu = FeatureMeans == null ? 0 : FeatureMeans[j];
                xin[j] = (x[j] - mu) / s;
            }
            return xin;
        }

        // Predict class label for one raw feature vector (target excluded, column order).
        public double Predict(double[] rawX)
        {
            var x = Std(rawX);
            int idx;
            if (ClassifyStd != null) idx = ClassifyStd(x);
            else if (Type == ClassifierType.LogisticRegression)
            {
                double best = double.NegativeInfinity; idx = 0;
                for (int c = 0; c < LogRegWeights.Length; c++)
                {
                    var w = LogRegWeights[c];
                    double z = w[w.Length - 1];
                    for (int j = 0; j < x.Length && j < w.Length - 1; j++) z += w[j] * x[j];
                    double p = 1.0 / (1.0 + Math.Exp(-z));
                    if (p > best) { best = p; idx = c; }
                }
            }
            else idx = KnnVote(x);
            return Classes[idx];
        }

        private int KnnVote(double[] x) =>
            Knn.Predict(KnnX, KnnY, Classes.Length, x, K, Model?.KnnWeights, Model?.KnnMetric, Model?.KnnAlgorithm, Model?.KnnLeafSize ?? KnnSearch.DefaultLeafSize);
    }

    public class ClassificationCVResult
    {
        public CrossValidationReport Report { get; set; }
        public int K { get; set; }
        public double[] FoldAccuracy { get; set; }
        public double[] FoldF1 { get; set; }
        public double MeanAccuracy { get; set; }
        public double StdAccuracy { get; set; }
        public double MeanF1 { get; set; }
        public double StdF1 { get; set; }
        public ClassificationResult FinalModel { get; set; }
    }

    public class ClassificationEngine
    {
        public ClassifierType Type { get; set; } = ClassifierType.LogisticRegression;
        public int Iterations { get; set; } = 500;
        public double LearningRate { get; set; } = 0.1;
        public int Neighbors { get; set; } = 5;
        // KNN vote weighting ("uniform" or "distance") and distance metric ("euclidean", "manhattan", "chebyshev"), scikit-learn names.
        public string KnnWeights { get; set; } = "uniform";
        public string KnnMetric { get; set; } = "euclidean";
        // KNN neighbor search: "brute" (default), "kd_tree" or "ball_tree". Same neighbors and predictions; only speed differs.
        public string KnnAlgorithm { get; set; } = "brute";
        // Tree leaf_size (KD Tree / Ball Tree only, default 30 as in scikit-learn). Affects speed and memory, never the result.
        public int KnnLeafSize { get; set; } = KnnSearch.DefaultLeafSize;
        public double TrainTestSplit { get; set; } = 0.8;   // legacy; Ratios is used
        public SplitRatios Ratios { get; set; } = SplitRatios.Default;
        // Feature scaling inside the model (None by default: the model sees the data exactly as prepared).
        // Fitted on the training rows of each fit only (each fold under K-fold), applied unchanged to the rest.
        public ScalingMethod Scaling { get; set; } = ScalingMethod.None;
        // Anomaly removal / PCA, fitted on the training rows of each fit only (see TrainingPrep).
        public TrainPrepOptions Prep { get; set; } = TrainPrepOptions.None;
        // Penalty for Logistic regression and SVM: "none", "l2" (default), "l1" or "elasticnet".
        public string Penalty { get; set; } = "l2";
        // λ (lambda): penalty strength, same meaning as in Linear regression. The objective is
        // mean loss + λ·‖w‖² (L2), + λ·‖w‖₁ (L1), or + λ·(r·‖w‖₁ + (1−r)·‖w‖²) (Elastic-Net, r = L1Ratio).
        // In scikit-learn terms C = 1 / (2·λ·n) for L2 and 1 / (λ·n) for L1.
        public double Lambda { get; set; } = 0.01;
        public double L1Ratio { get; set; } = 0.5;      // elastic-net mix: 0 = pure L2, 1 = pure L1
        public double AnnAlpha { get; set; } = 0.0001;  // ANN L2 penalty (scikit-learn MLP "alpha")
        public double XgbLambda { get; set; } = 1.0;    // XGBoost reg_lambda (L2 on leaf weights)
        public double XgbAlpha { get; set; } = 0.0;     // XGBoost reg_alpha (L1 on leaf weights)
        public double LgbmL2 { get; set; } = 0.01;      // LightGBM lambda_l2
        public double LgbmL1 { get; set; } = 0.0;       // LightGBM lambda_l1
        public int Trees { get; set; } = 50;            // Random Forest / boosted
        public int MaxDepth { get; set; } = 12;
        public int MinLeaf { get; set; } = 5;
        public int Seed { get; set; } = 42;
        public int AnnHidden { get; set; } = 32;        // ANN
        public int AnnLayers { get; set; } = 1;

        public ClassificationResult Run(MLDataset dataset, int targetCol, string[] featureNames)
        {
            Build(dataset, targetCol, out double[][] X, out int[] yIdx, out double[] classes);
            var sp = DataSplitter.Split(X.Length, Ratios, Seed);
            return BuildResult(X, yIdx, classes, sp.Train, sp.Test, featureNames, sp.Validation);
        }

        // Test share held out first; K folds split the other rows into train / validation; the final
        // model is fitted on all non-test rows and scored once on the test rows.
        public ClassificationCVResult CrossValidate(MLDataset dataset, int targetCol, string[] featureNames, int kFolds)
        {
            Build(dataset, targetCol, out double[][] X, out int[] yIdx, out double[] classes);
            var sp = DataSplitter.Split(X.Length, Ratios, Seed);
            int[] pool = sp.Pool;
            var folds = DataSplitter.Folds(pool, kFolds);
            int k = folds.Count;
            var report = new CrossValidationReport(true);
            var acc = new double[k];
            var f1 = new double[k];
            for (int f = 0; f < k; f++)
            {
                var r = BuildResult(X, yIdx, classes, folds[f].Train, folds[f].Validation, featureNames);
                report.AddClassification(folds[f].Train.Length, folds[f].Validation.Length, r.TrainAccuracy, r.TestAccuracy);
                acc[f] = r.TestAccuracy;
                f1[f] = r.MacroF1;
            }
            report.Complete();
            var final = BuildResult(X, yIdx, classes, pool, sp.Test, featureNames);
            if (sp.Test.Length > 0) report.AddFinalTest(pool.Length, sp.Test.Length, final.TrainAccuracy, final.TestAccuracy);
            return new ClassificationCVResult
            {
                Report = report,
                K = k,
                FoldAccuracy = acc,
                FoldF1 = f1,
                MeanAccuracy = acc.Average(),
                StdAccuracy = Std(acc),
                MeanF1 = f1.Average(),
                StdF1 = Std(f1),
                FinalModel = final
            };
        }

        // Copies the grid values of one tuning configuration into this engine.
        public void Apply(TuneConfig c)
        {
            foreach (var p in c.Params)
                switch (p.Name)
                {
                    case "Lambda": Lambda = p.Value; if (Penalty == "none") Penalty = "l2"; break;
                    case "K": Neighbors = (int)Math.Round(p.Value); break;
                    case "Weights": KnnWeights = p.Value == 1 ? "distance" : "uniform"; break;
                    case "Metric": KnnMetric = p.Value == 1 ? "manhattan" : p.Value == 2 ? "chebyshev" : "euclidean"; break;
                    case "Trees": Trees = (int)Math.Round(p.Value); break;
                    case "MaxDepth": MaxDepth = (int)Math.Round(p.Value); break;
                    case "MinLeaf": MinLeaf = (int)Math.Round(p.Value); break;
                    case "LearningRate": LearningRate = p.Value; break;
                    case "AnnHidden": AnnHidden = (int)Math.Round(p.Value); break;
                    case "AnnAlpha": AnnAlpha = p.Value; break;
                }
        }

        // Grid search for this classifier on validation rows only (holdout or K-fold); the test rows
        // (same seed and Ratios as Run / CrossValidate) are never used. This engine is not changed.
        // kOnly (KNN): search only k over that range (weights, metric and algorithm stay as set) instead of the
        // small K × weights × metric grid; the result then reads as a validation curve of accuracy against k.
        public TuneResult Tune(MLDataset dataset, int targetCol, string[] featureNames, bool useKFold, int kFolds,
            bool byMacroF1, IProgress<int> progress = null, System.Threading.CancellationToken cancel = default,
            KnnKRange kOnly = null)
        {
            Build(dataset, targetCol, out double[][] X, out int[] yIdx, out double[] classes);
            var sp = DataSplitter.Split(X.Length, Ratios, Seed);
            int trainRows = useKFold ? DataSplitter.Folds(sp.Pool, kFolds).Select(f => f.Train.Length).DefaultIfEmpty(0).Min() : sp.Train.Length;
            var grid = Type == ClassifierType.KNN && kOnly != null
                ? TuneGrids.KnnK(kOnly.From, kOnly.To, kOnly.Step, trainRows)
                : TuneGrids.Classification(Type, trainRows);
            if (grid.Count == 0 && kOnly != null)
                throw new ArgumentException($"No k to try: the range starts above the {trainRows} training rows" + (useKFold ? " per fold." : "."));
            var result = HyperparameterTuner.Search(X.Length, Ratios, Seed, useKFold, kFolds, grid,
                TuneMetrics.Classification(byMacroF1),
                (cfg, tr, va) =>
                {
                    var e = (ClassificationEngine)MemberwiseClone();
                    e.Apply(cfg);
                    var r = e.BuildResult(X, yIdx, classes, tr, va, featureNames);
                    return new TuneFoldScore(r.TrainAccuracy, r.TestAccuracy, r.TrainMacroF1, r.MacroF1);
                }, progress, cancel);
            if (kOnly != null) PreferSmootherK(result, byMacroF1);
            result.Algorithm = Type.ToString();
            return result;
        }

        // k alone: with few validation rows many k score exactly the same (often k = 1 ties with larger k).
        // Among the best, take the better other metric, then the larger k (a smoother, less overfitted model).
        private static void PreferSmootherK(TuneResult result, bool byMacroF1)
        {
            var m = result.Metrics;
            var ok = result.Scores.Where(s => s.Ok && double.IsFinite(HyperparameterTuner.Selected(s, m))).ToList();
            if (ok.Count == 0) return;
            double top = ok.Max(s => HyperparameterTuner.Selected(s, m));
            double Other(TuneScore s) { double v = byMacroF1 ? s.ValA : s.ValB; return double.IsFinite(v) ? v : double.NegativeInfinity; }
            var best = ok.Where(s => Math.Abs(HyperparameterTuner.Selected(s, m) - top) <= 1e-9 * Math.Max(1, Math.Abs(top)))
                .OrderByDescending(Other).ThenByDescending(s => s.Config["K"]).First();
            result.BestIndex = best.Index;
        }

        // ---------------- core ----------------
        // X holds the features as prepared. The scaling statistics come from the training rows only and are
        // applied unchanged to the validation / test rows (and saved with the model for new rows).
        private ClassificationResult BuildResult(double[][] rawX, int[] yIdx, double[] classes,
            int[] trainIdx, int[] testIdx, string[] featureNames, int[] valIdx = null)
        {
            valIdx ??= Array.Empty<int>();
            int trainBefore = trainIdx.Length;
            var prep = FittedTrainPrep.Fit(rawX, null, trainIdx, featureNames, Prep);   // training rows only
            trainIdx = prep.Train;
            rawX = prep.ApplyAll(rawX);
            featureNames = prep.FeatureNames;
            int nFeat = rawX[0].Length;
            FeatureScaling.Fit(nFeat, trainIdx, (i, j) => rawX[i][j], Scaling, out double[] means, out double[] stds);
            var X = Scaling == ScalingMethod.None ? rawX : FeatureScaling.ApplyAll(rawX, means, stds);
            int nClasses = classes.Length;
            var Xtr = trainIdx.Select(i => X[i]).ToArray();
            var ytr = trainIdx.Select(i => yIdx[i]).ToArray();
            var Xte = testIdx.Select(i => X[i]).ToArray();
            var yte = testIdx.Select(i => yIdx[i]).ToArray();

            var res = new ClassificationResult
            {
                Type = Type,
                FeatureNames = featureNames,
                Classes = classes,
                FeatureMeans = means,
                FeatureStds = stds,
                K = Neighbors,
                Prep = prep,
                PrepSummary = prep.Summary(trainBefore)
            };

            var st = new ClassifierState
            {
                Type = (int)Type, Classes = classes, Means = means, Stds = stds,
                NFeat = nFeat, NClasses = nClasses, K = Neighbors
            };
            switch (Type)
            {
                case ClassifierType.LogisticRegression:
                {
                    var W = new double[nClasses][];
                    for (int c = 0; c < nClasses; c++) W[c] = TrainBinaryLogistic(Xtr, ytr.Select(v => v == c ? 1.0 : 0.0).ToArray(), nFeat);
                    st.LogW = W; res.LogRegWeights = W;
                    res.ConvergenceMessage = $"Logistic regression (one-vs-rest), {Iterations} iters, {PenaltyText()}";
                    break;
                }
                case ClassifierType.KNN:
                    st.KnnX = Xtr; st.KnnY = ytr; res.KnnX = Xtr; res.KnnY = ytr;
                    st.KnnWeights = Knn.NormWeights(KnnWeights); st.KnnMetric = Knn.NormMetric(KnnMetric);
                    st.KnnAlgorithm = KnnSearch.NormAlgorithm(KnnAlgorithm);
                    st.KnnLeafSize = KnnSearch.NormLeafSize(KnnLeafSize);
                    res.ConvergenceMessage = $"KNN, k={Neighbors}, weights={st.KnnWeights}, metric={st.KnnMetric}, algorithm={st.KnnAlgorithm}"
                        + (st.KnnAlgorithm == "brute" ? "" : $", leaf_size={st.KnnLeafSize}");
                    break;
                case ClassifierType.NaiveBayes:
                {
                    var mean = new double[nClasses][]; var var_ = new double[nClasses][]; var prior = new double[nClasses];
                    for (int c = 0; c < nClasses; c++) { mean[c] = new double[nFeat]; var_[c] = new double[nFeat]; }
                    var cnt = new int[nClasses];
                    for (int i = 0; i < Xtr.Length; i++) { cnt[ytr[i]]++; for (int j = 0; j < nFeat; j++) mean[ytr[i]][j] += Xtr[i][j]; }
                    for (int c = 0; c < nClasses; c++) for (int j = 0; j < nFeat; j++) mean[c][j] /= Math.Max(1, cnt[c]);
                    for (int i = 0; i < Xtr.Length; i++) for (int j = 0; j < nFeat; j++) { double d = Xtr[i][j] - mean[ytr[i]][j]; var_[ytr[i]][j] += d * d; }
                    for (int c = 0; c < nClasses; c++) { for (int j = 0; j < nFeat; j++) var_[c][j] = var_[c][j] / Math.Max(1, cnt[c]) + 1e-6; prior[c] = (double)cnt[c] / Xtr.Length; }
                    st.NbMean = mean; st.NbVar = var_; st.NbPrior = prior;
                    res.ConvergenceMessage = "Gaussian Naive Bayes";
                    break;
                }
                case ClassifierType.SVM:
                {
                    var W = new double[nClasses][];
                    for (int c = 0; c < nClasses; c++) W[c] = TrainLinearSvm(Xtr, ytr.Select(v => v == c ? 1.0 : -1.0).ToArray(), nFeat);
                    st.SvmW = W;
                    res.ConvergenceMessage = $"Linear SVM (one-vs-rest), {PenaltyText()}";
                    break;
                }
                case ClassifierType.FastTree:
                    st.MlnetB64 = TrainMlNetBytes(Xtr, ytr, nFeat, nClasses, lightgbm: false); st.Lightgbm = false;
                    res.ConvergenceMessage = $"FastTree multiclass (one-vs-all), {Trees} trees";
                    break;
                case ClassifierType.LightGBM:
                    st.MlnetB64 = TrainMlNetBytes(Xtr, ytr, nFeat, nClasses, lightgbm: true); st.Lightgbm = true;
                    res.ConvergenceMessage = $"LightGBM multiclass, L2={G(LgbmL2)}, L1={G(LgbmL1)}";
                    break;
                case ClassifierType.XGBoost:
                    st.XgbB64 = TrainXgbBytes(Xtr, ytr, nFeat, nClasses);
                    res.ConvergenceMessage = $"XGBoost multiclass (softmax), {Trees} rounds, lambda={G(XgbLambda)}, alpha={G(XgbAlpha)}";
                    break;
                case ClassifierType.ANN:
                    TrainAnnSoftmax(Xtr, ytr, nFeat, nClasses, st);
                    res.ConvergenceMessage = $"Neural Net (softmax), {AnnLayers}x{AnnHidden}, alpha={G(AnnAlpha)}";
                    break;
                default: // RandomForest
                    st.Forest = TrainForest(Xtr, ytr, nClasses, nFeat).Select(ToDTO).ToArray();
                    res.ConvergenceMessage = $"Random Forest, {Trees} trees";
                    break;
            }
            res.Model = st;
            var classify = ClassifierRebuild.Build(st);
            res.ClassifyStd = classify;

            // predictions
            var trPred = Xtr.Select(classify).ToArray();
            var tePred = Xte.Select(classify).ToArray();

            res.TrainAccuracy = ytr.Zip(trPred, (a, p) => a == p ? 1 : 0).Average() * 100;
            res.TestAccuracy = yte.Length == 0 ? double.NaN : yte.Zip(tePred, (a, p) => a == p ? 1 : 0).Average() * 100;

            var test = ClassMetrics.From(yte, tePred, nClasses);
            res.TestMetrics = test;
            res.Confusion = test.Confusion;
            res.Precision = test.Precision; res.Recall = test.Recall; res.F1 = test.F1;
            res.MacroF1 = yte.Length == 0 ? double.NaN : test.MacroF1;
            if (valIdx.Length > 0)
            {
                var yva = valIdx.Select(i => yIdx[i]).ToArray();
                var vaPred = valIdx.Select(i => classify(X[i])).ToArray();
                res.ValMetrics = ClassMetrics.From(yva, vaPred, nClasses);
                res.ValAccuracy = res.ValMetrics.Accuracy;
                res.ValMacroF1 = res.ValMetrics.MacroF1;
            }
            res.TrainMetrics = ClassMetrics.From(ytr, trPred, nClasses);
            res.TrainMacroF1 = res.TrainMetrics.MacroF1;
            res.TestActual = yte.Select(i => classes[i]).ToArray();
            res.TestPredictions = tePred.Select(i => classes[i]).ToArray();
            return res;
        }

        // The settings that actually affect the chosen classifier (shown in Compare models).
        public List<KeyValuePair<string, string>> Settings(SplitRatios ratios, int? folds)
        {
            var s = new List<(string, object)>();
            switch (Type)
            {
                case ClassifierType.LogisticRegression: s.Add(("Iterations", Iterations)); s.Add(("Learning rate", LearningRate)); AddPenalty(s); break;
                case ClassifierType.KNN: s.Add(("k (neighbors)", Neighbors)); s.Add(("Weight mode", Knn.WeightsLabel(KnnWeights))); s.Add(("Distance metric", Knn.MetricLabel(KnnMetric))); s.Add(("Algorithm", KnnSearch.AlgorithmLabel(KnnAlgorithm))); if (KnnSearch.NormAlgorithm(KnnAlgorithm) != "brute") s.Add(("Leaf size", KnnSearch.NormLeafSize(KnnLeafSize))); break;
                case ClassifierType.SVM: s.Add(("Iterations", Iterations)); s.Add(("Learning rate", LearningRate)); AddPenalty(s); break;
                case ClassifierType.LightGBM: s.Add(("L2 (lambda_l2)", LgbmL2)); s.Add(("L1 (lambda_l1)", LgbmL1)); break;
                case ClassifierType.RandomForest: s.Add(("Trees", Trees)); s.Add(("Max depth", MaxDepth)); s.Add(("Min leaf", MinLeaf)); break;
                case ClassifierType.FastTree: s.Add(("Trees", Trees)); s.Add(("Max depth", MaxDepth)); s.Add(("Min leaf", MinLeaf)); s.Add(("Learning rate", LearningRate)); break;
                case ClassifierType.XGBoost: s.Add(("Trees", Trees)); s.Add(("Max depth", MaxDepth)); s.Add(("Learning rate", LearningRate)); s.Add(("reg_lambda (L2)", XgbLambda)); s.Add(("reg_alpha (L1)", XgbAlpha)); break;
                case ClassifierType.ANN: s.Add(("Hidden layers", AnnLayers)); s.Add(("Neurons per layer", AnnHidden)); s.Add(("Iterations", Iterations)); s.Add(("Learning rate", LearningRate)); s.Add(("L2 alpha", AnnAlpha)); break;
            }
            s.Add(("Feature scaling", FeatureScaling.Label(Scaling)));
            s.Add(("Anomalies (training rows)", Prep.AnomalyLabel));
            s.Add(("PCA (training rows)", Prep.PcaLabel));
            if (Prep.PowerColumns.Count > 0) s.Add(("Power transforms (training rows)", Prep.PowerLabel));
            s.Add(("Seed", Seed));
            s.Add(("Validation", MLRunHistory.ValidationText(ratios, folds)));
            return MLRunHistory.Settings(s.ToArray());
        }

        private string PenaltyKey => (Penalty ?? "l2").Trim().ToLowerInvariant();

        private static string G(double v) => v.ToString("G4", System.Globalization.CultureInfo.InvariantCulture);

        private string PenaltyText() => PenaltyKey switch
        {
            "none" => "no penalty",
            "l1" => $"L1, λ={G(Lambda)}",
            "elasticnet" => $"elastic-net, λ={G(Lambda)}, L1 ratio={G(L1Ratio)}",
            _ => $"L2, λ={G(Lambda)}"
        };

        private void AddPenalty(List<(string, object)> s)
        {
            s.Add(("Penalty", PenaltyKey == "elasticnet" ? "Elastic-Net" : PenaltyKey == "none" ? "None" : PenaltyKey.ToUpperInvariant()));
            if (PenaltyKey != "none") s.Add(("Lambda (λ)", Lambda));
            if (PenaltyKey == "elasticnet") s.Add(("L1 ratio", L1Ratio));
        }

        // l2 = the factor added to the gradient as l2·w (d/dw of λ·‖w‖² is 2λ·w);
        // l1 = the soft-threshold step for λ·‖w‖₁. m is unused but kept for the call sites.
        private void PenaltyParts(int m, out double l2, out double l1)
        {
            double lam = PenaltyKey == "none" ? 0 : Math.Max(0, Lambda);
            double r = PenaltyKey == "l1" ? 1 : PenaltyKey == "elasticnet" ? Math.Clamp(L1Ratio, 0, 1) : 0;
            l1 = lam * r; l2 = 2 * lam * (1 - r);
        }

        private static void SoftThreshold(double[] w, double t)
        {
            if (t <= 0) return;
            for (int j = 0; j < w.Length; j++) w[j] = Math.Sign(w[j]) * Math.Max(0, Math.Abs(w[j]) - t);
        }

        private double[] TrainBinaryLogistic(double[][] X, double[] y, int nFeat)
        {
            var w = new double[nFeat];
            double b = 0;
            int m = X.Length;
            PenaltyParts(m, out double l2, out double l1);   // the bias is never penalized (as in scikit-learn)
            for (int iter = 0; iter < Iterations; iter++)
            {
                var gw = new double[nFeat];
                double gb = 0;
                for (int i = 0; i < m; i++)
                {
                    double z = b;
                    for (int j = 0; j < nFeat; j++) z += w[j] * X[i][j];
                    double p = 1.0 / (1.0 + Math.Exp(-z));
                    double err = p - y[i];
                    for (int j = 0; j < nFeat; j++) gw[j] += err * X[i][j];
                    gb += err;
                }
                for (int j = 0; j < nFeat; j++) w[j] -= LearningRate * (gw[j] / m + l2 * w[j]);
                b -= LearningRate * gb / m;
                SoftThreshold(w, LearningRate * l1);
            }
            var outw = new double[nFeat + 1];
            Array.Copy(w, outw, nFeat);
            outw[nFeat] = b;
            return outw;
        }

        // ---- linear SVM (one binary, y in {+1,-1}) ----
        private double[] TrainLinearSvm(double[][] X, double[] y, int nFeat)
        {
            var w = new double[nFeat]; double b = 0;
            int m = Math.Max(1, X.Length);
            PenaltyParts(m, out double lambda, out double l1);
            for (int iter = 0; iter < Iterations; iter++)
                for (int i = 0; i < X.Length; i++)
                {
                    double z = b; for (int j = 0; j < nFeat; j++) z += w[j] * X[i][j];
                    double margin = y[i] * z;
                    if (margin < 1)
                    {
                        for (int j = 0; j < nFeat; j++) w[j] += LearningRate * (y[i] * X[i][j] - lambda * w[j]);
                        b += LearningRate * y[i];
                    }
                    else for (int j = 0; j < nFeat; j++) w[j] -= LearningRate * lambda * w[j];
                    SoftThreshold(w, LearningRate * l1);
                }
            var outw = new double[nFeat + 1]; Array.Copy(w, outw, nFeat); outw[nFeat] = b; return outw;
        }

        // ---- classification decision tree + random forest ----
        private class ClsNode { public bool IsLeaf; public int ClassIdx; public int Feature; public double Threshold; public ClsNode Left, Right; }

        private ClsNode[] TrainForest(double[][] X, int[] y, int nClasses, int nFeat)
        {
            int md = MaxDepth <= 0 ? int.MaxValue : MaxDepth;
            var forest = new ClsNode[Math.Max(1, Trees)];
            System.Threading.Tasks.Parallel.For(0, forest.Length, t =>
            {
                var rng = new Random(Seed + t * 9973);
                int n = X.Length;
                var bx = new double[n][]; var by = new int[n];
                for (int i = 0; i < n; i++) { int id = rng.Next(n); bx[i] = X[id]; by[i] = y[id]; }
                forest[t] = BuildClsTree(bx, by, nClasses, nFeat, 0, md, rng);
            });
            return forest;
        }
        private ClsNode BuildClsTree(double[][] X, int[] y, int nClasses, int nFeat, int depth, int maxDepth, Random rng)
        {
            int Majority()
            { var c = new int[nClasses]; foreach (var v in y) c[v]++; int b = 0; for (int i = 1; i < nClasses; i++) if (c[i] > c[b]) b = i; return b; }
            if (depth >= maxDepth || y.Length <= MinLeaf || y.Distinct().Count() == 1)
                return new ClsNode { IsLeaf = true, ClassIdx = y.Length > 0 ? Majority() : 0 };
            int k = Math.Max(1, (int)Math.Sqrt(nFeat));
            var feats = Enumerable.Range(0, nFeat).OrderBy(_ => rng.Next()).Take(k);
            int bestF = -1; double bestT = 0, bestGini = double.MaxValue; bool found = false;
            foreach (int f in feats)
            {
                var vals = X.Select(r => r[f]).OrderBy(v => v).ToArray();
                int step = Math.Max(1, vals.Length / 20);
                for (int i = 0; i < vals.Length - 1; i += step)
                {
                    double thr = 0.5 * (vals[i] + vals[i + 1]);
                    var lc = new int[nClasses]; var rc = new int[nClasses]; int ln = 0, rn = 0;
                    for (int r = 0; r < X.Length; r++) { if (X[r][f] < thr) { lc[y[r]]++; ln++; } else { rc[y[r]]++; rn++; } }
                    if (ln < MinLeaf || rn < MinLeaf) continue;
                    double gini = (ln * Gini(lc, ln) + rn * Gini(rc, rn)) / (ln + rn);
                    if (gini < bestGini) { bestGini = gini; bestF = f; bestT = thr; found = true; }
                }
            }
            if (!found) return new ClsNode { IsLeaf = true, ClassIdx = Majority() };
            var lx = new List<double[]>(); var ly = new List<int>(); var rx = new List<double[]>(); var ry = new List<int>();
            for (int r = 0; r < X.Length; r++) { if (X[r][bestF] < bestT) { lx.Add(X[r]); ly.Add(y[r]); } else { rx.Add(X[r]); ry.Add(y[r]); } }
            return new ClsNode
            {
                IsLeaf = false, Feature = bestF, Threshold = bestT,
                Left = BuildClsTree(lx.ToArray(), ly.ToArray(), nClasses, nFeat, depth + 1, maxDepth, rng),
                Right = BuildClsTree(rx.ToArray(), ry.ToArray(), nClasses, nFeat, depth + 1, maxDepth, rng)
            };
        }
        private static double Gini(int[] counts, int n) { if (n == 0) return 0; double g = 1; foreach (var c in counts) { double p = (double)c / n; g -= p * p; } return g; }
        private static int PredictTree(ClsNode n, double[] x) { while (!n.IsLeaf) n = x[n.Feature] < n.Threshold ? n.Left : n.Right; return n.ClassIdx; }
        private static ClsTreeDTO ToDTO(ClsNode n) => n == null ? null : new ClsTreeDTO { IsLeaf = n.IsLeaf, ClassIdx = n.ClassIdx, Feature = n.Feature, Threshold = n.Threshold, Left = ToDTO(n.Left), Right = ToDTO(n.Right) };

        // ---- ML.NET multiclass: train, return the saved model as base64 (rebuilt for predict in ClassifierRebuild) ----
        private string TrainMlNetBytes(double[][] Xtr, int[] ytr, int nFeat, int nClasses, bool lightgbm)
        {
            var ml = new MLContext(seed: Seed);
            var rows = new List<McInput>(Xtr.Length);
            for (int i = 0; i < Xtr.Length; i++)
                rows.Add(new McInput { Features = Xtr[i].Select(v => (float)v).ToArray(), Label = ytr[i] });
            var sd = SchemaDefinition.Create(typeof(McInput));
            sd["Features"].ColumnType = new VectorDataViewType(NumberDataViewType.Single, nFeat);
            var dv = ml.Data.LoadFromEnumerable(rows, sd);

            IEstimator<ITransformer> trainer = lightgbm
                ? ml.MulticlassClassification.Trainers.LightGbm(new Microsoft.ML.Trainers.LightGbm.LightGbmMulticlassTrainer.Options
                {
                    LabelColumnName = "LabelKey",
                    FeatureColumnName = "Features",
                    Booster = new Microsoft.ML.Trainers.LightGbm.GradientBooster.Options
                    {
                        L2Regularization = Math.Max(0, LgbmL2),
                        L1Regularization = Math.Max(0, LgbmL1)
                    }
                })
                : ml.MulticlassClassification.Trainers.OneVersusAll(
                    ml.BinaryClassification.Trainers.FastTree(
                        labelColumnName: "LabelKey",
                        numberOfLeaves: Math.Max(2, MaxDepth * 2), numberOfTrees: Trees,
                        minimumExampleCountPerLeaf: MinLeaf, learningRate: LearningRate),
                    labelColumnName: "LabelKey");

            var pipe = ml.Transforms.Conversion.MapValueToKey("LabelKey", "Label")
                .Append(trainer)
                .Append(ml.Transforms.Conversion.MapKeyToValue("PredLabel", "PredictedLabel"));
            var model = pipe.Fit(dv);
            using var ms = new System.IO.MemoryStream();
            ml.Model.Save(model, dv.Schema, ms);
            return Convert.ToBase64String(ms.ToArray());
        }

        // ---- XGBoost multiclass: train via high-level XGBClassifier, return model file bytes as base64 ----
        private string TrainXgbBytes(double[][] Xtr, int[] ytr, int nFeat, int nClasses)
        {
            var X = Xtr.Select(r => r.Select(v => (float)v).ToArray()).ToArray();
            var y = ytr.Select(v => (float)v).ToArray();
            var clf = new XGBoostSharp.XGBClassifier(maxDepth: MaxDepth, learningRate: (float)LearningRate,
                nEstimators: Trees, objective: "multi:softmax", numClass: Math.Max(2, nClasses),
                regLambda: (float)Math.Max(0, XgbLambda), regAlpha: (float)Math.Max(0, XgbAlpha));
            clf.Fit(X, y);
            var tmp = System.IO.Path.GetTempFileName();
            try { clf.SaveModelToFile(tmp); return Convert.ToBase64String(System.IO.File.ReadAllBytes(tmp)); }
            finally { try { System.IO.File.Delete(tmp); } catch { } clf.Dispose(); }
        }

        // ---- softmax neural net (pure C#): trains and stores weights into the state ----
        private void TrainAnnSoftmax(double[][] X, int[] y, int nFeat, int nClasses, ClassifierState st)
        {
            var rnd = new Random(Seed);
            int layers = Math.Max(1, AnnLayers) + 1;   // hidden layers + output
            int hid = Math.Max(2, AnnHidden);
            var W = new double[layers][][]; var b = new double[layers][];
            for (int l = 0; l < layers; l++)
            {
                int inS = l == 0 ? nFeat : hid;
                int outS = l == layers - 1 ? nClasses : hid;
                W[l] = new double[inS][]; for (int i = 0; i < inS; i++) W[l][i] = new double[outS];
                b[l] = new double[outS];
                double sd = Math.Sqrt(2.0 / (inS + outS));
                for (int i = 0; i < inS; i++) for (int j = 0; j < outS; j++)
                { double u1 = 1 - rnd.NextDouble(), u2 = 1 - rnd.NextDouble(); W[l][i][j] = sd * Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2); }
            }
            double Relu(double z) => z > 0 ? z : 0;
            double[] Forward(double[] x, out double[][] acts, out double[][] zs)
            {
                acts = new double[layers + 1][]; zs = new double[layers][];
                acts[0] = x;
                for (int l = 0; l < layers; l++)
                {
                    int inS = W[l].Length, outS = W[l][0].Length;
                    var z = new double[outS];
                    for (int j = 0; j < outS; j++) { double s = b[l][j]; for (int k = 0; k < inS; k++) s += acts[l][k] * W[l][k][j]; z[j] = s; }
                    zs[l] = z;
                    var a = new double[outS];
                    if (l == layers - 1) { double mx = z.Max(), sum = 0; for (int j = 0; j < outS; j++) { a[j] = Math.Exp(z[j] - mx); sum += a[j]; } for (int j = 0; j < outS; j++) a[j] /= sum; }
                    else for (int j = 0; j < outS; j++) a[j] = Relu(z[j]);
                    acts[l + 1] = a;
                }
                return acts[layers];
            }
            int n = X.Length;
            double decay = Math.Max(0, AnnAlpha) / Math.Max(1, n);   // L2 on weights (not biases), scikit-learn MLP style
            for (int ep = 0; ep < Iterations; ep++)
                for (int i = 0; i < n; i++)
                {
                    var outp = Forward(X[i], out var acts, out var zs);
                    var dZ = new double[nClasses];
                    for (int j = 0; j < nClasses; j++) dZ[j] = outp[j] - (y[i] == j ? 1.0 : 0.0);
                    for (int l = layers - 1; l >= 0; l--)
                    {
                        int inS = W[l].Length, outS = W[l][0].Length;
                        var aprev = acts[l];
                        var dPrev = new double[inS];
                        for (int k = 0; k < inS; k++)
                            for (int j = 0; j < outS; j++) dPrev[k] += dZ[j] * W[l][k][j];
                        for (int k = 0; k < inS; k++)
                            for (int j = 0; j < outS; j++) W[l][k][j] -= LearningRate * (dZ[j] * aprev[k] + decay * W[l][k][j]);
                        for (int j = 0; j < outS; j++) b[l][j] -= LearningRate * dZ[j];
                        if (l > 0) { var nd = new double[inS]; for (int k = 0; k < inS; k++) nd[k] = dPrev[k] * (zs[l - 1][k] > 0 ? 1 : 0); dZ = nd; }
                    }
                }
            st.AnnW = W; st.AnnB = b; st.AnnTotal = layers;
        }

        // features as prepared (scaling happens per fit in BuildResult, on training rows) + class index per row
        private void Build(MLDataset dataset, int targetCol, out double[][] X, out int[] yIdx, out double[] classes)
        {
            int rows = dataset.RowCount;
            int nFeat = dataset.ColCount - 1;
            var raw = new double[rows][];
            var yVals = new double[rows];
            for (int i = 0; i < rows; i++)
            {
                raw[i] = new double[nFeat];
                int f = 0;
                for (int j = 0; j < dataset.ColCount; j++)
                {
                    if (j == targetCol) { yVals[i] = dataset.Rows[i][j]; continue; }
                    raw[i][f++] = dataset.Rows[i][j];
                }
            }
            X = raw;
            classes = yVals.Distinct().OrderBy(v => v).ToArray();
            var map = new Dictionary<double, int>();
            for (int c = 0; c < classes.Length; c++) map[classes[c]] = c;
            yIdx = yVals.Select(v => map[v]).ToArray();
        }

        private int[] Shuffle(int total)
        {
            var idx = Enumerable.Range(0, total).ToArray();
            var rand = new Random(Seed);
            for (int i = total - 1; i > 0; i--)
            {
                int j = rand.Next(0, i + 1);
                (idx[i], idx[j]) = (idx[j], idx[i]);
            }
            return idx;
        }

        private static double Std(double[] v)
        {
            if (v.Length < 2) return 0;
            double m = v.Average();
            return Math.Sqrt(v.Select(x => (x - m) * (x - m)).Sum() / (v.Length - 1));
        }
    }
}
