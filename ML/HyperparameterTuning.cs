using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Threading;

namespace ArchiAI.ML
{
    // One value of one hyperparameter in a tuning configuration.
    // Name is the setting's internal key (e.g. "K", "maxDepth"); Label is shown to the user.
    public sealed class TuneParam
    {
        public string Name { get; }
        public string Label { get; }
        public double Value { get; }
        public string Text { get; }
        public TuneParam(string name, string label, double value, string text = null)
        {
            Name = name; Label = label ?? name; Value = value;
            Text = text ?? value.ToString("0.#####", CultureInfo.InvariantCulture);
        }
    }

    // One combination of hyperparameter values from the search grid.
    public sealed class TuneConfig
    {
        public IReadOnlyList<TuneParam> Params { get; }
        public TuneConfig(IEnumerable<TuneParam> ps) { Params = ps.ToList(); }
        public double this[string name] => Params.First(p => p.Name == name).Value;
        public bool Has(string name) => Params.Any(p => p.Name == name);
        public string Label => string.Join(", ", Params.Select(p => $"{p.Label} = {p.Text}"));
    }

    // One axis of the grid: a hyperparameter and the values to try.
    public sealed class TuneAxis
    {
        public string Name, Label;
        public double[] Values;
        public Func<double, string> Format;
        public TuneAxis(string name, string label, double[] values, Func<double, string> format = null)
        { Name = name; Label = label; Values = values; Format = format; }
    }

    // Train and validation scores of one configuration on one split (or one fold).
    // A = first metric (R² for regression, accuracy % for classification),
    // B = second metric (RMSE for regression, macro-F1 for classification).
    public readonly struct TuneFoldScore
    {
        public readonly double TrainA, ValA, TrainB, ValB;
        public TuneFoldScore(double trainA, double valA, double trainB, double valB)
        { TrainA = trainA; ValA = valA; TrainB = trainB; ValB = valB; }
    }

    // The two metrics of a task and which of them decides.
    public sealed class TuneMetrics
    {
        public string A { get; init; }
        public string B { get; init; }
        public bool BHigherIsBetter { get; init; }
        public bool UseB { get; init; }   // false: highest A wins; true: best B wins
        public string CriterionText => UseB ? (BHigherIsBetter ? "highest validation " + B : "lowest validation " + B) : "highest validation " + A;
        public string SelectedName => UseB ? B : A;

        public static TuneMetrics Regression(bool byRmse) => new TuneMetrics { A = "R²", B = "RMSE", BHigherIsBetter = false, UseB = byRmse };
        public static TuneMetrics Classification(bool byF1) => new TuneMetrics { A = "Accuracy (%)", B = "Macro-F1", BHigherIsBetter = true, UseB = byF1 };
    }

    // One row of the comparison table. Under K-fold the scores are means over the folds (Std = standard deviation).
    public sealed class TuneScore
    {
        public int Index { get; set; }              // 1-based position in the grid (chart x value)
        public TuneConfig Config { get; set; }
        public double TrainA { get; set; } = double.NaN;
        public double ValA { get; set; } = double.NaN;
        public double ValAStd { get; set; } = double.NaN;
        public double TrainB { get; set; } = double.NaN;
        public double ValB { get; set; } = double.NaN;
        public double ValBStd { get; set; } = double.NaN;
        public TimeSpan Duration { get; set; }
        public string Error { get; set; }           // null = scored; otherwise why this configuration was skipped
        public bool Ok => Error == null && (double.IsFinite(ValA) || double.IsFinite(ValB));
    }

    public sealed class TuneResult
    {
        public string Algorithm { get; set; }
        public List<TuneScore> Scores { get; set; } = new List<TuneScore>();
        public int BestIndex { get; set; }          // 1-based index into Scores
        public TuneMetrics Metrics { get; set; }
        public bool UsedKFold { get; set; }
        public int K { get; set; }
        public int TrainRows { get; set; }          // rows each configuration was trained on (per fold under K-fold)
        public int ValidationRows { get; set; }     // rows each configuration was validated on (all non-test rows under K-fold)
        public int TestRows { get; set; }           // held out; never used during the search
        public TuneScore Best => Scores.FirstOrDefault(s => s.Index == BestIndex);
        public string[] ParamLabels => Scores.Count == 0 ? Array.Empty<string>() : Scores[0].Config.Params.Select(p => p.Label).ToArray();
    }

    // Grid search over a small set of hyperparameter values, scored on validation rows only.
    // The test rows are split off first with the same seed as the final fit (DataSplitter.Split) and
    // never reach the search, so the final model's test score stays an honest estimate.
    // Holdout: train on the train rows, score on the validation rows.
    // K-fold: the same folds as the normal K-fold run (DataSplitter.Folds over the non-test rows).
    public static class HyperparameterTuner
    {
        public const string NoValidationMessage =
            "Automatic tuning needs validation rows: set Validation to Holdout % or K-fold (the test set is never used to choose settings).";

        // Every combination of the axes; the first axis changes slowest.
        public static List<TuneConfig> Grid(params TuneAxis[] axes)
        {
            var list = new List<List<TuneParam>> { new List<TuneParam>() };
            foreach (var axis in axes)
            {
                var next = new List<List<TuneParam>>();
                foreach (var prefix in list)
                    foreach (double v in axis.Values)
                        next.Add(new List<TuneParam>(prefix) { new TuneParam(axis.Name, axis.Label, v, axis.Format?.Invoke(v)) });
                list = next;
            }
            return list.Where(l => l.Count > 0).Select(l => new TuneConfig(l)).ToList();
        }

        public static TuneResult Search(int rowCount, SplitRatios ratios, int seed, bool useKFold, int kFolds,
            IReadOnlyList<TuneConfig> grid, TuneMetrics metrics,
            Func<TuneConfig, int[], int[], TuneFoldScore> fitScore,
            IProgress<int> progress = null, CancellationToken cancel = default)
        {
            if (grid == null || grid.Count == 0) throw new ArgumentException("This algorithm has no hyperparameters to tune.");
            if (!useKFold && !ratios.HasValidation) throw new ArgumentException(NoValidationMessage);

            var sp = DataSplitter.Split(rowCount, ratios, seed);
            var folds = useKFold ? DataSplitter.Folds(sp.Pool, kFolds) : null;
            if (useKFold && (folds == null || folds.Count < 2)) throw new ArgumentException("K-fold tuning needs at least two folds of non-test rows.");
            if (!useKFold && (sp.Train.Length == 0 || sp.Validation.Length == 0)) throw new ArgumentException("Not enough rows for a train and a validation split.");

            var result = new TuneResult
            {
                Metrics = metrics,
                UsedKFold = useKFold,
                K = folds?.Count ?? 0,
                TrainRows = useKFold ? folds[0].Train.Length : sp.Train.Length,
                ValidationRows = useKFold ? sp.Pool.Length : sp.Validation.Length,
                TestRows = sp.Test.Length
            };

            for (int c = 0; c < grid.Count; c++)
            {
                cancel.ThrowIfCancellationRequested();
                progress?.Report(c * 100 / grid.Count);   // percent done
                var row = new TuneScore { Index = c + 1, Config = grid[c] };
                var clock = Stopwatch.StartNew();
                try
                {
                    if (useKFold)
                    {
                        var s = new List<TuneFoldScore>();
                        for (int f = 0; f < folds.Count; f++)
                        {
                            cancel.ThrowIfCancellationRequested();
                            progress?.Report((c * folds.Count + f) * 100 / (grid.Count * folds.Count));
                            s.Add(fitScore(grid[c], folds[f].Train, folds[f].Validation));
                        }
                        row.TrainA = Mean(s.Select(v => v.TrainA)); row.TrainB = Mean(s.Select(v => v.TrainB));
                        row.ValA = Mean(s.Select(v => v.ValA)); row.ValAStd = Std(s.Select(v => v.ValA));
                        row.ValB = Mean(s.Select(v => v.ValB)); row.ValBStd = Std(s.Select(v => v.ValB));
                    }
                    else
                    {
                        var s = fitScore(grid[c], sp.Train, sp.Validation);
                        row.TrainA = s.TrainA; row.ValA = s.ValA; row.TrainB = s.TrainB; row.ValB = s.ValB;
                    }
                    if (!double.IsFinite(Selected(row, metrics))) row.Error = "No finite validation score";
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex) { row.Error = "Failed: " + ex.Message; }
                clock.Stop();
                row.Duration = clock.Elapsed;
                result.Scores.Add(row);
            }
            progress?.Report(100);

            var ok = result.Scores.Where(s => s.Ok && double.IsFinite(Selected(s, metrics))).ToList();
            if (ok.Count == 0)
                throw new InvalidOperationException("No configuration could be scored: " + (result.Scores[0].Error ?? "no finite validation score") + ".");
            // Ties go to the earlier configuration in the grid.
            bool higher = !metrics.UseB || metrics.BHigherIsBetter;
            var best = higher
                ? ok.OrderByDescending(s => Selected(s, metrics)).ThenBy(s => s.Index).First()
                : ok.OrderBy(s => Selected(s, metrics)).ThenBy(s => s.Index).First();
            result.BestIndex = best.Index;
            return result;
        }

        public static double Selected(TuneScore s, TuneMetrics m) => m.UseB ? s.ValB : s.ValA;

        private static double Mean(IEnumerable<double> v)
        {
            var a = v.Where(double.IsFinite).ToArray();
            return a.Length == 0 ? double.NaN : a.Average();
        }

        private static double Std(IEnumerable<double> v)
        {
            var a = v.Where(double.IsFinite).ToArray();
            if (a.Length < 2) return double.NaN;
            double m = a.Average();
            return Math.Sqrt(a.Sum(x => (x - m) * (x - m)) / (a.Length - 1));
        }

        // Short value formatters for the grids.
        public static string Num(double v) => v.ToString("0.#####", CultureInfo.InvariantCulture);
        public static string Int(double v) => ((int)Math.Round(v)).ToString(CultureInfo.InvariantCulture);
    }

    // KNN tuning of k alone: k = From, From + Step, ... up to To.
    public sealed class KnnKRange
    {
        public int From { get; }
        public int To { get; }
        public int Step { get; }
        public KnnKRange(int from, int to, int step) { From = Math.Max(1, from); To = Math.Max(From, to); Step = Math.Max(1, step); }
    }

    // ---------------- grids per algorithm (kept small: every configuration is trained once per fold) ----------------
    public static class TuneGrids
    {
        private static readonly double[] Lambdas = { 0.0001, 0.001, 0.01, 0.1, 1 };

        // KNN tuning of k only: kMin, kMin + step, ... up to kMax (at most MaxKValues values);
        // k above maxNeighbors (training rows per fold) is dropped.
        public const int MaxKValues = 200;
        public static List<TuneConfig> KnnK(int kMin, int kMax, int step, int maxNeighbors)
        {
            kMin = Math.Max(1, kMin); step = Math.Max(1, step);
            kMax = Math.Min(Math.Max(kMin, kMax), Math.Max(1, maxNeighbors));
            var ks = new List<double>();
            for (int k = kMin; k <= kMax && ks.Count < MaxKValues; k += step) ks.Add(k);
            return HyperparameterTuner.Grid(new TuneAxis("K", "k", ks.ToArray(), HyperparameterTuner.Int));
        }

        // Classification. maxNeighbors = training rows per fold (K above that is dropped).
        public static List<TuneConfig> Classification(ClassifierType t, int maxNeighbors)
        {
            switch (t)
            {
                case ClassifierType.LogisticRegression:
                case ClassifierType.SVM:
                    return HyperparameterTuner.Grid(new TuneAxis("Lambda", "λ (penalty strength)", Lambdas, HyperparameterTuner.Num));
                case ClassifierType.KNN:
                {
                    var ks = new double[] { 1, 3, 5, 7, 9, 15, 21 }.Where(k => k <= Math.Max(1, maxNeighbors)).ToArray();
                    return HyperparameterTuner.Grid(
                        new TuneAxis("K", "K", ks, HyperparameterTuner.Int),
                        new TuneAxis("Weights", "Weights", new double[] { 0, 1 }, v => v == 1 ? "distance" : "uniform"),
                        new TuneAxis("Metric", "Metric", new double[] { 0, 1, 2 }, v => v == 1 ? "manhattan" : v == 2 ? "chebyshev" : "euclidean"));
                }
                case ClassifierType.RandomForest:
                    return HyperparameterTuner.Grid(
                        new TuneAxis("Trees", "Trees", new double[] { 25, 50, 100 }, HyperparameterTuner.Int),
                        new TuneAxis("MaxDepth", "Max depth", new double[] { 4, 8, 16 }, HyperparameterTuner.Int),
                        new TuneAxis("MinLeaf", "Min leaf", new double[] { 1, 5 }, HyperparameterTuner.Int));
                case ClassifierType.FastTree:
                case ClassifierType.LightGBM:
                    return HyperparameterTuner.Grid(
                        new TuneAxis("Trees", "Trees", new double[] { 50, 100 }, HyperparameterTuner.Int),
                        new TuneAxis("MaxDepth", "Max depth", new double[] { 4, 8 }, HyperparameterTuner.Int),
                        new TuneAxis("LearningRate", "Learning rate", new double[] { 0.05, 0.2 }, HyperparameterTuner.Num));
                case ClassifierType.XGBoost:
                    return HyperparameterTuner.Grid(
                        new TuneAxis("Trees", "Trees", new double[] { 50, 100 }, HyperparameterTuner.Int),
                        new TuneAxis("MaxDepth", "Max depth", new double[] { 3, 6 }, HyperparameterTuner.Int),
                        new TuneAxis("LearningRate", "Learning rate", new double[] { 0.05, 0.2 }, HyperparameterTuner.Num));
                case ClassifierType.ANN:
                    return HyperparameterTuner.Grid(
                        new TuneAxis("AnnHidden", "Neurons", new double[] { 16, 32, 64 }, HyperparameterTuner.Int),
                        new TuneAxis("AnnAlpha", "L2 alpha", new double[] { 0.0001, 0.001, 0.01 }, HyperparameterTuner.Num));
                default:   // Naive Bayes: nothing to tune
                    return new List<TuneConfig>();
            }
        }

        // Linear regression (L1 / L2): λ, including 0 (no penalty) as the baseline.
        public static List<TuneConfig> LinearLambda() =>
            HyperparameterTuner.Grid(new TuneAxis("lambda", "λ (penalty strength)", new double[] { 0, 0.0001, 0.001, 0.01, 0.1, 1 }, HyperparameterTuner.Num));

        // Advanced regression: keys are the HyperSpec names; the other settings keep the typed values.
        public static List<TuneConfig> Regression(RegModelType t)
        {
            TuneAxis A(string name, string label, double[] v, bool isInt = false) =>
                new TuneAxis(name, label, v, isInt ? HyperparameterTuner.Int : HyperparameterTuner.Num);
            switch (t)
            {
                case RegModelType.NormalEquation:
                    return HyperparameterTuner.Grid(A("ridge", "Ridge λ", new double[] { 0, 0.0001, 0.001, 0.01, 0.1, 1, 10 }));
                case RegModelType.LWR:
                    return HyperparameterTuner.Grid(A("tau", "tau (bandwidth)", new double[] { 0.25, 0.5, 1, 2, 4 }));
                case RegModelType.RandomForest:
                    return HyperparameterTuner.Grid(
                        A("trees", "Trees", new double[] { 25, 50, 100 }, true),
                        A("maxDepth", "Max Depth", new double[] { 4, 8, 16 }, true),
                        A("minLeaf", "Min Samples / Leaf", new double[] { 1, 5 }, true));
                case RegModelType.MLP:
                    return HyperparameterTuner.Grid(
                        A("hiddenSize", "Hidden size", new double[] { 16, 32, 64 }, true),
                        A("learningRate", "Learning rate", new double[] { 0.001, 0.01 }),
                        A("alpha", "L2 alpha", new double[] { 0.0001, 0.01 }));
                case RegModelType.RBF:
                    return HyperparameterTuner.Grid(
                        A("epsilon", "epsilon", new double[] { 0.25, 0.5, 1, 2, 4 }),
                        A("smoothing", "smoothing", new double[] { 0, 0.1 }));
                case RegModelType.FastTree:
                    return HyperparameterTuner.Grid(
                        A("numberOfLeaves", "Leaves", new double[] { 8, 16, 31 }, true),
                        A("learningRate", "Learning rate", new double[] { 0.05, 0.2 }));
                case RegModelType.LightGBM:
                    return HyperparameterTuner.Grid(
                        A("numberOfLeaves", "Leaves", new double[] { 8, 16, 31 }, true),
                        A("learningRate", "Learning rate", new double[] { 0.05, 0.2 }),
                        A("l2", "L2 (lambda_l2)", new double[] { 0.01, 1 }));
                case RegModelType.OGD:
                    return HyperparameterTuner.Grid(
                        A("learningRate", "Learning rate", new double[] { 0.001, 0.01, 0.1 }),
                        A("l2", "L2", new double[] { 0, 0.001, 0.01 }));
                case RegModelType.XGBoost:
                    return HyperparameterTuner.Grid(
                        A("maxDepth", "Max depth", new double[] { 3, 6, 9 }, true),
                        A("eta", "eta", new double[] { 0.05, 0.1, 0.3 }),
                        A("lambda", "reg_lambda (L2)", new double[] { 1, 10 }));
                default: return new List<TuneConfig>();
            }
        }

        // One line for the options panel: what will be tried.
        public static string Describe(IReadOnlyList<TuneConfig> grid)
        {
            if (grid == null || grid.Count == 0) return "Nothing to tune for this algorithm.";
            var names = grid[0].Params.Select(p => p.Label).ToList();
            var parts = names.Select(n => n + " ∈ {" + string.Join(", ", grid.Select(c => c.Params.First(p => p.Label == n).Text).Distinct()) + "}");
            return $"{grid.Count} combinations: " + string.Join("; ", parts) + ". Other settings keep the values typed above.";
        }
    }
}

namespace ArchiAI.ML
{
    // Grid search for the advanced regression models (IRegressionModel). A = R², B = RMSE.
    public static class RegressionTuning
    {
        public static TuneResult Tune(RegModelType type, MLDataset ds, int targetCol, IReadOnlyDictionary<string, double> typed,
            ScalingMethod scaling, SplitRatios ratios, int seed, bool useKFold, int kFolds, bool byRmse,
            IProgress<int> progress = null, System.Threading.CancellationToken cancel = default, TrainPrepOptions prep = null)
        {
            DatasetBuilder.Build(ds, targetCol, out float[][] X, out float[] y, out string[] names);
            int nf = names.Length;
            var result = HyperparameterTuner.Search(X.Length, ratios, seed, useKFold, kFolds, TuneGrids.Regression(type),
                TuneMetrics.Regression(byRmse),
                (cfg, tr, va) =>
                {
                    var hp = new Dictionary<string, double>(typed);
                    foreach (var p in cfg.Params) hp[p.Name] = p.Value;
                    using var m = RegModelFactory.CreatePrepared(type, prep, names);
                    m.SetHyperparameters(hp);
                    if (m is IStandardizable s) s.Scaling = scaling;   // fitted on the tr rows only (inside Train)
                    var trDs = DatasetBuilder.Subset(X, y, tr);
                    var vaDs = DatasetBuilder.Subset(X, y, va);
                    m.Train(trDs);
                    var a = RegressionMetrics.Compute(trDs.y, m.Predict(trDs.X), nf);
                    var b = RegressionMetrics.Compute(vaDs.y, m.Predict(vaDs.X), nf);
                    return new TuneFoldScore(a.R2, b.R2, a.RMSE, b.RMSE);
                }, progress, cancel);
            result.Algorithm = RegModelInfo.Display(type);
            return result;
        }
    }
}
