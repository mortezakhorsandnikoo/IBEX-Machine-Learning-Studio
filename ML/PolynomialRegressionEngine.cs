using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace ArchiAI.ML
{
    // Result of a single fit (holdout, or the final all-data model under CV).
    public class PolynomialRegressionResult
    {
        public int Degree { get; set; }
        public double[] Weights { get; set; }      // raw coefficients (original units)
        public double Bias { get; set; }
        public string[] FeatureNames { get; set; } // expanded, e.g. "Area", "Area²", "Area·Rooms"
        public string TargetName { get; set; }
        public List<double> CostHistory { get; set; } = new List<double>();
        public double[] TrainPredictions { get; set; }
        public double[] TestPredictions { get; set; }
        public double[] TrainActual { get; set; }
        public double[] TestActual { get; set; }
        public double MSE { get; set; }
        public double RMSE { get; set; }
        public double MAE { get; set; }
        public double R2 { get; set; }             // on test split
        public double TrainR2 { get; set; }
        public double TrainMSE { get; set; }
        public double TrainRMSE { get; set; }
        public double TrainMAE { get; set; }
        // Validation split (empty arrays and NaN metrics when no validation share was set).
        public double[] ValActual { get; set; } = Array.Empty<double>();
        public double[] ValPredictions { get; set; } = Array.Empty<double>();
        public double ValR2 { get; set; } = double.NaN;
        public double ValMSE { get; set; } = double.NaN;
        public double ValRMSE { get; set; } = double.NaN;
        public double ValMAE { get; set; } = double.NaN;
        public bool HasTest => TestActual != null && TestActual.Length > 0;
        public string Equation { get; set; }
        // Anomaly removal / PCA of this fit, fitted on its training rows (PCA goes into the prediction recipe).
        public FittedTrainPrep Prep { get; set; }
        public string PrepSummary { get; set; }
        // Base features the terms are built from: the original columns, or PC1..PCk with PCA.
        public string[] BaseFeatureNames { get; set; }

        // Predict for one raw feature vector (base features in column order, target excluded).
        // Expands to every monomial up to Degree (powers and products) exactly as training did.
        public double Predict(double[] baseFeatures)
        {
            var expanded = PolynomialFeatures.Expand(baseFeatures, PolynomialFeatures.Terms(baseFeatures.Length, Degree));
            double y = Bias;
            for (int i = 0; i < Weights.Length && i < expanded.Length; i++)
                y += Weights[i] * expanded[i];
            return y;
        }
    }

    // Polynomial feature expansion like scikit-learn's PolynomialFeatures(include_bias=False):
    // every monomial of total degree 1..Degree, i.e. powers (a², a³) AND products (a·b, a²·b).
    // Terms are ordered the same way scikit-learn orders them: by degree, then lexicographically.
    public static class PolynomialFeatures
    {
        public const int MaxTerms = 2000;

        // Each term lists the base-feature indices that are multiplied, e.g. {0,0,1} = x0²·x1.
        public static List<int[]> Terms(int nFeatures, int degree)
        {
            var terms = new List<int[]>();
            if (nFeatures <= 0 || degree < 1) return terms;
            var current = new int[degree];
            for (int d = 1; d <= degree; d++)
                Combine(nFeatures, d, 0, 0, current, terms);
            return terms;
        }

        private static void Combine(int n, int d, int pos, int start, int[] current, List<int[]> terms)
        {
            if (pos == d) { terms.Add(current.Take(d).ToArray()); return; }
            for (int i = start; i < n; i++)
            {
                current[pos] = i;
                Combine(n, d, pos + 1, i, current, terms);
            }
        }

        // Number of terms = C(n + d, d) − 1, computed without building them.
        public static long Count(int nFeatures, int degree)
        {
            double c = 1;
            for (int k = 1; k <= degree; k++) c = c * (nFeatures + k) / k;
            return (long)Math.Round(c) - 1;
        }

        public static double[] Expand(double[] x, List<int[]> terms)
        {
            var e = new double[terms.Count];
            for (int t = 0; t < terms.Count; t++)
            {
                double v = 1.0;
                foreach (int f in terms[t]) v *= x[f];
                e[t] = v;
            }
            return e;
        }

        // Readable name with real superscript exponents and a middle dot for products: "Area²·Rooms".
        public static string Name(int[] term, IReadOnlyList<string> baseNames)
        {
            var parts = new List<string>();
            int i = 0;
            while (i < term.Length)
            {
                int j = i;
                while (j < term.Length && term[j] == term[i]) j++;
                int power = j - i;
                parts.Add(baseNames[term[i]] + (power > 1 ? Superscript(power) : ""));
                i = j;
            }
            return string.Join("·", parts);
        }

        public static string Superscript(int n)
        {
            const string digits = "⁰¹²³⁴⁵⁶⁷⁸⁹";
            return new string(n.ToString(System.Globalization.CultureInfo.InvariantCulture).Select(ch => digits[ch - '0']).ToArray());
        }
    }

    // Training failed for numeric reasons. The page turns this into advice that depends on whether the
    // data was already normalized, so the message itself stays neutral.
    public class PolynomialTrainingException : InvalidOperationException
    {
        public bool Diverged { get; }                   // cost blew up during gradient descent
        public double MaxStableLearningRate { get; }    // 2 / largest curvature of the cost (NaN if unknown)
        public PolynomialTrainingException(string message, bool diverged, double maxStableLearningRate = double.NaN)
            : base(message) { Diverged = diverged; MaxStableLearningRate = maxStableLearningRate; }
    }

    // Aggregated K-Fold cross-validation result.
    public class PolynomialCVResult
    {
        public CrossValidationReport Report { get; set; }
        public int K { get; set; }
        public double[] FoldR2 { get; set; }
        public double[] FoldRMSE { get; set; }
        public double[] FoldMAE { get; set; }
        public double MeanR2 { get; set; }
        public double StdR2 { get; set; }
        public double MeanRMSE { get; set; }
        public double StdRMSE { get; set; }
        public double MeanMAE { get; set; }
        public double StdMAE { get; set; }
        // Model trained on ALL rows — used for the equation, weights and charts.
        public PolynomialRegressionResult FinalModel { get; set; }
    }

    public static partial class PolynomialRegressionEngine
    {
        // -------- Public: holdout train/test (unchanged signature) --------
        public static PolynomialRegressionResult Train(
            MLDataset ds, int targetCol, int degree,
            double learningRate, int iterations, SplitRatios ratios, int seed = 42, ScalingMethod scaling = ScalingMethod.None,
            RegularizationType regularization = RegularizationType.None, double lambda = 0, TrainPrepOptions prep = null)
        {
            BuildBase(ds, targetCol, degree, out var B, out var y, out var baseNames, out var targetName);
            var sp = DataSplitter.Split(y.Length, ratios, seed);
            return FitPrepared(B, y, baseNames, targetName, degree, sp.Train, sp.Test, sp.Validation, learningRate, iterations, scaling, regularization, lambda, prep);
        }

        // -------- Public: K-Fold cross-validation --------
        // The test share is held out first. K folds split the remaining rows into train / validation;
        // the final model is fitted on all non-test rows and scored once on the test rows.
        // Without a test share the final model is fitted on all rows (no test score).
        public static PolynomialCVResult CrossValidate(
            MLDataset ds, int targetCol, int degree,
            double learningRate, int iterations, int kFolds, SplitRatios ratios, int seed = 42, ScalingMethod scaling = ScalingMethod.None,
            RegularizationType regularization = RegularizationType.None, double lambda = 0, TrainPrepOptions prep = null)
        {
            BuildBase(ds, targetCol, degree, out var B, out var y, out var baseNames, out var targetName);
            var sp = DataSplitter.Split(y.Length, ratios, seed);
            int[] pool = sp.Pool;
            var folds = DataSplitter.Folds(pool, kFolds);
            int k = folds.Count;

            var report = new CrossValidationReport();
            var r2 = new double[k];
            var rmse = new double[k];
            var mae = new double[k];
            for (int f = 0; f < k; f++)
            {
                var res = FitPrepared(B, y, baseNames, targetName, degree, folds[f].Train, folds[f].Validation, Array.Empty<int>(), learningRate, iterations, scaling, regularization, lambda, prep);
                report.AddRegression(res.TrainActual, res.TrainPredictions, res.TestActual, res.TestPredictions);
                r2[f] = res.R2;
                rmse[f] = res.RMSE;
                mae[f] = res.MAE;
            }
            report.Complete();

            // Final model on every non-test row; its "test" is the held-out test set (empty if none).
            var final = FitPrepared(B, y, baseNames, targetName, degree, pool, sp.Test, Array.Empty<int>(), learningRate, iterations, scaling, regularization, lambda, prep);
            if (sp.Test.Length > 0) report.AddFinalTest(pool.Length, sp.Test.Length, final.TrainR2, final.R2);

            return new PolynomialCVResult
            {
                Report = report,
                K = k,
                FoldR2 = r2,
                FoldRMSE = rmse,
                FoldMAE = mae,
                MeanR2 = r2.Average(),
                StdR2 = Std(r2),
                MeanRMSE = rmse.Average(),
                StdRMSE = Std(rmse),
                MeanMAE = mae.Average(),
                StdMAE = Std(mae),
                FinalModel = final
            };
        }

        // -------- Shared feature builder --------
        // Base features (target excluded) and target for every row; the terms are built per fit (after PCA).
        private static void BuildBase(
            MLDataset ds, int targetCol, int degree,
            out double[][] B, out double[] y, out string[] baseNames, out string targetName)
        {
            if (ds == null || ds.RowCount < 2)
                throw new ArgumentException("Polynomial regression needs at least two numeric rows. Load and preprocess data first.");
            if (targetCol < 0 || targetCol >= ds.ColCount)
                throw new ArgumentException("Invalid target column index.");

            int cols = ds.ColCount;
            int[] featureCols = Enumerable.Range(0, cols).Where(c => c != targetCol).ToArray();
            if (featureCols.Length == 0)
                throw new ArgumentException("Need at least one feature column besides the target.");
            CheckTermCount(featureCols.Length, Math.Max(1, degree));

            int rows = ds.RowCount;
            B = new double[rows][];
            y = new double[rows];
            for (int i = 0; i < rows; i++)
            {
                var rowData = ds.Rows[i];
                if (rowData.Any(v => !double.IsFinite(v)))
                    throw new ArgumentException("Data contains missing or non-finite values. Clean the dataset before training.");
                B[i] = featureCols.Select(c => rowData[c]).ToArray();
                y[i] = rowData[targetCol];
            }
            baseNames = featureCols.Select(c => ds.Headers[c]).ToArray();
            targetName = ds.Headers[targetCol];
        }

        private static void CheckTermCount(int features, int degree)
        {
            long termCount = PolynomialFeatures.Count(features, degree);
            if (termCount > PolynomialFeatures.MaxTerms)
                throw new ArgumentException($"Degree {degree} with {features} features creates {termCount:N0} polynomial terms " +
                    $"(powers and products). The limit is {PolynomialFeatures.MaxTerms:N0}. Lower the degree or remove some feature columns.");
        }

        // Every power and product up to the degree, for every row.
        private static void ExpandAll(double[][] B, string[] baseNames, int degree, out double[][] X, out string[] names)
        {
            if (degree < 1) degree = 1;
            CheckTermCount(baseNames.Length, degree);
            var terms = PolynomialFeatures.Terms(baseNames.Length, degree);
            names = terms.Select(t => PolynomialFeatures.Name(t, baseNames)).ToArray();
            X = new double[B.Length][];
            for (int i = 0; i < B.Length; i++)
            {
                var expanded = PolynomialFeatures.Expand(B[i], terms);
                if (expanded.Any(v => !double.IsFinite(v)))
                    throw new PolynomialTrainingException("The polynomial terms are too large to compute (overflow).", false);
                X[i] = expanded;
            }
        }

        // One fit: anomaly removal / PCA fitted on trainIdx only (when chosen), then the terms, then Fit.
        private static PolynomialRegressionResult FitPrepared(
            double[][] B, double[] y, string[] baseNames, string targetName, int degree,
            int[] trainIdx, int[] testIdx, int[] valIdx, double learningRate, int iterations, ScalingMethod scaling,
            RegularizationType regularization, double lambda, TrainPrepOptions prep)
        {
            var fp = FittedTrainPrep.Fit(B, y, trainIdx, baseNames, prep);
            ExpandAll(fp.ApplyAll(B), fp.FeatureNames, degree, out var X, out var names);
            var res = Fit(X, y, names, targetName, degree, fp.Train, testIdx, valIdx, learningRate, iterations, scaling, regularization, lambda);
            res.Prep = fp;
            res.PrepSummary = fp.Summary(trainIdx.Length);
            res.BaseFeatureNames = fp.FeatureNames;
            return res;
        }

        // -------- Shared fit core (scale with train-row stats, GD, evaluate on test) --------
        private static PolynomialRegressionResult Fit(
            double[][] X, double[] y, string[] names, string targetName, int degree,
            int[] trainIdx, int[] testIdx, int[] valIdx, double learningRate, int iterations, ScalingMethod scaling,
            RegularizationType regularization = RegularizationType.None, double lambda = 0)
        {
            if (!double.IsFinite(lambda) || lambda < 0) lambda = 0;
            if (!double.IsFinite(learningRate) || learningRate <= 0)
                throw new ArgumentException("Learning rate must be a finite number greater than zero.");
            if (iterations < 1) iterations = 1000;
            int nf = names.Length;

            // Optional scaling of the expanded terms with TRAIN-row statistics only (when the user asks for it);
            // validation / test rows reuse them unchanged. None: gradient descent runs on the raw terms.
            for (int f = 0; scaling != ScalingMethod.None && f < nf; f++)
                foreach (int i in trainIdx)
                    if (!double.IsFinite(X[i][f]))
                        throw new PolynomialTrainingException("The polynomial terms are too large to compute (overflow).", false);
            FeatureScaling.Fit(nf, trainIdx, (i, f) => X[i][f], scaling, out double[] mean, out double[] std);
            if (mean.Any(v => !double.IsFinite(v)) || std.Any(v => !double.IsFinite(v)))
                throw new PolynomialTrainingException("The polynomial terms are too large to compute (overflow).", false);

            double Sx(int i, int f) => (X[i][f] - mean[f]) / std[f];

            double[] w = new double[nf];
            double b = 0;
            var cost = new List<double>(iterations);
            int m = trainIdx.Length;

            for (int it = 0; it < iterations; it++)
            {
                double[] gW = new double[nf];
                double gB = 0, sumSq = 0;
                foreach (int i in trainIdx)
                {
                    double pred = b;
                    for (int f = 0; f < nf; f++) pred += w[f] * Sx(i, f);
                    double err = pred - y[i];
                    sumSq += err * err; gB += err;
                    for (int f = 0; f < nf; f++) gW[f] += err * Sx(i, f);
                }
                b -= learningRate * (gB / m);
                // Same penalty as Linear regression: L2 adds λ·Σw² (gradient 2λw), L1 adds λ·Σ|w| (gradient λ·sign(w)).
                // The bias is not penalized. With feature scaling on, the penalty applies to the scaled weights.
                for (int f = 0; f < nf; f++)
                {
                    double pen = regularization == RegularizationType.L2 ? 2.0 * lambda * w[f]
                               : regularization == RegularizationType.L1 ? lambda * Math.Sign(w[f]) : 0;
                    w[f] -= learningRate * (gW[f] / m + pen);
                }
                if (!double.IsFinite(sumSq) || !double.IsFinite(b) || w.Any(v => !double.IsFinite(v)))
                    throw new PolynomialTrainingException(
                        $"Training diverged at iteration {it + 1}: learning rate {learningRate:G4} is too large for these {nf} polynomial terms.",
                        true, MaxStableStep(trainIdx, nf, Sx));
                cost.Add(sumSq / (2.0 * m));
            }

            double Predict(int i)
            {
                double p = b;
                for (int f = 0; f < nf; f++) p += w[f] * Sx(i, f);
                return p;
            }

            double[] trainPred = trainIdx.Select(Predict).ToArray();
            double[] testPred = testIdx.Select(Predict).ToArray();
            if (trainPred.Concat(testPred).Any(v => !double.IsFinite(v)))
                throw new PolynomialTrainingException("Predictions overflowed.", true, MaxStableStep(trainIdx, nf, Sx));
            double[] trainAct = trainIdx.Select(i => y[i]).ToArray();
            double[] testAct = testIdx.Select(i => y[i]).ToArray();
            double[] valPred = valIdx.Select(Predict).ToArray();
            double[] valAct = valIdx.Select(i => y[i]).ToArray();
            var valScore = RegressionScore.Of(valAct, valPred);
            bool hasTest = testIdx.Length > 0;

            double mse = 0, mae = 0;
            for (int i = 0; i < testPred.Length; i++)
            {
                double e = testPred[i] - testAct[i];
                mse += e * e; mae += Math.Abs(e);
            }
            int nTest = Math.Max(1, testPred.Length);
            mse /= nTest; mae /= nTest;
            double trainMse = 0, trainMae = 0;
            for (int i = 0; i < trainPred.Length; i++)
            {
                double e = trainPred[i] - trainAct[i];
                trainMse += e * e; trainMae += Math.Abs(e);
            }
            int nTrain = Math.Max(1, trainPred.Length);
            trainMse /= nTrain; trainMae /= nTrain;

            // Fold standardization into raw coefficients (original units).
            double[] rawW = new double[nf];
            double rawB = b;
            for (int f = 0; f < nf; f++) { rawW[f] = w[f] / std[f]; rawB -= w[f] * mean[f] / std[f]; }

            return new PolynomialRegressionResult
            {
                Degree = degree,
                Weights = rawW,
                Bias = rawB,
                FeatureNames = names,
                TargetName = targetName,
                CostHistory = cost,
                TrainPredictions = trainPred,
                TestPredictions = testPred,
                TrainActual = trainAct,
                TestActual = testAct,
                MSE = hasTest ? mse : double.NaN,
                RMSE = hasTest ? Math.Sqrt(mse) : double.NaN,
                MAE = hasTest ? mae : double.NaN,
                R2 = hasTest ? R2(testAct, testPred) : double.NaN,
                ValActual = valAct,
                ValPredictions = valPred,
                ValR2 = valScore.R2,
                ValRMSE = valScore.RMSE,
                ValMSE = double.IsNaN(valScore.RMSE) ? double.NaN : valScore.RMSE * valScore.RMSE,
                ValMAE = valScore.MAE,
                TrainR2 = R2(trainAct, trainPred),
                TrainMSE = trainMse,
                TrainRMSE = Math.Sqrt(trainMse),
                TrainMAE = trainMae,
                Equation = BuildEquation(targetName, rawB, rawW, names)
            };
        }

        // Gradient descent on the mean-squared cost is stable only while learning rate < 2 / λmax, where λmax
        // is the largest eigenvalue of (1/m)·AᵀA (A = [1, terms]). Power iteration estimates λmax.
        private static double MaxStableStep(int[] trainIdx, int nf, Func<int, int, double> sx)
        {
            int m = trainIdx.Length;
            if (m == 0) return double.NaN;
            var v = Enumerable.Repeat(1.0 / Math.Sqrt(nf + 1), nf + 1).ToArray();
            double lambda = 0;
            for (int iter = 0; iter < 60; iter++)
            {
                var next = new double[nf + 1];
                foreach (int i in trainIdx)
                {
                    double dot = v[0];
                    for (int f = 0; f < nf; f++) dot += v[f + 1] * sx(i, f);
                    next[0] += dot;
                    for (int f = 0; f < nf; f++) next[f + 1] += dot * sx(i, f);
                }
                double norm = Math.Sqrt(next.Sum(t => t * t)) / m;
                if (!(norm > 0) || !double.IsFinite(norm)) return double.NaN;
                for (int k = 0; k <= nf; k++) next[k] /= norm * m;
                bool done = Math.Abs(norm - lambda) < 1e-6 * norm;
                lambda = norm; v = next;
                if (done) break;
            }
            return 2.0 / lambda;
        }

        // -------- helpers --------
        private static int[] Shuffle(int n, int seed)
        {
            int[] idx = Enumerable.Range(0, n).ToArray();
            var rnd = new Random(seed);
            for (int i = n - 1; i > 0; i--)
            {
                int j = rnd.Next(i + 1);
                (idx[i], idx[j]) = (idx[j], idx[i]);
            }
            return idx;
        }

        private static double Clamp01(double r) => (r <= 0 || r >= 1) ? 0.8 : r;

        private static double Std(double[] v)
        {
            if (v.Length < 2) return 0;
            double m = v.Average();
            return Math.Sqrt(v.Select(x => (x - m) * (x - m)).Sum() / (v.Length - 1));
        }

        private static double R2(double[] actual, double[] pred)
        {
            if (actual.Length == 0) return 0;
            double mean = actual.Average(), ssRes = 0, ssTot = 0;
            for (int i = 0; i < actual.Length; i++)
            {
                double e = actual[i] - pred[i]; ssRes += e * e;
                double d = actual[i] - mean; ssTot += d * d;
            }
            return ssTot < 1e-12 ? 0 : 1.0 - ssRes / ssTot;
        }

        private static string BuildEquation(string target, double bias, double[] w, string[] names)
        {
            var sb = new StringBuilder();
            sb.Append(target).Append(" = ").Append(bias.ToString("0.####"));
            for (int f = 0; f < w.Length; f++)
            {
                double c = w[f];
                sb.Append(c >= 0 ? " + " : " - ")
                  .Append(Math.Abs(c).ToString("0.####")).Append("·").Append(names[f]);
            }
            return sb.ToString();
        }
    }
}
