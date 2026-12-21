using System;
using System.Collections.Generic;
using System.Linq;

namespace ArchiAI.ML
{
    // What decides the best degree: highest mean validation R², or lowest mean validation RMSE.
    public enum DegreeCriterion { ValidationR2, ValidationRmse }

    // One row of the degree comparison: train and validation scores of one degree.
    // Under K-fold the scores are means over the folds (Std = standard deviation over folds).
    public class PolynomialDegreeScore
    {
        public int Degree { get; set; }
        public long Terms { get; set; }
        public double TrainR2 { get; set; } = double.NaN;
        public double TrainRMSE { get; set; } = double.NaN;
        public double ValR2 { get; set; } = double.NaN;
        public double ValR2Std { get; set; } = double.NaN;
        public double ValRMSE { get; set; } = double.NaN;
        public double ValRMSEStd { get; set; } = double.NaN;
        public double ValMAE { get; set; } = double.NaN;
        public TimeSpan Duration { get; set; }
        public string Error { get; set; }          // null = scored; otherwise why this degree was skipped
        public bool Ok => Error == null && double.IsFinite(ValRMSE);
    }

    public class PolynomialDegreeSearchResult
    {
        public List<PolynomialDegreeScore> Scores { get; set; } = new List<PolynomialDegreeScore>();
        public int BestDegree { get; set; }        // the degree used for the final model
        public int TopScoreDegree { get; set; }    // the degree with the best mean validation score
        public bool OneStandardError { get; set; } // true when the one-standard-error rule picked BestDegree
        public DegreeCriterion Criterion { get; set; }
        public bool UsedKFold { get; set; }
        public int K { get; set; }                 // folds used (0 for a validation split)
        public int TrainRows { get; set; }         // rows the degrees were trained on (per fold under K-fold)
        public int ValidationRows { get; set; }    // rows each degree was validated on (all pool rows under K-fold)
        public int TestRows { get; set; }          // held out; never used during the search
        public PolynomialDegreeScore Best => Scores.FirstOrDefault(s => s.Degree == BestDegree);
    }

    public static partial class PolynomialRegressionEngine
    {
        public const int MaxSearchDegree = 8;

        // Tries degrees 1..maxDegree on the non-test rows only and returns the best one.
        // useKFold: K folds over train + validation rows. Otherwise the validation share is used
        // (it must be > 0). The test rows are split off with the same seed as the final fit and are
        // never touched here, so the final test score stays an honest estimate.
        // A degree that fails (diverges, too many terms) is reported with its reason and skipped.
        // oneStandardError (K-fold only): prefer the simplest degree within one standard error of the top score.
        public static PolynomialDegreeSearchResult SelectDegree(
            MLDataset ds, int targetCol, int maxDegree, double learningRate, int iterations,
            SplitRatios ratios, int seed, ScalingMethod scaling, bool useKFold, int kFolds,
            DegreeCriterion criterion, IProgress<int> progress = null, bool oneStandardError = false,
            RegularizationType regularization = RegularizationType.None, double lambda = 0, TrainPrepOptions prep = null)
        {
            if (ds == null || ds.RowCount < 2)
                throw new ArgumentException("Polynomial regression needs at least two numeric rows. Load and preprocess data first.");
            maxDegree = Math.Max(1, Math.Min(MaxSearchDegree, maxDegree));
            if (!useKFold && !ratios.HasValidation)
                throw new ArgumentException("Automatic degree selection needs validation rows: choose Holdout % or K-fold as the validation method.");

            var sp = DataSplitter.Split(ds.RowCount, ratios, seed);
            var folds = useKFold ? DataSplitter.Folds(sp.Pool, kFolds) : null;
            var result = new PolynomialDegreeSearchResult
            {
                Criterion = criterion,
                UsedKFold = useKFold,
                K = folds?.Count ?? 0,
                TrainRows = useKFold ? folds[0].Train.Length : sp.Train.Length,
                ValidationRows = useKFold ? sp.Pool.Length : sp.Validation.Length,
                TestRows = sp.Test.Length
            };
            int nFeatures = ds.ColCount - 1;

            for (int d = 1; d <= maxDegree; d++)
            {
                progress?.Report(d);
                var row = new PolynomialDegreeScore { Degree = d, Terms = PolynomialFeatures.Count(nFeatures, d) };
                var clock = System.Diagnostics.Stopwatch.StartNew();
                try
                {
                    BuildBase(ds, targetCol, 1, out var B, out var y, out var baseNames, out var targetName);
                    if (useKFold)
                    {
                        var trR2 = new List<double>(); var trRmse = new List<double>();
                        var vR2 = new List<double>(); var vRmse = new List<double>(); var vMae = new List<double>();
                        foreach (var fold in folds)
                        {
                            var res = FitPrepared(B, y, baseNames, targetName, d, fold.Train, fold.Validation, Array.Empty<int>(), learningRate, iterations, scaling, regularization, lambda, prep);
                            row.Terms = res.Weights.Length;   // PCA can change the number of base features
                            trR2.Add(res.TrainR2); trRmse.Add(res.TrainRMSE);
                            vR2.Add(res.R2); vRmse.Add(res.RMSE); vMae.Add(res.MAE);
                        }
                        row.TrainR2 = trR2.Average(); row.TrainRMSE = trRmse.Average();
                        row.ValR2 = vR2.Average(); row.ValR2Std = Std(vR2.ToArray());
                        row.ValRMSE = vRmse.Average(); row.ValRMSEStd = Std(vRmse.ToArray());
                        row.ValMAE = vMae.Average();
                    }
                    else
                    {
                        // Train on the train rows, score on the validation rows; no test rows are passed in.
                        var res = FitPrepared(B, y, baseNames, targetName, d, sp.Train, Array.Empty<int>(), sp.Validation, learningRate, iterations, scaling, regularization, lambda, prep);
                        row.Terms = res.Weights.Length;
                        row.TrainR2 = res.TrainR2; row.TrainRMSE = res.TrainRMSE;
                        row.ValR2 = res.ValR2; row.ValRMSE = res.ValRMSE; row.ValMAE = res.ValMAE;
                    }
                    if (!double.IsFinite(row.ValRMSE)) row.Error = "No finite validation score";
                }
                catch (PolynomialTrainingException ex) { row.Error = ex.Diverged ? "Diverged (learning rate too large for this degree)" : "Overflow (terms too large)"; }
                catch (ArgumentException ex) when (ex.Message.Contains("polynomial terms")) { row.Error = $"Too many terms (limit {PolynomialFeatures.MaxTerms:N0})"; }
                clock.Stop();
                row.Duration = clock.Elapsed;
                result.Scores.Add(row);
            }

            var ok = result.Scores.Where(s => s.Ok).ToList();
            if (ok.Count == 0)
                throw new PolynomialTrainingException(
                    "No degree from 1 to " + maxDegree + " could be trained: " + result.Scores[0].Error + ".", result.Scores[0].Error?.StartsWith("Diverged") == true);
            // Ties go to the lower degree (simpler model). R² can be NaN for a constant validation target: then RMSE decides.
            bool useR2 = criterion == DegreeCriterion.ValidationR2 && ok.All(s => double.IsFinite(s.ValR2));
            result.Criterion = useR2 ? DegreeCriterion.ValidationR2 : DegreeCriterion.ValidationRmse;
            var best = useR2
                ? ok.OrderByDescending(s => s.ValR2).ThenBy(s => s.Degree).First()
                : ok.OrderBy(s => s.ValRMSE).ThenBy(s => s.Degree).First();
            result.TopScoreDegree = result.BestDegree = best.Degree;

            // One-standard-error rule (Hastie, Tibshirani & Friedman): under K-fold, take the lowest degree whose
            // mean validation score is within one standard error (std / √K) of the top score.
            if (oneStandardError && useKFold && result.K > 1)
            {
                double se = (useR2 ? best.ValR2Std : best.ValRMSEStd) / Math.Sqrt(result.K);
                if (double.IsFinite(se))
                {
                    var simplest = ok.Where(s => s.Degree < best.Degree &&
                        (useR2 ? s.ValR2 >= best.ValR2 - se : s.ValRMSE <= best.ValRMSE + se)).OrderBy(s => s.Degree).FirstOrDefault();
                    if (simplest != null) { result.BestDegree = simplest.Degree; result.OneStandardError = true; }
                }
            }
            return result;
        }
    }
}
