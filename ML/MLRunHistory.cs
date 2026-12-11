using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace ArchiAI.ML
{
    // One trained-model run, recorded for the Compare tab.
    public class MLRun
    {
        public string Task { get; set; }        // "Regression" | "Classification"
        public string Algorithm { get; set; }
        public string When { get; set; }        // clock time the run finished (kept for reference)
        public TimeSpan Duration { get; set; }  // how long training + evaluation took
        public string Target { get; set; }
        // Settings the run was trained with (name -> shown value), in display order.
        public List<KeyValuePair<string, string>> Settings { get; set; } = new();
        // Regression metrics, test split (or CV mean) and train split (NaN if not applicable)
        public double R2 { get; set; } = double.NaN;
        public double AdjR2 { get; set; } = double.NaN;
        public double MAE { get; set; } = double.NaN;
        public double RMSE { get; set; } = double.NaN;
        public double TrainR2 { get; set; } = double.NaN;
        public double TrainAdjR2 { get; set; } = double.NaN;
        public double TrainMAE { get; set; } = double.NaN;
        public double TrainRMSE { get; set; } = double.NaN;
        public double ValR2 { get; set; } = double.NaN;      // validation split, or K-fold mean
        public double ValAdjR2 { get; set; } = double.NaN;
        public double ValMAE { get; set; } = double.NaN;
        public double ValRMSE { get; set; } = double.NaN;
        // Classification metrics, test and train (NaN if not applicable)
        public double Accuracy { get; set; } = double.NaN;
        public double MacroF1 { get; set; } = double.NaN;
        public double TrainAccuracy { get; set; } = double.NaN;
        public double TrainMacroF1 { get; set; } = double.NaN;
        public double ValAccuracy { get; set; } = double.NaN;
        public double ValMacroF1 { get; set; } = double.NaN;
        // Clustering scores (NaN if not applicable). Target = the kept-aside label column compared with, if any.
        public int Clusters { get; set; }
        public int Noise { get; set; }
        public double Silhouette { get; set; } = double.NaN;
        public double DaviesBouldin { get; set; } = double.NaN;
        public double CalinskiHarabasz { get; set; } = double.NaN;
        public double Purity { get; set; } = double.NaN;
        public double ARI { get; set; } = double.NaN;
        public double NMI { get; set; } = double.NaN;
    }

    // Regression scores for one split.
    public readonly record struct RegScores(double R2, double AdjR2, double MAE, double RMSE)
    {
        public static readonly RegScores None = new(double.NaN, double.NaN, double.NaN, double.NaN);
    }

    // Global, in-memory history of model runs (persists while the app is open).
    public static class MLRunHistory
    {
        public static readonly List<MLRun> Runs = new List<MLRun>();

        public static void AddRegression(string algo, string target, RegScores train, RegScores validation, RegScores test, TimeSpan duration,
            IEnumerable<KeyValuePair<string, string>> settings = null)
        {
            Runs.Add(new MLRun
            {
                Settings = settings?.ToList() ?? new(),
                Task = "Regression", Algorithm = algo, Target = target,
                When = DateTime.Now.ToString("HH:mm:ss"), Duration = duration,
                R2 = test.R2, AdjR2 = test.AdjR2, MAE = test.MAE, RMSE = test.RMSE,
                TrainR2 = train.R2, TrainAdjR2 = train.AdjR2, TrainMAE = train.MAE, TrainRMSE = train.RMSE,
                ValR2 = validation.R2, ValAdjR2 = validation.AdjR2, ValMAE = validation.MAE, ValRMSE = validation.RMSE
            });
        }

        public static void AddClassification(string algo, string target, double trainAccuracy, double valAccuracy, double testAccuracy,
            double trainMacroF1, double valMacroF1, double testMacroF1, TimeSpan duration, IEnumerable<KeyValuePair<string, string>> settings = null)
        {
            Runs.Add(new MLRun
            {
                Settings = settings?.ToList() ?? new(),
                Task = "Classification", Algorithm = algo, Target = target,
                When = DateTime.Now.ToString("HH:mm:ss"), Duration = duration,
                Accuracy = testAccuracy, MacroF1 = testMacroF1,
                TrainAccuracy = trainAccuracy, TrainMacroF1 = trainMacroF1,
                ValAccuracy = valAccuracy, ValMacroF1 = valMacroF1
            });
        }

        public static void AddClustering(MLRun run)
        {
            run.Task = "Clustering";
            run.When = DateTime.Now.ToString("HH:mm:ss");
            Runs.Add(run);
        }

        // "850 ms", "4.27 s", "2 min 05 s", "1 h 03 min"
        public static string FormatDuration(TimeSpan t)
        {
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            if (t.TotalSeconds < 1) return $"{Math.Max(0, t.TotalMilliseconds).ToString("0", inv)} ms";
            if (t.TotalSeconds < 60) return $"{t.TotalSeconds.ToString("0.00", inv)} s";
            if (t.TotalMinutes < 60) return $"{(int)t.TotalMinutes} min {t.Seconds:00} s";
            return $"{(int)t.TotalHours} h {t.Minutes:00} min";
        }

        // "Holdout 70/15/15" or "5-fold CV on train+validation, test 20 %" for the Compare hover text.
        public static string ValidationText(SplitRatios r, int? folds) => folds.HasValue
            ? $"{folds}-fold CV" + (r.HasTest ? $" + test {r.Test * 100:0.#}%" : " on all rows")
            : $"Holdout {r}";

        // Builds a settings list; numbers use invariant formatting so equal values compare equal.
        public static List<KeyValuePair<string, string>> Settings(params (string Name, object Value)[] items) =>
            items.Select(i => new KeyValuePair<string, string>(i.Name, i.Value switch
            {
                double d => d.ToString("G6", CultureInfo.InvariantCulture),
                float f => f.ToString("G6", CultureInfo.InvariantCulture),
                null => "",
                _ => Convert.ToString(i.Value, CultureInfo.InvariantCulture)
            })).ToList();

        // Hover text for a run: only the settings that differ between runs of the same algorithm
        // (same task + algorithm name). Settings every such run shares are left out.
        public static string DifferenceText(MLRun run, string separator = "\n")
        {
            var peers = Runs.Where(r => r.Task == run.Task && r.Algorithm == run.Algorithm).ToList();
            int number = Runs.IndexOf(run) + 1;
            string head = $"Run {number} · {run.Algorithm}";
            if (peers.Count < 2) return head + separator + "Only run of this algorithm.";

            var names = peers.SelectMany(r => r.Settings.Select(s => s.Key)).Distinct().ToList();
            string ValueOf(MLRun r, string name) => r.Settings.FirstOrDefault(s => s.Key == name).Value ?? "—";
            var changed = names.Where(n => peers.Select(r => ValueOf(r, n)).Distinct().Count() > 1).ToList();
            if (changed.Count == 0) return head + separator + $"Same settings as the other {peers.Count - 1} run(s) of this algorithm.";
            return head + separator + string.Join(separator, changed.Select(n => $"{n}: {ValueOf(run, n)}"));
        }

        public static void Clear() => Runs.Clear();
    }
}
