using System;
using System.Collections.Generic;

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
        // Regression metrics, test split (or CV mean) and train split (NaN if not applicable)
        public double R2 { get; set; } = double.NaN;
        public double AdjR2 { get; set; } = double.NaN;
        public double MAE { get; set; } = double.NaN;
        public double RMSE { get; set; } = double.NaN;
        public double TrainR2 { get; set; } = double.NaN;
        public double TrainAdjR2 { get; set; } = double.NaN;
        public double TrainMAE { get; set; } = double.NaN;
        public double TrainRMSE { get; set; } = double.NaN;
        // Classification metrics, test and train (NaN if not applicable)
        public double Accuracy { get; set; } = double.NaN;
        public double MacroF1 { get; set; } = double.NaN;
        public double TrainAccuracy { get; set; } = double.NaN;
        public double TrainMacroF1 { get; set; } = double.NaN;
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

        public static void AddRegression(string algo, string target, RegScores train, RegScores test, TimeSpan duration)
        {
            Runs.Add(new MLRun
            {
                Task = "Regression", Algorithm = algo, Target = target,
                When = DateTime.Now.ToString("HH:mm:ss"), Duration = duration,
                R2 = test.R2, AdjR2 = test.AdjR2, MAE = test.MAE, RMSE = test.RMSE,
                TrainR2 = train.R2, TrainAdjR2 = train.AdjR2, TrainMAE = train.MAE, TrainRMSE = train.RMSE
            });
        }

        public static void AddClassification(string algo, string target, double trainAccuracy, double testAccuracy,
            double trainMacroF1, double testMacroF1, TimeSpan duration)
        {
            Runs.Add(new MLRun
            {
                Task = "Classification", Algorithm = algo, Target = target,
                When = DateTime.Now.ToString("HH:mm:ss"), Duration = duration,
                Accuracy = testAccuracy, MacroF1 = testMacroF1,
                TrainAccuracy = trainAccuracy, TrainMacroF1 = trainMacroF1
            });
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

        public static void Clear() => Runs.Clear();
    }
}
