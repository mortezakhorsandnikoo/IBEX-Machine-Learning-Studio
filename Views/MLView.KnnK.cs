using System;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using ArchiAI.ML;

using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;

namespace ArchiAI.Views
{
    // KNN under "Tune hyperparameters automatically": tune k alone over a range (default), shown as accuracy and
    // macro-F1 against k for the train and validation rows, or the small k × weight mode × metric grid.
    public partial class MLView
    {
        private bool _clsTuneKnnHooked;

        // KNN with "Only k, over a range" chosen (whether or not tuning is ticked).
        private bool ClsTuneKOnly => CmbClsAlgo?.SelectedIndex == (int)ClassifierType.KNN && (CmbClsTuneKnnMode?.SelectedIndex ?? 0) == 0;

        // Shows the KNN choices only while tuning is ticked and KNN is the algorithm.
        private void RefreshClsTuneKnnPanel()
        {
            if (ClsTune == null || ClsTuneKnnPanel == null) return;
            if (!_clsTuneKnnHooked)
            {
                _clsTuneKnnHooked = true;
                ClsTune.EnableBox.Checked += (_, __) => UpdateClsTuneGrid();
                ClsTune.EnableBox.Unchecked += (_, __) => UpdateClsTuneGrid();
            }
            bool knn = CmbClsAlgo?.SelectedIndex == (int)ClassifierType.KNN;
            ClsTuneKnnPanel.Visibility = knn && ClsTune.IsOn ? Visibility.Visible : Visibility.Collapsed;
            if (ClsTuneKRange != null) ClsTuneKRange.Visibility = ClsTuneKOnly ? Visibility.Visible : Visibility.Collapsed;
        }

        private void ClsTuneKnnMode_Changed(object sender, SelectionChangedEventArgs e) => UpdateClsTuneGrid();
        private void ClsTuneKRange_Changed(object sender, TextChangedEventArgs e) => UpdateClsTuneGrid();

        private KnnKRange ClsKRange() => new KnnKRange(
            ParseInt(TxtClsKMin?.Text, 1, 1, 100000), ParseInt(TxtClsKMax?.Text, 30, 1, 100000), ParseInt(TxtClsKStep?.Text, 1, 1, 100000));

        private string ClsKRangeText()
        {
            var r = ClsKRange();
            int n = TuneGrids.KnnK(r.From, r.To, r.Step, int.MaxValue).Count;
            return $"{n} values of k: {r.From} to {r.To}, step {r.Step}. Weight mode, metric and algorithm keep the values chosen above; " +
                   "k larger than the training rows is skipped. The card plots accuracy and macro-F1 against k for train and validation rows. " +
                   "When several k score the same, the larger k wins; with few rows, K-fold gives fewer ties than Holdout.";
        }

        // A tuning result whose only setting is k: k itself on the x axis instead of the combination number.
        private static bool IsKOnly(TuneResult r) => r != null && r.ParamLabels.Length == 1 && r.Scores.Count > 0 && r.Scores[0].Config.Has("K");

        private static void ShowKCurve(TuningCard card, TuneResult r)
        {
            if (card == null || !IsKOnly(r)) return;
            int bestK = KOf(r.Best);
            var m = r.Metrics;
            card.Caption.Text =
                $"KNN, k from {KOf(r.Scores[0])} to {KOf(r.Scores[^1])} ({r.Scores.Count} values): each k was {TuneHowText(r)}. " +
                (r.TestRows > 0 ? $"The {r.TestRows} test rows were not used here; they score only the final model. " : "No test share is set, so the final model has no test score. ") +
                $"Best k = {bestK}, by {m.CriterionText}; ties go to the better validation {(m.UseB ? m.A : m.B)}, then to the larger (smoother) k. It was written into the Neighbors (k) box and used for the final model. " +
                "Small k: training far above validation (overfitting); very large k: both fall (underfitting).";
            var table = TuneTable(r);
            table.Columns.Remove("#");
            card.Grid.ItemsSource = table.DefaultView;
            var ok = r.Scores.Where(s => s.Ok).ToList();
            card.TitleA.Text = m.A + " by k";
            card.TitleB.Text = m.B + " by k";
            if (card.SubtitleA != null) card.SubtitleA.Text = "Train vs validation for each k · brick marker: best k";
            string bestName = $"Best k ({bestK})";
            card.ChartA.Series = TuneSeries(ok, s => s.TrainA, s => s.ValA, r.BestIndex, s => KOf(s), bestName);
            card.ChartB.Series = TuneSeries(ok, s => s.TrainB, s => s.ValB, r.BestIndex, s => KOf(s), bestName);
            card.ChartA.XAxes = KAxis(r); card.ChartB.XAxes = KAxis(r);
        }

        private static int KOf(TuneScore s) => s == null ? 0 : (int)Math.Round(s.Config["K"]);

        // x = k itself; whole numbers only, about 15 labels at most.
        private static Axis[] KAxis(TuneResult r)
        {
            int lo = KOf(r.Scores[0]), hi = KOf(r.Scores[^1]);
            var axis = MakeAxes("k (neighbors)")[0];
            axis.MinStep = Math.Max(1, Math.Ceiling((hi - lo) / 15.0));
            axis.ForceStepToMin = true;
            axis.MinLimit = lo - 0.5; axis.MaxLimit = hi + 0.5;
            axis.Labeler = v => Math.Abs(v - Math.Round(v)) < 1e-6 ? Math.Round(v).ToString(CultureInfo.InvariantCulture) : "";
            return new[] { axis };
        }
    }
}
