using System;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Windows;
using ArchiAI.ML;

using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;

namespace ArchiAI.Views
{
    // KNN "Find the best k automatically": tries a range of k on validation rows only (Holdout % or K-fold),
    // shows train vs validation accuracy and macro-F1 for every k, then the page trains the final model with the best k.
    public partial class MLView
    {
        private CancellationTokenSource _clsKCts;

        private bool ClsKnnAutoKOn => CmbClsAlgo?.SelectedIndex == (int)ClassifierType.KNN && ChkClsKnnAutoK?.IsChecked == true;

        private void InitKnnKSearch()
        {
            if (ClsSplit != null) ClsSplit.MethodCombo.SelectionChanged += (_, __) => ClsKnnAutoK_Changed(null, null);
        }

        private void ClsKnnAutoK_Changed(object sender, RoutedEventArgs e)
        {
            bool auto = ChkClsKnnAutoK?.IsChecked == true;
            if (ClsKnnAutoPanel != null) ClsKnnAutoPanel.Visibility = auto ? Visibility.Visible : Visibility.Collapsed;
            if (TxtClsK != null)
            {
                TxtClsK.IsEnabled = !auto;
                TxtClsK.ToolTip = auto ? "Chosen automatically: see the k range below." : null;
            }
            if (ClsKnnAutoWarning != null)
                ClsKnnAutoWarning.Visibility = auto && ClsSplit != null && ClsSplit.Method == ValidationMethod.None ? Visibility.Visible : Visibility.Collapsed;
        }

        private CancellationToken BeginKSearch()
        {
            _clsKCts?.Cancel();
            _clsKCts = new CancellationTokenSource();
            ClsKSearchBar.Value = 0; ClsKSearchStatus.Text = "Searching k… 0%";
            BtnClsKSearchCancel.IsEnabled = true;
            ClsKSearchRunning.Visibility = Visibility.Visible;
            ChkClsKnnAutoK.IsEnabled = false;
            return _clsKCts.Token;
        }

        private void ReportKSearch(int percent)
        {
            ClsKSearchBar.Value = Math.Max(0, Math.Min(100, percent));
            if (BtnClsKSearchCancel.IsEnabled) ClsKSearchStatus.Text = $"Searching k… {percent}%";
        }

        private void EndKSearch()
        {
            _clsKCts?.Dispose(); _clsKCts = null;
            ClsKSearchRunning.Visibility = Visibility.Collapsed;
            ChkClsKnnAutoK.IsEnabled = true;
        }

        private void ClsKSearchCancel_Click(object sender, RoutedEventArgs e)
        {
            _clsKCts?.Cancel();
            ClsKSearchStatus.Text = "Cancelling after the current k…";
            BtnClsKSearchCancel.IsEnabled = false;
        }

        // Page reset / new data: stop a running search and hide its card.
        private void ClearKnnKSearch()
        {
            _clsKCts?.Cancel();
            ShowKnnKSearch(null);
        }

        // null hides the card.
        private void ShowKnnKSearch(TuneResult r)
        {
            var card = ClsKnnKCard;
            if (card == null) return;
            card.Result = r;
            if (r == null)
            {
                card.Visibility = Visibility.Collapsed;
                card.Grid.ItemsSource = null;
                card.Caption.Text = "";
                card.ChartA.Series = Array.Empty<ISeries>();
                card.ChartB.Series = Array.Empty<ISeries>();
                return;
            }
            card.Visibility = Visibility.Visible;
            var m = r.Metrics;
            int bestK = KOf(r.Best);
            string range = r.Scores.Count == 1 ? $"k = {KOf(r.Scores[0])}" : $"{r.Scores.Count} values of k from {KOf(r.Scores[0])} to {KOf(r.Scores[^1])}";
            card.Caption.Text =
                $"{range}: each k was {TuneHowText(r)}. " +
                (r.TestRows > 0 ? $"The {r.TestRows} test rows were not used here; they score only the final model. " : "No test share is set, so the final model has no test score. ") +
                $"Best k = {bestK}, by {m.CriterionText} (ties go to the smaller k). " +
                $"k = {bestK} was written into the Neighbors (k) box and used for the final model.";

            var table = TuneTable(r);
            table.Columns.Remove("#");
            card.Grid.ItemsSource = table.DefaultView;

            var ok = r.Scores.Where(s => s.Ok).ToList();
            card.TitleA.Text = "Accuracy (%) by k";
            card.TitleB.Text = "Macro-F1 by k";
            if (card.SubtitleA != null) card.SubtitleA.Text = "Train vs validation for each k · brick marker: best k";
            string bestName = $"Best k ({bestK})";
            card.ChartA.Series = TuneSeries(ok, s => s.TrainA, s => s.ValA, r.BestIndex, s => KOf(s), bestName);
            card.ChartB.Series = TuneSeries(ok, s => s.TrainB, s => s.ValB, r.BestIndex, s => KOf(s), bestName);
            card.ChartA.XAxes = KAxis(r); card.ChartB.XAxes = KAxis(r);
            card.ChartA.YAxes = MakeAxes(m.A); card.ChartB.YAxes = MakeAxes(m.B);
            card.ChartA.LegendPosition = card.ChartB.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;
            foreach (var chart in new[] { card.ChartA, card.ChartB })
                chart.CoreChart.Update(new LiveChartsCore.Kernel.ChartUpdateParams { Throttling = false });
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

        private static string KSearchText(TuneResult r) => r?.Best == null ? "Off"
            : $"k = {KOf(r.Best)} of {KOf(r.Scores[0])}..{KOf(r.Scores[^1])} by {r.Metrics.CriterionText}";
    }
}
