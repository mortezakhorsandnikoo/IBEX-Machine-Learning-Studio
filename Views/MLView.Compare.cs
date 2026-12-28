using ArchiAI.ML;
using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Data;
using System.Linq;
using System.Windows;

namespace ArchiAI.Views
{
    public partial class MLView
    {
        private void ComparePanel_IsVisibleChanged(object sender, DependencyPropertyChangedEventArgs e)
        {
            if ((bool)e.NewValue) RefreshCompare();
        }
        private void CompareRefresh_Click(object sender, RoutedEventArgs e) => RefreshCompare();
        private void CompareClear_Click(object sender, RoutedEventArgs e) { MLRunHistory.Clear(); RefreshCompare(); }

        private List<string> _compareRowTips = new();
        private DataTable _compareTable;
        private bool _compareTipsHooked;

        private void RefreshCompare()
        {
            var runs = MLRunHistory.Runs;
            if (runs.Count == 0)
            {
                TxtCompareInfo.Text = ""; CompareGrid.ItemsSource = null;
                CompareRegChart.Series = CompareRmseChart.Series = CompareClsChart.Series = CompareClustChart.Series = Array.Empty<ISeries>();
                return;
            }
            TxtCompareInfo.Text = $"{runs.Count} run(s) recorded this session";

            // table: train and test side by side for every metric; Duration = how long the run took
            var dt = new DataTable();
            // "Val" = validation split, or the K-fold mean over validation folds.
            foreach (var c in new[] { "Task", "Algorithm", "Target", "Duration",
                                      "Train R²", "Val R²", "Test R²", "Train AdjR²", "Val AdjR²", "Test AdjR²",
                                      "Train MAE", "Val MAE", "Test MAE", "Train RMSE", "Val RMSE", "Test RMSE",
                                      "Train Accuracy%", "Val Accuracy%", "Test Accuracy%", "Train MacroF1", "Val MacroF1", "Test MacroF1",
                                      "Clusters", "Noise", "Silhouette", "Davies–Bouldin", "Calinski–Harabasz", "Purity", "ARI", "NMI" })
                dt.Columns.Add(c);
            string F(double v, string fmt) => double.IsNaN(v) ? "" : v.ToString(fmt);
            foreach (var r in runs)
            {
                dt.Rows.Add(r.Task, r.Algorithm, r.Target, MLRunHistory.FormatDuration(r.Duration),
                    F(r.TrainR2, "F4"), F(r.ValR2, "F4"), F(r.R2, "F4"), F(r.TrainAdjR2, "F4"), F(r.ValAdjR2, "F4"), F(r.AdjR2, "F4"),
                    F(r.TrainMAE, "G5"), F(r.ValMAE, "G5"), F(r.MAE, "G5"), F(r.TrainRMSE, "G5"), F(r.ValRMSE, "G5"), F(r.RMSE, "G5"),
                    F(r.TrainAccuracy, "F2"), F(r.ValAccuracy, "F2"), F(r.Accuracy, "F2"), F(r.TrainMacroF1, "F3"), F(r.ValMacroF1, "F3"), F(r.MacroF1, "F3"),
                    r.Task == "Clustering" ? r.Clusters.ToString() : "", r.Task == "Clustering" && r.Algorithm == "DBSCAN" ? r.Noise.ToString() : "",
                    F(r.Silhouette, "F4"), F(r.DaviesBouldin, "F4"), F(r.CalinskiHarabasz, "G6"), F(r.Purity, "F4"), F(r.ARI, "F4"), F(r.NMI, "F4"));
            }
            // Drop metric columns no run filled (e.g. classification columns when only regression ran).
            for (int c = dt.Columns.Count - 1; c >= 4; c--)
                if (dt.Rows.Cast<DataRow>().All(row => string.IsNullOrEmpty(row[c] as string)))
                    dt.Columns.RemoveAt(c);
            CompareGrid.ItemsSource = dt.DefaultView;
            // Hover a row: the settings that differ from other runs of the same algorithm.
            _compareRowTips = runs.Select(r => MLRunHistory.DifferenceText(r)).ToList();
            _compareTable = dt;
            if (!_compareTipsHooked)
            {
                _compareTipsHooked = true;
                CompareGrid.LoadingRow += (_, e) =>
                {
                    int i = e.Row.Item is DataRowView v && _compareTable != null ? _compareTable.Rows.IndexOf(v.Row) : -1;
                    e.Row.ToolTip = i >= 0 && i < _compareRowTips.Count ? _compareRowTips[i] : null;
                };
            }

            // regression charts: train (light) next to test (dark) for each run
            var reg = runs.Where(r => r.Task == "Regression").ToList();
            var regTips = reg.Select(r => MLRunHistory.DifferenceText(r, " · ")).ToList();
            var regLabels = reg.Select((r, i) => $"{i + 1}.{r.Algorithm}").ToList();
            static double Z(double v) => double.IsNaN(v) ? 0 : v;
            ColumnSeries<double> Bars(string name, IEnumerable<double> values, SKColor color, double width) => new ColumnSeries<double>
            {
                YToolTipLabelFormatter = p => ChartTheme.Tip(p.Coordinate.PrimaryValue) + (p.Index < regTips.Count ? "   " + regTips[p.Index] : ""),
                Name = name, Values = values.ToList(), Fill = new SolidColorPaint(color), Stroke = null, MaxBarWidth = width
            };
            bool anyVal = reg.Any(r => !double.IsNaN(r.ValR2));   // validation bars only when some run has them
            ISeries[] Three(ISeries train, ISeries val, ISeries test) => anyVal ? new[] { train, val, test } : new[] { train, test };
            CompareRegChart.Series = Three(
                Bars("Train R²", reg.Select(r => Z(r.TrainR2)), ChartTheme.Steel, 18),
                Bars("Val R²", reg.Select(r => Z(r.ValR2)), ChartTheme.Blue, 18),
                Bars("Test R²", reg.Select(r => Z(r.R2)), ChartTheme.Navy, 18));
            CompareRegChart.XAxes = new Axis[] { new Axis { Labels = regLabels, LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, LabelsRotation = 25 } };
            CompareRegChart.YAxes = new Axis[] { new Axis { LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };

            CompareRmseChart.Series = Three(
                Bars("Train RMSE", reg.Select(r => Z(r.TrainRMSE)), ChartTheme.Accent.WithAlpha(90), 18),
                Bars("Val RMSE", reg.Select(r => Z(r.ValRMSE)), ChartTheme.Accent.WithAlpha(170), 18),
                Bars("Test RMSE", reg.Select(r => Z(r.RMSE)), ChartTheme.Accent, 18));
            CompareRmseChart.XAxes = new Axis[] { new Axis { Labels = regLabels, LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, LabelsRotation = 25 } };
            CompareRmseChart.YAxes = new Axis[] { new Axis { LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
            CompareRegChart.LegendPosition = CompareRmseChart.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;

            // classification chart (Accuracy% + MacroF1*100)
            var cls = runs.Where(r => r.Task == "Classification").ToList();
            var clsLabels = cls.Select((r, i) => $"{i + 1}.{r.Algorithm}").ToList();
            var clsTips = cls.Select(r => MLRunHistory.DifferenceText(r, " · ")).ToList();
            string ClsTip(LiveChartsCore.Kernel.ChartPoint p) =>
                ChartTheme.Tip(p.Coordinate.PrimaryValue) + (p.Index < clsTips.Count ? "   " + clsTips[p.Index] : "");
            CompareClsChart.Series = new ISeries[]
            {
                new ColumnSeries<double> { YToolTipLabelFormatter = ClsTip, Name = "Accuracy%", Values = cls.Select(r => double.IsNaN(r.Accuracy) ? 0 : r.Accuracy).ToList(), Fill = new SolidColorPaint(ChartTheme.Navy), MaxBarWidth = 24 },
                new ColumnSeries<double> { YToolTipLabelFormatter = ClsTip, Name = "MacroF1×100", Values = cls.Select(r => double.IsNaN(r.MacroF1) ? 0 : r.MacroF1 * 100).ToList(), Fill = new SolidColorPaint(ChartTheme.Blue), MaxBarWidth = 24 }
            };
            CompareClsChart.XAxes = new Axis[] { new Axis { Labels = clsLabels, LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, LabelsRotation = 25 } };
            CompareClsChart.YAxes = new Axis[] { new Axis { LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, MinLimit = 0, MaxLimit = 105 } };

            // clustering chart: silhouette always; purity, ARI and NMI for runs compared with a kept-aside label
            var clu = runs.Where(r => r.Task == "Clustering").ToList();
            var cluLabels = clu.Select((r, i) => $"{i + 1}.{r.Algorithm} k={r.Clusters}").ToList();
            var cluTips = clu.Select(r => MLRunHistory.DifferenceText(r, " · ")).ToList();
            string CluTip(LiveChartsCore.Kernel.ChartPoint p) =>
                ChartTheme.Tip(p.Coordinate.PrimaryValue) + (p.Index < cluTips.Count ? "   " + cluTips[p.Index] : "");
            ColumnSeries<double> CluBars(string name, Func<MLRun, double> pick, SKColor color) => new ColumnSeries<double>
            {
                YToolTipLabelFormatter = CluTip, Name = name, Values = clu.Select(r => Z(pick(r))).ToList(), Fill = new SolidColorPaint(color), Stroke = null, MaxBarWidth = 16
            };
            var cluSeries = new List<ISeries> { CluBars("Silhouette", r => r.Silhouette, ChartTheme.Navy) };
            if (clu.Any(r => !double.IsNaN(r.Purity)))
            {
                cluSeries.Add(CluBars("Purity", r => r.Purity, ChartTheme.Accent));
                cluSeries.Add(CluBars("ARI", r => r.ARI, ChartTheme.Blue));
                cluSeries.Add(CluBars("NMI", r => r.NMI, ChartTheme.Steel));
            }
            CompareClustChart.Series = clu.Count == 0 ? Array.Empty<ISeries>() : cluSeries.ToArray();
            CompareClustChart.XAxes = new Axis[] { new Axis { Labels = cluLabels, LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, LabelsRotation = 25 } };
            CompareClustChart.YAxes = new Axis[] { new Axis { LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, MaxLimit = 1.05 } };
            CompareClustChart.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;
        }
    }
}
