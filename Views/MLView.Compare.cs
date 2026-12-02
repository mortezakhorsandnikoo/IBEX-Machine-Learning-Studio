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
                CompareRegChart.Series = CompareRmseChart.Series = CompareClsChart.Series = Array.Empty<ISeries>();
                return;
            }
            TxtCompareInfo.Text = $"{runs.Count} run(s) recorded this session";

            // table: train and test side by side for every metric; Duration = how long the run took
            var dt = new DataTable();
            foreach (var c in new[] { "Task", "Algorithm", "Target", "Duration",
                                      "Train R²", "Test R²", "Train AdjR²", "Test AdjR²",
                                      "Train MAE", "Test MAE", "Train RMSE", "Test RMSE",
                                      "Train Accuracy%", "Test Accuracy%", "Train MacroF1", "Test MacroF1" })
                dt.Columns.Add(c);
            string F(double v, string fmt) => double.IsNaN(v) ? "" : v.ToString(fmt);
            foreach (var r in runs)
            {
                dt.Rows.Add(r.Task, r.Algorithm, r.Target, MLRunHistory.FormatDuration(r.Duration),
                    F(r.TrainR2, "F4"), F(r.R2, "F4"), F(r.TrainAdjR2, "F4"), F(r.AdjR2, "F4"),
                    F(r.TrainMAE, "G5"), F(r.MAE, "G5"), F(r.TrainRMSE, "G5"), F(r.RMSE, "G5"),
                    F(r.TrainAccuracy, "F2"), F(r.Accuracy, "F2"), F(r.TrainMacroF1, "F3"), F(r.MacroF1, "F3"));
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
            CompareRegChart.Series = new ISeries[]
            {
                Bars("Train R²", reg.Select(r => Z(r.TrainR2)), ChartTheme.Steel, 24),
                Bars("Test R²", reg.Select(r => Z(r.R2)), ChartTheme.Navy, 24)
            };
            CompareRegChart.XAxes = new Axis[] { new Axis { Labels = regLabels, LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, LabelsRotation = 25 } };
            CompareRegChart.YAxes = new Axis[] { new Axis { LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };

            CompareRmseChart.Series = new ISeries[]
            {
                Bars("Train RMSE", reg.Select(r => Z(r.TrainRMSE)), ChartTheme.Accent.WithAlpha(110), 24),
                Bars("Test RMSE", reg.Select(r => Z(r.RMSE)), ChartTheme.Accent, 24)
            };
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
        }
    }
}
