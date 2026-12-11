using ArchiAI.ML;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using LiveChartsCore;
using LiveChartsCore.Defaults;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.WPF;

namespace ArchiAI.Views
{
    public partial class MLView
    {
        private static IEnumerable<ISeries> ChartSeries(FrameworkElement element) => element switch
        {
            CartesianChart c => c.Series ?? Array.Empty<ISeries>(),
            PieChart c => c.Series ?? Array.Empty<ISeries>(),
            PolarChart c => c.Series ?? Array.Empty<ISeries>(),
            _ => Array.Empty<ISeries>()
        };

        private (string name, FrameworkElement el)[] ExportableCharts() => ChartsForTab(MainTabs.SelectedIndex)
            .Where(c => c.el.IsVisible && c.el.ActualWidth > 2 && c.el.ActualHeight > 2 &&
                (c.el is Canvas canvas ? canvas.Children.Count > 0 : ChartSeries(c.el).Any(s => s.Values?.Cast<object>().Any() == true)))
            .ToArray();

        private static string CsvValue(object value)
        {
            string text = Convert.ToString(value, CultureInfo.InvariantCulture) ?? "";
            return "\"" + text.Replace("\"", "\"\"") + "\"";
        }

        private static string CsvRows(IEnumerable<IEnumerable<object>> rows) => string.Join("\r\n", rows.Select(row => string.Join(",", row.Select(CsvValue)))) + "\r\n";

        // Includes numeric plot data on pages without a DataGrid, in the exact plotted order.
        public Dictionary<string, string> BuildExportTables()
        {
            var output = new Dictionary<string, string>();
            var cv = ActiveCrossValidationTable()?.Report;
            if (cv != null)
            {
                string metric = cv.Classification ? "accuracy (%)" : "R2";
                output["cross_validation"] = CsvRows(new[] { new object[] { "Fold", "Train rows", "Test rows", "Train " + metric, "Test " + metric } }
                    .Concat(cv.Rows.Select(r => new object[] { r.Fold, r.TrainRows, r.TestRows,
                        double.IsFinite(r.TrainScore) ? (object)r.TrainScore : "N/A",
                        double.IsFinite(r.TestScore) ? (object)r.TestScore : "N/A" })));
            }
            foreach (var (name, grid) in TablesForTab(MainTabs.SelectedIndex))
                if (grid.ItemsSource != null) output[name] = MlGridToCsv(grid);
            foreach (var (name, element) in ExportableCharts())
            {
                var rows = new List<object[]> { new object[] { "Series", "Index", "Category", "X", "Y" } };
                string[] labels = element switch
                {
                    CartesianChart c => c.XAxes?.OfType<Axis>().FirstOrDefault()?.Labels?.ToArray(),
                    PolarChart c => c.AngleAxes?.OfType<PolarAxis>().FirstOrDefault()?.Labels?.ToArray(),
                    _ => null
                };
                foreach (var series in ChartSeries(element))
                {
                    int index = 0;
                    foreach (object value in series.Values ?? Array.Empty<object>())
                    {
                        string label = labels != null && index < labels.Length ? labels[index] : "";
                        if (value is ObservablePoint point)
                            rows.Add(new object[] { series.Name, index, label, point.X, point.Y });
                        else rows.Add(new object[] { series.Name, index, label, index, value });
                        index++;
                    }
                }
                if (rows.Count > 1) output[name + "_data"] = CsvRows(rows);
            }
            if (_dataset != null && DataPreview.ItemsSource != null && MainTabs.SelectedIndex == 0)
            {
                var ds = DisplayDataset(); // export the original values shown on the Dataset page
                var rows = new List<object[]> { new object[] { "Column" }.Concat(ds.Headers.Cast<object>()).ToArray() };
                var matrix = ds.CorrelationMatrix();
                for (int i = 0; i < ds.ColCount; i++)
                    rows.Add(new object[] { ds.Headers[i] }.Concat(Enumerable.Range(0, ds.ColCount).Select(j => (object)matrix[i, j])).ToArray());
                output["correlation_matrix"] = CsvRows(rows);
                output["dataset"] = CsvRows(new[] { ds.Headers.Cast<object>() }.Concat(ds.Rows.Select(row => row.Cast<object>())));
            }
            if (MainTabs.SelectedIndex == 2 && ExportableCharts().Length > 0)
            {
                string metrics = CmbRegAlgo.SelectedIndex == 0 ? TxtResults.Text : CmbRegAlgo.SelectedIndex == 1 ? PolyMetricsText.Text : TxtAdvResults.Text;
                output["metrics"] = CsvRows(new[] { new object[] { "Result" } }.Concat(metrics.Split('\n').Where(line => !string.IsNullOrWhiteSpace(line)).Select(line => new object[] { line.Trim() })));
            }
            if (MainTabs.SelectedIndex == 3 && _clsResult?.Confusion != null)
            {
                var labels = _clsResult.Classes;
                // One confusion matrix and per-class table for each split shown (train / validation / test).
                foreach (var (splitName, m, _) in ClsSplits())
                {
                    string name = splitName.ToLowerInvariant().Replace(' ', '_');
                    var rows = new List<object[]> { new object[] { "Actual / Predicted" }.Concat(labels.Cast<object>()).ToArray() };
                    for (int i = 0; i < labels.Length; i++)
                        rows.Add(new object[] { labels[i] }.Concat(Enumerable.Range(0, labels.Length).Select(j => (object)m.Confusion[i, j])).ToArray());
                    output["confusion_matrix_" + name] = CsvRows(rows);
                    var metricRows = new List<object[]> { new object[] { "Class", "Precision", "Recall", "F1", "Support" } };
                    for (int c = 0; c < labels.Length; c++)
                        metricRows.Add(new object[] { labels[c], m.Precision[c], m.Recall[c], m.F1[c], Enumerable.Range(0, labels.Length).Sum(j => m.Confusion[c, j]) });
                    output["classification_metrics_" + name] = CsvRows(metricRows);
                }
            }
            if (MainTabs.SelectedIndex == 4 && _clustResult?.Labels != null)
            {
                // With a purity comparison, the kept-aside true value of each row is written next to its cluster.
                string[] truth = _clustPurity != null && _clustTruth != null && _clustTruth.TryGetValue(_clustPurity.ColumnName, out var t) && t.Length == _clustResult.Labels.Length ? t : null;
                var header = truth == null ? new object[] { "Row", "Cluster" } : new object[] { "Row", "Cluster", _clustPurity.ColumnName };
                output["cluster_assignments"] = CsvRows(new[] { header }.Concat(_clustResult.Labels.Select((label, index) =>
                    truth == null ? new object[] { index, label } : new object[] { index, label, truth[index] })));
                var purity = ClustPurityTable();
                if (purity != null) output["cluster_purity"] = CsvRows(purity);
            }
            if (MainTabs.SelectedIndex == 4 && KScoresValid)
            {
                // Elbow cost, silhouette and (when shown) purity for every k of the diagnostics charts.
                string name = ClustPurityBorder.Visibility == Visibility.Visible ? SelectedTruthColumn() : null;
                string[] truth = name != null && _kScoresTruth != null && _kScoresTruth.TryGetValue(name, out var kt) ? kt : null;
                var header = new List<object> { "k", _kScoresFromDendrogram ? "Cost" : ElbowCostName(), "Silhouette" };
                if (truth != null) header.Add("Purity vs " + name);
                output["scores_by_k"] = CsvRows(new[] { header.ToArray() }.Concat(_kScores.Select(s =>
                {
                    var row = new List<object> { s.K, double.IsNaN(s.Cost) ? "" : s.Cost, double.IsNaN(s.Silhouette) ? "" : s.Silhouette };
                    if (truth != null) row.Add(truth.Length == s.Labels.Length ? ClusterPurity.Compute(s.Labels, truth, name).Purity : "");
                    return row.ToArray();
                })));
            }
            return output;
        }
    }
}
