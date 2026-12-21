using ArchiAI.ML;
using LiveChartsCore;
using LiveChartsCore.Defaults;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;

namespace ArchiAI.Views
{
    // Prepare data → "Explore: outliers" and "Explore: PCA". Both look at the whole file and change nothing
    // by themselves. Outliers can then be removed on request (data cleaning); PCA is for looking only.
    // The leak-free versions (fitted on training rows only) live in each model page's panels.
    public partial class MLView
    {
        private MLDataset _outlierSource;   // dataset the outliers below were found in
        private int[] _outlierRows;         // row indices (in _outlierSource.Rows) flagged as outliers
        private double[] _outlierDistances; // Mahalanobis distance of every row of _outlierSource

        // Called after rows are removed from the file; keptDataLines are the data lines (0 = first line
        // after the header) that remain, in order.
        partial void AfterRowsRemoved(int[] keptDataLines);

        private void ResetExplore()
        {
            _outlierSource = null; _outlierRows = null; _outlierDistances = null;
            OutlierResultBox.Visibility = Visibility.Collapsed;
            TxtOutlierResult.Text = "";
            TxtAnomalyChartTitle.Text = "Mahalanobis Distance (red = outlier)";
            foreach (var border in new[] { AnomalyBorder, AnomalyChartBorder, PcaBorder, PcaScreeBorder, PcaCumBorder, PcaScatterBorder })
                border.Visibility = Visibility.Collapsed;
            TxtAnomalyReport.Text = TxtPcaReport.Text = "";
            AnomalyChart.Series = ScreeChart.Series = CumVarChart.Series = PcaScatterChart.Series = Array.Empty<ISeries>();
            BtnRemoveOutliers.Visibility = Visibility.Collapsed;
            TxtAnomalyThreshold.Text = "0.001";
            CmbPcaMode.SelectedIndex = 0;
            TxtPcaValue.Text = "0.95";
            ChkPcaHasTarget.IsChecked = true;
        }

        private bool OutliersCurrent => _outlierRows != null && ReferenceEquals(_outlierSource, _dataset);

        // ================ OUTLIERS ================
        private async void ExploreOutliers_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset == null) { PrepStatus("Load data first!"); return; }
            if (!double.TryParse(TxtAnomalyThreshold.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double threshold) || threshold <= 0)
            { PrepStatus("Invalid threshold: type a number above 0."); return; }

            var data = _dataset;
            int resetVersion = _pageResetVersions[1];
            PrepStatus("Looking for outliers...");
            try
            {
                var result = await Task.Run(() => PreprocessingEngine.DetectAnomalies(data, threshold));
                if (resetVersion != _pageResetVersions[1] || !ReferenceEquals(data, _dataset)) return;

                _outlierSource = data;
                _outlierRows = result.AnomalyIndices.OrderBy(i => i).ToArray();
                _outlierDistances = result.MahalanobisDistances;
                var flagged = new HashSet<int>(_outlierRows);

                var sb = new StringBuilder();
                sb.AppendLine($"Rows checked:     {result.TotalRows}");
                sb.AppendLine($"Outliers found:   {result.AnomalyCount}");
                sb.AppendLine($"Threshold:        {result.Threshold:E4}");
                sb.AppendLine($"Outlier rate:     {(double)result.AnomalyCount / Math.Max(1, result.TotalRows) * 100:F2}%");
                if (result.AnomalyCount > 0)
                {
                    sb.AppendLine();
                    sb.AppendLine("Highest Mahalanobis distances (row = row number in the data table):");
                    foreach (var (d, i) in result.MahalanobisDistances.Select((d, i) => (d, i)).OrderByDescending(x => x.d).Take(10))
                        sb.AppendLine($"  Row {i + 1}: {d:F4}{(flagged.Contains(i) ? "   ← outlier" : "")}");
                    if (_outlierRows.Length <= 40)
                        sb.AppendLine("\nOutlier rows: " + string.Join(", ", _outlierRows.Select(i => i + 1)));
                    sb.AppendLine("\nNothing has been removed. Click 'Remove these rows from the data' to clean the file.");
                }
                else
                {
                    sb.AppendLine();
                    sb.AppendLine("No row is below the threshold, so there is nothing to remove.");
                    sb.AppendLine("To flag more rows, type a larger threshold (for example 0.01) and click 'Find outliers' again.");
                }
                TxtAnomalyReport.Text = sb.ToString();
                AnomalyBorder.Visibility = Visibility.Visible;

                AnomalyChartBorder.Visibility = Visibility.Visible;
                UpdateLayout();
                await Dispatcher.InvokeAsync(() => { }, System.Windows.Threading.DispatcherPriority.Loaded);
                if (resetVersion != _pageResetVersions[1] || !ReferenceEquals(data, _dataset)) return;
                var dist = result.MahalanobisDistances;
                TxtAnomalyChartTitle.Text = result.AnomalyCount > 0
                    ? $"Mahalanobis Distance: {result.AnomalyCount} outliers in red, {result.TotalRows - result.AnomalyCount} normal rows in blue"
                    : $"Mahalanobis Distance: no outliers, all {result.TotalRows} rows are normal (blue)";
                DrawOutlierChart(
                    Enumerable.Range(0, dist.Length).Where(i => !flagged.Contains(i)).Select(i => new ObservablePoint(i + 1, dist[i])).ToList(),
                    _outlierRows.Select(i => new ObservablePoint(i + 1, dist[i])).ToList(), "Row");

                BtnRemoveOutliers.Content = $"Remove these {_outlierRows.Length} rows from the data";
                BtnRemoveOutliers.Visibility = _outlierRows.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
                if (result.AnomalyCount > 0)
                    ShowOutlierResult($"⚠ Found {result.AnomalyCount} outliers out of {result.TotalRows} rows (red points in the chart). Nothing is removed yet: click the button above to remove them.", OutlierNote.Found);
                else
                    ShowOutlierResult($"No outliers found: all {result.TotalRows} rows are above the threshold {threshold:G4}. Nothing to remove. Try a larger threshold (for example 0.01) to flag more rows.", OutlierNote.None);
                AnomalyBorder.BringIntoView();
                PrepStatus($"Found {result.AnomalyCount} outliers out of {result.TotalRows} rows. The data is unchanged.");
            }
            catch (Exception ex) { if (resetVersion == _pageResetVersions[1]) PrepStatus("Outlier search error: " + ex.Message); }
        }

        private void RemoveOutliers_Click(object sender, RoutedEventArgs e)
        {
            if (!OutliersCurrent) { BtnRemoveOutliers.Visibility = Visibility.Collapsed; PrepStatus("The data changed since the search: click 'Find outliers' again."); return; }
            if (_outlierRows.Length == 0) return;
            if (string.IsNullOrEmpty(_loadedCsvPath) || !File.Exists(_loadedCsvPath)) { PrepStatus("The data file was not found."); return; }
            try
            {
                var lines = File.ReadAllLines(_loadedCsvPath).Where(l => !string.IsNullOrWhiteSpace(l)).ToArray();
                var rowLines = DataLinesOfRows(lines, _dataset);
                if (rowLines == null) { PrepStatus("The data table no longer matches its file, so rows cannot be removed safely. Re-import the file and try again."); return; }

                var drop = new HashSet<int>(_outlierRows.Select(i => rowLines[i]));
                var kept = Enumerable.Range(0, lines.Length - 1).Where(l => !drop.Contains(l)).ToArray();
                if (kept.Length == 0) { PrepStatus("No rows would remain."); return; }

                string cleanPath = WorkingCopyPath();   // the one working copy, like every other Prepare data step
                File.WriteAllLines(cleanPath, new[] { lines[0] }.Concat(kept.Select(l => lines[l + 1])));

                int removed = drop.Count;
                int before = _dataset.RowCount;
                var removedSet = new HashSet<int>(_outlierRows);
                var dist = _outlierDistances;
                _dataset = MLDataset.LoadCsv(cleanPath);
                _loadedCsvPath = cleanPath;
                AfterRowsRemoved(kept);
                _outlierRows = null; _outlierSource = null; _outlierDistances = null;
                BtnRemoveOutliers.Visibility = Visibility.Collapsed;
                RefreshDataPreview();
                TxtAnomalyReport.Text = $"✅ Removed {removed} outlier rows.\nRows before:  {before}\nRows after:   {_dataset.RowCount}\n\n" + TxtAnomalyReport.Text
                    .Replace("\nNothing has been removed. Click 'Remove these rows from the data' to clean the file.", "");
                ShowOutlierResult($"✅ Removed {removed} outlier rows: {before} rows → {_dataset.RowCount} rows. The data now has {_dataset.RowCount} rows.", OutlierNote.Removed);

                // Show what is left: the remaining rows, renumbered as they are now, with their earlier distances.
                if (dist != null)
                {
                    var left = Enumerable.Range(0, dist.Length).Where(i => !removedSet.Contains(i)).ToList();
                    TxtAnomalyChartTitle.Text = $"After removal: {left.Count} rows remain, {removed} outliers removed (no red points left)";
                    DrawOutlierChart(left.Select((i, k) => new ObservablePoint(k + 1, dist[i])).ToList(), new List<ObservablePoint>(), "Row (after removal)");
                }
                AnomalyBorder.BringIntoView();
                PrepStatus($"✅ Removed {removed} outlier rows from the whole file: {before} → {_dataset.RowCount} rows.\nSaved: {cleanPath}");
            }
            catch (Exception ex) { PrepStatus("Remove outliers error: " + ex.Message); }
        }

        private enum OutlierNote { None, Found, Removed }

        private void ShowOutlierResult(string text, OutlierNote kind)
        {
            var (bg, fg) = kind switch
            {
                OutlierNote.Removed => ("#E3F4E8", "#1E6B34"),
                OutlierNote.Found => ("#FDECEA", "#9B2C22"),
                _ => ("#E8EEF7", "#22345A")
            };
            OutlierResultBox.Background = new System.Windows.Media.SolidColorBrush((System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString(bg));
            TxtOutlierResult.Foreground = new System.Windows.Media.SolidColorBrush((System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString(fg));
            TxtOutlierResult.Text = text;
            OutlierResultBox.Visibility = Visibility.Visible;
        }

        private void DrawOutlierChart(List<ObservablePoint> normal, List<ObservablePoint> outliers, string xName)
        {
            AnomalyChartBorder.Visibility = Visibility.Visible;
            AnomalyChart = ChartInVisiblePanel(AnomalyChart);
            var series = new List<ISeries>
            {
                new ScatterSeries<ObservablePoint>
                {
                    Name = "Normal", GeometrySize = 4, Stroke = null, Fill = new SolidColorPaint(ChartTheme.Navy), Values = normal
                }
            };
            if (outliers.Count > 0)
                series.Add(new ScatterSeries<ObservablePoint>
                {
                    Name = "Outlier", GeometrySize = 7, Stroke = null, Fill = new SolidColorPaint(ChartTheme.Accent), Values = outliers
                });
            AnomalyChart.Series = series.ToArray();
            AnomalyChart.XAxes = new[] { new Axis { Name = xName, NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
            AnomalyChart.YAxes = new[] { new Axis { Name = "Mahalanobis distance", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
        }

        // Data line (0 = first line after the header) of each row of `ds`, found the same way the file was
        // loaded (rows with the right number of cells whose numeric columns all parse). Null if the file
        // does not produce exactly these rows.
        private static int[] DataLinesOfRows(string[] lines, MLDataset ds)
        {
            if (lines.Length < 2 || ds?.SourceIndex == null) return null;
            var headers = CsvText.SplitLine(lines[0]).Select(h => h.Trim('"')).ToArray();
            int width = headers.Length;
            var numeric = ds.SourceIndex;
            if (numeric.Length != ds.ColCount || numeric.Any(j => j < 0 || j >= width)) return null;
            if (!numeric.Select(j => headers[j]).SequenceEqual(ds.Headers)) return null;
            var result = new List<int>();
            for (int i = 1; i < lines.Length; i++)
            {
                var parts = CsvText.SplitLine(lines[i]);
                if (parts.Length != width) continue;
                var nums = new double[numeric.Length];
                bool ok = true;
                for (int k = 0; k < numeric.Length && ok; k++)
                    ok = double.TryParse(parts[numeric[k]], NumberStyles.Any, CultureInfo.InvariantCulture, out nums[k]);
                if (!ok) continue;
                int r = result.Count;
                if (r >= ds.RowCount) return null;
                for (int k = 0; k < nums.Length; k++)
                    if (!(nums[k] == ds.Rows[r][k] || double.IsNaN(nums[k]) && double.IsNaN(ds.Rows[r][k]))) return null;
                result.Add(i - 1);
            }
            return result.Count == ds.RowCount ? result.ToArray() : null;
        }

        // ================ PCA (look only) ================
        private async void ExplorePca_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset == null) { PrepStatus("Load data first!"); return; }
            if (!double.TryParse(TxtPcaValue.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double value) || value <= 0)
            { PrepStatus("Invalid PCA value."); return; }

            int mode = CmbPcaMode.SelectedIndex;
            bool hasTarget = ChkPcaHasTarget.IsChecked == true;
            int resetVersion = _pageResetVersions[1];
            var data = _dataset;
            PrepStatus("Running PCA...");
            try
            {
                var result = await Task.Run(() => PreprocessingEngine.RunPCA(data, mode, value, hasTarget));
                if (resetVersion != _pageResetVersions[1] || !ReferenceEquals(data, _dataset)) return;

                var sb = new StringBuilder();
                sb.AppendLine($"Columns used:          {result.OriginalHeaders.Length}{(hasTarget ? $" (last column '{data.Headers[data.ColCount - 1]}' left out)" : "")}");
                sb.AppendLine($"Components kept:       {result.ComponentsKept}");
                sb.AppendLine($"Variance retained:     {result.VarianceRetained:F2}%");
                sb.AppendLine();
                sb.AppendLine("Eigenvalues:");
                for (int i = 0; i < result.Eigenvalues.Length; i++)
                    sb.AppendLine($"  {(i < result.ComponentsKept ? "✓" : " ")} PC{i + 1}: {result.Eigenvalues[i]:G6}  ({result.ExplainedVarianceRatio[i] * 100:F2}%)");
                if (result.Eigenvectors.Length > 0)
                {
                    sb.AppendLine();
                    sb.AppendLine("Column weights in PC1:");
                    for (int i = 0; i < result.OriginalHeaders.Length; i++)
                        sb.AppendLine($"  {result.OriginalHeaders[i],-15} {result.Eigenvectors[i][0]:F4}");
                }
                sb.AppendLine();
                sb.AppendLine("The data is not changed. To train on principal components, choose PCA on the model page.");
                TxtPcaReport.Text = sb.ToString();
                PcaBorder.Visibility = Visibility.Visible;

                // LiveCharts must measure a visible surface before accepting its first series.
                PcaScreeBorder.Visibility = PcaCumBorder.Visibility = Visibility.Visible;
                PcaScatterBorder.Visibility = result.ComponentsKept >= 2 ? Visibility.Visible : Visibility.Collapsed;
                UpdateLayout();
                await Dispatcher.InvokeAsync(() => { }, System.Windows.Threading.DispatcherPriority.Loaded);
                if (resetVersion != _pageResetVersions[1] || !ReferenceEquals(data, _dataset)) return;
                ScreeChart = ChartInVisiblePanel(ScreeChart);
                CumVarChart = ChartInVisiblePanel(CumVarChart);
                if (result.ComponentsKept >= 2) PcaScatterChart = ChartInVisiblePanel(PcaScatterChart);

                var evr = result.ExplainedVarianceRatio.Select(v => v * 100).ToList();
                int nPc = evr.Count;
                ScreeChart.Series = new ISeries[]
                {
                    new ColumnSeries<double> { Values = evr, Fill = new SolidColorPaint(ChartTheme.Navy), Stroke = null, MaxBarWidth = 30,
                        YToolTipLabelFormatter = p => ChartTheme.Tip(p.Coordinate.PrimaryValue) }
                };
                ScreeChart.XAxes = new[] { new Axis { Labels = Enumerable.Range(1, nPc).Select(i => $"PC{i}").ToList(), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 11 } };
                ScreeChart.YAxes = new[] { new Axis { Name = "Variance %", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };

                // Individual variance bars under a step line of the cumulative variance.
                var cumPct = result.CumulativeVariance.Select(v => v * 100).ToArray();
                var stepPts = new List<ObservablePoint>();
                for (int i = 0; i < nPc; i++)
                {
                    stepPts.Add(new ObservablePoint(i == 0 ? 1 : i + 0.5, cumPct[i]));
                    stepPts.Add(new ObservablePoint(i == nPc - 1 ? nPc : i + 1.5, cumPct[i]));
                }
                double thresh = mode == 0 ? value * 100 : result.VarianceRetained;
                CumVarChart.Series = new ISeries[]
                {
                    new ColumnSeries<ObservablePoint>
                    {
                        Name = "Individual explained variance", Values = evr.Select((v, i) => new ObservablePoint(i + 1, v)).ToList(),
                        Fill = new SolidColorPaint(ChartTheme.Steel), Stroke = null, MaxBarWidth = 30,
                        YToolTipLabelFormatter = p =>
                        {
                            int k = (int)Math.Round(p.Coordinate.SecondaryValue) - 1;
                            return $"PC{k + 1}: {p.Coordinate.PrimaryValue:F2}%  (cumulative {(k >= 0 && k < nPc ? cumPct[k] : double.NaN):F2}%)";
                        }
                    },
                    new LineSeries<ObservablePoint>
                    {
                        Name = "Cumulative explained variance", Values = stepPts, Fill = null,
                        Stroke = new SolidColorPaint(ChartTheme.Navy, 2), GeometrySize = 0, LineSmoothness = 0, IsHoverable = false
                    },
                    new LineSeries<ObservablePoint>
                    {
                        Name = "Threshold", Values = new List<ObservablePoint> { new(0.5, thresh), new(nPc + 0.5, thresh) }, Fill = null,
                        Stroke = new SolidColorPaint(ChartTheme.Accent, 1.5f) { PathEffect = new LiveChartsCore.SkiaSharpView.Painting.Effects.DashEffect(new float[] { 6, 4 }) },
                        GeometrySize = 0, LineSmoothness = 0, IsHoverable = false
                    }
                };
                CumVarChart.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;
                CumVarChart.XAxes = new[] { new Axis { Name = "Principal component", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10,
                    MinLimit = 0.5, MaxLimit = nPc + 0.5, MinStep = 1, ForceStepToMin = true,
                    Labeler = v => Math.Abs(v - Math.Round(v)) < 1e-6 && v >= 1 && v <= nPc ? $"{v:0}" : "" } };
                CumVarChart.YAxes = new[] { new Axis { Name = "Explained variance %", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, MinLimit = 0, MaxLimit = 105 } };

                if (result.ComponentsKept >= 2)
                {
                    var flagged = OutliersCurrent ? new HashSet<int>(_outlierRows) : new HashSet<int>();
                    var proj = result.ProjectedData;
                    var series = new List<ISeries>
                    {
                        new ScatterSeries<ObservablePoint>
                        {
                            Name = "Rows", GeometrySize = 4, Stroke = null, Fill = new SolidColorPaint(ChartTheme.Blue),
                            Values = Enumerable.Range(0, proj.Length).Where(i => !flagged.Contains(i)).Select(i => new ObservablePoint(proj[i][0], proj[i][1])).ToList()
                        }
                    };
                    if (flagged.Count > 0)
                        series.Add(new ScatterSeries<ObservablePoint>
                        {
                            Name = "Outliers", GeometrySize = 7, Stroke = null, Fill = new SolidColorPaint(ChartTheme.Accent),
                            Values = flagged.Where(i => i < proj.Length).Select(i => new ObservablePoint(proj[i][0], proj[i][1])).ToList()
                        });
                    PcaScatterChart.Series = series.ToArray();
                    PcaScatterChart.XAxes = new[] { new Axis { Name = "PC1", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
                    PcaScatterChart.YAxes = new[] { new Axis { Name = "PC2", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
                }
                PrepStatus($"PCA shown: {result.ComponentsKept} components keep {result.VarianceRetained:F1}% of the variance. The data is unchanged.");
            }
            catch (Exception ex) { if (resetVersion == _pageResetVersions[1]) PrepStatus("PCA error: " + ex.Message); }
        }
    }
}
