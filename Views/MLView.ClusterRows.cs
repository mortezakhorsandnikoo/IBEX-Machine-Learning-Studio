using ArchiAI.ML;
using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using LiveChartsCore.SkiaSharpView.WPF;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Data;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace ArchiAI.Views
{
    // After a clustering run: every row with its cluster (coloured like the chart), a filter by cluster,
    // a per-cluster summary, and for K-Modes a category profile chart instead of the numeric PC1/PC2 map.
    public partial class MLView
    {
        private const int ClustRowsMax = 20000;
        private DataTable _clustRowsTable;
        // Taken when the run starts: the data clustered and the file row number of each clustered row.
        private MLDataset _clustRunData;
        private int[] _clustRunOrigin;

        private void CaptureClustRows(MLDataset ds, bool categorical)
        {
            _clustRunData = ds;
            _clustRunOrigin = categorical ? _heldOut.OriginalRowsForRawRows(ds) : _heldOut.OriginalRowsForRows(ds);
        }

        // Cells of the prepared file (text columns included) for each clustered row.
        private string[][] ClusteredRawRows(ClusterResult r, MLDataset ds)
        {
            if (ds?.RawRows == null) return null;
            if (r.Modes != null) return ds.RawRows.Length == r.Labels.Length ? ds.RawRows : null;
            if (ds.RowLine == null || ds.RawLine == null || ds.RowCount != r.Labels.Length) return null;
            var rawOfLine = new Dictionary<int, int>();
            for (int i = 0; i < ds.RawLine.Length; i++) rawOfLine[ds.RawLine[i]] = i;
            return ds.RowLine.Select(l => rawOfLine.TryGetValue(l, out int i) ? ds.RawRows[i] : null).ToArray();
        }

        private static string ClusterName(int label) => label < 0 ? "noise" : "C" + label.ToString(CultureInfo.InvariantCulture);

        // Binding-safe, unique column names (a dot, slash, bracket or parenthesis would break the grid's bindings).
        private static string SafeColumn(DataTable t, string name)
        {
            var s = new string((string.IsNullOrWhiteSpace(name) ? "Column" : name).Select(c => "./[]()".IndexOf(c) >= 0 ? '_' : c).ToArray());
            string unique = s;
            for (int k = 2; t.Columns.Contains(unique); k++) unique = s + "_" + k;
            return unique;
        }

        private void ShowClusterRows()
        {
            var r = _clustResult; var ds = _clustRunData;
            if (r?.Labels == null || ds == null) { HideClusterRows(); return; }
            var raw = ClusteredRawRows(r, ds);
            var headers = ds.AllHeaders ?? ds.Headers;
            int n = r.Labels.Length;

            var t = new DataTable();
            t.Columns.Add("Cluster", typeof(string));
            t.Columns.Add("ClusterId", typeof(int));   // hidden; sorts the clusters in order
            bool hasOrigin = _clustRunOrigin != null && _clustRunOrigin.Length == n;
            t.Columns.Add("Row in file", typeof(int));
            var truthCols = (_clustTruth ?? new Dictionary<string, string[]>()).Where(kv => kv.Value.Length == n).ToList();
            var truthNames = truthCols.Select(kv => SafeColumn(t, kv.Key + " (kept aside)")).ToList();
            foreach (var name in truthNames) t.Columns.Add(name);
            var dataNames = new List<string>();
            int width = raw != null ? headers.Length : ds.ColCount;
            for (int j = 0; j < width; j++) { string c = SafeColumn(t, raw != null ? headers[j] : ds.Headers[j]); dataNames.Add(c); t.Columns.Add(c); }

            var order = Enumerable.Range(0, n).OrderBy(i => r.Labels[i] < 0 ? int.MaxValue : r.Labels[i]).ThenBy(i => hasOrigin ? _clustRunOrigin[i] : i).Take(ClustRowsMax).ToArray();
            t.BeginLoadData();
            foreach (int i in order)
            {
                var cells = new object[t.Columns.Count];
                cells[0] = ClusterName(r.Labels[i]); cells[1] = r.Labels[i] < 0 ? int.MaxValue : r.Labels[i];
                cells[2] = hasOrigin ? _clustRunOrigin[i] : i + 1;
                for (int c = 0; c < truthCols.Count; c++) cells[3 + c] = truthCols[c].Value[i];
                int off = 3 + truthCols.Count;
                for (int j = 0; j < width; j++)
                    cells[off + j] = raw != null ? (raw[i] != null && j < raw[i].Length ? raw[i][j] : "")
                                                 : ds.Rows[i][j].ToString("G6", CultureInfo.InvariantCulture);
                t.Rows.Add(cells);
            }
            t.EndLoadData();
            _clustRowsTable = t;

            var choices = new List<string> { "All clusters" };
            choices.AddRange(r.Labels.Distinct().OrderBy(l => l < 0 ? int.MaxValue : l).Select(l => $"{ClusterName(l)}  ({r.Labels.Count(x => x == l)} rows)"));
            CmbClustRowsFilter.SelectionChanged -= ClustRowsFilter_Changed;
            CmbClustRowsFilter.ItemsSource = choices;
            CmbClustRowsFilter.SelectedIndex = 0;
            CmbClustRowsFilter.SelectionChanged += ClustRowsFilter_Changed;
            ClustRowsGrid.AutoGeneratingColumn -= HideClusterIdColumn;
            ClustRowsGrid.AutoGeneratingColumn += HideClusterIdColumn;
            ClustRowsGrid.ItemsSource = t.DefaultView;
            TxtClustRowsInfo.Text = (hasOrigin ? "‘Row in file’ is the row number in the imported file. " : "") +
                (raw != null ? "Values are those of the prepared data the clustering used (after the Preprocessing steps). " : "Values are the numeric columns the clustering used. ") +
                (truthCols.Count > 0 ? "Columns marked (kept aside) were removed in Preprocessing and were not used for clustering. " : "") +
                (n > ClustRowsMax ? $"Only the first {ClustRowsMax} of {n} rows are listed. " : "") +
                "Click a column header to sort; pick a cluster above to see only its rows.";
            ClustRowsBorder.Visibility = Visibility.Visible;

            ShowClusterSummary(r, ds, raw, headers);
            ShowClusterProfile(r);
        }

        private void HideClusterIdColumn(object sender, DataGridAutoGeneratingColumnEventArgs e)
        {
            if (e.PropertyName == "ClusterId") e.Cancel = true;
        }

        private void HideClusterRows()
        {
            if (ClustRowsBorder == null) return;
            _clustRowsTable = null;
            ClustRowsGrid.ItemsSource = null; ClustSummaryGrid.ItemsSource = null;
            ClustRowsBorder.Visibility = ClustSummaryBorder.Visibility = ClustProfileBorder.Visibility = Visibility.Collapsed;
            ClustScatterBorder.Visibility = Visibility.Visible;
        }

        private void ClustRowsFilter_Changed(object sender, SelectionChangedEventArgs e)
        {
            if (_clustRowsTable == null || _clustResult == null) return;
            int idx = CmbClustRowsFilter.SelectedIndex;
            var ids = _clustResult.Labels.Distinct().OrderBy(l => l < 0 ? int.MaxValue : l).ToArray();
            _clustRowsTable.DefaultView.RowFilter = idx <= 0 || idx > ids.Length ? "" : $"Cluster = '{ClusterName(ids[idx - 1])}'";
        }

        // Each row is tinted with its cluster's chart colour.
        private void ClustRowsGrid_LoadingRow(object sender, DataGridRowEventArgs e)
        {
            if (e.Row.Item is not DataRowView v || !v.Row.Table.Columns.Contains("Cluster")) return;
            string name = v["Cluster"] as string;
            string hex = name == null || !name.StartsWith("C") || !int.TryParse(name.Substring(1), out int id) ? ChartTheme.NoiseHex : ClustPalette[id % ClustPalette.Length];
            var c = (Color)ColorConverter.ConvertFromString(hex);
            e.Row.Background = new SolidColorBrush(Color.FromArgb(0x40, c.R, c.G, c.B));
        }

        // One row per cluster: size, majority kept-aside class, and the mean (numeric) or mode (categories) of each column.
        private void ShowClusterSummary(ClusterResult r, MLDataset ds, string[][] raw, string[] headers)
        {
            var t = new DataTable();
            t.Columns.Add("Cluster"); t.Columns.Add("Rows", typeof(int)); t.Columns.Add("Share %");
            var ids = r.Labels.Distinct().OrderBy(l => l < 0 ? int.MaxValue : l).ToArray();
            int n = r.Labels.Length;
            string truthName = SelectedTruthColumn();
            string[] truth = truthName != null && _clustTruth != null && _clustTruth.TryGetValue(truthName, out var tv) && tv.Length == n ? tv : null;
            string truthCol = truth != null ? SafeColumn(t, "Most common " + truthName) : null;
            if (truthCol != null) t.Columns.Add(truthCol);
            bool medoids = r.MedoidRows != null;
            if (medoids) t.Columns.Add("Medoid row in file", typeof(int));

            string[] cols; Func<int[], int, string> value;
            if (r.Modes != null && raw != null)
            {
                // K-Modes: most frequent category of each clustering column, with its share in the cluster.
                cols = r.CategoryColumns;
                var idx = cols.Select(c => Array.IndexOf(headers, c)).ToArray();
                value = (rows, j) =>
                {
                    if (idx[j] < 0) return "";
                    var top = rows.GroupBy(i => ClusteringEngine.CategoryKey(raw[i][idx[j]])).OrderByDescending(g => g.Count()).First();
                    return $"{top.Key} ({100.0 * top.Count() / rows.Length:0}%)";
                };
                TxtClustSummaryInfo.Text = "For each clustering column: the most common category in the cluster and its share.";
            }
            else
            {
                cols = ds.Headers;
                value = (rows, j) => rows.Average(i => ds.Rows[i][j]).ToString("G5", CultureInfo.InvariantCulture);
                TxtClustSummaryInfo.Text = "Mean of each numeric column in the cluster, in the units of the prepared data (before the optional standardization).";
            }
            var colNames = cols.Select(c => SafeColumn(t, c)).ToList();
            foreach (var c in colNames) t.Columns.Add(c);

            for (int k = 0; k < ids.Length; k++)
            {
                var rows = Enumerable.Range(0, n).Where(i => r.Labels[i] == ids[k]).ToArray();
                var row = t.NewRow();
                row["Cluster"] = ClusterName(ids[k]); row["Rows"] = rows.Length;
                row["Share %"] = (100.0 * rows.Length / n).ToString("0.0", CultureInfo.InvariantCulture);
                if (truthCol != null)
                {
                    var top = rows.Select(i => truth[i]).Where(v => !CsvText.IsMissingToken(v)).GroupBy(v => v.Trim()).OrderByDescending(g => g.Count()).FirstOrDefault();
                    row[truthCol] = top == null ? "" : $"{top.Key} ({100.0 * top.Count() / rows.Length:0}%)";
                }
                if (medoids && ids[k] >= 0 && ids[k] < r.MedoidRows.Length)
                {
                    int m = r.MedoidRows[ids[k]];
                    row["Medoid row in file"] = _clustRunOrigin != null && m < _clustRunOrigin.Length ? _clustRunOrigin[m] : m + 1;
                }
                if (ids[k] >= 0 || r.Modes == null)
                    for (int j = 0; j < cols.Length; j++) row[colNames[j]] = value(rows, j);
                t.Rows.Add(row);
            }
            ClustSummaryGrid.ItemsSource = t.DefaultView;
            ClustSummaryBorder.Visibility = Visibility.Visible;
        }

        // K-Modes: category counts of one column per cluster; the numeric PC1/PC2 scatter is hidden.
        private void ShowClusterProfile(ClusterResult r)
        {
            bool categorical = r.Modes != null;
            ClustScatterBorder.Visibility = categorical ? Visibility.Collapsed : Visibility.Visible;
            ClustProfileBorder.Visibility = categorical ? Visibility.Visible : Visibility.Collapsed;
            if (!categorical) { ClustScatter = FreshChart(ClustScatter, false); return; }
            CmbClustProfileColumn.SelectionChanged -= ClustProfileColumn_Changed;
            CmbClustProfileColumn.ItemsSource = r.CategoryColumns;
            CmbClustProfileColumn.SelectedIndex = 0;
            CmbClustProfileColumn.SelectionChanged += ClustProfileColumn_Changed;
            DrawClusterProfile();
        }

        private void ClustProfileColumn_Changed(object sender, SelectionChangedEventArgs e) => DrawClusterProfile();

        private void DrawClusterProfile()
        {
            var r = _clustResult; var raw = r == null ? null : ClusteredRawRows(r, _clustRunData);
            string column = CmbClustProfileColumn.SelectedItem as string;
            var headers = _clustRunData?.AllHeaders;
            int j = column == null || headers == null ? -1 : Array.IndexOf(headers, column);
            ClustProfileChart = FreshChart(ClustProfileChart, false);
            if (r?.Modes == null || raw == null || j < 0) { ClustProfileChart.Series = Array.Empty<ISeries>(); return; }
            var keys = raw.Select(row => ClusteringEngine.CategoryKey(row[j])).ToArray();
            var cats = keys.GroupBy(k => k).OrderByDescending(g => g.Count()).Select(g => g.Key).Take(30).ToList();
            var ids = r.Labels.Distinct().OrderBy(l => l).ToArray();
            ClustProfileChart.Series = ids.Select(id => (ISeries)new ColumnSeries<double>
            {
                Name = ClusterName(id),
                Values = cats.Select(cat => (double)Enumerable.Range(0, keys.Length).Count(i => r.Labels[i] == id && keys[i] == cat)).ToList(),
                Fill = new SolidColorPaint(SKColor.Parse(ClustPalette[id % ClustPalette.Length])), Stroke = null, MaxBarWidth = 22
            }).ToArray();
            ClustProfileChart.XAxes = new[] { new Axis { Labels = cats, Name = column, LabelsRotation = cats.Count > 8 ? 30 : 0, NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
            ClustProfileChart.YAxes = new[] { new Axis { Name = "Rows", MinLimit = 0, NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
            ClustProfileChart.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;
        }
    }
}
