using ArchiAI.ML;
using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using LiveChartsCore.SkiaSharpView.WPF;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace ArchiAI.Views
{
    // Prepare data → "Skewness check": the skewness of every numeric column of the CURRENT data (after removed
    // columns, encoding, filled values, ...), recomputed after every change. Highly skewed columns are red and get
    // a suggested transform (log, square root, Box-Cox, ...). Ticked columns are transformed in the working copy,
    // so every model page uses the transformed values; the new column is renamed, e.g. price -> log_price.
    // No leakage: only transforms without anything learned from the data (log, √, ∛, 1/x, x²) are written into
    // the data. Box-Cox and Yeo-Johnson learn λ, so they are NOT written here: they are handed to every model page,
    // which fits λ on its training rows (each fold) and applies it unchanged to validation, test and new rows.
    public partial class MLView
    {
        private static readonly SolidColorBrush SkewHighBrush = Frozen(0xB4, 0x23, 0x18);
        private static readonly SolidColorBrush SkewHighBack = Frozen(0xFD, 0xEC, 0xEA);
        private static readonly SolidColorBrush SkewModerateBrush = Frozen(0xA1, 0x62, 0x07);
        private static readonly SolidColorBrush SkewModerateBack = Frozen(0xFE, 0xF6, 0xE4);
        private static readonly SolidColorBrush SkewOkBrush = Frozen(0x2F, 0x6B, 0x3A);
        private static readonly SolidColorBrush SkewMutedBrush = Frozen(0x64, 0x74, 0x8B);
        private static readonly SolidColorBrush SkewSelectedBack = Frozen(0xE9, 0xEE, 0xF6);

        private sealed class SkewRow
        {
            public SkewColumn Column;
            public CheckBox Apply;
            public ComboBox Choice;
            public TextBlock After;
            public Border Host;
        }

        private readonly List<SkewRow> _skewRows = new();
        private readonly List<string> _appliedTransforms = new();
        // Box-Cox / Yeo-Johnson columns, fitted on the training rows of each model (column name → kind).
        private readonly Dictionary<string, SkewTransformKind> _powerColumns = new(StringComparer.OrdinalIgnoreCase);
        private int _skewVersion;
        private string _skewSelected;

        private static SolidColorBrush Frozen(byte r, byte g, byte b)
        {
            var brush = new SolidColorBrush(Color.FromRgb(r, g, b));
            brush.Freeze();
            return brush;
        }

        private HashSet<string> CategoryCodeColumns() =>
            new HashSet<string>(_encodingMaps.Keys.Concat(_oneHotSources.Keys), StringComparer.OrdinalIgnoreCase);

        // Recomputes the table for the current data. Called after import and after every Prepare data step.
        private async void RefreshSkewness()
        {
            if (SkewBorder == null) return;
            int version = ++_skewVersion;
            var ds = _dataset;
            if (ds == null || ds.ColCount == 0)
            {
                SkewBorder.Visibility = Visibility.Collapsed;
                return;
            }
            TxtSkewTitle.Text = "Skewness check — computing…";
            SkewBorder.Visibility = Visibility.Visible;
            var skip = CategoryCodeColumns();
            List<SkewColumn> columns;
            try { columns = await Task.Run(() => SkewTransforms.Analyze(ds, skip)); }
            catch (Exception ex) { if (version == _skewVersion) TxtSkewTitle.Text = "Skewness check — error: " + ex.Message; return; }
            if (version != _skewVersion || !ReferenceEquals(ds, _dataset)) return;   // the data changed meanwhile
            ShowSkewness(columns);
        }

        private void ShowSkewness(List<SkewColumn> columns)
        {
            _skewRows.Clear();
            SkewTable.Children.Clear();
            SkewTable.Children.Add(SkewHeaderRow());
            foreach (var col in columns) SkewTable.Children.Add(BuildSkewRow(col));

            int high = columns.Count(c => c.SkipReason == null && c.Level == SkewLevel.High);
            int moderate = columns.Count(c => c.SkipReason == null && c.Level == SkewLevel.Moderate);
            TxtSkewTitle.Text = $"Skewness check — current data ({columns.Count} numeric columns)";
            TxtSkewSummary.Text = high + moderate == 0
                ? "✓ No skewed columns: every column is roughly symmetric (|skewness| < 0.5)."
                : $"{high} highly skewed column(s) (red, |skewness| ≥ 1) and {moderate} moderately skewed (amber, 0.5 – 1). " +
                  "Red columns with a helpful transform are ticked. Choose another transform in the list if you prefer, then press Apply.";
            TxtSkewSummary.Foreground = high > 0 ? SkewHighBrush : moderate > 0 ? SkewModerateBrush : SkewOkBrush;
            var lines = new List<string>();
            if (_appliedTransforms.Count > 0)
                lines.Add("Applied to the data:\n" + string.Join("\n", _appliedTransforms.Select(a => "  • " + a)));
            if (_powerColumns.Count > 0)
                lines.Add("Fitted inside every model on its training rows (λ learned there, not from the whole file):\n" +
                          string.Join("\n", _powerColumns.OrderBy(p => p.Key).Select(p => $"  • {(p.Value == SkewTransformKind.BoxCox ? "Box-Cox" : "Yeo-Johnson")}({p.Key})")));
            TxtSkewApplied.Text = string.Join("\n\n", lines);
            TxtSkewApplied.Visibility = lines.Count == 0 ? Visibility.Collapsed : Visibility.Visible;
            BtnSkewClearPower.Visibility = _powerColumns.Count == 0 ? Visibility.Collapsed : Visibility.Visible;

            var show = _skewRows.FirstOrDefault(r => r.Column.Name == _skewSelected)
                       ?? _skewRows.Where(r => r.Column.SkipReason == null).OrderByDescending(r => Math.Abs(r.Column.Skew)).FirstOrDefault();
            SelectSkewRow(show);
        }

        private static Grid SkewGrid()
        {
            var g = new Grid();
            foreach (var w in new[] { 28.0, 170, 80, 90, 230, 80 })
                g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(w) });
            return g;
        }

        private static TextBlock SkewCell(string text, int column, Brush fg = null, bool bold = false)
        {
            var t = new TextBlock
            {
                Text = text, FontSize = 12, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(4, 0, 4, 0),
                Foreground = fg ?? new SolidColorBrush(Color.FromRgb(0x17, 0x2B, 0x45)), TextTrimming = TextTrimming.CharacterEllipsis,
                FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal
            };
            Grid.SetColumn(t, column);
            return t;
        }

        private static UIElement SkewHeaderRow()
        {
            var g = SkewGrid();
            string[] names = { "", "Column", "Skewness", "Level", "Suggested transform (skewness after)", "After" };
            for (int i = 0; i < names.Length; i++)
                g.Children.Add(SkewCell(names[i], i, new SolidColorBrush(Color.FromRgb(0x22, 0x34, 0x5A)), true));
            return new Border { Child = g, Padding = new Thickness(2, 5, 2, 5), Background = new SolidColorBrush(Color.FromRgb(0xE2, 0xE7, 0xEF)) };
        }

        private static string Num(double v) => double.IsFinite(v) ? v.ToString("0.00", CultureInfo.InvariantCulture) : "–";

        private UIElement BuildSkewRow(SkewColumn col)
        {
            var g = SkewGrid();
            var row = new SkewRow { Column = col };
            bool skipped = col.SkipReason != null;
            Brush levelFg = skipped ? SkewMutedBrush
                : col.Level == SkewLevel.High ? SkewHighBrush
                : col.Level == SkewLevel.Moderate ? SkewModerateBrush : SkewOkBrush;
            string level = skipped ? col.SkipReason
                : col.Level == SkewLevel.High ? (col.Skew > 0 ? "high (right)" : "high (left)")
                : col.Level == SkewLevel.Moderate ? (col.Skew > 0 ? "moderate (right)" : "moderate (left)") : "symmetric";

            g.Children.Add(SkewCell(col.Name, 1, null, col.Level == SkewLevel.High && !skipped));
            g.Children.Add(SkewCell(Num(col.Skew), 2, levelFg, col.Level == SkewLevel.High && !skipped));
            g.Children.Add(SkewCell(level, 3, levelFg));
            row.After = SkewCell("", 5);
            g.Children.Add(row.After);

            if (!skipped && _powerColumns.TryGetValue(col.Name, out var pending))
                g.Children.Add(SkewCell($"✓ {(pending == SkewTransformKind.BoxCox ? "Box-Cox" : "Yeo-Johnson")} inside the models (λ from training rows)", 4, SkewOkBrush));
            else if (!skipped && col.Level != SkewLevel.Symmetric)
            {
                if (col.Recommended == null)
                    g.Children.Add(SkewCell("No transform makes it more symmetric.", 4, SkewMutedBrush));
                else
                {
                    row.Apply = new CheckBox { IsChecked = col.Level == SkewLevel.High, VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(4, 0, 0, 0),
                                               ToolTip = "Tick to transform this column when you press Apply" };
                    Grid.SetColumn(row.Apply, 0);
                    g.Children.Add(row.Apply);

                    row.Choice = new ComboBox { FontSize = 12, Margin = new Thickness(2, 1, 6, 1), Background = new SolidColorBrush(Color.FromRgb(0xF1, 0xF5, 0xF9)) };
                    var ordered = new[] { col.Recommended }.Concat(col.Candidates.Where(t => t != col.Recommended).OrderBy(t => Math.Abs(t.SkewAfter)));
                    foreach (var t in ordered)
                        row.Choice.Items.Add(new ComboBoxItem { Content = $"{t.Label}   ({Num(t.SkewAfter)})" + (t == col.Recommended ? "  ★ suggested" : ""), Tag = t });
                    row.Choice.SelectedIndex = 0;
                    row.Choice.SelectionChanged += (_, _) => { UpdateSkewAfter(row); SelectSkewRow(row); };
                    Grid.SetColumn(row.Choice, 4);
                    g.Children.Add(row.Choice);
                    UpdateSkewAfter(row);
                }
            }
            else if (!skipped)
                g.Children.Add(SkewCell("✓ no change needed", 4, SkewOkBrush));

            row.Host = new Border { Child = g, Padding = new Thickness(2, 3, 2, 3), BorderBrush = new SolidColorBrush(Color.FromRgb(0xE2, 0xE7, 0xEF)),
                                    BorderThickness = new Thickness(0, 0, 0, 1), Cursor = Cursors.Hand, Tag = row };
            row.Host.Background = RowBack(row, false);
            row.Host.MouseLeftButtonUp += (_, _) => SelectSkewRow(row);
            _skewRows.Add(row);
            return row.Host;
        }

        private static Brush RowBack(SkewRow row, bool selected) =>
            selected ? SkewSelectedBack
            : row.Column.SkipReason != null ? Brushes.White
            : row.Column.Level == SkewLevel.High ? SkewHighBack
            : row.Column.Level == SkewLevel.Moderate ? SkewModerateBack : Brushes.White;

        private static ColumnTransform ChosenTransform(SkewRow row) => (row.Choice?.SelectedItem as ComboBoxItem)?.Tag as ColumnTransform;

        private static void UpdateSkewAfter(SkewRow row)
        {
            var t = ChosenTransform(row);
            if (t == null) { row.After.Text = ""; return; }
            row.After.Text = Num(t.SkewAfter);
            var level = SkewTransforms.LevelOf(t.SkewAfter);
            row.After.Foreground = level == SkewLevel.High ? SkewHighBrush : level == SkewLevel.Moderate ? SkewModerateBrush : SkewOkBrush;
            row.After.FontWeight = FontWeights.SemiBold;
        }

        // Before / after histograms of the clicked column.
        private void SelectSkewRow(SkewRow row)
        {
            foreach (var r in _skewRows) r.Host.Background = RowBack(r, r == row);
            if (row == null || _dataset == null) { SkewHistPanel.Visibility = Visibility.Collapsed; return; }
            _skewSelected = row.Column.Name;
            int col = Array.IndexOf(_dataset.Headers, row.Column.Name);
            if (col < 0) { SkewHistPanel.Visibility = Visibility.Collapsed; return; }
            var values = SkewTransforms.ColumnValues(_dataset, col);
            var t = ChosenTransform(row);
            SkewHistBefore.Content = SkewHistogram(values);
            TxtSkewHistBefore.Text = $"{row.Column.Name} — now (skewness {Num(row.Column.Skew)})";
            if (t != null)
            {
                SkewHistAfter.Content = SkewHistogram(values.Select(t.Apply).Where(double.IsFinite).ToArray());
                TxtSkewHistAfter.Text = $"{t.ColumnName(row.Column.Name)} = {t.Formula}  (skewness {Num(t.SkewAfter)})";
                SkewHistAfterPanel.Visibility = Visibility.Visible;
            }
            else SkewHistAfterPanel.Visibility = Visibility.Collapsed;
            SkewHistPanel.Visibility = Visibility.Visible;
        }

        // A new chart every time: LiveCharts charts shown from a collapsed panel can stay empty otherwise.
        private static CartesianChart SkewHistogram(double[] values)
        {
            var chart = new CartesianChart { Height = 170, TooltipPosition = LiveChartsCore.Measure.TooltipPosition.Hidden };
            if (values.Length == 0) return chart;
            double min = values.Min(), max = values.Max();
            int bins = 20;
            double width = max > min ? (max - min) / bins : 1;
            var counts = new double[bins];
            foreach (var v in values) counts[Math.Min(bins - 1, (int)((v - min) / width))]++;
            chart.Series = new ISeries[]
            {
                new ColumnSeries<double> { Values = counts, Fill = new SolidColorPaint(ChartTheme.Navy), Stroke = null, MaxBarWidth = 40, Padding = 1 }
            };
            chart.XAxes = new[]
            {
                new Axis
                {
                    Labels = Enumerable.Range(0, bins).Select(i => (min + i * width).ToString("G3", CultureInfo.InvariantCulture)).ToArray(),
                    LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 9, LabelsRotation = 45
                }
            };
            chart.YAxes = new[] { new Axis { LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 9, MinLimit = 0 } };
            return chart;
        }

        // Writes the ticked transforms into the working copy and reloads it, so every page uses the new values.
        private void ApplySkewTransforms_Click(object sender, RoutedEventArgs e)
        {
            if (string.IsNullOrEmpty(_loadedCsvPath) || !File.Exists(_loadedCsvPath)) { PrepStatus("⚠ Load a CSV file first from the Data tab!"); return; }
            var chosen = _skewRows.Where(r => r.Apply?.IsChecked == true && ChosenTransform(r) != null)
                                  .Select(r => (r.Column.Name, Transform: ChosenTransform(r))).ToList();
            if (chosen.Count == 0) { PrepStatus("Tick one or more columns in the Skewness check table first."); return; }
            try
            {
                var lines = File.ReadAllLines(_loadedCsvPath).Where(l => !string.IsNullOrWhiteSpace(l)).ToArray();
                var headers = CsvText.SplitLine(lines[0]).Select(h => h.Trim('"')).ToArray();
                var jobs = new List<(int Index, ColumnTransform Transform, string NewName)>();
                foreach (var (name, t) in chosen)
                {
                    int j = Array.FindIndex(headers, h => string.Equals(h, name, StringComparison.Ordinal));
                    if (j < 0) continue;
                    string newName = t.ColumnName(name);
                    for (int k = 2; headers.Contains(newName, StringComparer.OrdinalIgnoreCase); k++) newName = t.ColumnName(name) + "_" + k;
                    jobs.Add((j, t, newName));
                }
                if (jobs.Count == 0) { PrepStatus("The ticked columns are not in the current data any more. Check the table again."); return; }

                // Box-Cox / Yeo-Johnson learn λ: never written into the data, fitted on each model's training rows instead.
                var power = jobs.Where(j => j.Transform.IsFittedPower).ToList();
                foreach (var job in power) _powerColumns[headers[job.Index]] = job.Transform.Kind;
                jobs = jobs.Where(j => !j.Transform.IsFittedPower).ToList();
                PushPowerColumns();
                if (jobs.Count == 0)
                {
                    RefreshSkewness();
                    PrepStatus($"✅ {string.Join(", ", power.Select(j => headers[j.Index]))}: {(power.Count == 1 ? "it gets" : "they get")} a Box-Cox / Yeo-Johnson transform inside every model. " +
                               "λ is learned from the training rows only (each fold), so nothing leaks from the test rows. The data file is not changed.");
                    return;
                }

                var newHeaders = (string[])headers.Clone();
                foreach (var job in jobs) newHeaders[job.Index] = job.NewName;
                string outPath = WorkingCopyPath();
                var output = new List<string>(lines.Length) { CsvText.JoinLine(newHeaders) };
                for (int i = 1; i < lines.Length; i++)
                {
                    var row = CsvText.SplitLine(lines[i], headers.Length);
                    foreach (var job in jobs)
                        if (job.Index < row.Length) row[job.Index] = SkewTransforms.ApplyToCell(job.Transform, row[job.Index]);
                    output.Add(CsvText.JoinLine(row));
                }
                File.WriteAllLines(outPath, output);

                foreach (var job in jobs)
                    _appliedTransforms.Add($"{job.NewName} = {job.Transform.FormulaOf(headers[job.Index])}  (skewness {Num(_skewRows.First(r => r.Column.Name == headers[job.Index]).Column.Skew)} → {Num(job.Transform.SkewAfter)})");
                string done = string.Join(", ", jobs.Select(j => $"{headers[j.Index]} → {j.NewName}"));
                _skewSelected = jobs[0].NewName;
                _dataset = MLDataset.LoadCsv(outPath);
                _loadedCsvPath = outPath;
                RefreshDataPreview();
                ShowPreparedPreview("transforming " + done);
                PrepStatus($"✅ Transformed {jobs.Count} column(s): {done}. Models now use the transformed values. " +
                           (power.Count > 0 ? $"Box-Cox / Yeo-Johnson for {string.Join(", ", power.Select(j => headers[j.Index]))} will be fitted on the training rows of each model. " : "") +
                           $"If the target was transformed, its predictions and errors are in the new units.\nSaved: {outPath}");
            }
            catch (Exception ex) { PrepStatus("Transform error: " + ex.Message); }
        }

        // Hands the Box-Cox / Yeo-Johnson columns to every model page (their "Anomalies and PCA" panel shows them).
        private void PushPowerColumns()
        {
            foreach (var panel in new[] { LinPrep, PolyPrep, AdvPrep, ClsPrep, ClustPrep })
                if (panel != null) panel.PowerColumns = _powerColumns;
        }

        private void ClearPowerTransforms_Click(object sender, RoutedEventArgs e)
        {
            _powerColumns.Clear();
            PushPowerColumns();
            RefreshSkewness();
            PrepStatus("Box-Cox / Yeo-Johnson transforms removed: the models use the columns as they are.");
        }

        private void SkewCheck_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset == null) { PrepStatus("Load data first!"); return; }
            RefreshSkewness();
            Dispatcher.BeginInvoke(new Action(() => SkewBorder.BringIntoView()), System.Windows.Threading.DispatcherPriority.Loaded);
        }
    }
}
