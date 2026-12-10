using ArchiAI.ML;
using System;
using System.Collections.Generic;
using System.Data;
using System.IO;
using System.Linq;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace ArchiAI.Views
{
    // Data page preview/info for datasets that contain text columns, and the Preprocessing
    // "Text columns & Encoding" tools that remove or encode them.
    public partial class MLView
    {
        private string _importedPath;   // file chosen by the user; the Data page always shows it
        // Label-encoding mapping of every encoded column (column name -> text value -> code).
        private readonly Dictionary<string, Dictionary<string, int>> _encodingMaps = new(StringComparer.OrdinalIgnoreCase);
        // One-hot columns made by the encoder: new column -> (source column, category it marks with 1).
        private readonly Dictionary<string, (string Source, string Category)> _oneHotSources = new(StringComparer.OrdinalIgnoreCase);

        // Fills the Data page grid with the imported file exactly as it is (text included).
        private void ShowOriginalPreview(MLDataset ds)
        {
            _importedPath = _loadedCsvPath;
            DataPreview.ItemsSource = PreviewTable(ds, 500).DefaultView;
        }

        // Preprocessing preview of the current prepared file, refreshed right after Encode or Remove columns.
        private void ShowPreparedPreview(string afterStep)
        {
            var ds = _dataset;
            if (ds == null) return;
            EncoderGrid.ItemsSource = PreviewTable(ds, 200).DefaultView;
            TxtEncoderPreviewTitle.Text = $"Data Preview — after {afterStep}  ({ds.RawRows.Length} rows × {ds.AllHeaders.Length} columns)";
            EncoderPreviewBorder.Visibility = Visibility.Visible;
            // Scroll the results panel so the updated table is visible at once.
            Dispatcher.BeginInvoke(new Action(() => EncoderPreviewBorder.BringIntoView()),
                                   System.Windows.Threading.DispatcherPriority.Loaded);
        }

        // All columns (text included) of a dataset as a table; duplicate headers get a suffix.
        private static DataTable PreviewTable(MLDataset ds, int maxRows)
        {
            var dt = new DataTable();
            var used = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var h in ds.AllHeaders)
            {
                string name = string.IsNullOrWhiteSpace(h) ? "Column" : h;
                string unique = name;
                for (int k = 2; !used.Add(unique); k++) unique = name + "_" + k;  // no brackets: column names become binding paths
                dt.Columns.Add(unique);
            }
            int previewCount = Math.Min(ds.RawRows.Length, maxRows);
            for (int i = 0; i < previewCount; i++) dt.Rows.Add(ds.RawRows[i].Cast<object>().ToArray());
            return dt;
        }

        private static string RowList(IEnumerable<int> rows, int total)
        {
            var list = rows.Take(5).ToList();
            string s = string.Join(", ", list);
            return total > list.Count ? s + ", …" : s;
        }

        // Dataset Info text: what the models can use and where the data needs attention.
        private string DataInfoText()
        {
            var ds = _dataset;
            var q = ds?.Quality;
            if (q == null) return "";
            var sb = new StringBuilder();
            sb.AppendLine($"Rows:       {ds.RawRows.Length}");
            sb.AppendLine($"Columns:    {ds.AllHeaders.Length}  ({ds.ColCount} numeric, {q.TextColumns.Length} text)");
            sb.AppendLine($"Used by models: {ds.RowCount} rows × {ds.ColCount} numeric columns");
            if (!string.Equals(_importedPath, _loadedCsvPath, StringComparison.OrdinalIgnoreCase) || HasNormalizationStep)
                sb.AppendLine("\nThe table shows the original imported data. Models use the prepared data from Preprocessing.");
            sb.AppendLine();
            sb.AppendLine("Columns:");
            foreach (var c in q.Columns)
                sb.AppendLine($"  [{c.Index}] {c.Name}" + (c.IsText ? "   · text" : ""));
            sb.AppendLine();
            sb.AppendLine("Data check:");
            if (q.IsClean) { sb.AppendLine("  ✓ All columns are numeric and complete."); return sb.ToString(); }
            foreach (var c in q.Columns.Where(c => c.IsText))
                sb.AppendLine($"  ⚠ \"{c.Name}\" [{c.Index}] is a text column" +
                              (c.ExampleValue != null ? $" (e.g. \"{Short(c.ExampleValue)}\")" : "") +
                              ". It is not used by the models. Remove it or encode it in Preprocessing → Text columns & Encoding.");
            foreach (var c in q.Columns.Where(c => !c.IsText && c.NonNumericCount > 0))
                sb.AppendLine($"  ⚠ \"{c.Name}\" [{c.Index}]: {c.NonNumericCount} non-numeric cell(s) in rows {RowList(c.ExampleRows, c.NonNumericCount)}" +
                              (c.ExampleValue != null ? $" (e.g. \"{Short(c.ExampleValue)}\")" : "") +
                              ". Fix them in Preprocessing → Missing Values (treated as missing) or remove the column.");
            foreach (var c in q.Columns.Where(c => !c.IsText && c.MissingCount > 0))
                sb.AppendLine($"  ⚠ \"{c.Name}\" [{c.Index}]: {c.MissingCount} empty / NA cell(s). Use Preprocessing → Missing Values.");
            if (q.BadShapeRows.Length > 0)
                sb.AppendLine($"  ⚠ {q.BadShapeRows.Length} row(s) have a different number of fields than the header and were skipped (rows {RowList(q.BadShapeRows, q.BadShapeRows.Length)}).");
            if (ds.RowCount < q.TotalRows - q.BadShapeRows.Length)
                sb.AppendLine($"  Rows with a problem cell are skipped by the models until fixed: {ds.RowCount} of {ds.RawRows.Length} rows are usable now.");
            return sb.ToString();
        }

        private static string Short(string s) => s.Length > 30 ? s.Substring(0, 30) + "…" : s;

        // Lists the columns of the current prepared file with their type and problems.
        private void RefreshColumnTools()
        {
            if (LstPrepColumns == null) return;
            LstPrepColumns.Items.Clear();
            var q = _dataset?.Quality;
            if (q == null) { TxtColumnTools.Text = "Load a dataset to check its columns."; return; }
            foreach (var c in q.Columns)
            {
                string note = _encodingMaps.ContainsKey(c.Name) ? $"encoded ({_encodingMaps[c.Name].Count} values)"
                    : _oneHotSources.TryGetValue(c.Name, out var oh) ? $"one-hot of {oh.Source}"
                    : c.IsText ? "text"
                    : c.NonNumericCount > 0 ? $"numeric · {c.NonNumericCount} bad cell(s)"
                    : c.MissingCount > 0 ? $"numeric · {c.MissingCount} missing"
                    : "numeric";
                var item = new ListBoxItem { Content = $"[{c.Index}] {c.Name}  —  {note}", Tag = c.Index };
                if (c.IsText || c.NonNumericCount > 0) item.Foreground = new SolidColorBrush(Color.FromRgb(0xA8, 0x43, 0x2A));
                LstPrepColumns.Items.Add(item);
            }
            if (TxtColumnMapping != null) TxtColumnMapping.Text = _encodingMaps.Count + _oneHotSources.Count > 0 ? "Click an encoded column to see its codes." : "";
            TxtColumnTools.Text = q.TextColumns.Length == 0 && q.Columns.All(c => c.NonNumericCount == 0)
                ? "✓ No text columns. Select columns here to remove them, or to encode numeric category codes."
                : $"{q.TextColumns.Length} text column(s) found (shown in brick). Models ignore them until you remove them or encode them as numbers. The Data page keeps showing the original file.";
        }

        // Shows the codes of the column the user just clicked (e.g. no → 0, yes → 1).
        private void PrepColumns_SelectionChanged(object sender, SelectionChangedEventArgs e)
        {
            var item = e.AddedItems.OfType<ListBoxItem>().LastOrDefault() ?? e.RemovedItems.OfType<ListBoxItem>().LastOrDefault();
            if (item == null || _dataset?.Quality == null) return;
            int idx = (int)item.Tag;
            if (idx >= _dataset.Quality.Columns.Length) return;
            string name = _dataset.Quality.Columns[idx].Name;
            if (_encodingMaps.TryGetValue(name, out var map))
                TxtColumnMapping.Text = $"{name}:\n" + string.Join("\n", map.OrderBy(m => m.Value).Select(m => $"  {m.Key} → {m.Value}"));
            else if (_oneHotSources.TryGetValue(name, out var oh))
                TxtColumnMapping.Text = $"{name}: 1 when {oh.Source} = \"{oh.Category}\", otherwise 0.";
            else
                TxtColumnMapping.Text = $"{name}: not encoded.";
        }

        private int[] SelectedPrepColumns() =>
            LstPrepColumns.SelectedItems.OfType<ListBoxItem>().Select(i => (int)i.Tag).OrderBy(i => i).ToArray();

        private void RemoveColumns_Click(object sender, RoutedEventArgs e)
        {
            if (string.IsNullOrEmpty(_loadedCsvPath) || !File.Exists(_loadedCsvPath)) { PrepStatus("⚠ Load a CSV file first from the Data tab!"); return; }
            var drop = SelectedPrepColumns();
            if (drop.Length == 0) { PrepStatus("Select one or more columns in the list first."); return; }
            try
            {
                var lines = File.ReadAllLines(_loadedCsvPath).Where(l => !string.IsNullOrWhiteSpace(l)).ToArray();
                var headers = CsvText.SplitLine(lines[0]).Select(h => h.Trim('"')).ToArray();
                var keep = Enumerable.Range(0, headers.Length).Where(j => !drop.Contains(j)).ToArray();
                if (keep.Length < 2) { PrepStatus("At least two columns must remain."); return; }

                string dir = Path.GetDirectoryName(_loadedCsvPath);
                string name = Path.GetFileNameWithoutExtension(_loadedCsvPath);
                string outPath = Path.Combine(dir, name + "_columns.csv");
                // The removed values are kept aside (one per data line) so clustering can compare its
                // groups with them later (purity). Models never see them.
                var removedValues = drop.Select(_ => new string[lines.Length - 1]).ToArray();
                using (var w = new StreamWriter(outPath))
                {
                    w.WriteLine(CsvText.JoinLine(keep.Select(j => headers[j])));
                    for (int i = 1; i < lines.Length; i++)
                    {
                        var row = CsvText.SplitLine(lines[i], headers.Length);
                        w.WriteLine(CsvText.JoinLine(keep.Select(j => row[j])));
                        for (int d = 0; d < drop.Length; d++) removedValues[d][i - 1] = row[drop[d]];
                    }
                }
                string removed = string.Join(", ", drop.Select(j => headers[j]));
                _dataset = MLDataset.LoadCsv(outPath);
                _loadedCsvPath = outPath;
                // Same lines in the same order, so values kept aside earlier stay aligned.
                for (int d = 0; d < drop.Length; d++) _heldOut.Add(headers[drop[d]], removedValues[d], removedByUser: true);
                RefreshClustTruthChoices();
                RefreshDataPreview();
                ShowPreparedPreview("removing " + removed);
                PrepStatus($"✅ Removed column(s): {removed}. Models now use {_dataset.RowCount} rows × {_dataset.ColCount} numeric columns.\n" +
                           $"The removed values are kept aside (not used by any model): Clustering can score its groups against them (purity).\nSaved: {outPath}");
            }
            catch (Exception ex) { PrepStatus("Remove columns error: " + ex.Message); }
        }

        private void EncodeColumns_Click(object sender, RoutedEventArgs e)
        {
            if (string.IsNullOrEmpty(_loadedCsvPath) || !File.Exists(_loadedCsvPath)) { PrepStatus("⚠ Load a CSV file first from the Data tab!"); return; }
            var q = _dataset?.Quality;
            var selected = SelectedPrepColumns();
            if (selected.Length == 0 && q != null) selected = q.TextColumns;   // nothing selected: encode every text column
            if (selected.Length == 0) { PrepStatus("There are no text columns to encode."); return; }
            var numeric = q == null ? Array.Empty<int>() : selected.Where(j => !q.Columns[j].IsText).ToArray();
            if (numeric.Length > 0 && ChkEncodeNumeric.IsChecked != true)
            {
                PrepStatus("Selected numeric column(s): " + string.Join(", ", numeric.Select(j => q.Columns[j].Name)) +
                           ". To treat them as categories, tick \"Also encode selected numeric columns as categories\". " +
                           "For a numeric column with a few bad cells, use Missing Values instead.");
                return;
            }
            switch (CmbEncodeMethod.SelectedIndex)
            {
                case 1: RunCategoryEncode(selected, CategoryEncoding.Ordinal); break;
                case 2: RunCategoryEncode(selected, CategoryEncoding.OneHot); break;
                default: RunLabelEncode(selected); break;
            }
        }

        private void EncodeMethod_Changed(object sender, SelectionChangedEventArgs e)
        {
            if (OrdinalPanel == null || ChkOneHotDropFirst == null) return;   // still loading
            OrdinalPanel.Visibility = CmbEncodeMethod.SelectedIndex == 1 ? Visibility.Visible : Visibility.Collapsed;
            ChkOneHotDropFirst.Visibility = CmbEncodeMethod.SelectedIndex == 2 ? Visibility.Visible : Visibility.Collapsed;
        }

        // Writes "column: a, b, c" for each selected column (all text columns if none selected) to edit by hand.
        private void FillOrdinalOrder_Click(object sender, RoutedEventArgs e)
        {
            var ds = _dataset;
            if (ds?.Quality == null) { PrepStatus("⚠ Load a CSV file first from the Data tab!"); return; }
            var cols = SelectedPrepColumns();
            if (cols.Length == 0) cols = ds.Quality.TextColumns;
            if (cols.Length == 0) { PrepStatus("Select the columns to order first."); return; }
            TxtOrdinalOrder.Text = string.Join(Environment.NewLine, cols.Where(j => j < ds.AllHeaders.Length)
                .Select(j => CategoricalEncoder.FormatOrder(ds.AllHeaders[j], CategoricalEncoder.Categories(ds.RawRows, j))));
            PrepStatus("Reorder the values on each line (lowest first), then select Encode.");
        }

        // Ordinal and one-hot encoding of the prepared file; label encoding is RunLabelEncode.
        private void RunCategoryEncode(int[] cols, CategoryEncoding method)
        {
            try
            {
                var lines = File.ReadAllLines(_loadedCsvPath).Where(l => !string.IsNullOrWhiteSpace(l)).ToArray();
                if (lines.Length < 2) { PrepStatus("No data to encode."); return; }
                var headers = CsvText.SplitLine(lines[0]).Select(h => h.Trim('"')).ToArray();
                var rows = lines.Skip(1).Select(l => CsvText.SplitLine(l, headers.Length)).ToArray();
                var names = cols.Where(j => j < headers.Length).Select(j => headers[j]).ToArray();
                var order = method == CategoryEncoding.Ordinal ? CategoricalEncoder.ParseOrder(TxtOrdinalOrder.Text, names) : null;

                CategoryEncodeResult result;
                try { result = CategoricalEncoder.Encode(headers, rows, cols, method, order, ChkOneHotDropFirst.IsChecked == true); }
                catch (ArgumentException ex) { PrepStatus("⚠ " + ex.Message + (method == CategoryEncoding.Ordinal ? " Use \"Fill order from selected columns\" to start." : "")); return; }

                foreach (var kv in result.CodeMaps) _encodingMaps[kv.Key] = kv.Value;
                foreach (var kv in result.OneHot)
                {
                    _encodingMaps.Remove(kv.Key);
                    foreach (var (col, cat) in kv.Value) _oneHotSources[col] = (kv.Key, cat);
                }

                string dir = Path.GetDirectoryName(_loadedCsvPath);
                string name = Path.GetFileNameWithoutExtension(_loadedCsvPath);
                string outPath = Path.Combine(dir, name + "_encoded.csv");
                using (var w = new StreamWriter(outPath))
                {
                    w.WriteLine(CsvText.JoinLine(result.Headers));
                    foreach (var row in result.Rows) w.WriteLine(CsvText.JoinLine(row));
                }

                TxtEncoderReport.Text = EncodingReportText();
                EncoderBorder.Visibility = Visibility.Visible;
                _dataset = MLDataset.LoadCsv(outPath);
                _loadedCsvPath = outPath;
                RefreshDataPreview();
                string label = method == CategoryEncoding.Ordinal ? "ordinal encoding" : "one-hot encoding";
                ShowPreparedPreview(label);
                PrepStatus($"✅ {char.ToUpper(label[0]) + label.Substring(1)} of {string.Join(", ", names)}. Saved: {outPath}");
            }
            catch (Exception ex) { PrepStatus("Encoder error: " + ex.Message); }
        }

        // Every code mapping and one-hot column made so far.
        private string EncodingReportText()
        {
            var sb = new StringBuilder();
            foreach (var kvp in _encodingMaps)
            {
                sb.AppendLine($"Column: {kvp.Key}");
                sb.AppendLine("─────────────────────────────");
                foreach (var m in kvp.Value.OrderBy(m => m.Value)) sb.AppendLine($"  {m.Key,-20} → {m.Value}");
                sb.AppendLine();
            }
            foreach (var g in _oneHotSources.GroupBy(o => o.Value.Source, StringComparer.OrdinalIgnoreCase))
            {
                sb.AppendLine($"One-hot: {g.Key}");
                sb.AppendLine("─────────────────────────────");
                foreach (var o in g) sb.AppendLine($"  {o.Value.Category,-20} → column {o.Key}");
                sb.AppendLine();
            }
            return sb.ToString();
        }

        // ---------- Correlation matrix pop-out ----------
        private void CorrCanvas_Click(object sender, MouseButtonEventArgs e) => CorrEnlarge_Click(sender, e);

        private void CorrEnlarge_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset == null || _dataset.ColCount == 0) return;
            var canvas = new Canvas { Background = Brushes.White, ClipToBounds = true };
            var host = new Border { Background = Brushes.White, Padding = new Thickness(24), Child = canvas };
            var save = new Button { Content = "Save PNG", Padding = new Thickness(14, 6, 14, 6), Margin = new Thickness(0, 0, 8, 0),
                                    Background = new SolidColorBrush(Color.FromRgb(0x22, 0x34, 0x5A)), Foreground = Brushes.White, BorderThickness = new Thickness(0) };
            var bar = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(12) };
            bar.Children.Add(save);
            var root = new DockPanel { Background = Brushes.White };
            DockPanel.SetDock(bar, Dock.Bottom);
            root.Children.Add(bar);
            root.Children.Add(host);
            var win = new Window
            {
                Title = "Correlation Matrix", Width = 900, Height = 820, Content = root,
                Owner = Window.GetWindow(this), WindowStartupLocation = WindowStartupLocation.CenterOwner,
                Background = Brushes.White
            };
            void Redraw()
            {
                double w = host.ActualWidth - 48, h = host.ActualHeight - 48;
                if (w > 50 && h > 50) DrawCorrelationInto(canvas, w, h, Math.Clamp(Math.Min(w, h) / 420, 1.2, 2.2));
            }
            host.SizeChanged += (_, __) => Redraw();
            save.Click += (_, __) =>
            {
                var dlg = new Microsoft.Win32.SaveFileDialog { Filter = "PNG image (*.png)|*.png", FileName = "correlation_matrix.png" };
                if (dlg.ShowDialog(win) != true) return;
                var bmp = new RenderTargetBitmap((int)Math.Ceiling(canvas.ActualWidth * 3), (int)Math.Ceiling(canvas.Height * 3), 288, 288, PixelFormats.Pbgra32);
                var bg = new DrawingVisual();
                using (var dc = bg.RenderOpen())
                    dc.DrawRectangle(new VisualBrush(canvas), null, new Rect(0, 0, canvas.ActualWidth, canvas.Height));
                var white = new DrawingVisual();
                using (var dc = white.RenderOpen()) dc.DrawRectangle(Brushes.White, null, new Rect(0, 0, canvas.ActualWidth, canvas.Height));
                bmp.Render(white);
                bmp.Render(bg);
                var png = new PngBitmapEncoder();
                png.Frames.Add(BitmapFrame.Create(bmp));
                using var fs = File.Create(dlg.FileName);
                png.Save(fs);
            };
            win.Show();
        }
    }
}
