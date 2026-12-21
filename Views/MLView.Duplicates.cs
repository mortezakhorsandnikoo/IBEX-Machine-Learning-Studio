using ArchiAI.ML;
using System;
using System.Collections.Generic;
using System.Data;
using System.IO;
using System.Linq;
using System.Text;
using System.Windows;

namespace ArchiAI.Views
{
    // Prepare data > Duplicate Rows: find rows that repeat an earlier row of the imported file
    // (all columns, text columns included) and optionally remove the repeats, keeping the first copy.
    public partial class MLView
    {
        private const int DuplicateGridLimit = 500;

        // Called after duplicate rows were removed from the file; keptDataLines are the data lines
        // (0 = first line after the header) that remain, in order. Lets features that keep values per
        // data line (for example columns kept aside for clustering purity) follow the rows.
        partial void AfterDuplicateRowsRemoved(int[] keptDataLines);

        // Reads the current file the same way Detect Missing does: blank lines skipped,
        // short rows padded with empty cells. Returns null (with a status message) when there is no file.
        private (string[] lines, string[] headers, List<string[]> rows, bool[] textCols)? ReadForDuplicates()
        {
            if (string.IsNullOrEmpty(_loadedCsvPath) || !File.Exists(_loadedCsvPath))
            {
                PrepStatus("⚠ Load a CSV file first from the Data tab!");
                return null;
            }
            var lines = File.ReadAllLines(_loadedCsvPath).Where(l => !string.IsNullOrWhiteSpace(l)).ToArray();
            if (lines.Length < 2) { PrepStatus("CSV is empty or has only headers."); return null; }
            var headers = CsvText.SplitLine(lines[0]).Select(h => h.Trim('"')).ToArray();
            var rows = lines.Skip(1).Select(l => CsvText.SplitLine(l, headers.Length)).ToList();
            return (lines, headers, rows, CsvText.DetectTextColumns(rows, headers.Length));
        }

        private void FindDuplicates_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                var read = ReadForDuplicates();
                if (read == null) return;
                var (_, headers, rows, textCols) = read.Value;
                var found = DuplicateRows.Find(rows, textCols, ChkDupIgnoreCase.IsChecked == true);
                ShowDuplicateReport(headers, rows, found);
                PrepStatus(found.Duplicates.Length == 0
                    ? "✅ No duplicate rows found."
                    : $"⚠ Found {found.Duplicates.Length} duplicate rows (copies of {found.Groups} distinct rows). The data is unchanged.");
            }
            catch (Exception ex) { PrepStatus("Duplicate search error: " + ex.Message); }
        }

        private void RemoveDuplicates_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                // Search again on the current file so the removal never uses an out-of-date result.
                var read = ReadForDuplicates();
                if (read == null) return;
                var (lines, headers, rows, textCols) = read.Value;
                var found = DuplicateRows.Find(rows, textCols, ChkDupIgnoreCase.IsChecked == true);
                if (found.Duplicates.Length == 0)
                {
                    ShowDuplicateReport(headers, rows, found);
                    PrepStatus("✅ No duplicate rows found. Nothing was removed.");
                    return;
                }

                var drop = new HashSet<int>(found.Duplicates);
                var kept = Enumerable.Range(0, rows.Count).Where(r => !drop.Contains(r)).ToArray();

                string dir = Path.GetDirectoryName(_loadedCsvPath);
                string name = Path.GetFileNameWithoutExtension(_loadedCsvPath);
                string backupPath = Path.Combine(dir, name + "_backup.csv");
                if (!File.Exists(backupPath)) File.Copy(_loadedCsvPath, backupPath, false);
                string cleanPath = Path.Combine(dir, name + "_no_duplicates.csv");
                // The kept lines are written exactly as they were in the file (same formatting and quotes).
                File.WriteAllLines(cleanPath, new[] { lines[0] }.Concat(kept.Select(r => lines[r + 1])));

                _dataset = MLDataset.LoadCsv(cleanPath);
                _loadedCsvPath = cleanPath;
                AfterDuplicateRowsRemoved(kept);
                RefreshDataPreview();

                DuplicateGrid.ItemsSource = null;
                DuplicateGrid.Visibility = Visibility.Collapsed;
                TxtDuplicateReport.Text =
                    $"✅ Removed {found.Duplicates.Length} duplicate rows (the first copy of each was kept).\n" +
                    $"{kept.Length} rows remain.\nSaved:  {cleanPath}\nBackup: {backupPath}";
                DuplicateBorder.Visibility = Visibility.Visible;
                PrepStatus($"✅ Removed {found.Duplicates.Length} duplicate rows. {kept.Length} rows remain.\nSaved: {cleanPath}\nBackup: {backupPath}");
            }
            catch (Exception ex) { PrepStatus("Remove duplicates error: " + ex.Message); }
        }

        private void ShowDuplicateReport(string[] headers, List<string[]> rows, DuplicateRows.Result found)
        {
            var sb = new StringBuilder();
            sb.AppendLine($"Total Rows:      {found.TotalRows}");
            sb.AppendLine($"Duplicate Rows:  {found.Duplicates.Length}" +
                          (found.TotalRows > 0 ? $" ({100.0 * found.Duplicates.Length / found.TotalRows:F1}%)" : ""));
            sb.AppendLine($"Unique Rows:     {found.UniqueRows}");
            sb.AppendLine($"Has Duplicates:  {(found.Duplicates.Length > 0 ? "YES ⚠️" : "NO ✅")}");
            if (found.Duplicates.Length > 0)
            {
                sb.AppendLine();
                sb.AppendLine("A duplicate row has the same value as an earlier row in every column.");
                sb.AppendLine("'Remove Duplicates' keeps the first copy and removes the later copies listed below.");
                if (found.Duplicates.Length > DuplicateGridLimit)
                    sb.AppendLine($"The table shows the first {DuplicateGridLimit} of {found.Duplicates.Length} duplicate rows.");
            }
            TxtDuplicateReport.Text = sb.ToString().TrimEnd();

            if (found.Duplicates.Length > 0)
            {
                var dt = new DataTable();
                dt.Columns.Add("Row in file", typeof(int));
                dt.Columns.Add("Same as row", typeof(int));
                var names = new HashSet<string>(new[] { "Row in file", "Same as row" });
                foreach (var h in headers)
                {
                    string col = GridColumnName(h);
                    string unique = col;
                    for (int k = 2; names.Contains(unique); k++) unique = $"{col} #{k}";
                    names.Add(unique);
                    dt.Columns.Add(unique, typeof(string));
                }
                for (int i = 0; i < Math.Min(found.Duplicates.Length, DuplicateGridLimit); i++)
                {
                    var values = new object[headers.Length + 2];
                    values[0] = found.Duplicates[i] + 1;   // 1-based data row, as in the missing value report
                    values[1] = found.FirstCopy[i] + 1;
                    var row = rows[found.Duplicates[i]];
                    for (int j = 0; j < headers.Length; j++) values[j + 2] = row[j];
                    dt.Rows.Add(values);
                }
                DuplicateGrid.ItemsSource = dt.DefaultView;
                DuplicateGrid.Visibility = Visibility.Visible;
            }
            else
            {
                DuplicateGrid.ItemsSource = null;
                DuplicateGrid.Visibility = Visibility.Collapsed;
            }
            DuplicateBorder.Visibility = Visibility.Visible;
        }

        // DataGrid binds generated columns by name, and . / [ ] ( ) break a binding path:
        // swap them for look-alike characters so every column still shows its values.
        private static string GridColumnName(string header)
        {
            if (string.IsNullOrWhiteSpace(header)) return "Column";
            return header.Replace('.', '\u2024').Replace('/', '\u2215').Replace('[', '\uFF3B').Replace(']', '\uFF3D')
                         .Replace('(', '\uFF08').Replace(')', '\uFF09');
        }

        private void ResetDuplicates()
        {
            DuplicateBorder.Visibility = Visibility.Collapsed;
            TxtDuplicateReport.Text = "";
            DuplicateGrid.ItemsSource = null;
            DuplicateGrid.Visibility = Visibility.Collapsed;
            ChkDupIgnoreCase.IsChecked = false;
        }
    }
}
