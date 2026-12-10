using ArchiAI.ML;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Windows;
using System.Windows.Controls;

namespace ArchiAI.Views
{
    // Columns removed in Preprocessing are kept aside (never given to a model). Clustering can compare
    // its groups with one of them: purity = rows in their cluster's majority class / rows scored.
    public partial class MLView
    {
        private readonly HeldOutColumns _heldOut = new();
        // Kept-aside values aligned with the rows of the last clustering run (taken when it started).
        private Dictionary<string, string[]> _clustTruth;
        private PurityResult _clustPurity;
        private const string NoTruthItem = "(none)";

        // A numeric-only step (anomaly removal, Normalize, PCA) wrote rows keptRows of `before` (in that
        // order) as the new file: its text columns are kept aside, and kept-aside values follow the rows.
        private void KeepAsideAfterNumericStep(MLDataset before, int[] keptRows)
        {
            if (before?.RowLine == null) { _heldOut.Clear(); RefreshClustTruthChoices(); return; }
            _heldOut.AddDroppedTextColumns(before, before.DataLineCount);
            _heldOut.Remap(keptRows.Select(i => before.RowLine[i]).ToArray());
            RefreshClustTruthChoices();
        }

        // Fills the "Compare with true labels" box; it is shown only when a column is kept aside.
        private void RefreshClustTruthChoices()
        {
            if (CmbClustTruth == null) return;
            string current = CmbClustTruth.SelectedItem as string;
            var names = _heldOut.Names;
            CmbClustTruth.SelectionChanged -= ClustTruth_Changed;
            CmbClustTruth.Items.Clear();
            CmbClustTruth.Items.Add(NoTruthItem);
            foreach (var n in names) CmbClustTruth.Items.Add(n);
            string pick = current != null && current != NoTruthItem && names.Contains(current) ? current
                        : _heldOut.LastRemovedByUser ?? NoTruthItem;
            CmbClustTruth.SelectedItem = pick;
            CmbClustTruth.SelectionChanged += ClustTruth_Changed;
            ClustTruthParams.Visibility = names.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
        }

        private void ClustTruth_Changed(object sender, SelectionChangedEventArgs e)
        {
            if (_clustResult != null) DisplayClust();
            DrawKScores();
        }

        private string SelectedTruthColumn() =>
            CmbClustTruth?.SelectedItem is string s && s != NoTruthItem ? s : null;

        // Called when a run starts: values aligned with the rows the algorithm will cluster
        // (RawRows for K-Modes, numeric Rows otherwise).
        private Dictionary<string, string[]> CaptureClustTruth(MLDataset ds, bool categorical)
        {
            var map = new Dictionary<string, string[]>(StringComparer.OrdinalIgnoreCase);
            foreach (var name in _heldOut.Names)
            {
                var values = categorical ? _heldOut.ForRawRows(ds, name) : _heldOut.ForRows(ds, name);
                if (values != null) map[name] = values;
            }
            return map;
        }

        // Purity block of the results text (empty when no column is chosen).
        private string ClustPurityText(ClusterResult r)
        {
            _clustPurity = null;
            string name = SelectedTruthColumn();
            if (name == null || r?.Labels == null) return "";
            var sb = new StringBuilder();
            sb.AppendLine();
            if (_clustTruth == null || !_clustTruth.TryGetValue(name, out var truth) || truth.Length != r.Labels.Length)
            {
                sb.AppendLine($"Purity vs \"{name}\": not available for this run. Run clustering again to compare.");
                return sb.ToString();
            }
            var p = ClusterPurity.Compute(r.Labels, truth, name);
            if (p.Scored == 0)
            {
                sb.AppendLine($"Purity vs \"{name}\": no row has a value in this column.");
                return sb.ToString();
            }
            _clustPurity = p;
            sb.AppendLine($"Purity vs \"{name}\": {p.Purity.ToString("F4", CultureInfo.InvariantCulture)}   (0..1, higher = purer)");
            sb.AppendLine($"  {p.Matched} of {p.Scored} rows are in their cluster's most common class.");
            for (int c = 0; c < p.ClusterIds.Length; c++)
            {
                double share = p.ClusterSize[c] == 0 ? 0 : 100.0 * p.MajorityCount[c] / p.ClusterSize[c];
                sb.AppendLine($"  Cluster {p.ClusterIds[c]}: {p.ClusterSize[c]} rows → {p.Majority[c]} ({p.MajorityCount[c]}, {share.ToString("F1", CultureInfo.InvariantCulture)}%)");
            }
            if (p.Noise > 0) sb.AppendLine($"  Noise: {p.Noise} rows, counted as not matched.");
            if (p.MissingLabels > 0) sb.AppendLine($"  {p.MissingLabels} row(s) have no value in \"{name}\" and are left out.");
            if (p.Classes.Length > Math.Max(20, p.Scored / 2))
                sb.AppendLine($"  ⚠ \"{name}\" has {p.Classes.Length} different values for {p.Scored} rows. It looks like an ID or a measurement, not a class, so purity says little here.");
            sb.AppendLine("  Purity rises with more clusters (one cluster per row gives 1.0), so compare runs with the same number of clusters.");
            return sb.ToString();
        }

        // Export: cluster × class counts with the majority class of each cluster.
        private List<object[]> ClustPurityTable()
        {
            var p = _clustPurity;
            if (p == null) return null;
            var rows = new List<object[]> { new object[] { "Cluster", "Rows", "Majority class", "Majority rows" }.Concat(p.Classes.Select(c => (object)c)).ToArray() };
            for (int c = 0; c < p.ClusterIds.Length; c++)
                rows.Add(new object[] { p.ClusterIds[c], p.ClusterSize[c], p.Majority[c], p.MajorityCount[c] }
                    .Concat(Enumerable.Range(0, p.Classes.Length).Select(k => (object)p.Counts[c, k])).ToArray());
            rows.Add(new object[] { $"All (purity vs {p.ColumnName} = {p.Purity.ToString("F4", CultureInfo.InvariantCulture)})", p.Scored, "", p.Matched });
            return rows;
        }
    }
}
