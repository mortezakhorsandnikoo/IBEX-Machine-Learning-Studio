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

        // Prepare data → Remove outlier rows / Remove Duplicates: kept-aside values follow the rows that remain.
        partial void AfterRowsRemoved(int[] keptDataLines)
        {
            _heldOut.Remap(keptDataLines);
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
            sb.AppendLine($"  Adjusted Rand Index: {ClusterMetrics.AdjustedRand(r.Labels, truth).ToString("F4", CultureInfo.InvariantCulture)}   (1 = same grouping, ≈0 = random)");
            sb.AppendLine($"  Normalized Mutual Info: {ClusterMetrics.NormalizedMutualInfo(r.Labels, truth).ToString("F4", CultureInfo.InvariantCulture)}   (0..1, higher = better)");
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

        // Adds the run to the Compare page: internal scores always, purity / ARI / NMI against the
        // kept-aside label chosen under "Compare with true labels" when there is one.
        private void RecordClusteringRun(ClusteringEngine engine, ClusterResult r, TimeSpan duration)
        {
            var settings = new List<(string, object)> { ("Clusters", r.NumClusters) };
            switch (r.Type)
            {
                case ClustererType.KMeans: settings.Add(("Initialization", CmbClustInit.Text)); settings.Add(("Restarts", engine.NInit)); settings.Add(("Iterations", engine.Iterations)); break;
                case ClustererType.KMedoids: settings.Add(("Method", CmbClustMedoidMethod.Text)); settings.Add(("Metric", CmbClustMetric.Text)); settings.Add(("Iterations", engine.Iterations)); break;
                case ClustererType.KModes: settings.Add(("Initialization", CmbClustModesInit.Text)); settings.Add(("Columns", string.Join(", ", r.CategoryColumns ?? Array.Empty<string>()))); break;
                case ClustererType.Fuzzy: settings.Add(("Fuzziness m", engine.Fuzziness)); settings.Add(("Iterations", engine.Iterations)); break;
                case ClustererType.DBSCAN: settings.Add(("eps", engine.Eps)); settings.Add(("Min points", engine.MinPts)); break;
                case ClustererType.Hierarchical: settings.Add(("Linkage", engine.Linkage)); break;
            }
            if (r.Type != ClustererType.KModes) settings.Add(("Feature scaling", FeatureScaling.Label(engine.Scaling)));
            var run = new MLRun
            {
                Algorithm = ClustAlgoName(r.Type) switch { "hierarchical clustering" => "Hierarchical", var s => s },
                Duration = duration, Settings = MLRunHistory.Settings(settings.ToArray()),
                Clusters = r.NumClusters, Noise = r.Labels.Count(l => l < 0),
                Silhouette = r.NumClusters >= 2 ? r.Silhouette : double.NaN,
                DaviesBouldin = r.DaviesBouldin, CalinskiHarabasz = r.CalinskiHarabasz, Target = ""
            };
            string name = SelectedTruthColumn();
            if (name != null && _clustTruth != null && _clustTruth.TryGetValue(name, out var truth) && truth.Length == r.Labels.Length)
            {
                var p = ClusterPurity.Compute(r.Labels, truth, name);
                if (p.Scored > 0)
                {
                    run.Target = name; run.Purity = p.Purity;
                    run.ARI = ClusterMetrics.AdjustedRand(r.Labels, truth);
                    run.NMI = ClusterMetrics.NormalizedMutualInfo(r.Labels, truth);
                }
            }
            MLRunHistory.AddClustering(run);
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
