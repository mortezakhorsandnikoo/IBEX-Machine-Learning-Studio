using ArchiAI.ML;
using LiveChartsCore;
using LiveChartsCore.Defaults;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace ArchiAI.Views
{
    public partial class MLView
    {
        private ClusterResult _clustResult;
        private readonly List<TextBox> _clustPredictBoxes = new();
        private static readonly string[] ClustPalette =
            ChartTheme.ClusterHex;

        private void ClustPanel_IsVisibleChanged(object sender, DependencyPropertyChangedEventArgs e)
        {
            if (!(bool)e.NewValue) return;
            EnsureModesColumnList();
            RefreshClustTruthChoices();
            UpdateClustStepHint();
            if (_clustPredictBoxes.Count == 0 && _clustResult != null) BuildClustPredictInputs();
        }

        // Elbow-guided methods: the elbow chart is step 1 before running them.
        private static bool UsesElbow(int algo) => algo == 0 || algo == 4 || algo == 5;

        private void ClustAlgo_Changed(object sender, SelectionChangedEventArgs e)
        {
            if (ClustKParams == null) return;
            int i = CmbClustAlgo.SelectedIndex; // 0 KMeans,1 DBSCAN,2 Hierarchical,3 Fuzzy,4 KMedoids,5 KModes
            ClustKParams.Visibility = i != 1 ? Visibility.Visible : Visibility.Collapsed;
            ClustIterParams.Visibility = (i == 0 || i == 3 || i == 4 || i == 5) ? Visibility.Visible : Visibility.Collapsed;
            ClustKMeansInitParams.Visibility = i == 0 ? Visibility.Visible : Visibility.Collapsed;
            ClustMedoidParams.Visibility = i == 4 ? Visibility.Visible : Visibility.Collapsed;
            ClustModesParams.Visibility = i == 5 ? Visibility.Visible : Visibility.Collapsed;
            // K-Modes compares categories, so z-scoring does not apply.
            ClustScalingPanel.Visibility = i == 5 ? Visibility.Collapsed : Visibility.Visible;
            UpdateClustNInitVisibility();
            if (i == 5) EnsureModesColumnList();
            ClustFuzzyParams.Visibility = i == 3 ? Visibility.Visible : Visibility.Collapsed;
            ClustDbscanParams.Visibility = i == 1 ? Visibility.Visible : Visibility.Collapsed;
            ClustLinkParams.Visibility = i == 2 ? Visibility.Visible : Visibility.Collapsed;
            ClustElbowParams.Visibility = UsesElbow(i) ? Visibility.Visible : Visibility.Collapsed;
            ClustDendroParams.Visibility = i == 2 ? Visibility.Visible : Visibility.Collapsed;
            // The elbow chart stays laid out for elbow methods (a chart created while collapsed can stay blank).
            ClustElbowBorder.Visibility = UsesElbow(i) ? Visibility.Visible : Visibility.Collapsed;
            UpdateElbowLabels();
            if (ElbowReady) DrawElbow(); else if (UsesElbow(i)) ResetElbowChart();
            ClustDendroBorder.Visibility = i == 2 && _dendrogram != null ? Visibility.Visible : Visibility.Collapsed;
            if (ClustDendroBorder.Visibility == Visibility.Visible) DrawDendrogram();
            UpdateClustStepHint();
        }

        private async void ClustRun_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset == null) { TxtClustResults.Text = "Load data first!"; return; }
            var type = (ClustererType)CmbClustAlgo.SelectedIndex;
            // Step 1 comes first: the elbow chart (K-Means/K-Medoids/K-Modes) or dendrogram (Hierarchical) guides the choice of k.
            if (UsesElbow((int)type) && !ElbowReady)
            { TxtClustResults.Text = $"Step 1: click ‘Show elbow method’ and choose k from the chart, then run {ClustAlgoName(type)}."; UpdateClustStepHint(); return; }
            if (type == ClustererType.Hierarchical && !DendrogramReady)
            { TxtClustResults.Text = "Step 1: click ‘Show dendrogram’ and choose the number of clusters, then run hierarchical clustering."; UpdateClustStepHint(); return; }
            if (type == ClustererType.KModes && SelectedModesColumns().Length == 0)
            { TxtClustResults.Text = "Tick at least one categorical column for K-Modes."; return; }
            var engine = BuildClustEngine(type);
            if (int.TryParse(TxtClustK.Text, out int k) && k > 0) engine.K = k;
            if (double.TryParse(TxtClustM.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double mm) && mm > 1) engine.Fuzziness = mm;
            if (double.TryParse(TxtClustEps.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double eps) && eps > 0) engine.Eps = eps;
            if (int.TryParse(TxtClustMinPts.Text, out int mp) && mp > 0) engine.MinPts = mp;
            engine.Linkage = SelectedLinkage();
            if (type == ClustererType.Hierarchical) engine.Precomputed = _dendrogram; // same tree the user just cut

            BtnClustRun.IsEnabled = false; ClustProgress.Visibility = Visibility.Visible; ClustProgress.IsIndeterminate = true;
            TxtClustResults.Text = "Clustering...";
            int resetVersion = _pageResetVersions[4];
            try
            {
                if (!TryClustData(out var trainingData, out var pcaFit, out string prepError)) throw new ArgumentException(prepError);
                // K-Modes reads the file's own values (text included), so no numeric preparation recipe applies.
                var pipeline = type == ClustererType.KModes ? null : PipelineWith(-1, pcaFit);
                // Values kept aside in Preprocessing (never clustered), for purity.
                var truth = CaptureClustTruth(trainingData, type == ClustererType.KModes);
                CaptureClustRows(trainingData, type == ClustererType.KModes);
                var watch = System.Diagnostics.Stopwatch.StartNew();
                var result = await Task.Run(() =>
                {
                    var r = engine.Run(trainingData);
                    if (r.StdX != null)
                    {
                        r.DaviesBouldin = ClusterMetrics.DaviesBouldin(r.StdX, r.Labels);
                        r.CalinskiHarabasz = ClusterMetrics.CalinskiHarabasz(r.StdX, r.Labels);
                    }
                    return r;
                });
                watch.Stop();
                if (resetVersion != _pageResetVersions[4]) return;
                _clustResult = result;
                _clustPipeline = pipeline;
                _clustTruth = truth;
                RecordClusteringRun(engine, result, watch.Elapsed);
                DisplayClust();
                BuildClustPredictInputs();
            }
            catch (Exception ex) { if (resetVersion == _pageResetVersions[4]) TxtClustResults.Text = "❌ " + ex.Message; }
            ClustProgress.Visibility = Visibility.Collapsed; BtnClustRun.IsEnabled = true;
        }

        private void DisplayClust()
        {
            var r = _clustResult; if (r == null) return;
            var sb = new StringBuilder();
            sb.AppendLine(r.Info);
            sb.AppendLine($"Clusters:    {r.NumClusters}");
            sb.AppendLine($"Silhouette:  {r.Silhouette:F4}   (−1..1, higher = better)");
            if (!double.IsNaN(r.DaviesBouldin)) sb.AppendLine($"Davies–Bouldin: {r.DaviesBouldin.ToString("F4", CultureInfo.InvariantCulture)}   (0 = best, lower = better)");
            if (!double.IsNaN(r.CalinskiHarabasz)) sb.AppendLine($"Calinski–Harabasz: {r.CalinskiHarabasz.ToString("G6", CultureInfo.InvariantCulture)}   (higher = better)");
            if (!double.IsNaN(r.Cost))
            {
                string costName = r.Type == ClustererType.KMeans ? "WCSS (inertia)" : r.Type == ClustererType.KMedoids ? "Total distance" : "Total mismatches";
                sb.AppendLine($"{costName}: {r.Cost.ToString("G6", CultureInfo.InvariantCulture)}");
            }
            sb.Append(ClustPurityText(r));
            sb.AppendLine();
            sb.AppendLine("Cluster sizes:");
            for (int c = 0; c < r.ClusterSizes.Length; c++) sb.AppendLine($"  Cluster {c}: {r.ClusterSizes[c]}");
            if (r.Labels.Any(l => l < 0)) sb.AppendLine($"  Noise: {r.Labels.Count(l => l < 0)}");
            if (r.MedoidRows != null)
            {
                sb.AppendLine();
                sb.AppendLine("Medoids (row number, counted from 1):");
                for (int c = 0; c < r.MedoidRows.Length; c++) sb.AppendLine($"  Cluster {c}: row {r.MedoidRows[c] + 1}");
            }
            if (r.Modes != null)
            {
                sb.AppendLine();
                sb.AppendLine("Modes (most frequent value per column):");
                for (int c = 0; c < r.Modes.Length; c++)
                    sb.AppendLine($"  Cluster {c}: " + string.Join(", ", r.CategoryColumns.Select((col, j) => $"{col}={r.Modes[c][j]}")));
            }
            TxtClustResults.Text = sb.ToString();

            // Rows coloured by cluster, per-cluster summary, and (K-Modes) the category profile instead of the scatter.
            ShowClusterRows();
            if (r.Modes != null) { ClustScatter.Series = Array.Empty<ISeries>(); return; }

            // scatter: one series per cluster (+ noise), positioned by PC1/PC2
            var series = new List<ISeries>();
            var byLabel = new Dictionary<int, List<ObservablePoint>>();
            for (int i = 0; i < r.Labels.Length; i++)
            {
                int l = r.Labels[i];
                if (!byLabel.ContainsKey(l)) byLabel[l] = new List<ObservablePoint>();
                byLabel[l].Add(new ObservablePoint(r.Proj2D[i][0], r.Proj2D[i][1]));
            }
            foreach (var kv in byLabel.OrderBy(k => k.Key))
            {
                string hex = kv.Key < 0 ? ChartTheme.NoiseHex : ClustPalette[kv.Key % ClustPalette.Length];
                series.Add(new ScatterSeries<ObservablePoint>
                {
                    Name = kv.Key < 0 ? "noise" : $"C{kv.Key}",
                    Values = kv.Value,
                    Fill = new SolidColorPaint(SKColor.Parse(hex)),
                    GeometrySize = 6, Stroke = null
                });
            }
            ClustScatter.Series = series.ToArray();
            ClustScatter.XAxes = new Axis[] { new Axis { Name = "PC1", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
            ClustScatter.YAxes = new Axis[] { new Axis { Name = "PC2", NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
        }

        private void BuildClustPredictInputs()
        {
            ClustPredictInputs.Children.Clear();
            _clustPredictBoxes.Clear();
            if (_dataset == null) return;
            bool categorical = _clustResult?.Modes != null;
            var names = categorical ? _clustResult.CategoryColumns : (_clustPipeline?.InputNames ?? _dataset.Headers);
            for (int j = 0; j < names.Length; j++)
            {
                string name = names[j];
                ClustPredictInputs.Children.Add(new TextBlock { Text = name, Foreground = ClustB("#334155"), FontSize = 12, Margin = new Thickness(0, 6, 0, 2) });
                // K-Modes takes category values; start from the first cluster's mode.
                var tb = new TextBox { Text = categorical ? _clustResult.Modes[0][j] : "0", FontSize = 13, Background = ClustB("#F1F5F9"), Foreground = Brushes.DarkSlateGray, BorderBrush = ClustB("#E2E7EF"), Padding = new Thickness(6, 4, 6, 4) };
                _clustPredictBoxes.Add(tb);
                ClustPredictInputs.Children.Add(tb);
            }
        }

        private void ClustPredict_Click(object sender, RoutedEventArgs e)
        {
            if (_clustResult == null) { ClustPredictResult.Text = "Run clustering first."; return; }
            if (_clustResult.Modes != null)
            {
                var values = _clustPredictBoxes.Select(b => b.Text).ToArray();
                ClustPredictResult.Text = $"Assigned to cluster: {_clustResult.AssignCategorical(values)}";
                return;
            }
            var x = new double[_clustPredictBoxes.Count];
            for (int i = 0; i < x.Length; i++)
                if (!double.TryParse(_clustPredictBoxes[i].Text.Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out x[i]))
                { ClustPredictResult.Text = $"Invalid value for {(_clustPipeline?.InputNames ?? _dataset.Headers)[i]}"; return; }
            try { ClustPredictResult.Text = $"Assigned to cluster: {_clustResult.Assign(_clustPipeline?.Transform(x) ?? x)}"; }
            catch (Exception ex) { ClustPredictResult.Text = "Assign error: " + ex.Message; }
        }

        private static string ClustAlgoName(ClustererType t) => t switch
        {
            ClustererType.KMeans => "K-Means", ClustererType.KMedoids => "K-Medoids", ClustererType.KModes => "K-Modes",
            ClustererType.Fuzzy => "Fuzzy C-Means", ClustererType.DBSCAN => "DBSCAN", _ => "hierarchical clustering"
        };

        // Engine with the page's settings (k is set by the caller where it applies).
        private ClusteringEngine BuildClustEngine(ClustererType type)
        {
            var engine = new ClusteringEngine
            {
                Type = type, Scaling = ClustStandardizeOn,
                Init = (KMeansInit)Math.Max(0, CmbClustInit.SelectedIndex),
                MedoidMethod = (KMedoidsMethod)Math.Max(0, CmbClustMedoidMethod.SelectedIndex),
                Metric = (ClusterMetric)Math.Max(0, CmbClustMetric.SelectedIndex),
                ModesInit = (KModesInit)Math.Max(0, CmbClustModesInit.SelectedIndex),
                CategoricalColumns = type == ClustererType.KModes ? SelectedModesColumns() : null
            };
            if (int.TryParse(TxtClustIter.Text, out int it) && it > 0) engine.Iterations = it;
            if (int.TryParse(TxtClustNInit.Text, out int ni) && ni > 0) engine.NInit = ni;
            return engine;
        }

        // Restarts matter only for randomly started methods (not PAM or Cao).
        private void UpdateClustNInitVisibility()
        {
            if (ClustNInitParams == null) return;
            int i = CmbClustAlgo.SelectedIndex;
            bool show = i == 0 || (i == 4 && CmbClustMedoidMethod.SelectedIndex == 1) || (i == 5 && CmbClustModesInit.SelectedIndex != 0);
            ClustNInitParams.Visibility = show ? Visibility.Visible : Visibility.Collapsed;
        }

        // A changed initialization / method / metric / column choice needs a new elbow curve.
        private void ClustOption_Changed(object sender, RoutedEventArgs e)
        {
            if (ClustNInitParams == null) return;
            UpdateClustNInitVisibility();
            if (UsesElbow(CmbClustAlgo.SelectedIndex) && !ElbowReady) ResetElbowChart();
            UpdateClustStepHint();
        }

        // ---- K-Modes column checklist ----
        private MLDataset _modesColumnsDataset;

        private void EnsureModesColumnList()
        {
            if (ClustModesColumns == null || _dataset == null || ReferenceEquals(_modesColumnsDataset, _dataset)) return;
            _modesColumnsDataset = _dataset;
            ClustModesColumns.Children.Clear();
            var (names, _) = ClusteringEngine.CategoricalSource(_dataset);
            var picked = new HashSet<string>(ClusteringEngine.DefaultCategoricalColumns(_dataset));
            foreach (var name in names)
            {
                var cb = new CheckBox { Content = name, IsChecked = picked.Contains(name), Foreground = ClustB("#172B45"), FontSize = 12, Margin = new Thickness(0, 2, 0, 2) };
                cb.Click += ClustOption_Changed;
                ClustModesColumns.Children.Add(cb);
            }
        }

        private string[] SelectedModesColumns()
        {
            EnsureModesColumnList();
            return ClustModesColumns?.Children.OfType<CheckBox>().Where(c => c.IsChecked == true).Select(c => c.Content.ToString()).ToArray() ?? Array.Empty<string>();
        }

        private static SolidColorBrush ClustB(string hex) => new SolidColorBrush((Color)ColorConverter.ConvertFromString(hex));
    }
}
