using ArchiAI.ML;
using LiveChartsCore;
using LiveChartsCore.Defaults;
using LiveChartsCore.Kernel;
using LiveChartsCore.Kernel.Sketches;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using LiveChartsCore.SkiaSharpView.WPF;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Windows;

namespace ArchiAI.Views
{
    // Silhouette by k and purity by k, side by side under the elbow chart (K-Means / K-Medoids / K-Modes)
    // or the dendrogram (Hierarchical). They come from the same runs as the elbow curve / tree cuts.
    // The purity chart appears only when a column is kept aside and chosen under "Compare with true labels".
    public partial class MLView
    {
        private const int DendrogramScoreMaxK = 10;
        private KScore[] _kScores;
        private bool _kScoresFromDendrogram;
        private Dictionary<string, string[]> _kScoresTruth;   // kept-aside values aligned with the scored rows
        private bool _kScoreClicksHooked;

        private void SetKScores(KScore[] scores, Dictionary<string, string[]> truth, bool fromDendrogram)
        {
            _kScores = scores; _kScoresTruth = truth; _kScoresFromDendrogram = fromDendrogram;
        }

        // The charts belong to the elbow curve or dendrogram that is valid for the current settings.
        private bool KScoresValid => _kScores != null && CmbClustAlgo != null &&
            (_kScoresFromDendrogram ? CmbClustAlgo.SelectedIndex == 2 && DendrogramReady
                                    : UsesElbow(CmbClustAlgo.SelectedIndex) && ElbowReady);

        private void DrawKScores()
        {
            if (ClustKScoresPanel == null || CmbClustAlgo == null) return;
            int algo = CmbClustAlgo.SelectedIndex;
            if (!KScoresValid)
            {
                // Like the elbow chart, the silhouette chart stays laid out for elbow methods and Hierarchical
                // (a chart first shown from a collapsed panel can stay blank).
                bool keepLaidOut = UsesElbow(algo) || (algo == 2 && ClustDendroBorder.Visibility == Visibility.Visible);
                ClustKScoresPanel.Visibility = keepLaidOut ? Visibility.Visible : Visibility.Collapsed;
                ClustPurityBorder.Visibility = Visibility.Collapsed;
                ClustSilhouetteChart.Series = Array.Empty<ISeries>();
                ClustPurityChart.Series = Array.Empty<ISeries>();
                TxtSilhouetteInfo.Text = algo == 2 ? "Click ‘Show dendrogram’ to plot the silhouette for k = 1…10."
                                                   : "Click ‘Show elbow method’ to plot the silhouette (and purity, when a label is kept aside) for each k.";
                return;
            }
            if (!_kScoreClicksHooked)
            {
                ClustSilhouetteChart.DataPointerDown += KScoreChart_DataPointerDown;
                ClustPurityChart.DataPointerDown += KScoreChart_DataPointerDown;
                _kScoreClicksHooked = true;
            }
            ClustKScoresPanel.Visibility = Visibility.Visible;
            int chosen = CurrentClustK();

            var sil = _kScores.Where(s => !double.IsNaN(s.Silhouette)).Select(s => (s.K, s.Silhouette)).ToArray();
            DrawKLine(ClustSilhouetteChart, sil, chosen, "Mean silhouette");
            int bestSil = sil.Length == 0 ? -1 : sil.OrderByDescending(p => p.Silhouette).First().K;
            string sampled = (_kScores[0].Labels?.Length ?? 0) > ClusteringEngine.SilhouetteSampleRows
                ? $" Computed on a random sample of {ClusteringEngine.SilhouetteSampleRows} rows." : "";
            TxtSilhouetteInfo.Text = (sil.Length == 0 ? "Silhouette needs at least two clusters."
                : $"Highest at k = {bestSil}. Higher = tighter, better separated clusters (−1..1). Click a point to choose k.") + sampled;

            string name = SelectedTruthColumn();
            string[] truth = null;
            if (name != null && _kScoresTruth != null && _kScoresTruth.TryGetValue(name, out var t) && t.Length == (_kScores[0].Labels?.Length ?? -1)) truth = t;
            if (truth == null)
            {
                ClustPurityBorder.Visibility = Visibility.Collapsed;
                ClustPurityChart.Series = Array.Empty<ISeries>();
                if (name != null)
                {
                    // A column was chosen after the charts were made: ask for a new curve.
                    TxtSilhouetteInfo.Text += $" Show the {(_kScoresFromDendrogram ? "dendrogram" : "elbow method")} again to add purity vs \"{name}\".";
                }
                RefreshKCharts();
                return;
            }
            var pur = _kScores.Select(s => (s.K, ClusterPurity.Compute(s.Labels, truth, name))).Where(p => p.Item2.Scored > 0)
                              .Select(p => (p.K, p.Item2.Purity)).ToArray();
            ClustPurityBorder.Visibility = pur.Length > 0 ? Visibility.Visible : Visibility.Collapsed;
            DrawKLine(ClustPurityChart, pur, chosen, "Purity", ChartTheme.Accent);
            TxtPurityChartTitle.Text = $"Purity by k · vs \"{name}\"";
            TxtPurityInfo.Text = "Share of rows in their cluster's most common class (0..1). It keeps rising with k, so look for where it levels off.";
            RefreshKCharts();
        }

        // Charts that just became visible need a layout pass, then an immediate redraw.
        private void RefreshKCharts()
        {
            void Update()
            {
                foreach (var chart in new[] { ClustSilhouetteChart, ClustPurityChart })
                    if (chart.IsVisible) chart.CoreChart.Update(new LiveChartsCore.Kernel.ChartUpdateParams { Throttling = false });
            }
            Update();
            Dispatcher.BeginInvoke(new Action(Update), System.Windows.Threading.DispatcherPriority.Loaded);
        }

        private void DrawKLine(CartesianChart chart, (int k, double v)[] points, int chosen, string yName, SKColor? color = null)
        {
            var c = color ?? ChartTheme.Navy;
            var series = new List<ISeries>
            {
                new LineSeries<ObservablePoint>
                {
                    Name = yName,
                    Values = points.Select(p => new ObservablePoint(p.k, p.v)).ToArray(),
                    Stroke = new SolidColorPaint(c) { StrokeThickness = 2.5f },
                    Fill = null, GeometrySize = 9, LineSmoothness = 0,
                    GeometryStroke = new SolidColorPaint(c) { StrokeThickness = 2 },
                    GeometryFill = new SolidColorPaint(SKColors.White),
                    YToolTipLabelFormatter = p => p.Coordinate.PrimaryValue.ToString("F4", CultureInfo.InvariantCulture)
                }
            };
            var hit = points.FirstOrDefault(p => p.k == chosen);
            if (hit.k > 0)
                series.Add(new ScatterSeries<ObservablePoint>
                {
                    Name = $"Chosen k = {chosen}",
                    Values = new[] { new ObservablePoint(hit.k, hit.v) },
                    Fill = new SolidColorPaint(ChartTheme.Accent), Stroke = null, GeometrySize = 15
                });
            chart.Series = series.ToArray();
            chart.XAxes = new[] { new Axis { Name = "Number of clusters (k)", MinStep = 1, NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
            chart.YAxes = new[] { new Axis { Name = yName, NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10,
                                             Labeler = v => v.ToString("0.###", CultureInfo.InvariantCulture) } };
        }

        private void KScoreChart_DataPointerDown(IChartView chart, IEnumerable<ChartPoint> points)
        {
            var hit = points?.Select(p => p.Context.DataSource as ObservablePoint).FirstOrDefault(p => p?.X != null);
            if (hit == null) return;
            Dispatcher.Invoke(() => TxtClustK.Text = ((int)Math.Round(hit.X.Value)).ToString(CultureInfo.InvariantCulture));
        }
    }
}
