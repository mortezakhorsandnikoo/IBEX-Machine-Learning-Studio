using System;
using System.Collections.Generic;
using System.Data;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using ArchiAI.ML;

using LiveChartsCore;
using LiveChartsCore.Defaults;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using LiveChartsCore.SkiaSharpView.Painting.Effects;
using LiveChartsCore.SkiaSharpView.WPF;
using SkiaSharp;

namespace ArchiAI.Views
{
    // Polynomial regression: automatic degree selection (charts + table of train vs validation per degree).
    public partial class MLView
    {
        private PolynomialDegreeSearchResult _polyDegreeSearch;
        private const string PolyBestMark = "★ Best";

        private static string PolyCriterionText(DegreeCriterion c) =>
            c == DegreeCriterion.ValidationRmse ? "lowest validation RMSE" : "highest validation R²";

        private void PolyAutoDegree_Changed(object sender, RoutedEventArgs e)
        {
            bool auto = PolyAutoDegree?.IsChecked == true;
            if (PolyAutoPanel != null) PolyAutoPanel.Visibility = auto ? Visibility.Visible : Visibility.Collapsed;
            if (PolyDegreeBox != null)
            {
                PolyDegreeBox.IsEnabled = !auto;
                PolyDegreeBox.ToolTip = auto ? "Chosen automatically: see Max degree (N) below." : null;
            }
        }

        // null hides the card and clears it.
        private void PolyShowDegreeSearch(PolynomialDegreeSearchResult search)
        {
            _polyDegreeSearch = search;
            if (PolyDegreeCard == null) return;
            if (search == null)
            {
                PolyDegreeCard.Visibility = Visibility.Collapsed;
                PolyDegreeGrid.ItemsSource = null;
                PolyDegreeCaption.Text = "";
                PolyDegreeR2Chart.Series = Array.Empty<ISeries>();
                PolyDegreeRmseChart.Series = Array.Empty<ISeries>();
                return;
            }
            PolyDegreeCard.Visibility = Visibility.Visible;

            string how = search.UsedKFold
                ? $"{search.K}-fold cross-validation on the {search.ValidationRows} train + validation rows (scores are fold means ± std)"
                : $"trained on {search.TrainRows} train rows, scored on {search.ValidationRows} validation rows";
            // One short sentence on the card; the full explanation is in the tooltip.
            PolyDegreeCaption.Text =
                $"Best degree: {search.BestDegree} of 1–{search.Scores.Count}, by {PolyCriterionText(search.Criterion)} " +
                (search.UsedKFold ? $"({search.K}-fold CV" : "(holdout validation") + (search.OneStandardError ? ", 1-SE rule" : "") + "; test set not used).";
            PolyDegreeCaption.ToolTip =
                $"Each degree from 1 to {search.Scores.Count} was {how}. " +
                (search.TestRows > 0 ? $"The {search.TestRows} test rows were not used here; they score only the final degree-{search.BestDegree} model. " : "No test share is set, so the final model has no test score. ") +
                (search.OneStandardError
                    ? $"Top mean score: degree {search.TopScoreDegree}. Chosen: degree {search.BestDegree}, the simplest degree within one standard error of it ({PolyCriterionText(search.Criterion)})."
                    : $"Best degree: {search.BestDegree}, by {PolyCriterionText(search.Criterion)} (ties go to the lower degree).");

            PolyDegreeGrid.ItemsSource = PolyDegreeTable(search).DefaultView;

            var ok = search.Scores.Where(s => s.Ok).ToList();
            PolyDegreeR2Chart.Series = PolyDegreeSeries(ok, s => s.TrainR2, s => s.ValR2, search.BestDegree);
            PolyDegreeR2Chart.XAxes = PolyDegreeAxis(search.Scores.Count);
            PolyDegreeR2Chart.YAxes = MakeAxes("R²");
            PolyDegreeRmseChart.Series = PolyDegreeSeries(ok, s => s.TrainRMSE, s => s.ValRMSE, search.BestDegree);
            PolyDegreeRmseChart.XAxes = PolyDegreeAxis(search.Scores.Count);
            PolyDegreeRmseChart.YAxes = MakeAxes("RMSE");
            PolyDegreeR2Chart.LegendPosition = PolyDegreeRmseChart.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;
            foreach (var chart in new[] { PolyDegreeR2Chart, PolyDegreeRmseChart })
                chart.CoreChart.Update(new LiveChartsCore.Kernel.ChartUpdateParams { Throttling = false });
        }

        private static DataTable PolyDegreeTable(PolynomialDegreeSearchResult search)
        {
            var t = new DataTable();
            string val = search.UsedKFold ? "Validation (mean ± std)" : "Validation";
            foreach (string c in new[] { "Degree", "Terms", "Train R²", val + " R²", "Train RMSE", val + " RMSE", "Validation MAE", "Time (s)", "Result" })
                t.Columns.Add(c);
            string F(double v) => double.IsFinite(v) ? v.ToString("0.####", CultureInfo.CurrentCulture) : "N/A";
            string PM(double v, double sd) => !double.IsFinite(v) ? "N/A" : search.UsedKFold && double.IsFinite(sd) ? $"{F(v)} ± {F(sd)}" : F(v);
            foreach (var s in search.Scores)
            {
                string result = s.Degree == search.BestDegree ? PolyBestMark
                    : s.Degree == search.TopScoreDegree ? "Top mean score (not clearly better: within 1 SE)" : s.Error ?? "";
                if (s.Ok)
                    t.Rows.Add(s.Degree, s.Terms, F(s.TrainR2), PM(s.ValR2, s.ValR2Std), F(s.TrainRMSE), PM(s.ValRMSE, s.ValRMSEStd), F(s.ValMAE),
                        s.Duration.TotalSeconds.ToString("0.00", CultureInfo.CurrentCulture), result);
                else
                    t.Rows.Add(s.Degree, s.Terms, "—", "—", "—", "—", "—", s.Duration.TotalSeconds.ToString("0.00", CultureInfo.CurrentCulture), result);
            }
            return t;
        }

        private void PolyDegreeGrid_LoadingRow(object sender, DataGridRowEventArgs e)
        {
            bool best = e.Row.Item is DataRowView row && (string)row["Result"] == PolyBestMark;
            e.Row.FontWeight = best ? FontWeights.Bold : FontWeights.Normal;
            e.Row.Background = best ? new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(0xF6, 0xE7, 0xE2)) : null;
        }

        // Train (light steel) and validation (navy) lines, plus the chosen degree as a brick marker
        // on the validation line and a dashed brick vertical line.
        private static ISeries[] PolyDegreeSeries(List<PolynomialDegreeScore> ok,
            Func<PolynomialDegreeScore, double> train, Func<PolynomialDegreeScore, double> val, int best)
        {
            ObservablePoint[] Pts(Func<PolynomialDegreeScore, double> f) =>
                ok.Where(s => double.IsFinite(f(s))).Select(s => new ObservablePoint(s.Degree, f(s))).ToArray();
            var trainPts = Pts(train);
            var valPts = Pts(val);
            var all = trainPts.Concat(valPts).Select(p => p.Y ?? 0).ToArray();
            double lo = all.Length > 0 ? all.Min() : 0, hi = all.Length > 0 ? all.Max() : 1;
            if (hi - lo < 1e-12) { lo -= 0.5; hi += 0.5; }
            var bestRow = ok.FirstOrDefault(s => s.Degree == best);
            var series = new List<ISeries>
            {
                new LineSeries<ObservablePoint>
                {
                    Values = new[] { new ObservablePoint(best, lo), new ObservablePoint(best, hi) },
                    Name = $"Best degree ({best})",
                    Stroke = new SolidColorPaint(ChartTheme.Accent.WithAlpha(150), 1.5f) { PathEffect = new DashEffect(new float[] { 5, 4 }) },
                    Fill = null, GeometrySize = 0, LineSmoothness = 0
                },
                new LineSeries<ObservablePoint>
                {
                    Values = trainPts, Name = "Train",
                    Stroke = new SolidColorPaint(ChartTheme.Blue, 2), Fill = null,
                    GeometrySize = 8, GeometryFill = new SolidColorPaint(SKColors.White), GeometryStroke = new SolidColorPaint(ChartTheme.Blue, 2),
                    LineSmoothness = 0
                },
                new LineSeries<ObservablePoint>
                {
                    Values = valPts, Name = "Validation",
                    Stroke = new SolidColorPaint(ChartTheme.Navy, 2.5f), Fill = null,
                    GeometrySize = 9, GeometryFill = new SolidColorPaint(ChartTheme.Navy), GeometryStroke = new SolidColorPaint(ChartTheme.Navy, 1),
                    LineSmoothness = 0
                }
            };
            if (bestRow != null && double.IsFinite(val(bestRow)))
                series.Add(new ScatterSeries<ObservablePoint>
                {
                    Values = new[] { new ObservablePoint(best, val(bestRow)) }, Name = "Chosen",
                    Fill = new SolidColorPaint(ChartTheme.Accent), Stroke = new SolidColorPaint(SKColors.White, 2),
                    GeometrySize = 16
                });
            return series.ToArray();
        }

        private static Axis[] PolyDegreeAxis(int maxDegree)
        {
            var axis = MakeAxes("Degree")[0];
            axis.MinStep = 1; axis.ForceStepToMin = true;
            axis.MinLimit = 0.7; axis.MaxLimit = maxDegree + 0.3;
            axis.Labeler = v => Math.Abs(v - Math.Round(v)) < 1e-6 ? Math.Round(v).ToString(CultureInfo.InvariantCulture) : "";
            return new[] { axis };
        }
    }
}
