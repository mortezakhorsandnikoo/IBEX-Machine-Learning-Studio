using System;
using System.Collections.Generic;
using System.Data;
using System.Globalization;
using System.Linq;
using System.Windows;
using ArchiAI.ML;

using LiveChartsCore;
using LiveChartsCore.Defaults;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using LiveChartsCore.SkiaSharpView.Painting.Effects;
using SkiaSharp;

namespace ArchiAI.Views
{
    // Automatic hyperparameter tuning: shared display of the search (charts + table) for
    // Linear regression, Advanced regression and Classification.
    public partial class MLView
    {
        // Wires the three option blocks to their split panels and fills the grid descriptions.
        private void InitTuning()
        {
            LinTune?.SetCriteria("Validation R² (highest)", "Validation RMSE (lowest)");
            AdvTune?.SetCriteria("Validation R² (highest)", "Validation RMSE (lowest)");
            ClsTune?.SetCriteria("Validation accuracy (highest)", "Validation macro-F1 (highest)");
            LinTune?.Bind(LinSplit); AdvTune?.Bind(AdvSplit); ClsTune?.Bind(ClsSplit);
            LinTune?.SetGrid(TuneGrids.Describe(TuneGrids.LinearLambda()) + " Needs L1 or L2 regularization.");
            UpdateAdvTuneGrid();
            UpdateClsTuneGrid();
            if (ChkAdvStandardize != null)
            {
                ChkAdvStandardize.Checked += (_, __) => UpdateAdvTauHint();
                ChkAdvStandardize.Unchecked += (_, __) => UpdateAdvTauHint();
            }
        }

        private void UpdateAdvTuneGrid() => AdvTune?.SetGrid(TuneGrids.Describe(TuneGrids.Regression(AdvType())));

        private void UpdateClsTuneGrid()
        {
            if (ClsTune == null || CmbClsAlgo == null) return;
            var t = (ClassifierType)Math.Max(0, CmbClsAlgo.SelectedIndex);
            RefreshClsTuneKnnPanel();
            if (ClsTuneKOnly) { ClsTune.SetGrid(ClsKRangeText()); return; }
            string extra = t == ClassifierType.KNN ? " K values larger than the training rows are skipped." :
                           t == ClassifierType.LogisticRegression || t == ClassifierType.SVM ? " Penalty None is tuned as L2." : "";
            ClsTune.SetGrid(TuneGrids.Describe(TuneGrids.Classification(t, int.MaxValue)) + extra);
        }

        private static string TuneHowText(TuneResult r) => r.UsedKFold
            ? $"{r.K}-fold cross-validation on the {r.ValidationRows} train + validation rows (scores are fold means ± std)"
            : $"trained on {r.TrainRows} train rows and scored on {r.ValidationRows} validation rows";

        // null hides the card.
        private static void ShowTuning(TuningCard card, TuneResult r)
        {
            if (card == null) return;
            card.Result = r;
            if (r == null)
            {
                card.Visibility = Visibility.Collapsed;
                card.Grid.ItemsSource = null;
                card.Caption.Text = "";
                card.ChartA.Series = Array.Empty<ISeries>();
                card.ChartB.Series = Array.Empty<ISeries>();
                return;
            }
            card.Visibility = Visibility.Visible;
            var m = r.Metrics;
            var best = r.Best;
            card.Caption.Text =
                $"{r.Algorithm}: each of the {r.Scores.Count} combinations was {TuneHowText(r)}. " +
                (r.TestRows > 0 ? $"The {r.TestRows} test rows were not used here; they score only the final model. " : "No test share is set, so the final model has no test score. ") +
                $"Chosen #{r.BestIndex} by {m.CriterionText} (ties go to the earlier row): {best?.Config.Label}. " +
                "These values were written into the settings boxes and used for the final model.";

            card.Grid.ItemsSource = TuneTable(r).DefaultView;
            var ok = r.Scores.Where(s => s.Ok).ToList();
            card.TitleA.Text = m.A + " by combination";
            if (card.SubtitleA != null) card.SubtitleA.Text = TuningCard.DefaultSubtitleA;
            card.TitleB.Text = m.B + " by combination";
            card.ChartA.Series = TuneSeries(ok, s => s.TrainA, s => s.ValA, r.BestIndex);
            card.ChartB.Series = TuneSeries(ok, s => s.TrainB, s => s.ValB, r.BestIndex);
            card.ChartA.XAxes = TuneAxis(r); card.ChartB.XAxes = TuneAxis(r);
            card.ChartA.YAxes = MakeAxes(m.A); card.ChartB.YAxes = MakeAxes(m.B);
            card.ChartA.LegendPosition = card.ChartB.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;
            foreach (var chart in new[] { card.ChartA, card.ChartB })
                chart.CoreChart.Update(new LiveChartsCore.Kernel.ChartUpdateParams { Throttling = false });
        }

        private static DataTable TuneTable(TuneResult r)
        {
            var t = new DataTable();
            var m = r.Metrics;
            string val = r.UsedKFold ? "Validation (mean ± std)" : "Validation";
            var labels = r.ParamLabels;
            t.Columns.Add("#");
            foreach (var l in labels) t.Columns.Add(l);
            foreach (string c in new[] { "Train " + m.A, val + " " + m.A, "Train " + m.B, val + " " + m.B, "Time (s)", "Result" })
                t.Columns.Add(c);
            string F(double v) => double.IsFinite(v) ? v.ToString("0.####", CultureInfo.CurrentCulture) : "N/A";
            string PM(double v, double sd) => !double.IsFinite(v) ? "N/A" : r.UsedKFold && double.IsFinite(sd) ? $"{F(v)} ± {F(sd)}" : F(v);
            foreach (var s in r.Scores)
            {
                var cells = new List<object> { s.Index };
                cells.AddRange(s.Config.Params.Select(p => (object)p.Text));
                string time = s.Duration.TotalSeconds.ToString("0.00", CultureInfo.CurrentCulture);
                string result = s.Index == r.BestIndex ? TuningCard.BestMark : s.Error ?? "";
                if (s.Ok) cells.AddRange(new object[] { F(s.TrainA), PM(s.ValA, s.ValAStd), F(s.TrainB), PM(s.ValB, s.ValBStd), time, result });
                else cells.AddRange(new object[] { "—", "—", "—", "—", time, result });
                t.Rows.Add(cells.ToArray());
            }
            return t;
        }

        // Train (light steel) and validation (navy) lines over the combination number,
        // the chosen combination as a brick marker and a dashed brick vertical line.
        // x: position on the x axis (default: the combination number; the k search uses k itself).
        private static ISeries[] TuneSeries(List<TuneScore> ok, Func<TuneScore, double> train, Func<TuneScore, double> val, int best,
            Func<TuneScore, double> x = null, string bestName = null)
        {
            x ??= s => s.Index;
            ObservablePoint[] Pts(Func<TuneScore, double> f) =>
                ok.Where(s => double.IsFinite(f(s))).Select(s => new ObservablePoint(x(s), f(s))).ToArray();
            var trainPts = Pts(train);
            var valPts = Pts(val);
            var all = trainPts.Concat(valPts).Select(p => p.Y ?? 0).ToArray();
            double lo = all.Length > 0 ? all.Min() : 0, hi = all.Length > 0 ? all.Max() : 1;
            if (hi - lo < 1e-12) { lo -= 0.5; hi += 0.5; }
            var bestRow = ok.FirstOrDefault(s => s.Index == best);
            double bx = bestRow != null ? x(bestRow) : best;
            var series = new List<ISeries>
            {
                new LineSeries<ObservablePoint>
                {
                    Values = new[] { new ObservablePoint(bx, lo), new ObservablePoint(bx, hi) },
                    Name = bestName ?? $"Chosen (#{best})",
                    Stroke = new SolidColorPaint(ChartTheme.Accent.WithAlpha(150), 1.5f) { PathEffect = new DashEffect(new float[] { 5, 4 }) },
                    Fill = null, GeometrySize = 0, LineSmoothness = 0
                },
                new LineSeries<ObservablePoint>
                {
                    Values = trainPts, Name = "Train",
                    Stroke = new SolidColorPaint(ChartTheme.Blue, 2), Fill = null,
                    GeometrySize = 7, GeometryFill = new SolidColorPaint(SKColors.White), GeometryStroke = new SolidColorPaint(ChartTheme.Blue, 2),
                    LineSmoothness = 0
                },
                new LineSeries<ObservablePoint>
                {
                    Values = valPts, Name = "Validation",
                    Stroke = new SolidColorPaint(ChartTheme.Navy, 2.5f), Fill = null,
                    GeometrySize = 8, GeometryFill = new SolidColorPaint(ChartTheme.Navy), GeometryStroke = new SolidColorPaint(ChartTheme.Navy, 1),
                    LineSmoothness = 0
                }
            };
            if (bestRow != null && double.IsFinite(val(bestRow)))
                series.Add(new ScatterSeries<ObservablePoint>
                {
                    Values = new[] { new ObservablePoint(bx, val(bestRow)) }, Name = "Best",
                    Fill = new SolidColorPaint(ChartTheme.Accent), Stroke = new SolidColorPaint(SKColors.White, 2),
                    GeometrySize = 15
                });
            return series.ToArray();
        }

        // x = combination number. With one hyperparameter and few values the value itself is shown.
        private static Axis[] TuneAxis(TuneResult r)
        {
            int n = r.Scores.Count;
            bool single = r.ParamLabels.Length == 1 && n <= 12;
            var axis = MakeAxes(single ? r.ParamLabels[0] : "Combination #")[0];
            axis.MinStep = n <= 24 ? 1 : Math.Ceiling(n / 12.0);
            axis.ForceStepToMin = true;
            axis.MinLimit = 0.5; axis.MaxLimit = n + 0.5;
            axis.Labeler = v =>
            {
                if (Math.Abs(v - Math.Round(v)) > 1e-6) return "";
                int i = (int)Math.Round(v);
                if (i < 1 || i > n) return "";
                return single ? r.Scores[i - 1].Config.Params[0].Text : i.ToString(CultureInfo.InvariantCulture);
            };
            return new[] { axis };
        }

        private static string TunedText(TuneResult r) => r?.Best == null ? "Off"
            : IsKOnly(r) ? $"k = {KOf(r.Best)} of {KOf(r.Scores[0])}..{KOf(r.Scores[^1])} by {r.Metrics.CriterionText}"
            : $"#{r.BestIndex} of {r.Scores.Count} by {r.Metrics.CriterionText}";
    }
}
