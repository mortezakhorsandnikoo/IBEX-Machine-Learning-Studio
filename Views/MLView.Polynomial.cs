using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using ArchiAI.ML;

// LiveCharts2
using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using LiveChartsCore.SkiaSharpView.Painting.Effects;
using LiveChartsCore.SkiaSharpView.Drawing.Geometries;
using LiveChartsCore.Defaults;
using SkiaSharp;

namespace ArchiAI.Views
{
    // Second partial for the Polynomial Regression tab.
    // Shares _dataset / _loadedCsvPath with the main MLView partial.
    public partial class MLView
    {
        private PolynomialRegressionResult _polyResult;
        private bool _polyCrossValidated;
        public bool IsTrainingPolynomial { get; private set; }

        private void ResetPolynomialResults()
        {
            PolyCvTable.Show(null);
            PolyShowDegreeSearch(null);
            _polyResult = null;
            _polyModel = null;
            _polyInputs.Clear();
            PolyPredictInputs.Children.Clear();
            PolyPredictResult.Text = "";
            PolyMetricsText.Text = "Train a model to see metrics.";
            PolyEquationText.Text = "";
            // Keep plot surfaces measured, even without data: collapsing them can skip the first render.
            SetPolyStatus("Ready to explore. Select a target and train your model to reveal the charts.");
            foreach (var chart in new[] { PolyCostChart, PolyScatterChart, PolyResidualChart, PolyImportanceChart })
                chart.Series = Array.Empty<ISeries>();
        }

        // ---- Theme colors (match the app) ----
        private static readonly SKColor PolyAccent = ChartTheme.Navy;
        private static readonly SKColor PolyYellow = ChartTheme.Blue;
        private static readonly SKColor PolyRed = ChartTheme.Accent;
        private static readonly SKColor PolyText = SKColor.Parse("#334155");
        private static readonly SKColor PolyGrid = SKColor.Parse("#E2E7EF");

        // Call this from LoadCsv_Click / RefreshDataPreview so the target combo
        // always reflects the CURRENT (post-preprocessing) dataset.
        public void RefreshPolyCombos()
        {
            if (PolyTargetCombo == null) return;
            int prev = PolyTargetCombo.SelectedIndex;
            PolyTargetCombo.Items.Clear();
            if (_dataset != null)
                foreach (var h in _dataset.Headers)
                    PolyTargetCombo.Items.Add(h);
            if (prev >= 0 && prev < PolyTargetCombo.Items.Count)
                PolyTargetCombo.SelectedIndex = prev;
            else if (PolyTargetCombo.Items.Count > 0)
                PolyTargetCombo.SelectedIndex = PolyTargetCombo.Items.Count - 1;
        }

        // Fires whenever the Polynomial panel becomes visible (tab opened / algorithm
        // selected). Repopulates the target combo from the CURRENT preprocessed dataset,
        // so you never have to wire anything into RefreshDataPreview().
        private void PolyPanel_IsVisibleChanged(object sender, DependencyPropertyChangedEventArgs e)
        {
            if (e.NewValue is bool visible && visible) RefreshPolyCombos();
        }

        // Algorithm selector for the single "Regression" tab.
        // Shows exactly one algorithm's panel. To add a new regression algorithm later:
        //   1) add a <ComboBoxItem> to CmbRegAlgo in the XAML,
        //   2) add its panel Grid (x:Name="Panel_Xxx") to the tab,
        //   3) add one line here toggling that panel.
        private void RegAlgo_Changed(object sender, SelectionChangedEventArgs e)
        {
            if (PanelLinear == null || PanelPoly == null || PanelAdvanced == null) return;
            int idx = CmbRegAlgo.SelectedIndex;
            // 0 = Linear, 1 = Polynomial, 2+ = advanced IRegressionModel algorithms
            PanelLinear.Visibility = idx == 0 ? Visibility.Visible : Visibility.Collapsed;
            PanelPoly.Visibility = idx == 1 ? Visibility.Visible : Visibility.Collapsed;
            PanelAdvanced.Visibility = idx >= 2 ? Visibility.Visible : Visibility.Collapsed;
            if (idx >= 2) AdvOnSelected();   // populate target + build hyperparameter sliders
        }

        private async void PolyTrain_Click(object sender, RoutedEventArgs e)
        {
            if (IsTrainingPolynomial) return;
            if (_dataset == null || _dataset.RowCount < 2)
            {
                SetPolyStatus("Import a CSV with at least two numeric rows from the Dataset page.", warning: true);
                return;
            }
            if (PolyTargetCombo.SelectedIndex < 0)
            {
                SetPolyStatus("Select the target column you want to predict.", warning: true);
                return;
            }

            int target = PolyTargetCombo.SelectedIndex;
            int degree = ParseInt(PolyDegreeBox?.Text, 2, 1, 8);
            bool autoDegree = PolyAutoDegree?.IsChecked == true;
            int maxDegree = ParseInt(PolyMaxDegreeBox?.Text, 5, 1, PolynomialRegressionEngine.MaxSearchDegree);
            var criterion = PolyCriterionCombo?.SelectedIndex == 1 ? DegreeCriterion.ValidationRmse : DegreeCriterion.ValidationR2;
            bool oneSE = PolyOneSE?.IsChecked == true;
            double lr = ParseDouble(PolyLearningRateBox?.Text, 0.01);
            int iters = ParseInt(PolyIterationsBox?.Text, 1000, 1, 200000);
            if (!PolySplit.TryRead(out var ratios, out bool useCV, out int folds, out string splitError)) { SetPolyStatus(splitError, warning: true); return; }
            // Degree search scores validation rows only, with the panel's validation method (Holdout or K-fold).
            if (autoDegree && !useCV && !ratios.HasValidation)
            {
                SetPolyStatus("Automatic degree selection needs validation rows: set Validation to Holdout % or K-fold. (The test set is never used to choose the degree.)", warning: true);
                return;
            }
            int seed = ParseSeed(PolySeedBox?.Text);
            bool standardize = PolyStandardize?.IsChecked == true;
            var polyReg = PolyRegCombo == null ? RegularizationType.None : (RegularizationType)PolyRegCombo.SelectedIndex;
            double polyLambda = 0;
            if (polyReg != RegularizationType.None &&
                (!double.TryParse(PolyLambdaBox?.Text, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out polyLambda) || polyLambda < 0 || !double.IsFinite(polyLambda)))
            { SetPolyStatus("Invalid lambda (λ): type a number ≥ 0.", warning: true); return; }
            var dataset = _dataset;
            ResetPolynomialResults();
            IsTrainingPolynomial = true;
            IsEnabled = false;
            SetPolyStatus(autoDegree ? $"Comparing degrees 1 to {maxDegree} on validation rows…" : "Training polynomial model… Your results will appear here.");
            bool searchKFold = useCV;
            var searchProgress = new Progress<int>(d => SetPolyStatus($"Comparing degrees on validation rows only · degree {d} of {maxDegree}…"));
            PolynomialDegreeSearchResult search = null;
            if (autoDegree) degree = 1;   // advice on failure refers to the simplest model
            try
            {
                var pipeline = CapturePredictionRecipe(target);
                PolynomialCVResult cv = null;
                var clock = System.Diagnostics.Stopwatch.StartNew();
                var result = await Task.Run(() =>
                {
                    if (autoDegree)
                    {
                        search = PolynomialRegressionEngine.SelectDegree(dataset, target, maxDegree, lr, iters, ratios, seed, standardize,
                            searchKFold, folds, criterion, searchProgress, oneSE, polyReg, polyLambda);
                        degree = search.BestDegree;
                    }
                    if (useCV)
                    {
                        cv = PolynomialRegressionEngine.CrossValidate(dataset, target, degree, lr, iters, folds, ratios, seed, standardize, polyReg, polyLambda);
                        return cv.FinalModel;
                    }
                    return PolynomialRegressionEngine.Train(dataset, target, degree, lr, iters, ratios, seed, standardize, polyReg, polyLambda);
                });
                clock.Stop();
                _polyResult = result;
                _polyCrossValidated = useCV;
                PolyDisplayResults(cv);
                if (search != null)
                    PolyMetricsText.Text = $"Best degree (automatic): {search.BestDegree} of 1–{search.Scores.Count}, by {PolyCriterionText(search.Criterion)}\n" + PolyMetricsText.Text;
                // LiveCharts must measure a visible surface before accepting its first series.
                PolyChartGrid.Visibility = Visibility.Visible;
                if (search != null) PolyDegreeCard.Visibility = Visibility.Visible;
                UpdateLayout();
                await Dispatcher.InvokeAsync(() => { }, System.Windows.Threading.DispatcherPriority.Loaded);
                PolyShowDegreeSearch(search);
                PolyDrawCostChart();
                PolyDrawScatter();
                PolyDrawResidual();
                PolyDrawImportance();
                foreach (var chart in new[] { PolyCostChart, PolyScatterChart, PolyResidualChart, PolyImportanceChart })
                    chart.CoreChart.Update(new LiveChartsCore.Kernel.ChartUpdateParams { Throttling = false });
                BuildPolyPredictInputs(pipeline);
                PolyScatterCaption.Text = "Light circles: train · Hollow circles: validation · Navy squares: test · Dashed: ideal";
                SetPolyStatus((search != null
                        ? $"Best degree: {search.BestDegree} (compared degrees 1–{search.Scores.Count} on validation rows only; see the chart and table). Final model uses degree {search.BestDegree}. "
                        : "") + (useCV
                    ? $"{cv.K}-fold validation complete on {result.TrainActual.Length} train + validation rows" +
                      (result.HasTest ? $"; final model scored on {result.TestActual.Length} test rows." : "; no test share, so the final model uses all rows.")
                    : $"Training complete · {result.TrainActual.Length} train · {result.ValActual.Length} validation · {result.TestActual.Length} test rows. Scroll to inspect all four charts."));
                // Train = fit on the training rows (all non-test rows under CV); validation = validation split
                // or K-fold mean; test = held-out test split (empty without a test share).
                MLRunHistory.AddRegression("Polynomial Regression", result.TargetName,
                    new RegScores(result.TrainR2, double.NaN, result.TrainMAE, result.TrainRMSE),
                    cv != null ? new RegScores(cv.MeanR2, double.NaN, cv.MeanMAE, cv.MeanRMSE)
                               : new RegScores(result.ValR2, double.NaN, result.ValMAE, result.ValRMSE),
                    new RegScores(result.R2, double.NaN, result.MAE, result.RMSE),
                    clock.Elapsed,
                    MLRunHistory.Settings(("Degree", search != null ? $"{degree} (auto, best of 1–{search.Scores.Count} by {PolyCriterionText(search.Criterion)})" : (object)degree), ("Learning rate", lr), ("Iterations", iters),
                        ("Regularization", polyReg == RegularizationType.None ? "None" : $"{polyReg} (λ = {polyLambda:G4})"),
                        ("Standardize inside model", standardize ? "On" : "Off"), ("Seed", seed), ("Validation", MLRunHistory.ValidationText(ratios, useCV ? folds : null))));
            }
            catch (PolynomialTrainingException ex)
            {
                ResetPolynomialResults();
                SetPolyStatus(PolyFailureAdvice(ex, target, degree, lr, standardize), warning: true);
            }
            catch (Exception ex)
            {
                ResetPolynomialResults();
                SetPolyStatus("Could not train: " + ex.Message, warning: true);
            }
            finally
            {
                IsTrainingPolynomial = false;
                IsEnabled = true;
            }
        }

        private static readonly System.Windows.Media.Brush PolyStatusNormal =
            new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(0x22, 0x34, 0x5A));
        private static readonly System.Windows.Media.Brush PolyStatusWarning =
            new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(0xC6, 0x28, 0x28));

        // Status line under the charts; warnings and errors are shown in red.
        private void SetPolyStatus(string text, bool warning = false)
        {
            PolyChartStatus.Text = text;
            PolyChartStatus.Foreground = warning ? PolyStatusWarning : PolyStatusNormal;
        }

        // Feature columns (target excluded) that no Normalize step has scaled. PCA outputs count as scaled.
        private List<string> UnscaledFeatures(int target)
        {
            var scaled = new HashSet<string>(_preprocessingSteps
                .SelectMany(s => s.Normalization?.Columns ?? (s.Outputs ?? Array.Empty<string>())), StringComparer.Ordinal);
            return _dataset.Headers.Where((h, i) => i != target && !scaled.Contains(h)).ToList();
        }

        // Advice that fits the situation: "normalize first" only when the data is not normalized yet.
        private string PolyFailureAdvice(PolynomialTrainingException ex, int target, int degree, double lr, bool standardize)
        {
            var sb = new System.Text.StringBuilder("Could not train: " + ex.Message);
            var unscaled = _dataset == null ? new List<string>() : UnscaledFeatures(target);
            if (!standardize && unscaled.Count > 0)
            {
                string cols = unscaled.Count <= 4 ? string.Join(", ", unscaled) : $"{string.Join(", ", unscaled.Take(4))} and {unscaled.Count - 4} more";
                sb.Append($"\n• The data is not normalized ({cols}). If you haven't done it yet, go to Prepare data → Normalize and do it first, then train again.");
            }
            if (ex.Diverged)
            {
                double max = ex.MaxStableLearningRate;
                if (double.IsFinite(max) && max > 0)
                    sb.Append($"\n• Lower the learning rate. With degree {degree} the largest stable value is about {max:G2}; try {NiceBelow(max / 2):G2} (you used {lr:G4}).");
                else
                    sb.Append($"\n• Lower the learning rate (you used {lr:G4}), for example by a factor of 10.");
                if (!standardize)
                    sb.Append("\n• Normalizing the columns does not scale their powers and products (a z-score of 5 becomes 125 as x³), " +
                              "so the terms stay very uneven. Tick \"Standardize features inside the model\" to scale each polynomial term; " +
                              "the current learning rate then usually works." +
                              (double.IsFinite(ex.MaxStableLearningRate) && ex.MaxStableLearningRate < 1e-4
                                  ? " (A learning rate this small would need a very large number of iterations.)" : ""));
                sb.Append("\n• Or lower the degree: higher powers make the terms much larger and more alike, so gradient descent needs a smaller step.");
            }
            else
                sb.Append("\n• Lower the degree, or normalize the data so powers of large values stay finite.");
            return sb.ToString();
        }

        // Largest 1, 2 or 5 × 10^k that is not above v (a readable learning rate to suggest).
        private static double NiceBelow(double v)
        {
            double p = Math.Pow(10, Math.Floor(Math.Log10(v)));
            foreach (double m in new[] { 5.0, 2.0, 1.0 }) if (m * p <= v) return m * p;
            return p;
        }

        private void PolyDisplayResults(PolynomialCVResult cv = null)
        {
            PolyCvTable.Show(cv?.Report);
            var r = _polyResult;
            if (PolyMetricsText != null)
            {
                var sb = new System.Text.StringBuilder($"Degree: {r.Degree} · {r.FeatureNames.Length} terms\n\n");
                if (cv != null)
                {
                    sb.AppendLine($"══════ {cv.K}-FOLD CV (validation folds) ══════");
                    sb.AppendLine($"R²:     {cv.MeanR2:0.####} ± {cv.StdR2:0.####}");
                    sb.AppendLine($"RMSE:   {cv.MeanRMSE:0.####} ± {cv.StdRMSE:0.####}");
                    sb.AppendLine($"MAE:    {cv.MeanMAE:0.####} ± {cv.StdMAE:0.####}");
                    sb.AppendLine();
                }
                AppendRegBlock(sb, cv == null ? "TRAIN SET" : (r.HasTest ? "FINAL FIT (train + validation rows)" : "FINAL FIT (all rows)"),
                    r.TrainR2, r.TrainMAE, r.TrainRMSE, false, r.TrainMSE);
                AppendRegBlock(sb, "VALIDATION SET", r.ValR2, r.ValMAE, r.ValRMSE, false, r.ValMSE);
                AppendRegBlock(sb, "TEST SET", r.R2, r.MAE, r.RMSE, false, r.MSE);
                PolyMetricsText.Text = sb.ToString().TrimEnd();
            }
            if (PolyEquationText != null)
                PolyEquationText.Text = r.Equation;
        }

        private void PolyDrawCostChart()
        {
            var pts = _polyResult.CostHistory
                .Select((c, i) => new ObservablePoint(i, c)).ToArray();

            PolyCostChart.Series = new ISeries[]
            {
                new LineSeries<ObservablePoint>
                {
                    Values = pts,
                    Name = "Cost",
                    Stroke = new SolidColorPaint(PolyAccent, 2),
                    Fill = null,
                    GeometrySize = 0,
                    LineSmoothness = 0
                }
            };
            PolyCostChart.XAxes = MakeAxes("Iteration");
            PolyCostChart.YAxes = MakeAxes("Cost");
        }

        private void PolyDrawScatter()
        {
            var train = _polyResult.TrainActual
                .Select((a, i) => new ObservablePoint(a, _polyResult.TrainPredictions[i])).ToArray();
            var test = _polyResult.TestActual
                .Select((a, i) => new ObservablePoint(a, _polyResult.TestPredictions[i])).ToArray();
            var val = _polyResult.ValActual
                .Select((a, i) => new ObservablePoint(a, _polyResult.ValPredictions[i])).ToArray();

            // Ideal y = x reference line spanning the actual range.
            var allActual = _polyResult.TrainActual.Concat(_polyResult.TestActual).Concat(_polyResult.ValActual).ToArray();
            double lo = allActual.Min(), hi = allActual.Max();
            if (lo == hi) { lo -= 0.5; hi += 0.5; }

            PolyScatterChart.Series = new ISeries[]
            {
                new LineSeries<ObservablePoint>
                {
                    Values = new [] { new ObservablePoint(lo, lo), new ObservablePoint(hi, hi) },
                    Name = "Ideal",
                    Stroke = new SolidColorPaint(PolyText, 1) { PathEffect = new DashEffect(new float[]{4,4}) },
                    Fill = null, GeometrySize = 0
                },
                // Same blue family, but clearly apart: train = light steel-blue circles (behind),
                // validation = hollow blue circles, test = navy squares with a white rim (on top).
                new ScatterSeries<ObservablePoint>
                {
                    Values = train, Name = "Train",
                    Fill = new SolidColorPaint(ChartTheme.Steel.WithAlpha(200)),
                    Stroke = new SolidColorPaint(ChartTheme.Blue, 1),
                    GeometrySize = 7
                },
                new ScatterSeries<ObservablePoint>
                {
                    Values = val, Name = "Validation",
                    Fill = new SolidColorPaint(SKColors.White),
                    Stroke = new SolidColorPaint(ChartTheme.Blue, 1.6f),
                    GeometrySize = 8
                },
                new ScatterSeries<ObservablePoint, SquareGeometry>
                {
                    Values = test, Name = "Test",
                    Fill = new SolidColorPaint(PolyAccent),
                    Stroke = new SolidColorPaint(SKColors.White, 1),
                    GeometrySize = 8
                }
            };
            PolyScatterChart.XAxes = MakeAxes("Actual");
            PolyScatterChart.YAxes = MakeAxes("Predicted");
        }

        private void PolyDrawResidual()
        {
            // Test residuals; without a test share, validation residuals; otherwise training residuals.
            var (act, pred) = _polyResult.HasTest ? (_polyResult.TestActual, _polyResult.TestPredictions)
                : _polyResult.ValActual.Length > 0 ? (_polyResult.ValActual, _polyResult.ValPredictions)
                : (_polyResult.TrainActual, _polyResult.TrainPredictions);
            var res = act.Select((a, i) => new ObservablePoint(pred[i], a - pred[i])).ToArray();

            PolyResidualChart.Series = new ISeries[]
            {
                new ScatterSeries<ObservablePoint>
                {
                    Values = res, Name = "Residual",
                    Fill = new SolidColorPaint(PolyRed), GeometrySize = 7
                }
            };
            PolyResidualChart.XAxes = MakeAxes("Predicted");
            PolyResidualChart.YAxes = MakeAxes("Residual");
        }

        private const int PolyImportanceMaxBars = 40;

        // Terms ranked by |coefficient|, largest first.
        private List<(string Name, double Value)> PolyRankedTerms() => _polyResult.FeatureNames
            .Select((n, i) => (Name: n, Value: Math.Abs(_polyResult.Weights[i])))
            .OrderByDescending(t => t.Value)
            .ToList();

        private static ISeries[] PolyImportanceSeries(List<(string Name, double Value)> terms) => new ISeries[]
        {
            new ColumnSeries<double>
            {
                YToolTipLabelFormatter = p => (p.Index < terms.Count ? terms[p.Index].Name + ": " : "") + ChartTheme.Tip(p.Coordinate.PrimaryValue),
                Values = terms.Select(t => t.Value).ToArray(), Name = "|Weight|",
                Fill = new SolidColorPaint(PolyAccent), MaxBarWidth = 28
            }
        };

        private static Axis PolyTermAxis(List<(string Name, double Value)> terms, int total, double textSize) => new Axis
        {
            Name = total > terms.Count ? $"Largest {terms.Count} of {total} terms" : null,
            NameTextSize = textSize,
            NamePaint = new SolidColorPaint(PolyText) { SKTypeface = ChartTheme.Typeface },
            Labels = terms.Select(t => t.Name).ToList(),
            MinStep = 1, ForceStepToMin = true,   // show every term
            LabelsRotation = -90,                 // vertical, read bottom-to-top: long names never overlap
            TextSize = textSize,
            // Typeface with real superscript digits (x², x³) and the middle dot used for products.
            LabelsPaint = new SolidColorPaint(PolyText) { SKTypeface = ChartTheme.Typeface },
            SeparatorsPaint = new SolidColorPaint(PolyGrid)
        };

        private void PolyDrawImportance()
        {
            // Largest coefficients first; the panel shows the top 40 so labels stay readable.
            // Enlarge shows every term.
            var ranked = PolyRankedTerms();
            int total = ranked.Count;
            if (total > PolyImportanceMaxBars) ranked = ranked.Take(PolyImportanceMaxBars).ToList();
            PolyImportanceChart.Series = PolyImportanceSeries(ranked);
            PolyImportanceChart.XAxes = new Axis[] { PolyTermAxis(ranked, total, ranked.Count > 25 ? 10 : 12) };
            PolyImportanceChart.YAxes = MakeAxes("|Coefficient|");
        }

        // Large window with every term: wide enough for one readable label per bar, horizontal
        // scrolling, mouse-wheel zoom on the term axis, and a PNG export sized for a paper figure.
        private void PolyImportanceEnlarge_Click(object sender, RoutedEventArgs e)
        {
            if (_polyResult == null) { SetPolyStatus("Train a model first, then enlarge the coefficient chart.", warning: true); return; }
            var terms = PolyRankedTerms();
            const double slot = 24;   // px per bar at 13 px labels
            var chart = new LiveChartsCore.SkiaSharpView.WPF.CartesianChart
            {
                Series = PolyImportanceSeries(terms),
                XAxes = new Axis[] { PolyTermAxis(terms, terms.Count, 13) },
                YAxes = MakeAxes("|Coefficient|"),
                ZoomMode = LiveChartsCore.Measure.ZoomAndPanMode.X,
                Width = Math.Max(1000, terms.Count * slot + 120),
                Height = 620
            };
            var scroll = new ScrollViewer
            {
                Content = chart, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
                VerticalScrollBarVisibility = ScrollBarVisibility.Disabled, Background = System.Windows.Media.Brushes.White
            };
            var save = new Button
            {
                Content = "Save PNG", Padding = new Thickness(14, 6, 14, 6), Margin = new Thickness(0, 0, 8, 0),
                Background = PolyStatusNormal, Foreground = System.Windows.Media.Brushes.White, BorderThickness = new Thickness(0)
            };
            var hint = new TextBlock
            {
                Text = $"{terms.Count} terms, largest first · mouse wheel zooms the term axis, drag to pan · Save PNG uses the Export sizes",
                Foreground = new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(0x64, 0x74, 0x8B)),
                VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(12, 0, 0, 0)
            };
            var bar = new DockPanel { Margin = new Thickness(12) };
            DockPanel.SetDock(save, Dock.Right);
            bar.Children.Add(save);
            bar.Children.Add(hint);
            var root = new DockPanel { Background = System.Windows.Media.Brushes.White };
            DockPanel.SetDock(bar, Dock.Bottom);
            root.Children.Add(bar);
            root.Children.Add(scroll);
            var win = new Window
            {
                Title = "Coefficient magnitude", Width = 1100, Height = 760, Content = root,
                Owner = Window.GetWindow(this), WindowStartupLocation = WindowStartupLocation.CenterOwner,
                Background = System.Windows.Media.Brushes.White
            };
            save.Click += (_, __) =>
            {
                var dlg = new Microsoft.Win32.SaveFileDialog { Filter = "PNG image (*.png)|*.png", FileName = "poly_coefficients.png" };
                if (dlg.ShowDialog(win) != true) return;
                try { MlExportChart(chart, dlg.FileName); }
                catch (Exception ex) { MessageBox.Show(win, "Could not save: " + ex.Message, "Save PNG"); }
            };
            win.Show();
        }

        // ---- shared small helpers (also used by Visualization partial) ----
        // Returns Axis[]; IEnumerable<Axis> is covariantly assignable to the
        // chart's XAxes/YAxes (IEnumerable<ICartesianAxis>), so no extra using needed.
        private static Axis[] MakeAxes(string name) => new Axis[]
        {
            new Axis
            {
                Name = name,
                TextSize = 11,
                NameTextSize = 12,
                NamePaint = new SolidColorPaint(PolyText),
                LabelsPaint = new SolidColorPaint(PolyText),
                SeparatorsPaint = new SolidColorPaint(PolyGrid)
            }
        };

        private static int ParseInt(string s, int fallback, int min, int max)
        {
            if (int.TryParse(s, out int v)) return Math.Max(min, Math.Min(max, v));
            return fallback;
        }

        private static double ParseDouble(string s, double fallback)
        {
            if (double.TryParse(s, out double v)) return v;
            return fallback;
        }
    }
}
