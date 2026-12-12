using ArchiAI.Helpers;
using ArchiAI.ML;
using LiveChartsCore;
using LiveChartsCore.SkiaSharpView;
using LiveChartsCore.SkiaSharpView.Painting;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Data;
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
        private ClassificationResult _clsResult;
        private ClassificationCVResult _clsCv;
        private readonly List<TextBox> _clsPredictBoxes = new();

        // Populate the class-target combo when the Classification tab is first shown.
        private void ClsPanel_IsVisibleChanged(object sender, DependencyPropertyChangedEventArgs e)
        {
            if (!(bool)e.NewValue || _dataset == null || CmbClsTarget == null) return;
            if (CmbClsTarget.Items.Cast<string>().SequenceEqual(_dataset.Headers)) return;
            CmbClsTarget.Items.Clear();
            foreach (var h in _dataset.Headers) CmbClsTarget.Items.Add(h);
            CmbClsTarget.SelectedIndex = _dataset.ColCount - 1;
        }

        // λ is hidden for "None"; L1 ratio only shows for Elastic-Net.
        private void ClsPenalty_Changed(object sender, SelectionChangedEventArgs e)
        {
            if (CmbClsPenalty == null || ClsLambdaRow == null || ClsL1RatioRow == null) return;
            int p = CmbClsPenalty.SelectedIndex;
            ClsLambdaRow.Visibility = p == 0 ? Visibility.Collapsed : Visibility.Visible;
            ClsL1RatioRow.Visibility = p == 3 ? Visibility.Visible : Visibility.Collapsed;
        }

        private void ClsAlgo_Changed(object sender, SelectionChangedEventArgs e)
        {
            if (ClsLogRegParams == null || ClsKnnParams == null) return;
            int i = CmbClsAlgo.SelectedIndex; // 0 LogReg,1 KNN,2 NB,3 SVM,4 RF,5 FastTree,6 LightGBM,7 XGBoost,8 ANN
            // Iterations + Learning Rate are used by LogReg, SVM, boosted (LR) and ANN (epochs)
            ClsLogRegParams.Visibility = (i == 0 || i == 3 || i == 5 || i == 6 || i == 7 || i == 8) ? Visibility.Visible : Visibility.Collapsed;
            ClsKnnParams.Visibility = i == 1 ? Visibility.Visible : Visibility.Collapsed;
            if (ClsSvmParams != null) ClsSvmParams.Visibility = i == 3 ? Visibility.Visible : Visibility.Collapsed;
            // trees/depth/leaf used by Random Forest + boosted (FastTree/LightGBM/XGBoost)
            if (ClsRfParams != null) ClsRfParams.Visibility = (i == 4 || i == 5 || i == 6 || i == 7) ? Visibility.Visible : Visibility.Collapsed;
            if (ClsAnnParams != null) ClsAnnParams.Visibility = i == 8 ? Visibility.Visible : Visibility.Collapsed;
            if (ClsPenaltyParams != null) ClsPenaltyParams.Visibility = (i == 0 || i == 3) ? Visibility.Visible : Visibility.Collapsed;
            ClsPenalty_Changed(null, null);
            if (ClsXgbRegParams != null) ClsXgbRegParams.Visibility = i == 7 ? Visibility.Visible : Visibility.Collapsed;
            if (ClsLgbmRegParams != null) ClsLgbmRegParams.Visibility = i == 6 ? Visibility.Visible : Visibility.Collapsed;
            UpdateClsTuneGrid();
        }

        private async void ClsTrain_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset == null) { TxtClsResults.Text = "Load data first!"; return; }
            if (ClsTune.IsRunning || _clsKCts != null) return;
            // ensure target combo is populated
            if (!CmbClsTarget.Items.Cast<string>().SequenceEqual(_dataset.Headers))
            {
                CmbClsTarget.Items.Clear();
                foreach (var h in _dataset.Headers) CmbClsTarget.Items.Add(h);
                CmbClsTarget.SelectedIndex = _dataset.ColCount - 1;
            }
            int targetCol = CmbClsTarget.SelectedIndex;
            if (targetCol < 0) { TxtClsResults.Text = "Select a target (class) column."; return; }

            var featureNames = new List<string>();
            for (int i = 0; i < _dataset.ColCount; i++)
                if (i != targetCol) featureNames.Add(_dataset.Headers[i]);

            if (!ClsSplit.TryRead(out var clsRatios, out bool useCv, out int folds, out string splitError)) { TxtClsResults.Text = splitError; return; }
            var engine = new ClassificationEngine
            {
                Type = (ClassifierType)CmbClsAlgo.SelectedIndex,
                Ratios = clsRatios,
                TrainTestSplit = clsRatios.Train,
                Seed = ParseSeed(TxtClsSeed.Text)
            };
            if (!int.TryParse(TxtClsIter.Text, out int iters) || iters < 1) iters = 500;
            if (!double.TryParse(TxtClsLR.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double lr) || lr <= 0) lr = 0.1;
            if (!int.TryParse(TxtClsK.Text, out int kn) || kn < 1) kn = 5;
            engine.Iterations = iters; engine.LearningRate = lr; engine.Neighbors = kn;
            engine.KnnWeights = (CmbClsKnnWeights?.SelectedIndex ?? 0) == 1 ? "distance" : "uniform";
            engine.KnnMetric = (CmbClsKnnMetric?.SelectedIndex ?? 0) switch { 1 => "manhattan", 2 => "chebyshev", _ => "euclidean" };
            engine.KnnAlgorithm = (CmbClsKnnAlgorithm?.SelectedIndex ?? 0) switch { 1 => "kd_tree", 2 => "ball_tree", _ => "brute" };
            // SVM + Random Forest params (fall back to defaults if boxes empty/invalid)
            // Regularization (scikit-learn names). Bad or negative entries fall back to the defaults.
            double Num(TextBox box, double fallback, double min = 0) =>
                box != null && double.TryParse(box.Text, NumberStyles.Any, CultureInfo.InvariantCulture, out double v) && v >= min ? v : fallback;
            engine.Penalty = (CmbClsPenalty?.SelectedIndex ?? 1) switch { 0 => "none", 2 => "l1", 3 => "elasticnet", _ => "l2" };
            engine.Lambda = Num(TxtClsLambda, 0.01);
            engine.L1Ratio = Math.Min(1, Num(TxtClsL1Ratio, 0.5));
            engine.AnnAlpha = Num(TxtClsAnnAlpha, 0.0001);
            engine.XgbLambda = Num(TxtClsXgbLambda, 1.0);
            engine.XgbAlpha = Num(TxtClsXgbAlpha, 0.0);
            engine.LgbmL2 = Num(TxtClsLgbmL2, 0.01);
            engine.LgbmL1 = Num(TxtClsLgbmL1, 0.0);
            if (TxtClsTrees != null && int.TryParse(TxtClsTrees.Text, out int trees) && trees > 0) engine.Trees = trees;
            if (TxtClsDepth != null && int.TryParse(TxtClsDepth.Text, out int depth) && depth > 0) engine.MaxDepth = depth;
            if (TxtClsLeaf != null && int.TryParse(TxtClsLeaf.Text, out int leaf) && leaf > 0) engine.MinLeaf = leaf;
            if (TxtClsAnnHidden != null && int.TryParse(TxtClsAnnHidden.Text, out int ah) && ah > 0) engine.AnnHidden = ah;
            if (TxtClsAnnLayers != null && int.TryParse(TxtClsAnnLayers.Text, out int al) && al > 0) engine.AnnLayers = al;

            engine.StandardizeFeatures = ChkClsStandardize.IsChecked == true;
            ClsCvTable.Show(null);
            int resetVersion = _pageResetVersions[3];
            var trainingData = _dataset;

            if (ClsKnnAutoKOn && ClsTune.IsOn)
            {
                TxtClsResults.Text = "Use either \"Find the best k automatically\" or \"Tune hyperparameters automatically\" (tuning already tries k), not both.";
                return;
            }
            // Automatic tuning: grid scored on validation rows only; the best values go into the boxes and are trained below.
            TuneResult tune = null;
            if (ClsTune.IsOn)
            {
                if (!useCv && !clsRatios.HasValidation) { TxtClsResults.Text = HyperparameterTuner.NoValidationMessage; return; }
                TxtClsResults.Text = "Tuning hyperparameters...";
                var ct = ClsTune.Begin();
                var progress = new Progress<int>(ClsTune.Report);
                bool byF1 = ClsTune.UseB;
                var names = featureNames.ToArray();
                try { tune = await Task.Run(() => engine.Tune(trainingData, targetCol, names, useCv, folds, byF1, progress, ct)); }
                catch (OperationCanceledException) { if (resetVersion == _pageResetVersions[3]) TxtClsResults.Text = "Tuning cancelled. Nothing was trained."; return; }
                catch (Exception ex) { if (resetVersion == _pageResetVersions[3]) TxtClsResults.Text = "Tuning failed:\n" + ex.Message; return; }
                finally { ClsTune.End(); }
                if (resetVersion != _pageResetVersions[3]) return;
                engine.Apply(tune.Best.Config);
                ClsWriteTuned(engine, tune.Best.Config);
            }
            ShowTuning(ClsTuneCard, tune);

            // KNN "Find the best k": every k in the range is scored on validation rows only;
            // the best k goes into the Neighbors (k) box and the final model below is trained with it.
            TuneResult kSearch = null;
            if (ClsKnnAutoKOn)
            {
                if (!useCv && !clsRatios.HasValidation) { TxtClsResults.Text = "Finding the best k needs validation rows: set Validation to Holdout % or K-fold (the test set is never used to choose k)."; return; }
                int kMin = ParseInt(TxtClsKMin?.Text, 1, 1, 100000);
                int kMax = ParseInt(TxtClsKMax?.Text, 30, 1, 100000);
                int kStep = ParseInt(TxtClsKStep?.Text, 1, 1, 100000);
                if (kMax < kMin) { TxtClsResults.Text = "k to must be at least k from."; return; }
                TxtClsResults.Text = "Searching for the best k...";
                var ct = BeginKSearch();
                var progress = new Progress<int>(ReportKSearch);
                bool byF1 = CmbClsKCriterion?.SelectedIndex == 1;
                var names = featureNames.ToArray();
                try { kSearch = await Task.Run(() => engine.SearchK(trainingData, targetCol, names, kMin, kMax, kStep, useCv, folds, byF1, progress, ct)); }
                catch (OperationCanceledException) { if (resetVersion == _pageResetVersions[3]) TxtClsResults.Text = "k search cancelled. Nothing was trained."; return; }
                catch (Exception ex) { if (resetVersion == _pageResetVersions[3]) TxtClsResults.Text = "Finding the best k failed:\n" + ex.Message; return; }
                finally { EndKSearch(); }
                if (resetVersion != _pageResetVersions[3]) return;
                engine.Apply(kSearch.Best.Config);
                TxtClsK.Text = engine.Neighbors.ToString(CultureInfo.InvariantCulture);
            }
            ShowKnnKSearch(kSearch);
            TxtClsResults.Text = "Training...";
            try
            {
                var pipeline = CapturePredictionRecipe(targetCol);
                var clock = System.Diagnostics.Stopwatch.StartNew();
                if (useCv)
                {
                    var cv = await Task.Run(() => engine.CrossValidate(trainingData, targetCol, featureNames.ToArray(), folds));
                    if (resetVersion != _pageResetVersions[3]) return;
                    _clsCv = cv;
                    _clsResult = cv.FinalModel;
                }
                else
                {
                    _clsCv = null;
                    var result = await Task.Run(() => engine.Run(trainingData, targetCol, featureNames.ToArray()));
                    if (resetVersion != _pageResetVersions[3]) return;
                    _clsResult = result;
                }
                clock.Stop();
                _clsResult.Pipeline = pipeline;
                _clsResult.TargetName = pipeline.TargetName;
                DisplayClsResults();
                BuildClsPredictInputs();
                try
                {
                    string algo = (CmbClsAlgo.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Classifier";
                    string tgt = CmbClsTarget.SelectedItem?.ToString() ?? "";
                    // Validation = validation split, or the K-fold mean under K-fold.
                    MLRunHistory.AddClassification(algo, tgt,
                        _clsResult.TrainAccuracy, _clsCv?.MeanAccuracy ?? _clsResult.ValAccuracy, _clsResult.TestAccuracy,
                        _clsResult.TrainMacroF1, _clsCv?.MeanF1 ?? _clsResult.ValMacroF1, _clsResult.MacroF1, clock.Elapsed,
                        engine.Settings(engine.Ratios, useCv ? folds : null)
                            .Append(new KeyValuePair<string, string>("Tuned automatically", TunedText(tune)))
                            .Append(new KeyValuePair<string, string>("Best k search", KSearchText(kSearch))).ToList());
                }
                catch { }
            }
            catch (Exception ex)
            {
                if (resetVersion == _pageResetVersions[3]) TxtClsResults.Text = "Training failed:\n" + ex.Message;
            }
        }

        // Shows the tuned values in the settings boxes, so the trained model matches what is on screen.
        private void ClsWriteTuned(ClassificationEngine engine, TuneConfig cfg)
        {
            string N(double v) => v.ToString("0.#####", CultureInfo.InvariantCulture);
            foreach (var p in cfg.Params)
                switch (p.Name)
                {
                    case "Lambda":
                        TxtClsLambda.Text = N(engine.Lambda);
                        if (CmbClsPenalty.SelectedIndex == 0) CmbClsPenalty.SelectedIndex = 1;   // None was tuned as L2
                        break;
                    case "K": TxtClsK.Text = engine.Neighbors.ToString(CultureInfo.InvariantCulture); break;
                    case "Weights": CmbClsKnnWeights.SelectedIndex = engine.KnnWeights == "distance" ? 1 : 0; break;
                    case "Metric": CmbClsKnnMetric.SelectedIndex = engine.KnnMetric == "manhattan" ? 1 : engine.KnnMetric == "chebyshev" ? 2 : 0; break;
                    case "Trees": TxtClsTrees.Text = engine.Trees.ToString(CultureInfo.InvariantCulture); break;
                    case "MaxDepth": TxtClsDepth.Text = engine.MaxDepth.ToString(CultureInfo.InvariantCulture); break;
                    case "MinLeaf": TxtClsLeaf.Text = engine.MinLeaf.ToString(CultureInfo.InvariantCulture); break;
                    case "LearningRate": TxtClsLR.Text = N(engine.LearningRate); break;
                    case "AnnHidden": TxtClsAnnHidden.Text = engine.AnnHidden.ToString(CultureInfo.InvariantCulture); break;
                    case "AnnAlpha": TxtClsAnnAlpha.Text = N(engine.AnnAlpha); break;
                }
        }

        private void DisplayClsResults()
        {
            ClsCvTable.Show(_clsCv?.Report);
            if (_clsResult == null) return;
            var r = _clsResult;
            var sb = new StringBuilder();
            if (_clsCv != null)
            {
                sb.AppendLine($"══════ {_clsCv.K}-FOLD CV (validation folds) ══════");
                sb.AppendLine($"Accuracy: {_clsCv.MeanAccuracy:F2}% ± {_clsCv.StdAccuracy:F2}");
                sb.AppendLine($"Macro-F1: {_clsCv.MeanF1:F3} ± {_clsCv.StdF1:F3}");
                sb.AppendLine();
            }
            sb.AppendLine($"Model: {r.ConvergenceMessage}");
            sb.AppendLine($"Classes: {string.Join(", ", r.Classes.Select(c => c.ToString("G6")))}");
            sb.AppendLine();
            string trainLabel = _clsCv == null ? "Train" : (r.HasTest ? "Final fit (train + validation rows)" : "Final fit (all rows)");
            sb.AppendLine($"{trainLabel} accuracy: {r.TrainAccuracy:F2}%   Macro-F1: {r.TrainMacroF1:F3}");
            if (!double.IsNaN(r.ValAccuracy))
                sb.AppendLine($"Validation accuracy: {r.ValAccuracy:F2}%   Macro-F1: {r.ValMacroF1:F3}");
            if (r.HasTest)
                sb.AppendLine($"Test accuracy: {r.TestAccuracy:F2}%   Macro-F1: {r.MacroF1:F3}");
            else
                sb.AppendLine("No test share: only training (and validation) results are shown below.");
            TxtClsResults.Text = sb.ToString();
            ShowClsSplits();
        }

        // The splits shown side by side: Train, Validation (only with a validation share) and Test.
        // Under K-fold CV: the final model's fit rows (train + validation) and the test rows.
        private List<(string Name, ClassMetrics Metrics, SKColor Color)> ClsSplits()
        {
            var r = _clsResult;
            var list = new List<(string, ClassMetrics, SKColor)>();
            if (r == null) return list;
            if (r.TrainMetrics != null) list.Add((_clsCv == null ? "Train" : "Final fit", r.TrainMetrics, ChartTheme.Steel));
            if (r.ValMetrics != null && r.ValMetrics.Count > 0) list.Add(("Validation", r.ValMetrics, ChartTheme.Blue));
            if (r.TestMetrics != null && r.TestMetrics.Count > 0) list.Add(("Test", r.TestMetrics, ChartTheme.Navy));
            return list;
        }

        // Confusion matrices, per-class F1 chart and per-class table for every split at the same time,
        // so training and held-out results can be compared directly (overfitting check).
        private void ShowClsSplits()
        {
            if (_clsResult == null) return;
            var r = _clsResult;
            var splits = ClsSplits();
            if (splits.Count == 0) return;
            string names = string.Join(" vs ", splits.Select(s => s.Name));
            TxtClsConfTitle.Text = $"Confusion Matrix ({names})";
            TxtClsF1Title.Text = $"Per-Class F1 Score ({names})";
            TxtClsMetricsTitle.Text = $"Per-Class Metrics ({names})";

            // per-class metrics grid: one column per split for each metric, so values sit next to each other
            static int Support(ClassMetrics m, int c, int n) { int t = 0; for (int j = 0; j < n; j++) t += m.Confusion[c, j]; return t; }
            int nc = r.Classes.Length;
            var dt = new DataTable();
            dt.Columns.Add("Class");
            var metrics = new (string Label, Func<ClassMetrics, int, string> Value)[]
            {
                ("Precision", (m, c) => m.Precision[c].ToString("F3")),
                ("Recall", (m, c) => m.Recall[c].ToString("F3")),
                ("F1", (m, c) => m.F1[c].ToString("F3")),
                ("Support", (m, c) => Support(m, c, nc).ToString(CultureInfo.InvariantCulture))
            };
            foreach (var (label, _) in metrics)
                foreach (var sp in splits) dt.Columns.Add($"{label} ({sp.Name})");
            for (int c = 0; c < nc; c++)
            {
                var row = dt.NewRow();
                row[0] = r.Classes[c].ToString("G6");
                int col = 1;
                foreach (var (_, value) in metrics)
                    foreach (var sp in splits) row[col++] = value(sp.Metrics, c);
                dt.Rows.Add(row);
            }
            ClsMetricsGrid.ItemsSource = dt.DefaultView;

            // per-class F1 bar chart: one bar per split for each class
            var labels = r.Classes.Select(c => c.ToString("G4")).ToList();
            ClsF1Chart.Series = splits.Select(sp => (ISeries)new ColumnSeries<double>
            {
                Name = sp.Name,
                YToolTipLabelFormatter = p => ChartTheme.Tip(p.Coordinate.PrimaryValue),
                Values = sp.Metrics.F1.ToList(),
                Fill = new SolidColorPaint(sp.Color),
                Stroke = null, MaxBarWidth = 28
            }).ToArray();
            ClsF1Chart.LegendPosition = LiveChartsCore.Measure.LegendPosition.Top;
            ClsF1Chart.XAxes = new Axis[]
            {
                new Axis { Labels = labels, LabelsPaint = new SolidColorPaint(SKColors.Gray),
                    TextSize = 11, LabelsRotation = 15 }
            };
            ClsF1Chart.YAxes = new Axis[]
            {
                new Axis { Name = "F1", NamePaint = new SolidColorPaint(SKColors.Gray),
                    LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10, MinLimit = 0, MaxLimit = 1 }
            };

            DrawConfusionMatrices(r.Classes, splits.Select(sp => (sp.Name, sp.Metrics)).ToList());
        }

        // All confusion matrices in one canvas, left to right; each is coloured against its own maximum
        // (training counts are larger). Row labels are drawn once, left of the first matrix.
        private void DrawConfusionMatrices(double[] classes, List<(string Name, ClassMetrics Metrics)> sets)
        {
            ClsConfCanvas.Children.Clear();
            int n = classes.Length, k = sets.Count;
            double viewW = ClsConfScroll != null && ClsConfScroll.ActualWidth > 10 ? ClsConfScroll.ActualWidth - 4
                         : ClsConfCanvas.ActualWidth > 10 ? ClsConfCanvas.ActualWidth : 520;
            double labelW = 70, top = 64, gap = 24;
            double cell = Math.Min((viewW - labelW - (k - 1) * gap) / (k * (double)n), 300.0 / n);
            cell = Math.Max(22, cell);
            double blockW = n * cell;
            ClsConfCanvas.Width = labelW + k * blockW + (k - 1) * gap + 4;
            ClsConfCanvas.Height = top + n * cell + 20;

            var dv = new DrawingVisual();
            using (var dc = dv.RenderOpen())
            {
                dc.DrawText(MkTxt("Actual ↓", 11, Brushes.Gray), new Point(4, top - 18));
                for (int i = 0; i < n; i++)
                {
                    var rl = MkTxt(classes[i].ToString("G4"), 10, Brushes.DimGray);
                    dc.DrawText(rl, new Point(labelW - rl.Width - 6, top + i * cell + cell / 2 - rl.Height / 2));
                }
                for (int s = 0; s < k; s++)
                {
                    var (name, m) = sets[s];
                    var conf = m.Confusion;
                    double x0 = labelW + s * (blockW + gap);
                    int max = 0;
                    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (conf[i, j] > max) max = conf[i, j];
                    if (max == 0) max = 1;
                    string acc = double.IsNaN(m.Accuracy) ? "" : $" · {m.Accuracy:F1}%";
                    var title = MkTxt($"{name} (n={m.Count}{acc})", 12, Brushes.Black);
                    dc.DrawText(title, new Point(x0 + blockW / 2 - title.Width / 2, 2));
                    var pred = MkTxt("Predicted →", 10, Brushes.Gray);
                    dc.DrawText(pred, new Point(x0 + blockW / 2 - pred.Width / 2, 22));
                    for (int j = 0; j < n; j++)
                    {
                        var ft = MkTxt(classes[j].ToString("G4"), 10, Brushes.DimGray);
                        dc.DrawText(ft, new Point(x0 + j * cell + cell / 2 - ft.Width / 2, top - 18));
                    }
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                        {
                            int v = conf[i, j];
                            double t = (double)v / max;
                            // correct predictions (diagonal) in navy tones, errors in brick tones
                            Color col = (i == j) ? ChartTheme.Sequential(t) : ChartTheme.SequentialWarm(t);
                            var rect = new Rect(x0 + j * cell, top + i * cell, cell - 2, cell - 2);
                            dc.DrawRectangle(new SolidColorBrush(col), null, rect);
                            var vt = MkTxt(v.ToString(), Math.Max(9, cell * 0.30),
                                new SolidColorBrush(CorrelationTextColor(col)));
                            dc.DrawText(vt, new Point(rect.X + rect.Width / 2 - vt.Width / 2,
                                                      rect.Y + rect.Height / 2 - vt.Height / 2));
                        }
                }
            }
            ClsConfCanvas.Children.Add(new DrawingVisualHost(dv));
        }

        private void BuildClsPredictInputs()
        {
            ClsPredictInputs.Children.Clear();
            _clsPredictBoxes.Clear();
            if (_clsResult == null) return;
            foreach (var name in _clsResult.InputNames)
            {
                var lbl = new TextBlock { Text = name, Foreground = ClsB("#334155"), FontSize = 12, Margin = new Thickness(0, 6, 0, 2) };
                var tb = new TextBox { Text = "0", FontSize = 13, Background = ClsB("#F1F5F9"), Foreground = Brushes.DarkSlateGray, BorderBrush = ClsB("#E2E7EF"), Padding = new Thickness(6, 4, 6, 4) };
                _clsPredictBoxes.Add(tb);
                ClsPredictInputs.Children.Add(lbl);
                ClsPredictInputs.Children.Add(tb);
            }
        }

        private void ClsPredict_Click(object sender, RoutedEventArgs e)
        {
            if (_clsResult == null) { ClsPredictResult.Text = "Train a model first."; return; }
            var x = new double[_clsPredictBoxes.Count];
            for (int i = 0; i < x.Length; i++)
            {
                if (!double.TryParse(_clsPredictBoxes[i].Text.Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out x[i]))
                { ClsPredictResult.Text = $"Invalid value for {_clsResult.InputNames[i]}"; return; }
            }
            try
            {
                double cls = _clsResult.PredictRaw(x);
                ClsPredictResult.Text = $"{_clsResult.TargetName ?? "Predicted class"}: {cls:G6}";
            }
            catch (Exception ex) { ClsPredictResult.Text = "Predict error: " + ex.Message; }
        }

        private void ClsSaveModel_Click(object sender, RoutedEventArgs e)
        {
            if (_clsResult?.Model == null) { ClsPredictResult.Text = "Train a model first."; return; }
            var dlg = new Microsoft.Win32.SaveFileDialog { Filter = "ArchiAI Classifier|*.aiclf", FileName = "classifier.aiclf" };
            if (dlg.ShowDialog() == true)
            {
                try { ClassificationIO.Save(_clsResult, _clsResult.FeatureNames, CmbClsTarget.SelectedItem?.ToString() ?? "", dlg.FileName); ClsPredictResult.Text = "✅ Saved: " + dlg.FileName; }
                catch (Exception ex) { ClsPredictResult.Text = "Save error: " + ex.Message; }
            }
        }

        private void ClsLoadModel_Click(object sender, RoutedEventArgs e)
        {
            var dlg = new Microsoft.Win32.OpenFileDialog { Filter = "ArchiAI Classifier|*.aiclf" };
            if (dlg.ShowDialog() != true) return;
            try
            {
                _clsResult = ClassificationIO.Load(dlg.FileName, out _, out _);
                ClsCvTable.Show(null); ShowTuning(ClsTuneCard, null);
                _clsCv = null;
                BuildClsPredictInputs();
                ClsPredictResult.Text = "✅ Model loaded — enter feature values and Predict.";
            }
            catch (Exception ex) { ClsPredictResult.Text = "Load error: " + ex.Message; }
        }

        private static SolidColorBrush ClsB(string hex) => new SolidColorBrush((Color)ColorConverter.ConvertFromString(hex));
    }
}
