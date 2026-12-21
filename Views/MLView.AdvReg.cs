using ArchiAI.Helpers;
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
        private IRegressionModel _advModel;
        private RegModelType _advTrainedType;
        private string[] _advFeatureNames;
        private readonly List<(HyperSpec spec, TextBox box)> _advHyper = new();
        private readonly List<TextBox> _advPredictBoxes = new();

        // The single Regression dropdown drives this: index 0=Linear, 1=Polynomial,
        // 2.. = advanced IRegressionModel algorithms (enum order starts at NormalEquation).
        private RegModelType AdvType() =>
            (RegModelType)Math.Max(0, CmbRegAlgo.SelectedIndex - 2);

        // Called by RegAlgo_Changed when an advanced algorithm is selected.
        private void AdvOnSelected()
        {
            if (_dataset != null && CmbAdvTarget != null && !CmbAdvTarget.Items.Cast<string>().SequenceEqual(_dataset.Headers))
            {
                CmbAdvTarget.Items.Clear();
                foreach (var h in _dataset.Headers) CmbAdvTarget.Items.Add(h);
                CmbAdvTarget.SelectedIndex = _dataset.ColCount - 1;
            }
            BuildAdvHyper();
            UpdateAdvTuneGrid();
            if (AdvScaleWarning != null) AdvScaleWarning.Visibility = Visibility.Collapsed;
            if (AdvTreeBorder != null)
                AdvTreeBorder.Visibility = (AdvType() == RegModelType.RandomForest) ? Visibility.Visible : Visibility.Collapsed;
        }


        // Same layout as the Classification settings: a label above a typed box.
        private void BuildAdvHyper()
        {
            if (AdvHyperPanel == null) return;
            AdvHyperPanel.Children.Clear();
            _advHyper.Clear();
            _advTauHint = null;
            foreach (var spec in RegModelInfo.Hyper(AdvType()))
            {
                AdvHyperPanel.Children.Add(new TextBlock { Text = spec.Label, Foreground = AdvB("#172B45"), FontSize = 13 });
                var box = new TextBox
                {
                    Text = spec.IsInteger ? ((int)spec.Default).ToString(CultureInfo.InvariantCulture)
                                          : spec.Default.ToString("0.####", CultureInfo.InvariantCulture),
                    FontSize = 13,
                    Background = AdvB("#F1F5F9"),
                    Foreground = AdvB("#172B45"),
                    BorderBrush = AdvB("#E2E7EF"),
                    Padding = new Thickness(8, 5, 8, 5),
                    Margin = new Thickness(0, 3, 0, 10),
                    ToolTip = (spec.Help != null ? spec.Help + "\n" : "") + $"Type {spec.Describe()}. Default {spec.Default.ToString("0.####", CultureInfo.InvariantCulture)}."
                };
                if (AdvType() == RegModelType.LWR && spec.Name == "tau")
                {
                    // Visible units line under τ; follows the Feature scaling box.
                    box.Margin = new Thickness(0, 3, 0, 2);
                    _advTauHint = new TextBlock { FontSize = 11, Foreground = AdvB("#64748B"), TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 10) };
                    AdvHyperPanel.Children.Add(box);
                    AdvHyperPanel.Children.Add(_advTauHint);
                    UpdateAdvTauHint();
                }
                else AdvHyperPanel.Children.Add(box);
                _advHyper.Add((spec, box));
            }
        }

        private TextBlock _advTauHint;

        private ScalingMethod AdvScalingChoice => FeatureScaling.FromIndex(AdvScaling?.SelectedIndex ?? 0);

        // τ units follow the Feature scaling box: raw prepared data, standard deviations (Z-score) or the scaled range.
        private void UpdateAdvTauHint()
        {
            if (_advTauHint == null || AdvScaling == null) return;
            _advTauHint.Text = AdvScalingChoice switch
            {
                ScalingMethod.ZScore => "Units: standard deviations (Z-score scaling fitted on the training rows).",
                ScalingMethod.MinMax => "Units: fractions of each feature's training range (Min-Max, 0 to 1).",
                ScalingMethod.MaxAbs => "Units: fractions of each feature's largest absolute training value (Max-Abs).",
                _ => "Units: the raw prepared data (choose Z-score under Feature scaling to use standard deviations)."
            };
        }

        // LWR measures distances on the features as prepared unless a Feature scaling is chosen.
        // When the feature spreads differ a lot (largest std > 10 × smallest), one column dominates the distance:
        // show a yellow hint recommending standardization. Training still runs as asked.
        public const double LwrScaleRatioLimit = 10;

        private void AdvShowScaleWarning(RegModelType type, bool standardize, MLDataset ds, int targetCol)
        {
            if (AdvScaleWarning == null) return;
            double ratio = 0; string hi = null, lo = null;
            if (type == RegModelType.LWR && !standardize) ratio = FeatureSpreadRatio(ds, targetCol, out hi, out lo);
            if (ratio > LwrScaleRatioLimit)
            {
                AdvScaleWarningText.Text = $"⚠ The feature spreads differ about {ratio:0}× (std of \"{hi}\" vs \"{lo}\"). LWR measures distances in raw units, so the widest column dominates and τ is in its units. Choose Z-score under Feature scaling (τ then in standard deviations; fitted on the training rows only).";
                AdvScaleWarning.Visibility = Visibility.Visible;
            }
            else AdvScaleWarning.Visibility = Visibility.Collapsed;
        }

        // Largest / smallest standard deviation over the non-constant feature columns (target excluded).
        public static double FeatureSpreadRatio(MLDataset ds, int targetCol, out string widest, out string narrowest)
        {
            widest = narrowest = null;
            if (ds == null || ds.RowCount < 2) return 0;
            double max = 0, min = double.PositiveInfinity;
            for (int j = 0; j < ds.ColCount; j++)
            {
                if (j == targetCol) continue;
                double mean = 0; for (int i = 0; i < ds.RowCount; i++) mean += ds.Rows[i][j]; mean /= ds.RowCount;
                double ss = 0; for (int i = 0; i < ds.RowCount; i++) { double d = ds.Rows[i][j] - mean; ss += d * d; }
                double sd = Math.Sqrt(ss / ds.RowCount);
                if (!double.IsFinite(sd) || sd < 1e-12) continue;
                if (sd > max) { max = sd; widest = ds.Headers[j]; }
                if (sd < min) { min = sd; narrowest = ds.Headers[j]; }
            }
            return max > 0 && double.IsFinite(min) ? max / min : 0;
        }

        // Reads the typed boxes. Returns false with a message when a box is not a valid value.
        private bool TryAdvReadHyper(out Dictionary<string, double> d, out string error)
        {
            d = new Dictionary<string, double>();
            error = null;
            foreach (var (spec, box) in _advHyper)
            {
                string text = (box.Text ?? "").Trim();
                if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) || !spec.IsValid(v))
                {
                    error = $"{spec.Label}: \"{text}\" is not valid. Type {spec.Describe()}.";
                    box.Focus();
                    return false;
                }
                d[spec.Name] = spec.IsInteger ? Math.Round(v) : v;
            }
            return true;
        }

        private class AdvResult
        {
            public CrossValidationReport Report;
            public string[] FeatureNames;
            public string PrepSummary;   // anomaly removal / PCA of the train-split fit
            public RegMetrics TrTrain, TrTest, TrVal;
            public bool HasVal, HasTest;
            public bool Cv; public double CvR2, CvR2Std, CvRMSE, CvMAE; public int K;
            public double[] ScAct, ScPred, ResPred, ResVal;
            public double[] LcSize, LcTrain, LcVal;
            public double[] VcVal, VcTrain, VcVal2; public string VcParam;
            public IRegressionModel FullModel; public RegTreeNode Tree;
            public int NFeatures; public string Error;
        }

        private async void AdvTrain_Click(object sender, RoutedEventArgs e)
        {
            if (_dataset == null) { TxtAdvResults.Text = "Load data first!"; return; }
            if (AdvTune.IsRunning) return;
            if (!CmbAdvTarget.Items.Cast<string>().SequenceEqual(_dataset.Headers))
            {
                CmbAdvTarget.Items.Clear();
                foreach (var h in _dataset.Headers) CmbAdvTarget.Items.Add(h);
                CmbAdvTarget.SelectedIndex = _dataset.ColCount - 1;
            }
            int targetCol = CmbAdvTarget.SelectedIndex;
            if (targetCol < 0) { TxtAdvResults.Text = "Select a target column."; return; }
            PredictionRecipe pipeline;
            try { pipeline = CapturePredictionRecipe(targetCol); }
            catch (System.Exception ex) { TxtAdvResults.Text = ex.Message; return; }

            var type = AdvType();
            if (!TryAdvReadHyper(out var hyper, out string hyperError)) { TxtAdvResults.Text = hyperError; return; }
            if (!AdvSplit.TryRead(out var ratios, out bool cv, out int folds, out string splitError)) { TxtAdvResults.Text = splitError; return; }
            int seed = ParseSeed(TxtAdvSeed.Text);
            bool curves = ChkAdvCurves.IsChecked == true;
            var scaling = AdvScalingChoice;   // fitted on the training rows only, inside each model's Train
            if (!AdvPrep.TryRead(out var prep, out string prepError)) { TxtAdvResults.Text = prepError; return; }
            bool standardize = scaling != ScalingMethod.None;

            int resetVersion = _pageResetVersions[2];
            var trainingData = _dataset;
            AdvShowScaleWarning(type, standardize, trainingData, targetCol);

            // Automatic tuning: grid scored on validation rows only; the best values go into the boxes and are trained below.
            TuneResult tune = null;
            if (AdvTune.IsOn)
            {
                if (!cv && !ratios.HasValidation) { TxtAdvResults.Text = HyperparameterTuner.NoValidationMessage; return; }
                AdvCvTable.Show(null);
                TxtAdvResults.Text = "Tuning hyperparameters...";
                BtnAdvTrain.IsEnabled = false;
                var ct = AdvTune.Begin();
                var progress = new Progress<int>(AdvTune.Report);
                bool byRmse = AdvTune.UseB;
                var typed = new Dictionary<string, double>(hyper);
                try { tune = await Task.Run(() => RegressionTuning.Tune(type, trainingData, targetCol, typed, scaling, ratios, seed, cv, folds, byRmse, progress, ct, prep)); }
                catch (OperationCanceledException) { if (resetVersion == _pageResetVersions[2]) TxtAdvResults.Text = "Tuning cancelled. Nothing was trained."; return; }
                catch (Exception ex) { if (resetVersion == _pageResetVersions[2]) TxtAdvResults.Text = "Tuning failed:\n" + ex.Message; return; }
                finally { AdvTune.End(); BtnAdvTrain.IsEnabled = true; }
                if (resetVersion != _pageResetVersions[2]) return;
                foreach (var p in tune.Best.Config.Params)
                {
                    hyper[p.Name] = p.Value;
                    var box = _advHyper.FirstOrDefault(h => h.spec.Name == p.Name).box;
                    if (box != null) box.Text = p.Text;
                }
            }
            ShowTuning(AdvTuneCard, tune);

            BtnAdvTrain.IsEnabled = false; AdvProgress.Visibility = Visibility.Visible; AdvProgress.IsIndeterminate = true;
            AdvCvTable.Show(null);
            TxtAdvResults.Text = "Training...";
            var clock = System.Diagnostics.Stopwatch.StartNew();
            AdvResult r = await Task.Run(() => AdvCompute(type, targetCol, hyper, ratios, cv, folds, curves, trainingData, scaling, seed, prep));
            clock.Stop();
            if (resetVersion != _pageResetVersions[2]) { r.FullModel?.Dispose(); return; }

            if (r.Error != null)
            {
                TxtAdvResults.Text = "❌ " + r.Error;
                AdvProgress.Visibility = Visibility.Collapsed; BtnAdvTrain.IsEnabled = true;
                return;
            }

            _advModel = r.FullModel;
            _advFeatureNames = r.FeatureNames;
            _advPipeline = pipeline;
            if (r.FullModel is PreparedRegressionModel prepared)
            {
                // Predict and Save use the inner model; its PCA (fitted on the rows it was trained on) joins the recipe.
                _advModel = prepared.Inner;
                _advFeatureNames = prepared.Fitted.FeatureNames;
                try { _advPipeline = PipelineWith(targetCol, prepared.Fitted); }
                catch (Exception ex) { TxtAdvResults.Text = ex.Message; AdvProgress.Visibility = Visibility.Collapsed; BtnAdvTrain.IsEnabled = true; return; }
            }
            AdvCvTable.Show(r.Report);
            _advTrainedType = AdvType();

            var sb = new StringBuilder();
            if (r.Cv)
            {
                sb.AppendLine($"══════ {r.K}-FOLD CV (validation folds) ══════");
                sb.AppendLine($"R²:   {r.CvR2:F4} ± {r.CvR2Std:F4}");
                sb.AppendLine($"RMSE: {r.CvRMSE:G5}");
                sb.AppendLine($"MAE:  {r.CvMAE:G5}");
                sb.AppendLine(CrossValidationReport.JudgeNote);
                sb.AppendLine();
            }
            void Block(string title, RegMetrics m)
            {
                sb.AppendLine($"══════ {title} ══════");
                sb.AppendLine($"R²:     {m.R2:F4}");
                sb.AppendLine($"AdjR²:  {m.AdjR2:F4}");
                sb.AppendLine($"MAE:    {m.MAE:G5}");
                sb.AppendLine($"RMSE:   {m.RMSE:G5}");
                sb.AppendLine();
            }
            Block(r.Cv ? CrossValidationReport.FinalFitTitle(r.HasTest) : "TRAIN", r.TrTrain);
            if (r.HasVal) Block("VALIDATION", r.TrVal);
            if (r.HasTest) Block("TEST", r.TrTest);
            if (r.PrepSummary != null) sb.AppendLine(r.PrepSummary);
            sb.AppendLine("Predict and Save use a model refitted on all rows.");
            TxtAdvResults.Text = sb.ToString();

            // record for the Compare tab
            try
            {
                string tgt = CmbAdvTarget.SelectedItem?.ToString() ?? "";
                MLRunHistory.AddRegression(RegModelInfo.Display(AdvType()), tgt,
                    new RegScores(r.TrTrain.R2, r.TrTrain.AdjR2, r.TrTrain.MAE, r.TrTrain.RMSE),
                    r.Cv ? new RegScores(r.CvR2, double.NaN, r.CvMAE, r.CvRMSE)
                         : r.HasVal ? new RegScores(r.TrVal.R2, r.TrVal.AdjR2, r.TrVal.MAE, r.TrVal.RMSE) : RegScores.None,
                    r.HasTest ? new RegScores(r.TrTest.R2, r.TrTest.AdjR2, r.TrTest.MAE, r.TrTest.RMSE) : RegScores.None, clock.Elapsed,
                    MLRunHistory.Settings(hyper.Select(h => (h.Key, (object)h.Value))
                        .Append(("Feature scaling", FeatureScaling.Label(scaling)))
                        .Append(("Anomalies (training rows)", (object)prep.AnomalyLabel))
                        .Append(("PCA (training rows)", (object)prep.PcaLabel)).Append(("Power transforms (training rows)", (object)prep.PowerLabel))
                        .Append(("Seed", (object)seed))
                        .Append(("Validation", MLRunHistory.ValidationText(ratios, cv ? folds : null)))
                        .Append(("Tuned automatically", (object)TunedText(tune))).ToArray()));
            }
            catch { }

            DrawAdvScatter(r.ScAct, r.ScPred);
            DrawAdvResidual(r.ResPred, r.ResVal);
            if (curves) { DrawAdvLearning(r.LcSize, r.LcTrain, r.LcVal); DrawAdvValidation(r.VcVal, r.VcTrain, r.VcVal2, r.VcParam); }
            else { AdvLearnChart.Series = Array.Empty<ISeries>(); AdvValChart.Series = Array.Empty<ISeries>(); }

            if (type == RegModelType.RandomForest && r.Tree != null)
            {
                AdvTreeBorder.Visibility = Visibility.Visible;
                DrawAdvTree(r.Tree);
            }
            else AdvTreeBorder.Visibility = Visibility.Collapsed;

            BuildAdvPredictInputs();
            AdvProgress.Visibility = Visibility.Collapsed; BtnAdvTrain.IsEnabled = true;
        }

        // ---- all heavy work off the UI thread ----
        private AdvResult AdvCompute(RegModelType type, int targetCol, Dictionary<string, double> hyper,
            SplitRatios ratios, bool cv, int folds, bool curves, MLDataset trainingData, ScalingMethod scaling, int seed, TrainPrepOptions prep)
        {
            try
            {
                DatasetBuilder.Build(trainingData, targetCol, out float[][] X, out float[] y, out string[] names);
                int n = X.Length, nf = names.Length;
                var split = DataSplitter.Split(n, ratios, seed);
                var trIdx = cv ? split.Pool : split.Train;          // K-fold: the final model uses train + validation rows
                var vaIdx = cv ? Array.Empty<int>() : split.Validation;
                var teIdx = split.Test;
                // Rows the charts and curves are scored on: test, else validation, else train.
                var evIdx = teIdx.Length > 0 ? teIdx : vaIdx.Length > 0 ? vaIdx : trIdx;
                var curveIdx = split.Validation.Length > 0 && !cv ? split.Validation : evIdx;

                var trDs = DatasetBuilder.Subset(X, y, trIdx);
                var teDs = DatasetBuilder.Subset(X, y, evIdx);
                var cvDs = DatasetBuilder.Subset(X, y, curveIdx);

                IRegressionModel Make(Dictionary<string, double> hp)
                {
                    var m = RegModelFactory.CreatePrepared(type, prep, names); m.SetHyperparameters(hp);
                    if (m is IStandardizable s) s.Scaling = scaling;   // None unless the user chose one; fitted in Train (training rows)
                    return m;
                }

                var res = new AdvResult { NFeatures = nf, FeatureNames = names, HasVal = vaIdx.Length > 0, HasTest = teIdx.Length > 0 };

                using (var splitModel = Make(hyper))
                {
                    splitModel.Train(trDs);
                    if (splitModel is PreparedRegressionModel pm) res.PrepSummary = pm.Fitted.Summary(trDs.X.Length);
                    var pTr = splitModel.Predict(trDs.X);
                    var pTe = splitModel.Predict(teDs.X);
                    res.TrTrain = RegressionMetrics.Compute(trDs.y, pTr, nf);
                    res.TrTest = RegressionMetrics.Compute(teDs.y, pTe, nf);
                    if (res.HasVal)
                    {
                        var vaDs = DatasetBuilder.Subset(X, y, vaIdx);
                        res.TrVal = RegressionMetrics.Compute(vaDs.y, splitModel.Predict(vaDs.X), nf);
                    }
                    res.ScAct = teDs.y.Select(v => (double)v).ToArray();
                    res.ScPred = pTe.Select(v => (double)v).ToArray();
                    res.ResPred = res.ScPred;
                    res.ResVal = new double[teDs.y.Length];
                    for (int i = 0; i < teDs.y.Length; i++) res.ResVal[i] = teDs.y[i] - pTe[i];
                }

                if (cv)
                {
                    res.Report = new CrossValidationReport();
                    var r2 = new List<double>(); var rmse = new List<double>(); var mae = new List<double>();
                    var parts = DataSplitter.Folds(split.Pool, folds);   // train / validation folds over the non-test rows
                    folds = parts.Count;
                    for (int f = 0; f < folds; f++)
                    {
                        var teI = parts[f].Validation; var trI = parts[f].Train;
                        using (var m = Make(hyper))
                        {
                            m.Train(DatasetBuilder.Subset(X, y, trI));
                            var td = DatasetBuilder.Subset(X, y, teI);
                            var p = m.Predict(td.X);
                            var trainData = DatasetBuilder.Subset(X, y, trI);
                            res.Report.AddRegression(trainData.y.Select(v => (double)v).ToArray(),
                                m.Predict(trainData.X).Select(v => (double)v).ToArray(),
                                td.y.Select(v => (double)v).ToArray(), p.Select(v => (double)v).ToArray());
                            var mm = RegressionMetrics.Compute(td.y, p, nf);
                            r2.Add(mm.R2); rmse.Add(mm.RMSE); mae.Add(mm.MAE);
                        }
                    }
                    res.Cv = true; res.K = folds;
                    res.Report.Complete();
                    res.CvR2 = r2.Average(); res.CvRMSE = rmse.Average(); res.CvMAE = mae.Average();
                    res.CvR2Std = Math.Sqrt(r2.Select(v => (v - res.CvR2) * (v - res.CvR2)).Sum() / Math.Max(1, r2.Count));
                    if (res.HasTest) res.Report.AddFinalTest(trIdx.Length, teIdx.Length, res.TrTrain.R2, res.TrTest.R2);
                }

                // full-data model for predict + tree diagram
                res.FullModel = Make(hyper);
                res.FullModel.Train(new Dataset { X = X, y = y });
                if (type == RegModelType.RandomForest && res.FullModel is RandomForestModel rf) res.Tree = rf.FirstTree;

                if (curves)
                {
                    // learning curve: R² (train vs test) as training size grows
                    var sizes = new[] { 0.2, 0.4, 0.6, 0.8, 1.0 };
                    var lcS = new List<double>(); var lcT = new List<double>(); var lcV = new List<double>();
                    foreach (var frac in sizes)
                    {
                        int s = Math.Max(2, (int)(trIdx.Length * frac));
                        var sub = trIdx.Take(s).ToArray();
                        using (var m = Make(hyper))
                        {
                            m.Train(DatasetBuilder.Subset(X, y, sub));
                            var subDs = DatasetBuilder.Subset(X, y, sub);
                            var pt = m.Predict(subDs.X);
                            var pv = m.Predict(cvDs.X);
                            lcS.Add(s);
                            lcT.Add(RegressionMetrics.Compute(subDs.y, pt, nf).R2);
                            lcV.Add(RegressionMetrics.Compute(cvDs.y, pv, nf).R2);
                        }
                    }
                    res.LcSize = lcS.ToArray(); res.LcTrain = lcT.ToArray(); res.LcVal = lcV.ToArray();

                    // validation curve: vary the first hyperparameter
                    var specs = RegModelInfo.Hyper(type);
                    if (specs.Count > 0)
                    {
                        var sp = specs[0];
                        res.VcParam = sp.Name;
                        var vals = new List<double>(); var vt = new List<double>(); var vv = new List<double>();
                        int steps = 6;
                        for (int k = 0; k <= steps; k++)
                        {
                            double val = sp.Lo + (sp.Hi - sp.Lo) * k / steps;
                            if (sp.IsInteger) val = Math.Round(val);
                            var hp = new Dictionary<string, double>(hyper); hp[sp.Name] = val;
                            using (var m = Make(hp))
                            {
                                m.Train(trDs);
                                var pt = m.Predict(trDs.X);
                                var pv = m.Predict(cvDs.X);
                                vals.Add(val);
                                vt.Add(RegressionMetrics.Compute(trDs.y, pt, nf).R2);
                                vv.Add(RegressionMetrics.Compute(cvDs.y, pv, nf).R2);
                            }
                        }
                        res.VcVal = vals.ToArray(); res.VcTrain = vt.ToArray(); res.VcVal2 = vv.ToArray();
                    }
                }
                return res;
            }
            catch (Exception ex) { return new AdvResult { Error = ex.Message }; }
        }

        // ---- charts ----
        private void DrawAdvScatter(double[] act, double[] pred)
        {
            var pts = new List<ObservablePoint>();
            for (int i = 0; i < act.Length; i++) pts.Add(new ObservablePoint(act[i], pred[i]));
            double mn = act.Length > 0 ? act.Min() : 0, mx = act.Length > 0 ? act.Max() : 1;
            AdvScatter.Series = new ISeries[]
            {
                new ScatterSeries<ObservablePoint>{ Values = pts, Fill = new SolidColorPaint(ChartTheme.Navy), GeometrySize = 5, Stroke = null },
                new LineSeries<ObservablePoint>{ Values = new[]{ new ObservablePoint(mn,mn), new ObservablePoint(mx,mx)}, Fill=null, Stroke=new SolidColorPaint(ChartTheme.Accent,2), GeometrySize=0, LineSmoothness=0 }
            };
            AdvAxes(AdvScatter, "Actual", "Predicted");
        }
        private void DrawAdvResidual(double[] pred, double[] res)
        {
            var pts = new List<ObservablePoint>();
            for (int i = 0; i < pred.Length; i++) pts.Add(new ObservablePoint(pred[i], res[i]));
            double mn = pred.Length > 0 ? pred.Min() : 0, mx = pred.Length > 0 ? pred.Max() : 1;
            AdvResidual.Series = new ISeries[]
            {
                new ScatterSeries<ObservablePoint>{ Values = pts, Fill = new SolidColorPaint(ChartTheme.Blue), GeometrySize = 5, Stroke = null },
                new LineSeries<ObservablePoint>{ Values = new[]{ new ObservablePoint(mn,0), new ObservablePoint(mx,0)}, Fill=null, Stroke=new SolidColorPaint(SKColors.Gray,1), GeometrySize=0, LineSmoothness=0 }
            };
            AdvAxes(AdvResidual, "Predicted", "Residual");
        }
        private void DrawAdvLearning(double[] size, double[] tr, double[] val)
        {
            AdvLearnChart.Series = new ISeries[]
            {
                Line(size, tr, ChartTheme.NavyHex, "Train"),
                Line(size, val, ChartTheme.AccentHex, "Validation")
            };
            AdvAxes(AdvLearnChart, "Train size", "R²");
        }
        private void DrawAdvValidation(double[] pv, double[] tr, double[] val, string param)
        {
            AdvValChart.Series = new ISeries[]
            {
                Line(pv, tr, ChartTheme.NavyHex, "Train"),
                Line(pv, val, ChartTheme.AccentHex, "Validation")
            };
            AdvAxes(AdvValChart, param ?? "param", "R²");
        }
        private static LineSeries<ObservablePoint> Line(double[] x, double[] yv, string hex, string name)
        {
            var pts = new List<ObservablePoint>();
            for (int i = 0; i < x.Length; i++) pts.Add(new ObservablePoint(x[i], yv[i]));
            return new LineSeries<ObservablePoint> { Name = name, Values = pts, Fill = null, Stroke = new SolidColorPaint(SKColor.Parse(hex), 2), GeometrySize = 8, GeometryFill = new SolidColorPaint(SKColor.Parse(hex)), LineSmoothness = 0 };
        }
        private static void AdvAxes(LiveChartsCore.SkiaSharpView.WPF.CartesianChart c, string x, string y)
        {
            c.XAxes = new Axis[] { new Axis { Name = x, NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
            c.YAxes = new Axis[] { new Axis { Name = y, NamePaint = new SolidColorPaint(SKColors.Gray), LabelsPaint = new SolidColorPaint(SKColors.Gray), TextSize = 10 } };
        }

        // ---- tree branching diagram (Random Forest, first tree) ----
        private void DrawAdvTree(RegTreeNode root)
        {
            AdvTreeCanvas.Children.Clear();
            if (root == null) return;
            int maxDepth = 4;
            var dv = new DrawingVisual();
            double w = AdvTreeCanvas.ActualWidth > 10 ? AdvTreeCanvas.ActualWidth : 900;
            double h = 360;
            using (var dc = dv.RenderOpen())
            {
                void Draw(RegTreeNode n, int depth, double xmin, double xmax, double? px, double? py)
                {
                    if (n == null || depth > maxDepth) return;
                    double x = (xmin + xmax) / 2;
                    double y = 30 + depth * ((h - 50) / (maxDepth + 1));
                    if (px.HasValue)
                        dc.DrawLine(new Pen(new SolidColorBrush(ChartTheme.Sequential(0.6)), 1.5), new Point(px.Value, py.Value), new Point(x, y));
                    string label = n.IsLeaf ? $"{n.Value:F2}" : $"x{n.Feature}<{n.Threshold:F2}";
                    var brush = n.IsLeaf ? new SolidColorBrush(ChartTheme.Sequential(0.12)) : new SolidColorBrush(ChartTheme.Sequential(1));
                    var ft = MkTxt(label, 10, n.IsLeaf ? Brushes.Black : Brushes.White);
                    double bw = ft.Width + 12, bh = ft.Height + 6;
                    dc.DrawRoundedRectangle(brush, new Pen(new SolidColorBrush(ChartTheme.Sequential(0.6)), 1), new Rect(x - bw / 2, y - bh / 2, bw, bh), 4, 4);
                    dc.DrawText(ft, new Point(x - ft.Width / 2, y - ft.Height / 2));
                    if (!n.IsLeaf && depth < maxDepth)
                    {
                        Draw(n.Left, depth + 1, xmin, x, x, y);
                        Draw(n.Right, depth + 1, x, xmax, x, y);
                    }
                }
                Draw(root, 0, 10, w - 10, null, null);
            }
            AdvTreeCanvas.Children.Add(new DrawingVisualHost(dv));
        }

        // ---- predict ----
        private void BuildAdvPredictInputs()
        {
            AdvPredictInputs.Children.Clear();
            _advPredictBoxes.Clear();
            if (_advFeatureNames == null) return;
            foreach (var name in _advPipeline?.InputNames ?? _advFeatureNames)
            {
                AdvPredictInputs.Children.Add(new TextBlock { Text = name, Foreground = AdvB("#334155"), FontSize = 12, Margin = new Thickness(0, 6, 0, 2) });
                var tb = new TextBox { Text = "0", FontSize = 13, Background = AdvB("#F1F5F9"), Foreground = Brushes.DarkSlateGray, BorderBrush = AdvB("#E2E7EF"), Padding = new Thickness(6, 4, 6, 4) };
                _advPredictBoxes.Add(tb);
                AdvPredictInputs.Children.Add(tb);
            }
        }
        private void AdvPredict_Click(object sender, RoutedEventArgs e)
        {
            if (_advModel == null) { AdvPredictResult.Text = "Train a model first."; return; }
            var x = new double[_advPredictBoxes.Count];
            for (int i = 0; i < x.Length; i++)
                if (!double.TryParse(_advPredictBoxes[i].Text.Trim(), NumberStyles.Any, CultureInfo.InvariantCulture, out x[i]))
                { AdvPredictResult.Text = $"Invalid value for {(_advPipeline?.InputNames ?? _advFeatureNames)[i]}"; return; }
            try
            {
                var features = (_advPipeline?.Transform(x) ?? x).Select(v => (float)v).ToArray();
                var p = _advModel.Predict(new float[][] { features });
                AdvPredictResult.Text = $"{_advPipeline?.TargetName ?? "Prediction"}: {(_advPipeline?.RestoreTarget(p[0]) ?? p[0]):G6}";
            }
            catch (Exception ex) { AdvPredictResult.Text = "Predict error: " + ex.Message; }
        }

        private void AdvSaveModel_Click(object sender, RoutedEventArgs e)
        {
            if (_advModel == null) { AdvPredictResult.Text = "Train a model first."; return; }
            var dlg = new Microsoft.Win32.SaveFileDialog
            {
                Filter = "ArchiAI Model|*.aimodel",
                FileName = RegModelInfo.Display(_advTrainedType).Replace(" ", "_") + ".aimodel"
            };
            if (dlg.ShowDialog() == true)
            {
                try { RegModelIO.Save(_advModel, _advTrainedType, _advFeatureNames, dlg.FileName, _advPipeline); AdvPredictResult.Text = "✅ Saved: " + dlg.FileName; }
                catch (Exception ex) { AdvPredictResult.Text = "Save error: " + ex.Message; }
            }
        }

        private void AdvLoadModel_Click(object sender, RoutedEventArgs e)
        {
            var dlg = new Microsoft.Win32.OpenFileDialog { Filter = "ArchiAI Model|*.aimodel" };
            if (dlg.ShowDialog() != true) return;
            try
            {
                _advModel = RegModelIO.Load(dlg.FileName, out var type, out var feats, out _advPipeline);
                AdvCvTable.Show(null); ShowTuning(AdvTuneCard, null);
                _advTrainedType = type; _advFeatureNames = feats;
                CmbRegAlgo.SelectedIndex = (int)type + 2;   // switch dropdown to the matching algorithm panel
                BuildAdvPredictInputs();
                AdvPredictResult.Text = $"✅ Loaded {RegModelInfo.Display(type)} — enter feature values and Predict.";
            }
            catch (Exception ex) { AdvPredictResult.Text = "Load error: " + ex.Message; }
        }

        private static SolidColorBrush AdvB(string hex) => new SolidColorBrush((Color)ColorConverter.ConvertFromString(hex));
    }
}
