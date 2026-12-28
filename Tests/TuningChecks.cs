using System.Data;
using System.Windows;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;
using LiveChartsCore.SkiaSharpView.WPF;

internal static partial class Smoke
{
    // Automatic hyperparameter tuning: validation-only grid search on Linear, Advanced regression and Classification.
    private static async Task CheckHyperparameterTuning(MainWindow window, MLView view)
    {
        // ---- Engine ----
        var rnd = new Random(5);
        string blobs = System.IO.Path.Combine(output, "blobs.csv");
        System.IO.File.WriteAllText(blobs, "x1,x2,label\n" + string.Join("\n", Enumerable.Range(0, 150).Select(i =>
        {
            int c = i % 3;
            return FormattableString.Invariant($"{c * 2.0 + rnd.NextDouble() * 2.5},{(c == 1 ? 2.0 : 0.0) + rnd.NextDouble() * 2.5},{c}");
        })));
        var ds = MLDataset.LoadCsv(blobs);
        var names = new[] { "x1", "x2" };
        var kfold = new SplitRatios(0.8, 0, 0.2);
        var knn = new ClassificationEngine { Type = ClassifierType.KNN, Ratios = kfold, Seed = 42 };
        var tuned = knn.Tune(ds, 2, names, true, 5, false);
        Assert(tuned.Scores.Count == 42 && tuned.UsedKFold && tuned.K == 5, "KNN grid: 7 K values × 2 weightings × 3 metrics, K-fold");
        Assert(tuned.TestRows == 30 && tuned.ValidationRows == 120, "Tuning uses only the 120 non-test rows");
        Assert(knn.Neighbors == 5 && knn.KnnMetric == "euclidean", "Tuning does not change the engine's own settings");
        knn.Apply(tuned.Best.Config);
        var cv = knn.CrossValidate(ds, 2, names, 5);
        Assert(Math.Abs(cv.MeanAccuracy - tuned.Best.ValA) < 1e-9, "Best combination's score equals a normal K-fold run with those settings");
        Assert(tuned.Scores.Where(s => s.Ok).All(s => s.ValA <= tuned.Best.ValA), "Best has the highest validation accuracy");

        var holdout = new ClassificationEngine { Type = ClassifierType.RandomForest, Ratios = new SplitRatios(0.6, 0.2, 0.2), Seed = 1 }
            .Tune(ds, 2, names, false, 5, true);
        Assert(!holdout.UsedKFold && holdout.ValidationRows == 30 && holdout.Scores.Count == 18 && holdout.Metrics.UseB, "Holdout tunes Random Forest by macro-F1");
        bool noValidation = false;
        try { new ClassificationEngine { Type = ClassifierType.KNN, Ratios = kfold }.Tune(ds, 2, names, false, 5, false); }
        catch (ArgumentException ex) { noValidation = ex.Message.Contains("validation rows"); }
        Assert(noValidation, "Tuning without Holdout or K-fold asks for a validation method");
        bool nothing = false;
        try { new ClassificationEngine { Type = ClassifierType.NaiveBayes, Ratios = kfold }.Tune(ds, 2, names, true, 5, false); }
        catch (ArgumentException) { nothing = true; }
        Assert(nothing, "Naive Bayes has nothing to tune");
        var cts = new CancellationTokenSource(); cts.Cancel();
        bool cancelled = false;
        try { knn.Tune(ds, 2, names, true, 5, false, null, cts.Token); } catch (OperationCanceledException) { cancelled = true; }
        Assert(cancelled, "Cancel stops the search");

        // ---- UI: Classification (KNN, K-fold) ----
        Assert(view.LoadDataset(blobs), "Blobs load for tuning");
        window.ShowSection(3); await Settle(window);
        Find<ComboBox>(view, "CmbClsAlgo").SelectedIndex = 1; await Settle(window);
        var clsSplit = Find<ValidationSplitPanel>(view, "ClsSplit");
        clsSplit.Set(ValidationMethod.KFold, 20);
        var clsTune = Find<TuningOptions>(view, "ClsTune");
        clsTune.EnableBox.IsChecked = true;
        Find<ComboBox>(view, "CmbClsTuneKnnMode").SelectedIndex = 1;   // k × weights × metric grid
        Click(view, "ClsTrain_Click");
        await Until(() => Find<TuningCard>(view, "ClsTuneCard").Result != null && Find<TextBox>(view, "TxtClsResults").Text.Contains("Test accuracy"));
        var card = Find<TuningCard>(view, "ClsTuneCard");
        var res = card.Result;
        Assert(res != null && res.Scores.Count == 42, "Classification tuning runs the KNN grid");
        Assert(Find<TextBox>(view, "TxtClsK").Text == res.Best.Config["K"].ToString(System.Globalization.CultureInfo.InvariantCulture), "Best K is written into the K box");
        var cls = Field<ClassificationResult>(view, "_clsResult");
        Assert(cls != null && cls.HasTest && cls.K == (int)res.Best.Config["K"], "Final model uses the tuned settings and is scored on the test rows");
        await Settle(window);
        var table = ((DataView)card.Grid.ItemsSource).Table;
        Assert(table.Rows.Count == 42 && table.Rows.Cast<DataRow>().Count(r => (string)r["Result"] == TuningCard.BestMark) == 1, "Tuning table lists every combination and marks one best");
        Assert(card.IsVisible && card.ChartA.Series.Count() >= 3 && card.ChartB.Series.Count() >= 3, "Tuning charts show train, validation and the chosen combination");
        Assert(view.BuildExportTables().ContainsKey("cls_tuning"), "Tuning table is included in table export");
        Render(window, "tuning-classification");

        clsSplit.Set(ValidationMethod.None, 20);
        Click(view, "ClsTrain_Click");
        Assert(Find<TextBox>(view, "TxtClsResults").Text.Contains("validation rows"), "Tuning with Validation = None asks for Holdout or K-fold");
        clsTune.EnableBox.IsChecked = false;
        Find<TextBox>(view, "TxtClsK").Text = "3";
        Click(view, "ClsTrain_Click");
        await Until(() => Field<ClassificationResult>(view, "_clsResult")?.K == 3);
        Assert(Field<ClassificationResult>(view, "_clsResult").K == 3 && !Find<TuningCard>(view, "ClsTuneCard").IsVisible, "Manual settings still work and hide the tuning card");

        // ---- UI: Linear regression (L2, holdout) ----
        var sample = System.IO.Path.Combine(AppContext.BaseDirectory, "Samples", "curve.csv");
        Assert(view.LoadDataset(sample), "Sample loads for regression tuning");
        window.ShowSection(2); await Settle(window);
        Find<ComboBox>(view, "CmbRegAlgo").SelectedIndex = 0; await Settle(window);
        Find<ComboBox>(view, "CmbReg").SelectedIndex = (int)RegularizationType.L2;
        Find<ValidationSplitPanel>(view, "LinSplit").Set(ValidationMethod.Holdout, 20, 20);
        Find<TuningOptions>(view, "LinTune").EnableBox.IsChecked = true;
        Click(view, "Train_Click");
        await Until(() => Find<TuningCard>(view, "LinTuneCard").Result != null && Find<TextBox>(view, "TxtResults").Text.Contains("TEST SET"));
        var lin = Find<TuningCard>(view, "LinTuneCard").Result;
        Assert(lin != null && lin.Scores.Count == 6 && !lin.UsedKFold, "Linear tuning tries six λ values on the validation split");
        Assert(Find<TextBox>(view, "TxtLinLambda").Text == lin.Best.Config.Params[0].Text, "Best λ is written into the λ box");
        Find<TuningOptions>(view, "LinTune").EnableBox.IsChecked = false;

        // ---- UI: Advanced regression (Normal Equation ridge, K-fold) ----
        Find<ComboBox>(view, "CmbRegAlgo").SelectedIndex = 2; await Settle(window);
        Find<ValidationSplitPanel>(view, "AdvSplit").Set(ValidationMethod.KFold, 20);
        Find<CheckBox>(view, "ChkAdvCurves").IsChecked = false;
        Find<TuningOptions>(view, "AdvTune").EnableBox.IsChecked = true;
        Click(view, "AdvTrain_Click");
        await Until(() => Find<TuningCard>(view, "AdvTuneCard").Result != null && Find<Button>(view, "BtnAdvTrain").IsEnabled && Find<TextBox>(view, "TxtAdvResults").Text.Contains("TEST"));
        var adv = Find<TuningCard>(view, "AdvTuneCard").Result;
        Assert(adv != null && adv.UsedKFold && adv.Scores.Count == 7, "Advanced regression tunes the ridge λ with K-fold");
        await Settle(window);
        Assert(view.BuildExportTables().ContainsKey("adv_tuning"), "Advanced tuning table is exported");
        Render(window, "tuning-advanced");
        Find<TuningOptions>(view, "AdvTune").EnableBox.IsChecked = false;

        // LWR scale hint: shown only without standardization when feature spreads differ more than 10×.
        string mixed = System.IO.Path.Combine(output, "mixed_scales.csv");
        System.IO.File.WriteAllText(mixed, "small,large,y\n" + string.Join("\n", Enumerable.Range(0, 60).Select(i =>
            FormattableString.Invariant($"{(i % 7) * 0.1},{(i % 5) * 100},{i * 0.5 + (i % 3)}"))));
        var mixedDs = MLDataset.LoadCsv(mixed);
        Assert(MLView.FeatureSpreadRatio(mixedDs, 2, out var wide, out var narrow) > 100 && wide == "large" && narrow == "small", "Feature spread ratio finds the widest and narrowest columns");
        Assert(view.LoadDataset(mixed), "Mixed-scale data loads");
        window.ShowSection(2); await Settle(window);
        Find<ComboBox>(view, "CmbRegAlgo").SelectedIndex = 2 + (int)RegModelType.LWR; await Settle(window);
        Find<ValidationSplitPanel>(view, "AdvSplit").Set(ValidationMethod.None, 20);
        Find<ComboBox>(view, "AdvScaling").SelectedIndex = (int)ScalingMethod.None;
        Click(view, "AdvTrain_Click");
        await Until(() => Find<Button>(view, "BtnAdvTrain").IsEnabled);
        Assert(Find<Border>(view, "AdvScaleWarning").Visibility == Visibility.Visible, "LWR on raw mixed scales shows the standardize hint");
        Find<ComboBox>(view, "AdvScaling").SelectedIndex = (int)ScalingMethod.ZScore;
        Click(view, "AdvTrain_Click");
        await Until(() => Find<Button>(view, "BtnAdvTrain").IsEnabled);
        Assert(Find<Border>(view, "AdvScaleWarning").Visibility == Visibility.Collapsed, "Standardized LWR hides the hint");
        Find<ComboBox>(view, "AdvScaling").SelectedIndex = (int)ScalingMethod.None;
    }

    private static async Task Until(Func<bool> done, int seconds = 60)
    {
        var deadline = DateTime.UtcNow.AddSeconds(seconds);
        while (!done() && DateTime.UtcNow < deadline) await Task.Delay(40);
    }
}
