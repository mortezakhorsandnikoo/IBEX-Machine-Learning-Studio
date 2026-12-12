using System.Data;
using System.Windows;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;
using LiveChartsCore.SkiaSharpView.WPF;

internal static partial class Smoke
{
    // KNN "Find the best k automatically": k range scored on validation rows only, accuracy-by-k card, final fit at the best k.
    private static async Task CheckKnnBestK(MainWindow window, MLView view)
    {
        // ---- Engine ----
        var rnd = new Random(11);
        string blobs = System.IO.Path.Combine(output, "knn_blobs.csv");
        System.IO.File.WriteAllText(blobs, "x1,x2,label\n" + string.Join("\n", Enumerable.Range(0, 150).Select(i =>
        {
            int c = i % 3;
            return FormattableString.Invariant($"{c * 2.0 + rnd.NextDouble() * 2.5},{(c == 1 ? 2.0 : 0.0) + rnd.NextDouble() * 2.5},{c}");
        })));
        var ds = MLDataset.LoadCsv(blobs);
        var names = new[] { "x1", "x2" };
        var holdout = new ClassificationEngine { Type = ClassifierType.KNN, Ratios = new SplitRatios(0.6, 0.2, 0.2), Seed = 42 };
        var search = holdout.SearchK(ds, 2, names, 1, 25, 2, false, 5, false);
        Assert(search.Scores.Count == 13 && !search.UsedKFold && search.ValidationRows == 30 && search.TestRows == 30, "k search: k = 1, 3, ..., 25 scored on the 30 validation rows");
        Assert(holdout.Neighbors == 5, "k search does not change the engine's own k");
        Assert(search.Scores.Where(s => s.Ok).All(s => s.ValA <= search.Best.ValA), "Best k has the highest validation accuracy");
        Assert(search.Scores.Where(s => s.Ok && s.ValA == search.Best.ValA).All(s => s.Config["K"] >= search.Best.Config["K"]), "Ties go to the smaller k");
        var check = new ClassificationEngine { Type = ClassifierType.KNN, Ratios = new SplitRatios(0.6, 0.2, 0.2), Seed = 42 };
        check.Apply(search.Best.Config);
        Assert(Math.Abs(check.Run(ds, 2, names).ValAccuracy - search.Best.ValA) < 1e-9, "Best k's score equals a normal holdout run's validation accuracy");

        var kfold = new ClassificationEngine { Type = ClassifierType.KNN, Ratios = new SplitRatios(0.8, 0, 0.2), Seed = 42 };
        var byFolds = kfold.SearchK(ds, 2, names, 1, 500, 1, true, 5, true);
        Assert(byFolds.UsedKFold && byFolds.K == 5 && byFolds.Scores.Count == 96 && byFolds.Metrics.UseB, "K-fold k search by macro-F1 skips k above the 96 training rows per fold");
        kfold.Apply(byFolds.Best.Config);
        Assert(Math.Abs(kfold.CrossValidate(ds, 2, names, 5).MeanF1 - byFolds.Best.ValB) < 1e-9, "K-fold best k equals a normal K-fold run");
        bool noValidation = false;
        try { new ClassificationEngine { Type = ClassifierType.KNN, Ratios = new SplitRatios(0.8, 0, 0.2) }.SearchK(ds, 2, names, 1, 10, 1, false, 5, false); }
        catch (ArgumentException ex) { noValidation = ex.Message.Contains("validation rows"); }
        Assert(noValidation, "k search without Holdout or K-fold asks for a validation method");

        // ---- UI: Classification, KNN, Holdout ----
        Assert(view.LoadDataset(blobs), "Blobs load for the k search");
        window.ShowSection(3); await Settle(window);
        Find<ComboBox>(view, "CmbClsAlgo").SelectedIndex = 1; await Settle(window);
        var split = Find<ValidationSplitPanel>(view, "ClsSplit");
        split.Set(ValidationMethod.Holdout, 20, 20);
        Find<TuningOptions>(view, "ClsTune").EnableBox.IsChecked = false;
        Find<CheckBox>(view, "ChkClsKnnAutoK").IsChecked = true;
        Assert(!Find<TextBox>(view, "TxtClsK").IsEnabled && Find<StackPanel>(view, "ClsKnnAutoPanel").Visibility == Visibility.Visible, "Auto k replaces the fixed k box");
        Find<TextBox>(view, "TxtClsKMin").Text = "1";
        Find<TextBox>(view, "TxtClsKMax").Text = "15";
        Find<TextBox>(view, "TxtClsKStep").Text = "1";
        Click(view, "ClsTrain_Click");
        var card = Find<TuningCard>(view, "ClsKnnKCard");
        await Until(() => card.Result != null && Find<TextBox>(view, "TxtClsResults").Text.Contains("Test accuracy"));
        await Settle(window);
        var res = card.Result;
        Assert(res != null && res.Scores.Count == 15 && !res.UsedKFold, "UI tries k = 1..15 on the validation split");
        int bestK = (int)res.Best.Config["K"];
        Assert(Find<TextBox>(view, "TxtClsK").Text == bestK.ToString(System.Globalization.CultureInfo.InvariantCulture), "Best k is written into the k box");
        var cls = Field<ClassificationResult>(view, "_clsResult");
        Assert(cls != null && cls.HasTest && cls.K == bestK, "Final model uses the best k and is scored on the test rows");
        Assert(card.IsVisible && !Find<TuningCard>(view, "ClsTuneCard").IsVisible, "Best k card is shown");
        var table = ((DataView)card.Grid.ItemsSource).Table;
        Assert(table.Rows.Count == 15 && table.Rows.Cast<DataRow>().Count(r => (string)r["Result"] == TuningCard.BestMark) == 1, "k table lists every k and marks one best");
        Assert(card.ChartA.IsVisible && card.ChartA.ActualWidth > 150 && card.ChartA.Series.Count() >= 3, "Accuracy-by-k chart shows train, validation and the best k");
        Assert(view.BuildExportTables().ContainsKey("knn_k_search"), "k table is included in table export");
        Render(window, "knn-best-k");

        // Both options at once, or Validation None: a message, nothing trained.
        Find<TuningOptions>(view, "ClsTune").EnableBox.IsChecked = true;
        Click(view, "ClsTrain_Click");
        await Until(() => Find<TextBox>(view, "TxtClsResults").Text.Contains("not both"));
        Assert(Find<TextBox>(view, "TxtClsResults").Text.Contains("not both"), "k search and tuning together ask for one of them");
        Find<TuningOptions>(view, "ClsTune").EnableBox.IsChecked = false;
        split.Set(ValidationMethod.None, 20);
        Click(view, "ClsTrain_Click");
        Assert(Find<TextBox>(view, "TxtClsResults").Text.Contains("validation rows"), "k search with Validation = None asks for Holdout or K-fold");

        // Manual k still works and hides the card.
        Find<CheckBox>(view, "ChkClsKnnAutoK").IsChecked = false;
        Find<TextBox>(view, "TxtClsK").Text = "3";
        Click(view, "ClsTrain_Click");
        await Until(() => Field<ClassificationResult>(view, "_clsResult")?.K == 3);
        Assert(Field<ClassificationResult>(view, "_clsResult").K == 3 && !card.IsVisible, "Manual k mode is unchanged and hides the k card");
    }
}
