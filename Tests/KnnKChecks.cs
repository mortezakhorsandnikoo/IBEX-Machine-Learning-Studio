using System.Data;
using System.Windows;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;
using LiveChartsCore.SkiaSharpView.WPF;

internal static partial class Smoke
{
    // KNN tuning of k alone ("Only k, over a range"): validation curve of accuracy against k, final fit at the best k.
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
        var search = holdout.Tune(ds, 2, names, false, 5, false, null, default, new KnnKRange(1, 25, 2));
        Assert(search.Scores.Count == 13 && !search.UsedKFold && search.ValidationRows == 30 && search.TestRows == 30, "k only: k = 1, 3, ..., 25 scored on the 30 validation rows");
        Assert(search.ParamLabels.Length == 1 && holdout.Neighbors == 5, "Only k is tuned and the engine's own k is unchanged");
        Assert(search.Scores.Where(s => s.Ok).All(s => s.ValA <= search.Best.ValA), "Best k has the highest validation accuracy");
        Assert(search.Scores.Where(s => s.Ok && s.ValA == search.Best.ValA && s.ValB == search.Best.ValB).All(s => s.Config["K"] <= search.Best.Config["K"]), "Ties go to the better macro-F1, then the larger k");
        var check = new ClassificationEngine { Type = ClassifierType.KNN, Ratios = new SplitRatios(0.6, 0.2, 0.2), Seed = 42 };
        check.Apply(search.Best.Config);
        Assert(Math.Abs(check.Run(ds, 2, names).ValAccuracy - search.Best.ValA) < 1e-9, "Best k's score equals a normal holdout run's validation accuracy");

        var kfold = new ClassificationEngine { Type = ClassifierType.KNN, Ratios = new SplitRatios(0.8, 0, 0.2), Seed = 42 };
        var byFolds = kfold.Tune(ds, 2, names, true, 5, true, null, default, new KnnKRange(1, 500, 1));
        Assert(byFolds.UsedKFold && byFolds.K == 5 && byFolds.Scores.Count == 96 && byFolds.Metrics.UseB, "K-fold k search by macro-F1 skips k above the 96 training rows per fold");
        kfold.Apply(byFolds.Best.Config);
        Assert(Math.Abs(kfold.CrossValidate(ds, 2, names, 5).MeanF1 - byFolds.Best.ValB) < 1e-9, "K-fold best k equals a normal K-fold run");

        // ---- UI: Classification, KNN, Holdout, Tune = Only k ----
        Assert(view.LoadDataset(blobs), "Blobs load for the k search");
        window.ShowSection(3); await Settle(window);
        Find<ComboBox>(view, "CmbClsAlgo").SelectedIndex = 1; await Settle(window);
        Find<ValidationSplitPanel>(view, "ClsSplit").Set(ValidationMethod.Holdout, 20, 20);
        var tune = Find<TuningOptions>(view, "ClsTune");
        tune.EnableBox.IsChecked = true;
        Assert(Find<StackPanel>(view, "ClsTuneKnnPanel").Visibility == Visibility.Visible, "KNN tuning choices appear with tuning on");
        Find<ComboBox>(view, "CmbClsTuneKnnMode").SelectedIndex = 0;
        Find<TextBox>(view, "TxtClsKMin").Text = "1";
        Find<TextBox>(view, "TxtClsKMax").Text = "15";
        Find<TextBox>(view, "TxtClsKStep").Text = "1";
        Click(view, "ClsTrain_Click");
        var card = Find<TuningCard>(view, "ClsTuneCard");
        await Until(() => card.Result != null && Find<TextBox>(view, "TxtClsResults").Text.Contains("Test accuracy"));
        await Settle(window);
        var res = card.Result;
        Assert(res != null && res.Scores.Count == 15 && !res.UsedKFold, "UI tunes k = 1..15 on the validation split");
        int bestK = (int)res.Best.Config["K"];
        Assert(Find<TextBox>(view, "TxtClsK").Text == bestK.ToString(System.Globalization.CultureInfo.InvariantCulture), "Best k is written into the k box");
        var cls = Field<ClassificationResult>(view, "_clsResult");
        Assert(cls != null && cls.HasTest && cls.K == bestK, "Final model uses the best k and is scored on the test rows");
        Assert(card.TitleA.Text.EndsWith("by k") && card.ChartA.IsVisible && card.ChartA.Series.Count() >= 3, "Tuning card plots accuracy against k");
        var table = ((DataView)card.Grid.ItemsSource).Table;
        Assert(table.Rows.Count == 15 && table.Columns.Contains("k") && table.Rows.Cast<DataRow>().Count(r => (string)r["Result"] == TuningCard.BestMark) == 1, "k table lists every k and marks one best");
        Render(window, "knn-best-k");

        // Manual k still works and hides the card.
        tune.EnableBox.IsChecked = false;
        Assert(Find<StackPanel>(view, "ClsTuneKnnPanel").Visibility == Visibility.Collapsed, "KNN tuning choices hide with tuning off");
        Find<TextBox>(view, "TxtClsK").Text = "3";
        Click(view, "ClsTrain_Click");
        await Until(() => Field<ClassificationResult>(view, "_clsResult")?.K == 3);
        Assert(Field<ClassificationResult>(view, "_clsResult").K == 3 && !card.IsVisible, "Manual k is unchanged and hides the tuning card");
    }
}
