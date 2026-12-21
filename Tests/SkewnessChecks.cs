using System.IO;
using System.Windows;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;

internal static partial class Smoke
{
    // Prepare data → Skewness check: follows the current data (removed columns), flags skewed columns,
    // suggests a transform and writes it into the working copy that the models use.
    private static async Task CheckSkewness(MainWindow window, MLView view)
    {
        // Engine: same skewness as pandas .skew(), and log is suggested for log-normal data.
        Assert(Math.Abs(SkewTransforms.Skewness(new double[] { 1, 2, 3, 4, 10 }) - 1.69706) < 1e-4, "Skewness matches pandas .skew() (1, 2, 3, 4, 10 → 1.697)");
        var rnd = new Random(7);
        var lognormal = Enumerable.Range(0, 400).Select(_ => Math.Exp(Math.Sqrt(-2 * Math.Log(1 - rnd.NextDouble())) * Math.Cos(2 * Math.PI * rnd.NextDouble()))).ToArray();
        var col = SkewTransforms.Analyze("price", lognormal);
        Assert(col.Level == SkewLevel.High && col.Recommended?.Kind == SkewTransformKind.Log && Math.Abs(col.Recommended.SkewAfter) < 0.3, "Log-normal column is highly skewed and log is suggested");
        Assert(SkewTransforms.Analyze("flag", new double[] { 0, 0, 0, 0, 1 }).SkipReason != null, "Binary columns are not transformed");

        // No leakage: Box-Cox / Yeo-Johnson λ comes from the training rows only, so changing test rows leaves it unchanged.
        var X = lognormal.Select((v, i) => new[] { v, i % 7.0 }).ToArray();
        var train = Enumerable.Range(0, 300).ToArray();
        var power = new TrainPrepOptions { PowerColumns = new Dictionary<string, SkewTransformKind> { { "price", SkewTransformKind.YeoJohnson } } };
        var f1 = FittedTrainPrep.Fit(X, null, train, new[] { "price", "b" }, power);
        var X2 = X.Select(r => (double[])r.Clone()).ToArray();
        for (int i = 300; i < X2.Length; i++) X2[i][0] *= 1000;
        var f2 = FittedTrainPrep.Fit(X2, null, train, new[] { "price", "b" }, power);
        Assert(f1.Power.PowerLambdas[0] == f2.Power.PowerLambdas[0], "Yeo-Johnson λ is fitted on the training rows only");
        Assert(Math.Abs(PredictionRecipe.Create(new[] { "price", "b" }, null, new[] { f1.Power }).Transform(X[0])[0] - f1.Apply(X[0])[0]) < 1e-12, "Predict replays the training-row λ");

        string folder = Path.Combine(output, "skewness");
        if (Directory.Exists(folder)) Directory.Delete(folder, true);
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, "sk.csv");
        var inv = System.Globalization.CultureInfo.InvariantCulture;
        var lines = new List<string> { "id,price,size,y" };
        for (int i = 0; i < lognormal.Length; i++)
            lines.Add($"{i},{lognormal[i].ToString("R", inv)},{(i % 37).ToString(inv)},{(2 * Math.Log(lognormal[i]) + 1).ToString("R", inv)}");
        File.WriteAllLines(path, lines);
        view.LoadDataset(path); window.ShowSection(1); await Settle(window);
        await Until(() => Field<System.Collections.IList>(view, "_skewRows").Count == 4, "Skewness check lists every numeric column after import");

        var list = Find<ListBox>(view, "LstPrepColumns");
        list.SelectedItems.Clear();
        list.SelectedItems.Add(list.Items.OfType<ListBoxItem>().First(item => ((string)item.Content).Contains("] id  ")));
        Click(view, "RemoveColumns_Click");
        await Until(() => Field<System.Collections.IList>(view, "_skewRows").Count == 3, "Skewness check follows removed columns");
        Assert(Find<FrameworkElement>(view, "SkewBorder").Visibility == Visibility.Visible, "Skewness check is shown on Prepare data");
        await Settle(window); Render(window, "skewness-check");

        Click(view, "ApplySkewTransforms_Click");
        var edited = File.ReadAllLines(Path.Combine(folder, "sk_edited.csv"));
        Assert(edited[0] == "log_price,size,y", "The highly skewed column is replaced by log_price in the working copy (" + edited[0] + ")");
        double first = double.Parse(edited[1].Split(',')[0], inv);
        Assert(Math.Abs(first - Math.Log(lognormal[0])) < 1e-9, "log_price holds log(price)");
        var ds = Field<MLDataset>(view, "_dataset");
        Assert(ds.Headers.Contains("log_price") && Math.Abs(ds.Skewness(Array.IndexOf(ds.Headers, "log_price"))) < 0.5, "Models use the transformed, symmetric column");
        await Until(() => Field<System.Collections.IList>(view, "_skewRows").Count == 3, "Skewness check is recomputed after the transform");

        // Box-Cox / Yeo-Johnson are not written into the data: every model page gets them and fits λ itself.
        var rows = Field<System.Collections.IList>(view, "_skewRows").Cast<object>().ToList();
        var sizeRow = rows.First(r => ((SkewColumn)r.GetType().GetField("Column")!.GetValue(r)!).Name == "size");
        Assert(sizeRow.GetType().GetField("Choice")!.GetValue(sizeRow) == null, "Symmetric columns get no transform");
        string before = File.ReadAllText(Path.Combine(folder, "sk_edited.csv"));
        var powerColumns = Field<Dictionary<string, SkewTransformKind>>(view, "_powerColumns");
        powerColumns["size"] = SkewTransformKind.YeoJohnson;
        typeof(MLView).GetMethod("PushPowerColumns", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.Invoke(view, null);
        Assert(Find<TrainPrepPanel>(view, "LinPrep").TryRead(out var linPrep, out _) && linPrep.PowerColumns.ContainsKey("size"), "Model pages receive the Yeo-Johnson column");
        Assert(File.ReadAllText(Path.Combine(folder, "sk_edited.csv")) == before, "Yeo-Johnson does not change the data file");
        Click(view, "ClearPowerTransforms_Click");
        Assert(Find<TrainPrepPanel>(view, "LinPrep").TryRead(out linPrep, out _) && linPrep.PowerColumns.Count == 0, "Power transforms can be removed again");
    }
}
