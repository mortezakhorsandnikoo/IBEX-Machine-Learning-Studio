using System.Data;
using System.Windows;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;
using LiveChartsCore.SkiaSharpView.WPF;

internal static partial class Smoke
{
    // Automatic polynomial degree selection: validation-only search, chart + table, final fit at the chosen degree.
    private static async Task CheckPolyAutoDegree(MainWindow window, MLView view)
    {
        // Engine: a cubic signal is found, the test rows are never part of the search, and failures are reported.
        var rnd = new Random(3);
        string cubic = System.IO.Path.Combine(output, "cubic.csv");
        System.IO.File.WriteAllText(cubic, "x,y\n" + string.Join("\n", Enumerable.Range(0, 200).Select(_ =>
        {
            double x = rnd.NextDouble() * 4 - 2;
            return FormattableString.Invariant($"{x},{1 + 2 * x - 1.5 * x * x * x + rnd.NextDouble() * 0.6}");
        })));
        var ds = MLDataset.LoadCsv(cubic);
        var search = PolynomialRegressionEngine.SelectDegree(ds, 1, 5, 0.01, 4000, SplitRatios.Default, 42, ScalingMethod.ZScore, true, 5, DegreeCriterion.ValidationR2, null, true);
        Assert(search.BestDegree == 3 && search.Scores.Count == 5, "Degree search finds the cubic signal (best " + search.BestDegree + ")");
        Assert(search.TestRows == 40 && search.ValidationRows == 160, "Degree search uses only the 160 non-test rows");
        var holdout = PolynomialRegressionEngine.SelectDegree(ds, 1, 4, 0.01, 4000, new SplitRatios(0.6, 0.2, 0.2), 42, ScalingMethod.ZScore, false, 5, DegreeCriterion.ValidationRmse);
        Assert(!holdout.UsedKFold && holdout.ValidationRows == 40 && holdout.BestDegree >= 3, "Validation split scores each degree");
        var raw = PolynomialRegressionEngine.SelectDegree(ds, 1, 8, 0.05, 2000, SplitRatios.Default, 42, ScalingMethod.None, true, 5, DegreeCriterion.ValidationR2);
        Assert(raw.Scores.Any(s => !s.Ok && s.Error != null) && raw.Scores.First(s => s.Degree == raw.BestDegree).Ok, "Diverging degrees are reported and skipped");
        bool noValidation = false;
        try { PolynomialRegressionEngine.SelectDegree(ds, 1, 3, 0.01, 100, SplitRatios.Default, 42, ScalingMethod.None, false, 5, DegreeCriterion.ValidationR2); }
        catch (ArgumentException) { noValidation = true; }
        Assert(noValidation, "Degree search without K-fold needs a validation share");

        // Regularization: L2 / L1 shrink the polynomial weights; None leaves them unchanged.
        double SumW(PolynomialRegressionResult r) => r.Weights.Sum(Math.Abs);
        var plain = PolynomialRegressionEngine.Train(ds, 1, 3, 0.01, 4000, SplitRatios.Default, 42, ScalingMethod.ZScore);
        var ridge = PolynomialRegressionEngine.Train(ds, 1, 3, 0.01, 4000, SplitRatios.Default, 42, ScalingMethod.ZScore, RegularizationType.L2, 0.1);
        var lasso = PolynomialRegressionEngine.Train(ds, 1, 3, 0.01, 4000, SplitRatios.Default, 42, ScalingMethod.ZScore, RegularizationType.L1, 0.1);
        Assert(SumW(ridge) < SumW(plain) && SumW(lasso) < SumW(plain), "Polynomial L2 and L1 shrink the weights");

        // UI: the sample curve, K-fold search (None is the default validation method).
        var sample = System.IO.Path.Combine(AppContext.BaseDirectory, "Samples", "curve.csv");
        Assert(view.LoadDataset(sample), "Sample reloads for degree selection");
        window.ShowSection(2); await Settle(window);
        Find<ComboBox>(view, "CmbRegAlgo").SelectedIndex = 1; await Settle(window);
        var split = Find<ValidationSplitPanel>(view, "PolySplit");
        Assert(split.Method == ValidationMethod.None, "None is the default validation method");
        split.Set(ValidationMethod.KFold, 20);
        Find<ComboBox>(view, "PolyScaling").SelectedIndex = (int)ScalingMethod.ZScore;
        Find<CheckBox>(view, "PolyAutoDegree").IsChecked = true;
        Assert(!Find<TextBox>(view, "PolyDegreeBox").IsEnabled && Find<StackPanel>(view, "PolyAutoPanel").Visibility == Visibility.Visible, "Auto mode replaces the fixed degree box");
        Find<TextBox>(view, "PolyMaxDegreeBox").Text = "4";
        await Train(view);
        await Settle(window);
        var found = Field<PolynomialDegreeSearchResult>(view, "_polyDegreeSearch");
        var model = Field<PolynomialRegressionResult>(view, "_polyResult");
        Assert(found != null && found.UsedKFold && found.Scores.Count == 4, "UI runs a K-fold degree search with the K-fold method");
        Assert(model.Degree == found.BestDegree, "Final model uses the chosen degree");
        Assert(model.HasTest && model.TestActual.Length == found.TestRows, "Final model is scored once on the held-out test rows");
        Assert(Find<Border>(view, "PolyDegreeCard").IsVisible, "Degree selection card is shown");
        var table = ((DataView)Find<DataGrid>(view, "PolyDegreeGrid").ItemsSource).Table;
        Assert(table.Rows.Count == 4 && table.Rows.Cast<DataRow>().Count(r => (string)r["Result"] == "★ Best") == 1, "Degree table lists every degree and marks one best");
        foreach (string name in new[] { "PolyDegreeR2Chart", "PolyDegreeRmseChart" })
        {
            var chart = Find<CartesianChart>(view, name);
            Assert(chart.IsVisible && chart.ActualWidth > 150 && chart.Series.Count() >= 3, name + " shows train, validation and the chosen degree");
        }
        Assert(view.BuildExportTables().ContainsKey("poly_degree_selection"), "Degree table is included in table export");
        Render(window, "polynomial-auto-degree");

        // Holdout: the validation share scores each degree. None: the search asks for a validation method.
        split.Set(ValidationMethod.Holdout, 20, 20);
        await Train(view);
        var byHoldout = Field<PolynomialDegreeSearchResult>(view, "_polyDegreeSearch");
        Assert(byHoldout != null && !byHoldout.UsedKFold && byHoldout.ValidationRows == 16, "Holdout % scores each degree on the validation share");
        split.Set(ValidationMethod.None, 20);
        Click(view, "PolyTrain_Click");
        Assert(!view.IsTrainingPolynomial && Find<TextBlock>(view, "PolyChartStatus").Text.Contains("needs validation rows"), "Auto degree with no validation asks for Holdout or K-fold");
        split.Set(ValidationMethod.Holdout, 20, 0);
        Assert(!split.TryRead(out _, out _, out _, out _), "Holdout needs a validation share above 0");
        split.Set(ValidationMethod.KFold, 20);

        // Manual mode still works and hides the card.
        Find<CheckBox>(view, "PolyAutoDegree").IsChecked = false;
        Find<TextBox>(view, "PolyDegreeBox").Text = "2";
        await Train(view);
        Assert(Field<PolynomialRegressionResult>(view, "_polyResult").Degree == 2 && !Find<Border>(view, "PolyDegreeCard").IsVisible, "Manual degree mode is unchanged");
        Find<ComboBox>(view, "PolyScaling").SelectedIndex = (int)ScalingMethod.None;
    }
}
