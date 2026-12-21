using System.Globalization;
using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using ArchiAI;
using ArchiAI.ML;
using ArchiAI.Views;
using LiveChartsCore.SkiaSharpView.WPF;

internal static partial class Smoke
{
    private static T Field<T>(MLView view, string name) => (T)typeof(MLView).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(view)!;
    private static async Task Until(Func<bool> predicate, string message)
    {
        var deadline = DateTime.UtcNow.AddSeconds(30);
        while (!predicate() && DateTime.UtcNow < deadline) await Task.Delay(40);
        Assert(predicate(), message);
    }

    private static async Task CheckPcaAndPageResets(MainWindow window, MLView view)
    {
        var inv = CultureInfo.InvariantCulture;
        var rawRows = Enumerable.Range(0, 40).Select(i => new[] { 20.0 + i, 2.0 + (i % 7), 100.0 + 2*i + 3*(i%7) }).ToArray();
        string path = Path.Combine(output, "original-features.csv");
        File.WriteAllText(path, "Area,Height,Response\n" + string.Join("\n", rawRows.Select(row => string.Join(",", row.Select(v => v.ToString("R", inv))))));
        var original = MLDataset.LoadCsv(path);
        foreach (var method in new[] { NormMethod.ZScore, NormMethod.MinMax, NormMethod.MaxAbs })
        {
            var normalization = NormalizationRecipe.ForDataset(original, method);
            var normalized = PreprocessingEngine.NormalizeData(original, method);
            Assert(rawRows.SelectMany((row, i) => row.Select((v, c) => Math.Abs(normalization.Transform(original.Headers[c], v) - normalized.NormalizedData[i][c]))).Max() < 1e-10,
                method + " recipe reproduces normalization exactly");
        }
        var pca = PreprocessingEngine.RunPCA(original, 1, 1, true);
        var recipe = PredictionRecipe.Create(new[] { "PC1" }, "Response", new[] { PreprocessingStep.FromPca(pca) });
        Assert(recipe.InputNames.SequenceEqual(new[] { "Area", "Height" }), "PCA recipe asks for original feature names and excludes target");
        Assert(rawRows.Select((row, i) => Math.Abs(recipe.Transform(row.Take(2).ToArray())[0] - pca.ProjectedData[i][0])).Max() < 1e-10,
            "Prediction projection matches PCA training projection on every row");
        bool rejected = false;
        try { PredictionRecipe.Create(new[] { "Response" }, "PC1", new[] { PreprocessingStep.FromPca(pca) }); }
        catch (InvalidOperationException) { rejected = true; }
        Assert(rejected, "Supervised prediction rejects a PCA component as the target");
        string secondPath = Path.Combine(output, "second-pca.csv");
        File.WriteAllText(secondPath, "PC1,Response\n" + string.Join("\n", pca.ProjectedData.Select((row, i) => row[0].ToString("R", inv) + "," + rawRows[i][2].ToString("R", inv))));
        var secondPca = PreprocessingEngine.RunPCA(MLDataset.LoadCsv(secondPath), 1, 1, true);
        var repeatedRecipe = PredictionRecipe.Create(new[] { "PC1" }, "Response", new[] { PreprocessingStep.FromPca(pca), PreprocessingStep.FromPca(secondPca) });
        Assert(rawRows.Select((row, i) => Math.Abs(repeatedRecipe.Transform(row.Take(2).ToArray())[0] - secondPca.ProjectedData[i][0])).Max() < 1e-10,
            "Repeated PCA retains the full original-feature transformation chain");
        var legacy = new SavedModel { Type = "Linear", TargetName = "Response", FeatureNames = new[] { "Area", "Height" }, Weights = new[] { 2.0, 3.0 }, Bias = 7 };
        ModelIO.Save(legacy, Path.Combine(output, "legacy-no-pca.aimodel"));
        var restoredLegacy = ModelIO.Load(Path.Combine(output, "legacy-no-pca.aimodel"));
        Assert(restoredLegacy.Pipeline == null && restoredLegacy.PredictRaw(new[] { 4.0, 5.0 }) == 30,
            "Existing models without preprocessing metadata keep their original prediction behavior");

        view.LoadDataset(path); window.ShowSection(1); await Settle(window);
        Assert(view.FindName("CmbNormMethod") == null && typeof(MLView).GetMethod("Normalize_Click", BindingFlags.Instance | BindingFlags.NonPublic) == null,
            "Prepare data has no whole-file Normalize step (scaling lives inside each model, fitted on training rows)");
        foreach (string gone in new[] { "Anomaly_Click", "Pca_Click" })
            Assert(typeof(MLView).GetMethod(gone, BindingFlags.Instance | BindingFlags.NonPublic) == null,
                "Prepare data has no whole-file " + gone.Replace("_Click", "") + " step (it moved into the model pages)");
        Assert(Field<List<PreprocessingStep>>(view, "_preprocessingSteps").Count == 0 && Field<MLDataset>(view, "_dataset").Headers[0] == "Area",
            "The prepared data keeps its original columns");
        // Prepare data → Explore: PCA only shows; Explore: outliers changes nothing until "Remove these rows".
        string outlierPath = Path.Combine(output, "explore-outliers.csv");
        File.WriteAllText(outlierPath, "Name,A,B\n" + string.Join("\n", Enumerable.Range(0, 30).Select(i => $"r{i},{i},{(i * 7) % 11}")) + "\nbad,1000,-500\n");
        view.LoadDataset(outlierPath); window.ShowSection(1); await Settle(window);
        var exploreData = Field<MLDataset>(view, "_dataset");
        Click(view, "ExplorePca_Click");
        await Until(() => Find<Border>(view, "PcaBorder").Visibility == Visibility.Visible, "Explore: PCA shows its report");
        Assert(ReferenceEquals(exploreData, Field<MLDataset>(view, "_dataset")), "Explore: PCA does not change the data");
        Find<TextBox>(view, "TxtAnomalyThreshold").Text = "0.001";
        Click(view, "ExploreOutliers_Click");
        await Until(() => Find<Button>(view, "BtnRemoveOutliers").Visibility == Visibility.Visible, "Explore: outliers offers to remove what it found");
        Assert(ReferenceEquals(exploreData, Field<MLDataset>(view, "_dataset")) && exploreData.RowCount == 31, "Finding outliers does not change the data");
        Click(view, "RemoveOutliers_Click");
        var cleaned = Field<MLDataset>(view, "_dataset");
        Assert(cleaned.RowCount < 31 && cleaned.Rows.All(r => r[0] < 1000) && cleaned.AllHeaders.Contains("Name"),
            "Remove these rows drops the outlier rows and keeps the text column");
        Assert(Find<Border>(view, "OutlierResultBox").Visibility == Visibility.Visible
            && Find<TextBlock>(view, "TxtOutlierResult").Text.Contains($"31 rows → {cleaned.RowCount} rows")
            && Find<TextBlock>(view, "TxtAnomalyChartTitle").Text.StartsWith("After removal"),
            "After removing outliers the card says how many rows were removed and the chart shows what is left");

        view.LoadDataset(path); window.ShowSection(1); await Settle(window);
        // PCA inside each model: one component, fitted on that model's training rows.
        foreach (string panel in new[] { "LinPrep", "PolyPrep", "AdvPrep", "ClsPrep", "ClustPrep" })
            Find<TrainPrepPanel>(view, panel).Set(false, PcaChoice.FixedComponents, 1);
        double[] raw = rawRows[8].Take(2).ToArray();

        window.ShowSection(2); Find<ComboBox>(view, "CmbRegAlgo").SelectedIndex = 0;
        Find<ValidationSplitPanel>(view, "LinSplit").Method = ValidationMethod.None;
        Click(view, "Train_Click");
        await Until(() => Field<SavedModel>(view, "_linModel")?.Pipeline != null, "Linear model captures its preprocessing recipe");
        var linear = Field<SavedModel>(view, "_linModel");
        Assert(linear.FeatureNames.SequenceEqual(new[] { "PC1" }) && linear.Pipeline.Steps.Count == 1, "Linear model trains on its own PC1 and keeps the PCA step");
        Assert(linear.InputNames.SequenceEqual(new[] { "Area", "Height" }) && Field<List<TextBox>>(view, "_linInputs").Count == 2,
            "Linear prediction form uses two original features despite one PCA component");
        TestSavedModel(linear, "linear-pca.aimodel", raw);
        Fill(Field<List<TextBox>>(view, "_linInputs"), raw); Click(view, "LinPredict_Click");
        Assert(Find<TextBlock>(view, "LinPredictResult").Text.StartsWith("Response ="), "Linear prediction labels the original target");

        Find<ComboBox>(view, "CmbRegAlgo").SelectedIndex = 1;
        Find<ValidationSplitPanel>(view, "PolySplit").Method = ValidationMethod.None;
        await Train(view);
        var polynomial = Field<SavedModel>(view, "_polyModel");
        Assert(polynomial.InputNames.SequenceEqual(new[] { "Area", "Height" }), "Polynomial prediction uses original feature names");
        TestSavedModel(polynomial, "polynomial-pca.aimodel", raw);
        Fill(Field<List<TextBox>>(view, "_polyInputs"), raw); Click(view, "PolyPredict_Click");
        window.Width = 1440; window.Height = 900; await Settle(window);
        Find<StackPanel>(view, "PolyPredictInputs").BringIntoView(); await Settle(window);
        Render(window, "pca-original-feature-prediction");

        Find<ComboBox>(view, "CmbRegAlgo").SelectedIndex = 2;
        Find<ValidationSplitPanel>(view, "AdvSplit").Method = ValidationMethod.None;
        Find<CheckBox>(view, "ChkAdvCurves").IsChecked = false;
        Click(view, "AdvTrain_Click");
        await Until(() => Field<IRegressionModel>(view, "_advModel") != null, "Advanced regression trains on PCA data");
        var advanced = Field<IRegressionModel>(view, "_advModel");
        var advPipeline = Field<PredictionRecipe>(view, "_advPipeline");
        Assert(advPipeline.InputNames.SequenceEqual(new[] { "Area", "Height" }) && Field<List<TextBox>>(view, "_advPredictBoxes").Count == 2,
            "Advanced regression form uses original features");
        var advPath = Path.Combine(output, "advanced-pca.aimodel");
        RegModelIO.Save(advanced, RegModelType.NormalEquation, advPipeline.ModelFeatures, advPath, advPipeline);
        using (var loaded = RegModelIO.Load(advPath, out _, out _, out var restored))
        {
            var before = advPipeline.RestoreTarget(advanced.Predict(new[] { advPipeline.Transform(raw).Select(v => (float)v).ToArray() })[0]);
            var after = restored.RestoreTarget(loaded.Predict(new[] { restored.Transform(raw).Select(v => (float)v).ToArray() })[0]);
            Assert(Math.Abs(before - after) < 1e-6, "Advanced model save/load preserves PCA and target units");
        }
        Fill(Field<List<TextBox>>(view, "_advPredictBoxes"), raw); Click(view, "AdvPredict_Click");
        Assert(Find<TextBlock>(view, "AdvPredictResult").Text.StartsWith("Response:"), "Advanced prediction labels original target");

        window.ShowSection(3); await Settle(window);
        Find<ComboBox>(view, "CmbClsAlgo").SelectedIndex = 1;
        Find<ValidationSplitPanel>(view, "ClsSplit").Method = ValidationMethod.None;
        Click(view, "ClsTrain_Click");
        await Until(() => Field<ClassificationResult>(view, "_clsResult")?.Pipeline != null, "Classification captures its preprocessing pipeline");
        var classifier = Field<ClassificationResult>(view, "_clsResult");
        Assert(classifier.InputNames.SequenceEqual(new[] { "Area", "Height" }), "Classification prediction uses original features");
        string clsPath = Path.Combine(output, "classifier-pca.aiclf");
        ClassificationIO.Save(classifier, classifier.FeatureNames, classifier.TargetName, clsPath);
        var loadedCls = ClassificationIO.Load(clsPath, out _, out _);
        Assert(Math.Abs(classifier.PredictRaw(raw) - loadedCls.PredictRaw(raw)) < 1e-9, "Classifier save/load preserves original-input prediction");

        window.ShowSection(4); Click(view, "ClustRun_Click");
        Assert(Field<ClusterResult>(view, "_clustResult") == null, "K-Means waits until the elbow method has been shown");
        Click(view, "ClustElbow_Click");
        await Until(() => Field<(int k, double wcss)[]>(view, "_elbowCurve") != null, "Elbow method runs before K-Means");
        Find<TextBox>(view, "TxtClustK").Text = "3";
        Click(view, "ClustRun_Click");
        await Until(() => Field<ClusterResult>(view, "_clustResult") != null, "Clustering trains on prepared data");
        Assert(Field<PredictionRecipe>(view, "_clustPipeline").InputNames.SequenceEqual(original.Headers),
            "Clustering assignment uses original columns");
        Fill(Field<List<TextBox>>(view, "_clustPredictBoxes"), rawRows[8]); Click(view, "ClustPredict_Click");
        Assert(Find<TextBlock>(view, "ClustPredictResult").Text.StartsWith("Assigned to cluster:"), "Clustering applies PCA internally for assignment");
        Find<ComboBox>(view, "CmbClustAlgo").SelectedIndex = 2;
        Click(view, "ClustDendrogram_Click");
        await Until(() => Field<Dendrogram>(view, "_dendrogram") != null, "Dendrogram is built before hierarchical clustering");
        Find<TextBox>(view, "TxtClustK").Text = "2";
        Click(view, "ClustRun_Click");
        await Until(() => Field<ClusterResult>(view, "_clustResult") is { Type: ClustererType.Hierarchical, NumClusters: 2 },
            "Hierarchical clustering uses the number of clusters chosen from the dendrogram");

        // K-Medoids and K-Modes follow the same elbow-first workflow, each with its own curve.
        Find<ComboBox>(view, "CmbClustAlgo").SelectedIndex = 4;
        Click(view, "ClustRun_Click");
        Assert(Field<ClusterResult>(view, "_clustResult").Type == ClustererType.Hierarchical, "K-Medoids waits for its own elbow curve");
        Click(view, "ClustElbow_Click");
        await Until(() => Field<string>(view, "_elbowKey")?.StartsWith("kmedoids") == true, "Elbow curve runs for K-Medoids");
        Find<TextBox>(view, "TxtClustK").Text = "3";
        Click(view, "ClustRun_Click");
        await Until(() => Field<ClusterResult>(view, "_clustResult") is { Type: ClustererType.KMedoids, MedoidRows.Length: 3 },
            "K-Medoids (PAM) finds three medoid rows");
        Find<ComboBox>(view, "CmbClustAlgo").SelectedIndex = 5;
        Click(view, "ClustElbow_Click");
        await Until(() => Field<string>(view, "_elbowKey")?.StartsWith("kmodes") == true, "Elbow curve runs for K-Modes");
        Find<TextBox>(view, "TxtClustK").Text = "2";
        Click(view, "ClustRun_Click");
        await Until(() => Field<ClusterResult>(view, "_clustResult") is { Type: ClustererType.KModes, Modes: not null }, "K-Modes trains on categorical columns");
        Click(view, "ClustPredict_Click");
        Assert(Find<TextBlock>(view, "ClustPredictResult").Text.StartsWith("Assigned to cluster:"), "K-Modes assigns a row of category values");
        Find<ComboBox>(view, "CmbClustAlgo").SelectedIndex = 0;

        // Reset each page and verify the trained models on other pages remain usable.
        bool regressionReset = false;
        foreach (int page in new[] { 1, 0, 6, 2, 5, 4, 3 })
        {
            window.ShowSection(page); await Settle(window);
            Assert(Find<Button>(view, "ResetPageButton").IsVisible, "Reset action visible on workspace page " + page);
            var datasetBefore = Field<MLDataset>(view, "_dataset");
            var stepsBefore = Field<List<PreprocessingStep>>(view, "_preprocessingSteps").Count;
            Click(view, "ResetPage_Click"); await Settle(window);
            Assert(ReferenceEquals(datasetBefore, Field<MLDataset>(view, "_dataset")) && stepsBefore == Field<List<PreprocessingStep>>(view, "_preprocessingSteps").Count,
                "Page " + page + " reset preserves shared data and preprocessing lineage");
            Assert(view.BuildExportTables().Count == 0, "Page " + page + " reset removes its exported results");
            if (page == 2) regressionReset = true;
            if (!regressionReset)
                Assert(ReferenceEquals(linear, Field<SavedModel>(view, "_linModel")) && double.IsFinite(linear.PredictRaw(raw)),
                    "Page " + page + " reset preserves regression model and original-input predictions");
            if (page != 3)
                Assert(ReferenceEquals(classifier, Field<ClassificationResult>(view, "_clsResult")),
                    "Page " + page + " reset preserves the classification model");
        }
        Assert(Field<SavedModel>(view, "_linModel") == null && Field<SavedModel>(view, "_polyModel") == null
            && Field<IRegressionModel>(view, "_advModel") == null, "Regression reset clears all algorithm models on that page");
        window.ShowSection(0); await Settle(window);
        Assert(Find<Canvas>(view, "CorrCanvas").Children.Count == 0 && Find<DataGrid>(view, "DataPreview").ItemsSource == null,
            "Reset dataset page stays empty after navigation and layout changes");
        Render(window, "dataset-after-page-reset");
        window.ShowSection(3); Click(view, "ClsTrain_Click"); Click(view, "ResetPage_Click");
        await Task.Delay(1200);
        Assert(Field<ClassificationResult>(view, "_clsResult") == null && Find<TextBox>(view, "TxtClsResults").Text == "",
            "Reset discards a classification result that finishes in the background");

        void TestSavedModel(SavedModel model, string file, double[] input)
        {
            string savedPath = Path.Combine(output, file); ModelIO.Save(model, savedPath);
            var loaded = ModelIO.Load(savedPath);
            Assert(loaded.InputNames.SequenceEqual(model.InputNames) && Math.Abs(loaded.PredictRaw(input) - model.PredictRaw(input)) < 1e-9,
                model.Type + " save/load preserves original features, PCA, and target units");
        }
        void Fill(List<TextBox> boxes, double[] values)
        { for (int i = 0; i < values.Length; i++) boxes[i].Text = values[i].ToString("R", inv); }
    }
}
