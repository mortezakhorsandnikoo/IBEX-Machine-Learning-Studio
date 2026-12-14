using ArchiAI.ML;

internal static partial class Smoke
{
    // Feature scaling lives inside each model and is fitted on the TRAINING rows only. Changing the
    // test rows (or, under K-fold, rows outside a fold's training part) must not change the fitted
    // scaling or the trained model: no information from the test rows may reach the model.
    private static void CheckScalingWithoutLeakage()
    {
        var rnd = new Random(7);
        const int n = 80;
        var rows = Enumerable.Range(0, n).Select(_ =>
        {
            double a = rnd.NextDouble() * 10, b = rnd.NextDouble() * 1000;
            return new[] { a, b, a + b / 100 > 10 ? 1.0 : 0.0 };
        }).ToArray();
        var headers = new[] { "A", "B", "Y" };
        var ratios = new SplitRatios(0.75, 0, 0.25);
        var sp = DataSplitter.Split(n, ratios, 42);
        // Same rows, but the test rows' features are far away from everything else.
        var shifted = rows.Select(r => (double[])r.Clone()).ToArray();
        foreach (int i in sp.Test) { shifted[i][0] = shifted[i][0] * 50 + 400; shifted[i][1] = -shifted[i][1] * 30; }
        var ds = MLDataset.FromRows(headers, rows);
        var dsShifted = MLDataset.FromRows(headers, shifted);

        bool Same(double[] a, double[] b) => a != null && b != null && a.Length == b.Length && a.Zip(b).All(p => Math.Abs(p.First - p.Second) < 1e-12);
        double Mean(int col) => sp.Train.Average(i => rows[i][col]);

        foreach (ScalingMethod method in new[] { ScalingMethod.ZScore, ScalingMethod.MinMax, ScalingMethod.MaxAbs })
        {
            // Classification (KNN uses the scaled features directly).
            var cls = new ClassificationEngine { Type = ClassifierType.KNN, Neighbors = 3, Ratios = ratios, Seed = 42, Scaling = method };
            var r1 = cls.Run(ds, 2, new[] { "A", "B" });
            var r2 = cls.Run(dsShifted, 2, new[] { "A", "B" });
            Assert(Same(r1.FeatureMeans, r2.FeatureMeans) && Same(r1.FeatureStds, r2.FeatureStds) && r1.TrainAccuracy == r2.TrainAccuracy,
                $"Classification {method} scaling ignores the test rows");
            if (method == ScalingMethod.ZScore)
                Assert(Math.Abs(r1.FeatureMeans[0] - Mean(0)) < 1e-9 && Math.Abs(r1.FeatureMeans[1] - Mean(1)) < 1e-9,
                    "Classification Z-score mean is the training-row mean");

            // Classification K-fold: the final model is fitted on the non-test rows only.
            var cv1 = cls.CrossValidate(ds, 2, new[] { "A", "B" }, 4);
            var cv2 = cls.CrossValidate(dsShifted, 2, new[] { "A", "B" }, 4);
            Assert(cv1.MeanAccuracy == cv2.MeanAccuracy && Same(cv1.FinalModel.FeatureMeans, cv2.FinalModel.FeatureMeans),
                $"Classification K-fold {method} scaling uses each fold's training rows only");

            // Linear regression.
            var lin = new LinearRegressionEngine { Ratios = ratios, Seed = 42, Scaling = method, Iterations = 20 };
            var l1 = lin.Run(ds, 2, new[] { "A", "B" });
            var l2 = lin.Run(dsShifted, 2, new[] { "A", "B" });
            Assert(Same(l1.FeatureMeans, l2.FeatureMeans) && Same(l1.FeatureStds, l2.FeatureStds) && Same(l1.Weights, l2.Weights),
                $"Linear regression {method} scaling ignores the test rows");

            // Polynomial regression (raw coefficients already include the training-row scaling).
            var p1 = PolynomialRegressionEngine.Train(ds, 2, 2, 0.01, 200, ratios, 42, method);
            var p2 = PolynomialRegressionEngine.Train(dsShifted, 2, 2, 0.01, 200, ratios, 42, method);
            Assert(Same(p1.Weights, p2.Weights) && Math.Abs(p1.Bias - p2.Bias) < 1e-9, $"Polynomial {method} scaling ignores the test rows");

            // Advanced regression models scale inside Train, which only ever sees the training rows.
            DatasetBuilder.Build(ds, 2, out float[][] X, out float[] y, out _);
            using var ne = RegModelFactory.Create(RegModelType.NormalEquation);
            ((IStandardizable)ne).Scaling = method;
            ne.Train(DatasetBuilder.Subset(X, y, sp.Train));
            var before = ne.Predict(new[] { X[sp.Test[0]] })[0];
            using var ne2 = RegModelFactory.Create(RegModelType.NormalEquation);
            ne2.LoadState(ne.SaveState());
            Assert(Math.Abs(ne2.Predict(new[] { X[sp.Test[0]] })[0] - before) < 1e-4, $"Advanced model keeps its {method} training-row scaling after save/load");
        }
    }
}
